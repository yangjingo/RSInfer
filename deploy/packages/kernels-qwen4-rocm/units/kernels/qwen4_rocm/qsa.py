# type: ignore
"""QSA scoring over the causally visible compressed pages."""

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_scores(query, indexes, pages, lanes, positions, scores,
                  groups: tl.constexpr, entries: tl.constexpr, ratio: tl.constexpr, budget: tl.constexpr,
                  stride_q: tl.constexpr, stride_head: tl.constexpr, stride_page: tl.constexpr,
                  heads: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    token = tl.program_id(0)
    end = tl.load(positions + token) + 1
    group = tl.program_id(1) * block + tl.arange(0, block)
    valid = (group < groups) & (group < end // ratio)
    score = tl.full((block,), 0, tl.float32)
    if end > budget and tl.program_id(1) * block < end // ratio:
        lane = tl.load(lanes + token)
        page = tl.load(pages + lane * stride_page + group // entries, valid, 0)
        slot = page * entries + group % entries
        channel = tl.arange(0, width)
        key = tl.load(indexes + slot[:, None] * width + channel[None, :], valid[:, None], 0).to(tl.float32)
        for head in tl.static_range(heads):
            q = tl.load(query + token * stride_q + head * stride_head + channel).to(tl.float32)
            score += tl.maximum(tl.sum(key * q[None, :], 1), 0.0)
    tl.store(scores + token * groups + group, score * (width ** -0.5), group < groups)


def paged_index_score(query: torch.Tensor, indexes: torch.Tensor, pages: torch.Tensor,
                      lanes: torch.Tensor, entries: int, groups: int, positions: torch.Tensor,
                      ratio: int, budget: int,
                      prefill_rows: tuple[tuple[int, int], ...] = ()) -> torch.Tensor:
    rows, heads, width = query.shape
    out = query.new_empty((rows, groups), dtype=torch.float32)
    if not out.numel():
        return out
    if not prefill_rows or rows <= 8:
        _paged_scores[(rows, triton.cdiv(groups, 16))](
            query, indexes, pages, lanes, positions, out, groups, entries, ratio, budget,
            query.stride(0), query.stride(1), pages.stride(0), heads, width, 16, num_warps=4)
        return out
    # The HIP operator writes only causally visible columns for one request.
    out.zero_()
    visible = positions.new_empty((rows,), dtype=torch.int32)
    table = pages.int().contiguous()
    cache = indexes.view(-1, entries, 1, width)
    begin = 0
    for lane, (count, length) in enumerate(prefill_rows):
        end = begin + count
        if count and length > budget:
            torch.ops.strix.qsa_indexer_bf16(out[begin:end, :length // ratio], visible[begin:end], query[begin:end],
                                            cache, table[lane], positions[begin:end], (positions[end - 1:end] + 1).int(),
                                            ratio, width ** 0.5)
        begin = end
    return out.masked_fill_(positions[:, None] < budget, 0.0)


def expand(blocks: torch.Tensor, positions: torch.Tensor, ratio: int) -> torch.Tensor:
    rows, groups = blocks.shape
    budget = groups * ratio
    result = blocks.new_empty((rows, budget + ratio - 1))
    if rows:
        token_rows = torch.arange(rows, dtype=torch.int32, device=positions.device)
        torch.ops.strix.qsa_expand_indices(result, blocks, positions, positions + 1, token_rows, ratio, budget)
    return result

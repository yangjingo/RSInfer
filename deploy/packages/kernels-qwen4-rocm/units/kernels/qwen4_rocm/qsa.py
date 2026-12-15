# type: ignore
"""QSA scoring over the causally visible compressed pages."""

import torch
import triton
import triton.language as tl


@triton.jit
def _normalize_rope(values, weight, cache, location, channel, width: tl.constexpr,
                    rotary_dim: tl.constexpr, eps: tl.constexpr):
    inverse_rms = tl.rsqrt(tl.sum(values * values, axis=0) / width + eps)
    normalized = (values * inverse_rms * (1.0 + weight)).to(tl.bfloat16).to(tl.float32)
    half: tl.constexpr = rotary_dim // 2
    rotated = channel < rotary_dim
    paired = tl.where(rotated, (channel + half) % rotary_dim, channel)
    other = tl.gather(normalized, paired, axis=0)
    frequency = channel % half
    cosine = tl.load(cache + location + frequency, rotated, 0).to(tl.bfloat16).to(tl.float32)
    sine = tl.load(cache + location + frequency + half, rotated, 0).to(tl.bfloat16).to(tl.float32)
    # Preserve the rounding at each BF16 product, as in the separate RoPE operations.
    first = (normalized * cosine).to(tl.bfloat16).to(tl.float32)
    second = (other * sine).to(tl.bfloat16).to(tl.float32)
    return tl.where(rotated, first + tl.where(channel < half, -second, second), normalized)


@triton.jit
def _qk_rope(q_gate, keys, q_weight, k_weight, cache, positions, queries, key_out, gate_out,
             q_stride: tl.constexpr, k_stride: tl.constexpr, cache_stride: tl.constexpr,
             q_heads: tl.constexpr, kv_heads: tl.constexpr, width: tl.constexpr,
             rotary_dim: tl.constexpr, eps: tl.constexpr):
    slot = tl.program_id(0)
    token = slot // (q_heads + kv_heads)
    head = slot % (q_heads + kv_heads)
    channel = tl.arange(0, width)
    location = tl.load(positions + token) * cache_stride
    if head < q_heads:
        start = token * q_stride + head * 2 * width + channel
        values = tl.load(q_gate + start).to(tl.float32)
        weights = tl.load(q_weight + channel).to(tl.float32)
        normed = _normalize_rope(values, weights, cache, location, channel, width, rotary_dim, eps)
        offset = (token * q_heads + head) * width + channel
        tl.store(queries + offset, normed)
        tl.store(gate_out + offset, tl.load(q_gate + start + width))
    else:
        local_head = head - q_heads
        values = tl.load(keys + token * k_stride + local_head * width + channel).to(tl.float32)
        weights = tl.load(k_weight + channel).to(tl.float32)
        normed = _normalize_rope(values, weights, cache, location, channel, width, rotary_dim, eps)
        tl.store(key_out + (token * kv_heads + local_head) * width + channel, normed)


def qk_norm_rope(catalog, q_gate: torch.Tensor, keys: torch.Tensor, q_weight: torch.Tensor,
                 k_weight: torch.Tensor, cache: torch.Tensor, positions: torch.Tensor, eps: float,
                 q_heads: int, kv_heads: int, width: int, rotary_dim: int,
                 has_gate: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if (not has_gate or q_gate.dtype != torch.bfloat16 or keys.dtype != q_gate.dtype
            or any(t.stride(-1) != 1 for t in (q_gate, keys, q_weight, k_weight, cache))):
        return catalog.resolve("reference.attn.qk_norm_rope_gate@1")(
            q_gate, keys, q_weight, k_weight, cache, positions, eps, q_heads, kv_heads, width, rotary_dim, has_gate)
    rows = q_gate.shape[0]
    q = q_gate.new_empty((rows, q_heads * width))
    k = keys.new_empty((rows, kv_heads * width))
    gate = torch.empty_like(q)
    if rows:
        _qk_rope[(rows * (q_heads + kv_heads),)](
            q_gate, keys, q_weight, k_weight, cache, positions.flatten().contiguous(), q, k, gate,
            q_gate.stride(0), keys.stride(0), cache.stride(0), q_heads, kv_heads, width, rotary_dim, eps,
            num_warps=4, enable_fp_fusion=False)
    return q, k, gate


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


@triton.jit
def _sort_visible(scores, selected, visible, count: tl.constexpr, tile: tl.constexpr):
    columns = tl.arange(0, tile)
    values = tl.load(scores + columns, columns < visible, 0.0)
    bits = tl.where(values == 0.0, 0.0, values).to(tl.uint32, bitcast=True)
    sign: tl.constexpr = 0x80000000
    ordered = tl.where((bits & sign) != 0, ~bits, bits ^ sign)
    ordered = tl.where(values != values, 0xFFFFFFFF, ordered)
    # Break equal-score ties by the lowest block ID, including negative zero.
    keys = (ordered.to(tl.uint64) << 32) | (0xFFFFFFFF - columns.to(tl.uint32)).to(tl.uint64)
    keys = tl.topk(tl.where(columns < visible, keys, 0), count, descending=True)
    ids = (0xFFFFFFFF - keys.to(tl.uint32)).to(tl.int32)
    rank = tl.arange(0, count)
    tl.store(selected + rank, tl.where(rank < visible, ids, -1))


@triton.jit
def _select_small_rows(scores, positions, selected, groups: tl.constexpr, stride_s: tl.constexpr,
                       ratio: tl.constexpr, count: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0)
    visible = tl.minimum(tl.maximum(tl.load(positions + row) + 1, 0) // ratio, groups)
    scores += row * stride_s
    selected += row * count
    rank = tl.arange(0, count)
    unchanged = tl.full((), False, tl.int1)
    if visible <= count:
        values = tl.load(scores + rank, rank < visible, 0.0)
        unchanged = tl.sum(((values != 0) & (rank < visible)).to(tl.int32), 0) == 0
    if unchanged:
        tl.store(selected + rank, tl.where(rank < visible, rank, -1))
    elif tile > 1024 and visible <= 1024:
        _sort_visible(scores, selected, visible, count, 1024)
    elif tile > 4096 and visible <= 4096:
        _sort_visible(scores, selected, visible, count, 4096)
    else:
        _sort_visible(scores, selected, visible, count, tile)


def select(catalog, scores: torch.Tensor, positions: torch.Tensor, ratio: int, count: int) -> torch.Tensor:
    """Select stable block IDs for decode-sized batches without sorting all-zero short rows."""
    rows, groups = scores.shape
    if (count != 512 or not count <= groups <= 16384 or rows > 64 or scores.dtype != torch.float32
            or scores.stride(1) != 1 or not positions.is_contiguous()):
        return catalog.resolve("reference.qwen4.qsa_select@1")(scores, positions, ratio, count)
    result = positions.new_empty((rows, count), dtype=torch.int32)
    if rows:
        _select_small_rows[(rows,)](scores, positions, result, groups, scores.stride(0), ratio,
                                   count, triton.next_power_of_2(groups), num_warps=16)
    return result


def expand(blocks: torch.Tensor, positions: torch.Tensor, ratio: int) -> torch.Tensor:
    rows, groups = blocks.shape
    budget = groups * ratio
    result = blocks.new_empty((rows, budget + ratio - 1))
    if rows:
        token_rows = torch.arange(rows, dtype=torch.int32, device=positions.device)
        torch.ops.strix.qsa_expand_indices(result, blocks, positions, positions + 1, token_rows, ratio, budget)
    return result

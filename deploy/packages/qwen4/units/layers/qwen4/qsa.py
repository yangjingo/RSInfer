# Copyright 2023-2026 SGLang Team, and contributors to vLLM.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA arithmetic as pure torch (no framework imports), so it is testable on CPU and a kernel
package can replace each piece behind the ``qwen4.qsa_*@1`` definitions.

- ``select_blocks``: ``qwen4.qsa_index_score@1`` + ``qwen4.qsa_select@1`` (indexer scoring, causal
  stable top-k over completed compressed blocks);
- ``blocks_to_positions``: ``qwen4.qsa_expand@1`` (selected blocks -> token positions + open tail);
- ``sparse_attend``: ``qwen4.sparse_gqa@1`` (attention over the selected positions only).
"""
from __future__ import annotations

import torch

def select_blocks(q: torch.Tensor, blocks: torch.Tensor, positions: torch.Tensor, ratio: int,
                   block_topk: int, index_dim: int) -> torch.Tensor:
    """``qwen4.qsa_index_score@1`` + ``qwen4.qsa_select@1``: score each completed compressed block
    with the indexer's query (ReLU head dots, scaled), then the causal stable top-k. ``q`` ``[n, H,
    D]``, ``blocks`` ``[nb, D]``, ``positions`` ``[n]``. Returns ``[n, block_topk]`` ids (``-1``)."""
    n = q.shape[0]
    if blocks.shape[0] == 0:
        return torch.full((n, block_topk), -1, dtype=torch.int32, device=q.device)
    scores = torch.einsum("nhd,bd->nbh", q, blocks.float()).relu().sum(-1) / index_dim ** 0.5
    visible = ((positions + 1) // ratio).clamp_min(0)
    ids = torch.arange(scores.shape[1], device=q.device)[None] < visible[:, None]
    masked = scores.masked_fill(~ids, -torch.inf)
    top = torch.argsort(masked, dim=-1, descending=True, stable=True)[:, :block_topk]
    top = torch.where(ids.gather(1, top), top, -1).to(torch.int32)
    if top.shape[1] < block_topk:
        top = torch.nn.functional.pad(top, (0, block_topk - top.shape[1]), value=-1)
    return top

def blocks_to_positions(blocks: torch.Tensor, positions: torch.Tensor, ratio: int, seq: int) -> torch.Tensor:
    """``qwen4.qsa_expand@1``: expand selected block ids to token positions, plus the open group's
    causal tail (the block still being filled), clipped to the row and stably deduplicated."""
    n = blocks.shape[0]
    per_block = blocks.unsqueeze(-1) * ratio + torch.arange(ratio, device=blocks.device)
    end = positions.long() + 1
    valid = (blocks.unsqueeze(-1) >= 0) & ((blocks.unsqueeze(-1) + 1) * ratio <= end[:, None, None])
    per_block = torch.where(valid, per_block, -1).reshape(n, -1)
    tail = (end // ratio * ratio)[:, None] + torch.arange(ratio - 1, device=blocks.device)
    tail = torch.where(tail < end[:, None], tail, -1)
    cand = torch.cat([per_block, tail], dim=1)
    cand = torch.where(cand < seq, cand, -1)
    order = torch.arange(cand.shape[1], device=cand.device).expand_as(cand)
    return cand.gather(1, torch.argsort(torch.where(cand >= 0, order, order + cand.shape[1]), dim=1, stable=True))

def sparse_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor,
                  positions: torch.Tensor, num_kv_heads: int, scaling: float) -> torch.Tensor:
    """``qwen4.sparse_gqa@1``: attend each query row over the selected positions only. ``q`` ``[n, H,
    D]``, ``k``/``v`` ``[seq, Hkv, D]``, ``indices`` ``[n, S]`` row positions (``-1`` pad, and only
    the causal ones ``<= positions[row]`` are kept, as the reference masks them)."""
    n, h, _ = q.shape
    group = h // num_kv_heads
    acc = torch.zeros_like(q, dtype=torch.float32)
    for i in range(n):
        idx = indices[i]
        good = (idx >= 0) & (idx <= positions[i])
        if not bool(good.any()):
            continue
        sel = idx[good]
        kk = k[sel].float().repeat_interleave(group, dim=1)
        vv = v[sel].float().repeat_interleave(group, dim=1)
        logits = torch.einsum("hd,shd->hs", q[i].float(), kk) * scaling
        acc[i] = torch.einsum("hs,shd->hd", torch.softmax(logits, dim=-1), vv)
    return acc
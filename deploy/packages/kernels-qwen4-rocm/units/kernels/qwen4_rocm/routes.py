# type: ignore
# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Block-align local expert slots for libstrix GEMM, adapted from SGLang
02767951e250 (python/sglang/srt/rocm_muse_spark/muse_moe_triton.py, LICENSE.sglang).
All IDs are local. Gather segment starts directly for the 256-expert table.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _align_count_kernel(ids, counts, n, experts: tl.constexpr, block: tl.constexpr):
    offs = tl.program_id(0) * block + tl.arange(0, block)
    local = tl.load(ids + offs, offs < n, other=experts)
    valid = (local >= 0) & (local < experts)
    hist = tl.histogram(tl.where(valid, local, experts), 2 * experts)
    bins = tl.arange(0, 2 * experts)
    tl.atomic_add(counts + bins, hist, mask=bins < experts, sem="relaxed")


@triton.jit
def _align_scatter_kernel(ids, counts, sorted_ids, expert_ids, num_post, n, capacity,
                           experts: tl.constexpr, align: tl.constexpr, block: tl.constexpr):
    e = tl.arange(0, experts)
    lengths = tl.load(counts + e)
    padded = tl.cdiv(lengths, align) * align
    ends = tl.cumsum(padded, axis=0)
    starts = ends - padded
    offs = tl.program_id(0) * block + tl.arange(0, block)
    local = tl.load(ids + offs, offs < n, other=0)
    valid = (offs < n) & (local >= 0) & (local < experts)
    local = tl.where(valid, local, 0)
    # The GEMM writes back to the original token-route slot, independently
    # of how the slots within a single expert were ordered.
    rank = tl.atomic_add(counts + experts + local, 1, mask=valid, sem="relaxed")
    seg = tl.gather(starts, local, axis=0)
    tl.store(sorted_ids + seg + rank, offs, mask=valid)
    if tl.program_id(0) == 0:
        tl.store(num_post, tl.sum(padded, axis=0))
    # Each block belongs to the first expert whose padded end lies beyond its start.
    for first in range(tl.program_id(0) * 32, capacity, tl.num_programs(0) * 32):
        b = first + tl.arange(0, 32)
        owner = tl.sum((ends[None, :] <= (b * align)[:, None]).to(tl.int32), axis=1)
        tl.store(expert_ids + b, owner, mask=b < capacity)


def align_routes(picked: torch.Tensor, block: int, experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group local int32 route IDs; pad each expert to a whole GEMM block."""
    slots = picked.numel()
    capacity = min(slots, triton.cdiv(slots + experts * (block - 1), block))
    # Histogram followed by per-expert write cursors. One past the last slot is padding.
    counts = picked.new_zeros((2 * experts,))
    sorted_ids = picked.new_full((capacity * block,), slots)
    expert_ids = picked.new_empty((capacity,))
    num_post = picked.new_empty((1,))
    _align_count_kernel[(triton.cdiv(slots, 1024),)](picked, counts, slots, experts, 1024)
    _align_scatter_kernel[(triton.cdiv(slots, 256),)](
        picked, counts, sorted_ids, expert_ids, num_post, slots, capacity, experts, block, 256)
    return sorted_ids, expert_ids, num_post

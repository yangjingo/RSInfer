"""Bounded eager oracles for Qwen4's packed expert and paged attention layouts."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from kernels.qwen4.index_quant import quantize_rows
from kernels.qwen4.ops import block_dequant


def _activation(x: torch.Tensor, block: int) -> torch.Tensor:
    packed, scale = quantize_rows(x, block)
    return packed.float() * scale.repeat_interleave(block, -1)[:, :x.shape[-1]]


def gdn_output_gate(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen4 normalizes the recurrent output before applying its sigmoid gate."""
    values = x.float()
    normed = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    return (normed * weight.float() * z.float().sigmoid()).to(x.dtype)


def shared_gdn_prefill(*args: Any) -> None:
    """Request the shared GDN backend when a Qwen4 prefill specialization does not fit."""
    return None


def pack_dense_w8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    blocks = weight.float().unflatten(-1, (-1, 128))
    scales = (blocks.abs().amax(-1) / 127).to(weight.dtype)
    scales = torch.where(scales == 0, 1, scales)
    codes = ((blocks / scales.float().unsqueeze(-1)).round().clamp(-127, 127) + 128).to(torch.uint8)
    return codes.flatten(-2), scales


def linear(x: torch.Tensor, weight: torch.Tensor, w8_codes: torch.Tensor | None = None,
           w8_scales: torch.Tensor | None = None, *, prefill_weight: torch.Tensor | None = None) -> torch.Tensor:
    if prefill_weight is not None:
        return torch.mm(x, prefill_weight)
    return F.linear(x, weight)


def moe_fp8(x: torch.Tensor, picked: torch.Tensor, factors: torch.Tensor, gate_up: torch.Tensor,
            gate_up_scale: torch.Tensor, down: torch.Tensor, down_scale: torch.Tensor,
            block: int = 128) -> torch.Tensor:
    """Oracle for dynamic FP8 SwiGLU, one selected expert per token-route pair."""
    num_tokens, routes = picked.shape
    flat_experts = picked.reshape(-1)
    flat_x = _activation(x, block)
    gate, up = gate_up.chunk(2, dim=1)
    gate_scale, up_scale = gate_up_scale.chunk(2, dim=1)
    outputs: list[torch.Tensor] = []
    for start in range(0, flat_experts.numel(), 16):
        end = min(start + 16, flat_experts.numel())
        experts = flat_experts[start:end]
        tokens = torch.arange(start, end, device=x.device) // routes
        activations = flat_x[tokens, :, None]
        gate_weight = block_dequant(gate[experts].view(torch.float8_e4m3fn), gate_scale[experts], block)
        up_weight = block_dequant(up[experts].view(torch.float8_e4m3fn), up_scale[experts], block)
        g = torch.bmm(gate_weight, activations).squeeze(-1).to(x.dtype)
        u = torch.bmm(up_weight, activations).squeeze(-1).to(x.dtype)
        mid = _activation(F.silu(g) * u, block)
        down_weight = block_dequant(down[experts].view(torch.float8_e4m3fn), down_scale[experts], block)
        outputs.append(torch.bmm(down_weight, mid.unsqueeze(-1)).squeeze(-1))
    if not outputs:
        return torch.empty_like(x)
    expert_output = torch.cat(outputs).reshape(num_tokens, routes, x.shape[-1])
    return (expert_output * factors.float().unsqueeze(-1)).sum(dim=1).to(x.dtype)


def paged_index_score(query: torch.Tensor, indexes: torch.Tensor, page_table: torch.Tensor,
                      lanes: torch.Tensor, entries: int, max_groups: int, positions: torch.Tensor,
                      ratio: int, budget: int,
                      prefill_rows: tuple[tuple[int, int], ...] = ()) -> torch.Tensor:
    """Score visible compressed groups of rows that need sparse selection."""
    groups = torch.arange(max_groups, device=query.device)
    keys = page_table[lanes[:, None], groups[None, :] // entries] * entries + groups[None, :] % entries
    ends = positions + 1
    visible = (groups[None, :] < ends[:, None] // ratio) & (ends[:, None] > budget)
    results: list[torch.Tensor] = []
    for begin in range(0, query.shape[0], 32):
        end = begin + 32
        pooled = indexes[keys[begin:end]].float()
        scores = torch.bmm(pooled, query[begin:end].float().transpose(1, 2))
        result = scores.relu().sum(-1) * (query.shape[-1] ** -0.5)
        results.append(result.masked_fill(~visible[begin:end], 0.0))
    return torch.cat(results) if results else query.new_empty((0, max_groups), dtype=torch.float32)


def paged_sparse_gqa(query: torch.Tensor, k: torch.Tensor, v: torch.Tensor, page_table: torch.Tensor,
                     lanes: torch.Tensor, selected: torch.Tensor, page: int,
                     prefill_rows: tuple[tuple[int, int], ...] = ()) -> torch.Tensor:
    """Gather only selected physical rows and broadcast Q heads by KV group."""
    size, heads, dim = query.shape
    kv_heads = k.shape[1]
    result: list[torch.Tensor] = []
    for begin in range(0, size, 16):
        end = min(size, begin + 16)
        logical = selected[begin:end].clamp_min(0).long()
        valid = selected[begin:end] >= 0
        pages = page_table[lanes[begin:end, None], logical // page]
        slots = pages * page + logical % page
        keys, values = k[slots], v[slots]
        if k.dtype == torch.uint8:
            keys, values = keys.view(torch.float8_e4m3fn), values.view(torch.float8_e4m3fn)
        keys, values = keys.float().transpose(1, 2), values.float().transpose(1, 2)
        q = query[begin:end].float().reshape(end - begin, kv_heads, heads // kv_heads, dim)
        logits = (q @ keys.transpose(-1, -2)) * dim ** -0.5
        logits = logits.masked_fill(~valid[:, None, None, :], -torch.inf)
        logits = torch.where(valid.any(-1)[:, None, None, None], logits, 0.0)
        probabilities = logits.softmax(-1).masked_fill(~valid[:, None, None, :], 0.0)
        result.append((probabilities @ values).reshape(end - begin, heads, dim).to(query.dtype))
    return torch.cat(result) if result else torch.empty_like(query)

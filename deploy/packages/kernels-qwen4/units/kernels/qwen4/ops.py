"""CPU correctness kernels. No production GPU speed claims.

HC and PLE hash/gate semantics follow SGLang qwen4_exp.py (blob 4f245b3a)
and hyperconnection.py. QSA consumes preselected request-relative blocks;
indexer projection/scoring and physical page mapping are separate contracts.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def block_dequant(w: torch.Tensor, scales: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Multiply E4M3 weights by per-block inverse quantization scales."""
    if block <= 0 or w.ndim < 2:
        raise ValueError("invalid block geometry")
    m, n = w.shape[-2:]
    if scales.shape != (*w.shape[:-2], (m + block - 1) // block, (n + block - 1) // block):
        raise ValueError("invalid scale geometry")
    return w.float() * scales.float().repeat_interleave(block, -2).repeat_interleave(block, -1)[..., :m, :n]


def fp8_linear(x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Weight-only reference, not a native FP8 activation GEMM."""
    return F.linear(x.float(), block_dequant(w, scales, block))


def hc_norm(streams: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    values = streams.float()
    norm = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    return (norm + norm * weight.reshape(streams.shape[-2:]).float()).to(streams.dtype)


def hc_mix(residual: torch.Tensor, normed: torch.Tensor, down: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """[rows, streams, hidden] -> [rows, hidden], with precomputed RMS norm."""
    streams = residual.shape[-2]
    if normed.shape != residual.shape:
        raise ValueError("HC layout mismatch")
    low = F.linear(normed.flatten(-2), down)
    activated = F.silu(low.float() / streams).to(low.dtype)
    gate = F.linear(activated, up).float().sigmoid()
    return (gate.reshape_as(normed) * normed.float()).mean(-2).to(residual.dtype)


def hc_inject(residual: torch.Tensor, normed: torch.Tensor, output: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    streams = residual.shape[-2]
    gate = 2 * torch.sigmoid(F.linear(normed.flatten(-2), weight).float() / streams)
    return (residual.float() + gate.unsqueeze(-1) * output.float().unsqueeze(-2)).to(residual.dtype)


def hc_inject_mix(residual: torch.Tensor, normed: torch.Tensor, output: torch.Tensor, inject: torch.Tensor,
                  norm_weight: torch.Tensor, down: torch.Tensor, up: torch.Tensor, eps: float,
                  w8: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    residual = hc_inject(residual, normed, output, inject)
    normed = hc_norm(residual, norm_weight, eps)
    return residual, hc_mix(residual, normed, down, up), normed


def ngram_hash(contexts: torch.Tensor, multipliers: torch.Tensor, sizes: torch.Tensor,
               offsets: torch.Tensor, eos: int) -> torch.Tensor:
    """Hash the final token in each right-aligned context; EOS cuts prior history.

    Multipliers, prime vocabulary sizes and offsets are checkpoint buffers.
    Contexts are [rows, ngram_size], EOS-padded on the left.
    """
    width = contexts.shape[-1]
    if contexts.ndim != 2 or width < 2 or multipliers.shape != (width,) or sizes.numel() == 0 or sizes.numel() % (width - 1) or sizes.shape != offsets.shape:
        raise ValueError("invalid ngram geometry")
    rows = contexts.long()
    heads = sizes.numel() // (width - 1)
    h = rows[:, -1] * multipliers[0]
    alive = torch.ones_like(h, dtype=torch.bool)
    result = []
    for lag in range(1, width):
        prev = rows[:, -1-lag]
        alive = alive & (prev != eos)
        h = h ^ (torch.where(alive, prev, eos) * multipliers[lag])
        start = (lag - 1) * heads
        result.append(h[:, None].remainder(sizes[start:start+heads]) + offsets[start:start+heads])
    return torch.cat(result, dim=-1)


def ple_lookup(table: torch.Tensor, ids: torch.Tensor, stage_host: bool = False) -> torch.Tensor:
    """Gather unscaled PLE codes from a table on the indices' device."""
    return table[ids]


def moe_gated_add(routed: torch.Tensor, shared: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    return routed + shared * logits.sigmoid()


def ple_gate(key: torch.Tensor, query: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Inputs key/query already group-normalized; value is one hidden vector."""
    dtype = key.dtype
    products = (key.float() * query.float()).to(dtype)
    dot = products.float().sum(-1, keepdim=True).to(dtype)
    dot = (dot.float() / key.shape[-1] ** 0.5).to(dtype)
    gate = torch.sigmoid(dot.abs().clamp_min(1e-6).sqrt() * dot.sign())
    return gate * value.unsqueeze(-2)


def ple_conv(x: torch.Tensor, history: torch.Tensor, weight: torch.Tensor, dilation: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched causal depthwise convolution; explicit immutable history input.

    x [B,T,C], history [B,(K-1)*dilation,C], weight [C,1,K].
    Returns pre-activation convolution and next history (no hidden mutation).
    """
    if dilation <= 0 or x.ndim != 3 or weight.ndim != 3 or weight.shape[:2] != (x.shape[-1], 1):
        raise ValueError("invalid convolution geometry")
    keep = (weight.shape[-1] - 1) * dilation
    if history.shape != (x.shape[0], keep, x.shape[-1]):
        raise ValueError("invalid convolution history")
    if x.shape[1] == 0:
        return x.clone(), history.clone()
    full = torch.cat((history, x), dim=1)
    y = F.conv1d(full.float().transpose(1, 2), weight.float(), groups=x.shape[-1], dilation=dilation).transpose(1, 2)
    return y, full[:, -keep:].clone() if keep else full[:, :0].clone()


def qsa_expand(blocks: torch.Tensor, positions: torch.Tensor, ratio: int) -> torch.Tensor:
    """Expand distinct completed block IDs and append current partial group.

    -1 is padding. The block containing the current token is available as a
    complete block only at its final token; otherwise append its partial group.
    The caller's indexer must supply that completed block if selected.
    """
    if ratio < 2 or blocks.ndim != 2 or positions.shape != blocks.shape[:1]:
        raise ValueError("invalid QSA metadata")
    end = positions + 1
    idx = blocks.unsqueeze(-1) * ratio + torch.arange(ratio, device=blocks.device)
    valid = (blocks.unsqueeze(-1) >= 0) & ((blocks.unsqueeze(-1)+1)*ratio <= end[:, None, None])
    idx = torch.where(valid, idx, -1).flatten(1)
    tail = (end // ratio * ratio)[:, None] + torch.arange(ratio - 1, device=blocks.device)
    tail = torch.where(tail < end[:, None], tail, -1)
    result = torch.cat((idx, tail), dim=1)
    order = torch.arange(result.shape[1], device=result.device).expand_as(result)
    return result.gather(1, torch.argsort(torch.where(result >= 0, order, order + result.shape[1]), dim=1, stable=True)).to(torch.int32)


def sparse_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor,
               positions: torch.Tensor) -> torch.Tensor:
    """Batched logical-index attention, k/v [B,T,Hkv,D], q [B,Hq,D].

    Selected IDs are unique; -1 and noncausal indices are masked. Empty rows
    yield zeros (e.g. padding), not NaNs. No cross-request reads.
    """
    b, h, d = q.shape
    if k.shape != v.shape or k.ndim != 4 or k.shape[0] != b or k.shape[-1] != d or h % k.shape[2]:
        raise ValueError("invalid GQA layout")
    if indices.ndim != 2 or indices.shape[0] != b or positions.shape != (b,):
        raise ValueError("invalid selection layout")
    if k.shape[1] == 0 or indices.shape[1] == 0:
        return torch.zeros_like(q, dtype=torch.float32)
    good = (indices >= 0) & (indices < k.shape[1]) & (indices <= positions[:, None])
    safe = indices.clamp(0, k.shape[1]-1).long()
    batch = torch.arange(b, device=q.device)[:, None]
    kk = k[batch, safe].float().repeat_interleave(h // k.shape[2], dim=2)
    vv = v[batch, safe].float().repeat_interleave(h // k.shape[2], dim=2)
    logits = torch.einsum('bhd,bshd->bhs', q.float(), kk) / d**0.5
    logits = logits.masked_fill(~good[:, None], -torch.inf)
    probs = torch.softmax(torch.where(good.any(-1)[:, None, None], logits, 0.), dim=-1)
    probs = probs.masked_fill(~good[:, None], 0.)
    return torch.einsum('bhs,bshd->bhd', probs, vv)

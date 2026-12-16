"""Reference FP8 activation quantization and QSA scoring/selection."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from kernels.qwen4.ops import block_dequant


def quantize_rows(x: torch.Tensor, block: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic E4M3 quantization per row and column group; multiplicative scales."""
    if x.ndim != 2 or block <= 0 or x.shape[-1] == 0:
        raise ValueError("expected a nonempty feature dimension and positive block")
    width = x.shape[-1]
    padded = F.pad(x.float(), (0, (-width) % block)).reshape(x.shape[0], (width + block - 1) // block, block)
    maximum = padded.abs().amax(-1)
    scales = torch.where(maximum > 0, maximum / 448, 1.).clamp_min(torch.finfo(torch.float32).tiny)
    quant = (padded / scales[..., None]).clamp(-448,448).to(torch.float8_e4m3fn)
    return quant.flatten(1)[:, :width], scales


def fp8_dynamic_linear(x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, block: int = 128) -> torch.Tensor:
    """CPU oracle: quantize activations, dequantize both operands, accumulate FP32."""
    if w.dtype != torch.float8_e4m3fn or w.ndim != 2 or w.shape[1] != x.shape[-1]:
        raise ValueError("invalid FP8 linear weight")
    a, a_scale = quantize_rows(x, block)
    a = a.float() * a_scale.repeat_interleave(block, -1)[:, :x.shape[-1]]
    return F.linear(a, block_dequant(w, scales, block))


def qsa_index_score(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """QSA MQA score: sum of ReLU head dot products, scaled by sqrt(head_dim).

    q [B,H,D], k [B,N,D] request-relative pooled/normalized/rotated keys.
    See SGLang qsa/mqa.py, blob 9a92c1b.
    """
    if q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ValueError("invalid indexer shape")
    return torch.einsum('bhd,bnd->bnh', q.float(), k.float()).relu().sum(-1) / q.shape[-1]**0.5


def qsa_select(scores: torch.Tensor, positions: torch.Tensor, ratio: int, count: int) -> torch.Tensor:
    """Stable CPU top-k oracle; only completed blocks are eligible.

    Tie policy for this reference is lowest block id first. Production topk may
    choose other tied blocks; compare scores or control ties during parity tests.
    """
    if scores.ndim != 2 or positions.shape != scores.shape[:1] or ratio < 2 or count <= 0:
        raise ValueError("invalid topk metadata")
    visible = (positions + 1).clamp_min(0) // ratio
    valid = torch.arange(scores.shape[-1], device=scores.device)[None] < visible[:, None]
    masked = scores.masked_fill(~valid, -torch.inf)
    ids = torch.argsort(masked, dim=-1, descending=True, stable=True)[:, :count]
    ids = torch.where(valid.gather(1, ids), ids, -1)
    return F.pad(ids, (0, count - ids.shape[1]), value=-1).to(torch.int32)

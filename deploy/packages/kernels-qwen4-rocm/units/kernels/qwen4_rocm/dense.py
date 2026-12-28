# type: ignore
"""Low-row BF16 projections with FP32 accumulation on gfx1151."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gemv(weight, inputs, output, stride_x: tl.constexpr, stride_w: tl.constexpr,
          rows: tl.constexpr, features: tl.constexpr, columns: tl.constexpr,
          tile_k: tl.constexpr, tile_n: tl.constexpr):
    n = tl.program_id(0) * tile_n + tl.arange(0, tile_n)
    split = tl.program_id(1)
    k = split * tile_k + tl.arange(0, tile_k)
    coeff = tl.load(weight + n[:, None] * stride_w + k[None, :],
                    (n[:, None] < columns) & (k[None, :] < features), 0).to(tl.float32)
    for m in tl.static_range(rows):
        values = tl.load(inputs + m * stride_x + k, k < features, 0).to(tl.float32)
        acc = tl.sum(coeff * values[None, :], 1)
        tl.store(output + (split * rows + m) * columns + n, acc, n < columns)


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Select the low-row path without changing how the checkpoint stores its weights."""
    if (x.ndim != 2 or not 1 <= x.shape[0] <= 4 or weight.dtype != torch.bfloat16
            or x.stride(1) != 1 or weight.stride(1) != 1 or x.shape[1] > 8192):
        return torch.nn.functional.linear(x, weight)
    rows, features = x.shape
    columns = weight.shape[0]
    split_k = features > 4096 and 16 <= columns <= 512
    tile_k = 1024 if split_k else triton.next_power_of_2(features)
    tile_n = 16 if split_k or features <= 1024 else 4
    # Run the four long HC injection dot products in independent workgroups.
    if columns == 4 and features == 8192:
        tile_n = 1
    splits = triton.cdiv(features, tile_k)
    shape = (splits, rows, columns) if split_k else (rows, columns)
    out = torch.empty(shape, dtype=torch.float32 if split_k else x.dtype, device=x.device)
    _gemv[(triton.cdiv(columns, tile_n), splits)](
        weight, x, out, x.stride(0), weight.stride(0), rows, features, columns, tile_k, tile_n, num_warps=4)
    return out.sum(0).to(x.dtype) if split_k else out


def pack_w8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    codes, scales, group = torch.ops.strix.dense_w8_quantize(weight)
    if group != 128:
        raise ValueError("Qwen4 derived W8 projections require 128-element groups")
    return codes, scales


def project(cu_count: int, x: torch.Tensor, weight: torch.Tensor, w8_codes: torch.Tensor | None = None,
            w8_scales: torch.Tensor | None = None, *, prefill_weight: torch.Tensor | None = None) -> torch.Tensor:
    if prefill_weight is not None:
        return torch.mm(x, prefill_weight)
    if w8_codes is not None and w8_scales is not None and 0 < x.shape[0] <= 64:
        codes = w8_codes[:, :weight.shape[1]]
        if torch.ops.strix.dense_w8_skinny_ok(x.shape[0], codes.numel()):
            return torch.ops.strix.w8a16_skinny_gemm(codes, x.contiguous(), w8_scales, None, cu_count, 128)
        return torch.ops.strix.w8a16_stream_gemm(x.contiguous(), codes, w8_scales, None, 128, -1)
    return linear(x, weight)

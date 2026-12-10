"""Per-channel ModelSlim W8A8 projections and per-group INT8 Engram rows."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module

import torch

from kernels.ds1017_w4a8.unit import FRACTAL_NZ


@dataclass(frozen=True)
class Linear:
    weight: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def from_tensors(cls, values: Mapping[str, torch.Tensor], prefix: str) -> Linear:
        weight = values[prefix + ".weight"]
        scale = values[prefix + ".weight_scale"]
        offset = values[prefix + ".weight_offset"]
        if weight.dtype != torch.int8 or weight.ndim != 2:
            raise ValueError(f"{prefix}: expected INT8 [out, in] weights")
        if scale.shape != (weight.shape[0], 1) or not scale.is_floating_point():
            raise ValueError(f"{prefix}: expected one floating-point scale per output")
        if not torch.isfinite(scale).all().item() or torch.any(scale < 0).item():
            raise ValueError(f"{prefix}: invalid W8A8 scales")
        if offset.shape != scale.shape or torch.count_nonzero(offset).item():
            raise ValueError(f"{prefix}: only symmetric per-channel W8A8 is supported")
        return cls(weight, scale.flatten())

    def reference(self, x: torch.Tensor) -> torch.Tensor:
        """Reference arithmetic for symmetric per-token activations and per-output weights."""
        value = x.float()
        step = value.abs().amax(dim=-1, keepdim=True) / 127
        quant = (value / step.masked_fill(step == 0, 1)).round().clamp(-127, 127).int()
        result = (quant @ self.weight.T.int()).float() * step * self.scale.float()
        return result.to(x.dtype)

    def prepare_npu(self, device: torch.device) -> Linear:
        npu = import_module("torch_npu")
        weight = npu.npu_format_cast(self.weight.T.contiguous().to(device), FRACTAL_NZ)
        return Linear(weight, self.scale.contiguous().to(device))

    def run_npu(self, x: torch.Tensor) -> torch.Tensor:
        npu = import_module("torch_npu")
        quant, token_scale = npu.npu_dynamic_quant(x, dst_type=torch.int8)
        return npu.npu_quant_matmul(quant, self.weight, self.scale, pertoken_scale=token_scale,
                                    output_dtype=x.dtype)


def engram_rows(
    weight: torch.Tensor, scale: torch.Tensor, rows: torch.Tensor, *, group_size: int = 32,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode only the requested INT8 embedding rows into the activation dtype."""
    if (group_size < 1 or weight.dtype != torch.int8 or weight.ndim != 2
            or weight.shape[1] % group_size or scale.shape != (weight.shape[0], weight.shape[1] // group_size)
            or not scale.is_floating_point()):
        raise ValueError("invalid grouped INT8 Engram weight/scale layout")
    values = weight[rows].unflatten(-1, (-1, group_size)).float() * scale[rows].float().unsqueeze(-1)
    return values.flatten(-2).to(dtype)

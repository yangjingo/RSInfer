"""Unfused ModelSlim expert for Ascend 910B eager inference.

The storage layouts and GMM arguments follow vLLM Ascend v0.34.0rc1
(f76408ca5744871adfe43a15a31a458d973b45fd), quantization/methods/w4a8/w4a8.py.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import Any

import torch
import torch.nn.functional as F

from core.contracts.kernels import Definition, Implementation, Solution, Tolerance

OP = "ds.w4a8_expert@1"
ASCEND = "ascend.ds.w4a8_expert"
ORACLE = "reference.ds.w4a8_expert"
FRACTAL_NZ = 29  # CANN ACL format used by the A2 W4A8 grouped matmul.


@dataclass(frozen=True)
class Projection:
    weight: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor


def prepare_projection(
    projection: Projection, device: torch.device, format_cast: Callable[[torch.Tensor, int], torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Translate output-packed int8 storage, per-channel scales and scale bias to A2 GMM inputs."""
    weight = projection.weight.T.contiguous().unsqueeze(0).to(device)
    weight = format_cast(weight, FRACTAL_NZ).view(torch.int32).contiguous()
    # CANN consumes the FP32 scale bit pattern in the low 32 bits of an int64.
    scale_bits = projection.scale.flatten().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    scale = scale_bits.view(1, 1, -1).to(device)
    bias = projection.bias.sum(dim=1).unsqueeze(0).to(device)
    return weight, scale, bias


type GMMWeights = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class PreparedExpert:
    gate_up: GMMWeights
    down: GMMWeights


def prepare_expert(
    projections: tuple[Projection, ...], device: torch.device,
    format_cast: Callable[[torch.Tensor, int], torch.Tensor],
) -> PreparedExpert:
    gate, up, down = projections
    fused = Projection(torch.cat((gate.weight, up.weight)), torch.cat((gate.scale, up.scale)),
                       torch.cat((gate.bias, up.bias)))
    return PreparedExpert(prepare_projection(fused, device, format_cast),
                          prepare_projection(down, device, format_cast))


def candidate(
    npu: Any, weights: PreparedExpert, x: torch.Tensor, limit: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    groups = torch.tensor([x.shape[0]], dtype=torch.int64, device=x.device)

    def gmm(inp: torch.Tensor, params: GMMWeights) -> torch.Tensor:
        weight, scale, bias = params
        quantized, per_token = npu.npu_dynamic_quant(inp, dst_type=torch.int8)
        return npu.npu_grouped_matmul(
            x=[quantized], weight=[weight], scale=[scale], bias=[bias], per_token_scale=[per_token],
            split_item=2, group_type=0, group_list=groups, group_list_type=1, output_dtype=torch.bfloat16,
        )[0]

    gate_up = gmm(x, weights.gate_up)
    hidden = activate(gate_up, limit)
    return gate_up, hidden, gmm(hidden, weights.down)


def activate(gate_up: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    if limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)


def eager_expert(
    weights: PreparedExpert, x: torch.Tensor, limit: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return candidate(import_module("torch_npu"), weights, x, limit)


def registrations() -> tuple[Definition, Implementation]:
    return (
        Definition(OP, "ModelSlim W4A8 gate/up, SwiGLU and down for a single routed expert.",
                   ORACLE, Tolerance(atol=0.002, rtol=0.01)),
        Implementation(Solution(ASCEND, OP, f"{__name__}:eager_expert", library="torch_npu",
                                requires=["npu"]), eager_expert),
    )


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        for item in registrations():
            ctx.register("kernels.catalog@1", item, label="DS1017 W4A8 expert")

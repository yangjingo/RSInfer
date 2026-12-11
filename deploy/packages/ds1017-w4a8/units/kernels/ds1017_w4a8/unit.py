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
        if config["dsv41.smoke.checkpoint"]:
            register_smoke_moe(ctx, config["dsv41.smoke.checkpoint"], config["dsv41.smoke.expert"])


def register_smoke_moe(ctx: Any, checkpoint: str, selection: str) -> None:
    """Selected only in the single-rank, one-routed-expert DS1017 serving fixture."""
    import sys
    from pathlib import Path

    from kernels.ds1017_w4a8.checkpoint import load_expert

    npu = import_module("torch_npu")
    prefix, projections = load_expert(Path(checkpoint), selection or None)
    packed = prepare_expert(projections, torch.device("npu", 0), npu.npu_format_cast)
    catalog = ctx.use("kernels.catalog@1")
    reported: set[str] = set()

    def smoke_moe(
        group: Any, x: torch.Tensor, gate_weight: torch.Tensor, gate_bias: torch.Tensor,
        gate_bf16: torch.Tensor, w13: torch.Tensor, p13: torch.Tensor, w2: torch.Tensor, p2: torch.Tensor,
        sw13: torch.Tensor, ss13: torch.Tensor, sp13: torch.Tensor,
        sw2: torch.Tensor, ss2: torch.Tensor, sp2: torch.Tensor, topk: int, route_scale: float,
        limit: float, to_physical: torch.Tensor | None = None, copies: torch.Tensor | None = None,
        taken: torch.Tensor | None = None, valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if group.size != 1 or topk != 1 or gate_weight.shape[0] != 1:
            raise ValueError("the W4A8 smoke kernel requires a single-rank, single-expert fixture")
        if x.shape[0] == 0:
            return torch.empty_like(x)
        gate = catalog.resolve("reference.ds.moe_gate@1")
        shared = catalog.resolve("reference.ds.shared_expert@1")
        scale, _ = gate(x, gate_weight, gate_bias, topk, route_scale)
        run_expert = catalog.resolve(ASCEND)
        _, _, routed = run_expert(packed, x, limit)
        out = (routed.float() * scale + shared(x, sw13, ss13, sp13, sw2, ss2, sp2, limit)).to(x.dtype)
        phase = "single-token" if x.shape[0] == 1 else "multi-token"
        if phase not in reported:
            ctx.platform.synchronize(0)
            print(f"DS1017 W4A8 smoke: {phase} executed {prefix}", file=sys.stderr, flush=True)
            reported.add(phase)
        return out

    ctx.register(
        "kernels.catalog@1",
        Implementation(Solution("ascend.ds.moe@1", "ds.moe@1", f"{__name__}:register_smoke_moe",
                                library="torch_npu", requires=["npu"]), smoke_moe),
        label="DS1017 W4A8 serving fixture",
    )

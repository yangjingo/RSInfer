"""Compare one ModelSlim DSV4.1 routed expert with the vLLM Ascend A2 image."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch

from core.kernels.unit import KernelCatalog
from platforms.torch_eager import TorchEagerPlatform

# The experimental package ships with this branch; it can also be installed into a workspace.
sys.path.insert(0, str(Path(__file__).resolve().parent / "packages/ds1017-w4a8/units"))
kernel = import_module("kernels.ds1017_w4a8.unit")
Projection = kernel.Projection


PROJECTIONS = (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2"))
TENSORS = ("weight", "weight_scale", "weight_offset", "scale_bias")
EXPERT = re.compile(r"^(.+\.experts\.\d+)\.(gate_proj|up_proj|down_proj|w[123])\.weight$")


def find_expert(
    index: dict[str, str], description: dict[str, object], requested: str | None
) -> tuple[str, tuple[str, ...]]:
    candidates: dict[str, set[str]] = defaultdict(set)
    for key in index:
        match = EXPERT.fullmatch(key)
        if match and description.get(key) == "W4A8_DYNAMIC":
            prefix, projection = match.groups()
            candidates[prefix].add(projection)
    for prefix in [requested] if requested is not None else sorted(candidates):
        available = candidates.get(prefix, set())
        names = tuple(next((name for name in pair if name in available), "") for pair in PROJECTIONS)
        bases = tuple(f"{prefix}.{name}" for name in names)
        if all(names) and all(f"{base}.{field}" in index for base in bases for field in TENSORS):
            return prefix, bases
    raise ValueError(f"no complete ModelSlim W4A8_DYNAMIC routed expert found (requested: {requested!r})")


def load_expert(root: Path, requested: str | None) -> tuple[str, tuple[Any, ...]]:
    safe_open = import_module("safetensors").safe_open
    index = cast(dict[str, str], json.loads((root / "model.safetensors.index.json").read_text())["weight_map"])
    description = cast(dict[str, object], json.loads((root / "quant_model_description.json").read_text()))
    if int(str(description.get("group_size", 0))) > 0:
        raise ValueError("this check supports only per-channel ModelSlim W4A8")
    prefix, bases = find_expert(index, description, requested)
    by_file: dict[str, list[str]] = defaultdict(list)
    for base in bases:
        for field in TENSORS:
            key = f"{base}.{field}"
            by_file[index[key]].append(key)
    values: dict[str, torch.Tensor] = {}
    for file, keys in by_file.items():
        with safe_open(root / file, framework="pt", device="cpu") as shard:
            for key in keys:
                values[key] = shard.get_tensor(key)

    projections: list[Any] = []
    for base in bases:
        weight, scale, offset, bias = (values[f"{base}.{field}"] for field in TENSORS)
        if weight.dtype != torch.int8 or weight.ndim != 2 or weight.shape[0] % 4:
            raise ValueError(f"{base}: expected output-packed INT4 weights (int8 [out/2, in], out aligned to 8)")
        outputs = 2 * weight.shape[0]
        if scale.dtype != torch.float32 or scale.shape != (outputs, 1):
            raise ValueError(f"{base}: expected FP32 per-output scale [out, 1]")
        if offset.shape != scale.shape or torch.count_nonzero(offset).item():
            raise ValueError(f"{base}: expected zero per-output offsets")
        if bias.dtype != torch.float32 or bias.ndim != 2 or bias.shape[0] != outputs:
            raise ValueError(f"{base}: expected FP32 scale_bias [out, partitions]")
        projections.append(Projection(weight, scale, bias))
    gate, up, down = projections
    if (gate.weight.shape != up.weight.shape or down.weight.shape[1] != 2 * gate.weight.shape[0]
            or 2 * down.weight.shape[0] != gate.weight.shape[1]):
        raise ValueError(f"{prefix}: inconsistent gate/up/down dimensions")
    return prefix, tuple(projections)


def reference(
    npu: Any, projections: tuple[Any, ...], x: torch.Tensor, limit: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # vLLM Ascend v0.34.0rc1 (f76408ca): exercise the image's ModelSlim preprocessing
    # and unfused GMM hooks locally, without allocating a model or initializing HCCL.
    module = import_module("vllm_ascend.quantization.methods.w4a8.w4a8")
    scheme = module.AscendW4A8DynamicFusedMoEMethod
    method = scheme.__new__(scheme)
    method.use_expert_weight_list = False
    gate, up, down = projections
    layer = torch.nn.Module()
    for name in ("weight", "scale", "bias"):
        suffix = {"weight": "weight", "scale": "weight_scale", "bias": "scale_bias"}[name]
        for prefix, tensor in (
            ("w13", torch.cat((getattr(gate, name), getattr(up, name)))),
            ("w2", getattr(down, name)),
        ):
            layer.register_parameter(f"{prefix}_{suffix}",
                                     torch.nn.Parameter(tensor.unsqueeze(0).to(x.device), requires_grad=False))
    method.process_weights_after_loading_modelslim(layer)
    for weight in (layer.w13_weight, layer.w2_weight):
        weight.data = method._pack_to_int32(npu.npu_format_cast(weight.data, kernel.FRACTAL_NZ))
    inputs = SimpleNamespace(
        layer=layer, hidden_states=x.clone(), dynamic_scale=None, group_list_type=1,
        group_list=torch.tensor([x.shape[0]], dtype=torch.int64, device=x.device),
    )
    gate_up = cast(torch.Tensor, method.apply_gmm1(inputs))
    gate, up = gate_up.chunk(2, dim=-1)
    if limit > 0:
        gate_up_input = torch.cat((gate.clamp(max=limit), up.clamp(min=-limit, max=limit)), dim=-1)
    else:
        gate_up_input = gate_up
    hidden = npu.npu_swiglu(gate_up_input)
    quantized, scale = method.apply_act_quant(inputs, hidden)
    out = cast(torch.Tensor, method.apply_gmm2(inputs, quantized, scale))
    return gate_up, hidden, out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--expert", help="exact checkpoint prefix, e.g. model.layers.2.mlp.experts.0")
    parser.add_argument("--atol", type=float, default=0.002)
    parser.add_argument("--rtol", type=float, default=0.01)
    args = parser.parse_args()

    platform = TorchEagerPlatform(npu=True)
    probe = platform.alloc(0, 0, shape=(16, 16), dtype="bf16")
    x = platform.tensor(probe).fill_(1)
    torch.testing.assert_close(x @ x, torch.full_like(x, 16))
    platform.synchronize(0)
    device = x.device
    del x
    platform.free(probe)
    print(f"NPU eager OK: {platform.devices()[0].name}", flush=True)

    prefix, projections = load_expert(args.model, args.expert)
    config = json.loads((args.model / "config.json").read_text())
    text_config = config.get("text_config", config)
    limit = float(text_config.get("swiglu_limit") or 0)
    print(f"Comparing {prefix}; swiglu_limit={limit}", flush=True)
    npu = import_module("torch_npu")
    packed = kernel.prepare_expert(projections, device, npu.npu_format_cast)
    catalog = KernelCatalog(platform.devices()[0].capabilities)
    for item in kernel.registrations():
        catalog.register(item)
    generator = torch.Generator().manual_seed(11)
    with torch.inference_mode():
        for rows in (1, 16):
            x = torch.randn(rows, projections[0].weight.shape[1], generator=generator).to(torch.bfloat16).to(device)
            expected = reference(npu, projections, x, limit)
            selection = catalog.select(kernel.OP, {"rows": rows}, backend="ascend")
            actual = cast(tuple[torch.Tensor, ...], catalog.resolve(selection.solution)(packed, x, limit))
            for name, got, want in zip(("gate_up", "swiglu", "down"), actual, expected, strict=True):
                got, want = got.float().cpu(), want.float().cpu()
                torch.testing.assert_close(got, want, atol=args.atol, rtol=args.rtol,
                                           msg=lambda msg: f"M={rows} {name}: {msg}")
                print(f"M={rows} {name}: max_abs={(got - want).abs().max().item():.6g}", flush=True)


if __name__ == "__main__":
    main()

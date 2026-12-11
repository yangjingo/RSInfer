"""Compare one ModelSlim DSV4.1 routed expert with the vLLM Ascend A2 image."""

from __future__ import annotations

import argparse
import json
import sys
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


checkpoint = import_module("kernels.ds1017_w4a8.checkpoint")
load_expert = checkpoint.load_expert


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
    parser.add_argument("--inspect", action="store_true", help="report checkpoint metadata without an NPU")
    args = parser.parse_args()
    if args.inspect:
        print(json.dumps(checkpoint.inspect_checkpoint(args.model), indent=2))
        return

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

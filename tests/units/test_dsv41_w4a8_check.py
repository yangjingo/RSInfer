"""CPU checks for the DSV4.1 W4A8 validation entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from core.nodeagent.agent import child_env
from core.supervisor.protocol import ProcSpec
from unit.runtime import ProcessPlan
from deploy import dsv41_w4a8_check as check
from core.kernels.unit import KernelCatalog
from deploy.rsinfer import rank_gpus
from unit.runtime.host import make_platform
from core.common.ids import HostId, Identity, ProcId


def test_npu_worker_visibility_and_probe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[int] = []
    runtime = SimpleNamespace(
        is_available=lambda: True, set_device=calls.append, device_count=lambda: 1,
        config=SimpleNamespace(allow_internal_format=False),
        get_device_properties=lambda _: SimpleNamespace(name="910B fixture", total_memory=1024),
    )
    monkeypatch.setattr("platforms.torch_eager.import_module", lambda _: SimpleNamespace(npu=runtime))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5")
    args = argparse.Namespace(device="npu", gpu=None, gpus=None, ranks=1, cuda_graph="off")
    gpus = rank_gpus(args)
    proc = ProcId(HostId("test"), "worker", 0)
    identity = Identity("test")
    spec = ProcSpec(proc, identity, ProcessPlan(proc, identity, []), "test", "test",
                    gpus=gpus, platform="torch_eager", platform_options={"npu": 1})
    env = child_env({"CUDA_VISIBLE_DEVICES": "2", "ASCEND_RT_VISIBLE_DEVICES": "1"}, spec, tmp_path)
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "4"
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert make_platform(spec).devices()[0].capabilities == ["npu"]
    assert calls == [0]
    assert runtime.config.allow_internal_format
    args.cuda_graph = "required"
    with pytest.raises(SystemExit, match="one eager worker"):
        rank_gpus(args)


def test_load_and_prepare_modelslim_expert(tmp_path: Path) -> None:
    prefix = "model.layers.2.mlp.experts.3"
    index: dict[str, str] = {}
    description: dict[str, str] = {}
    for projection in ("w1", "w3", "w2"):
        base = f"{prefix}.{projection}"
        description[f"{base}.weight"] = "W4A8_DYNAMIC"
        tensors = {
            f"{base}.weight": torch.arange(32, dtype=torch.int8).reshape(4, 8),
            f"{base}.weight_scale": torch.full((8, 1), 0.5),
            f"{base}.weight_offset": torch.zeros(8, 1),
            f"{base}.scale_bias": torch.arange(16, dtype=torch.float32).reshape(8, 2),
        }
        filename = f"{projection}.safetensors"
        save_file(tensors, tmp_path / filename)
        index.update(dict.fromkeys(tensors, filename))
    index["model.embed_tokens.weight"] = "should-not-be-opened.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    (tmp_path / "quant_model_description.json").write_text(json.dumps(description))

    selected, projections = check.load_expert(tmp_path, None)
    assert selected == prefix
    weight, scale, bias = check.kernel.prepare_projection(projections[0], torch.device("cpu"), lambda data, _: data)
    assert weight.dtype == torch.int32 and weight.shape == (1, 8, 1)
    torch.testing.assert_close(weight.view(torch.int8)[0], projections[0].weight.T)
    assert scale.tolist() == [[[0x3F000000] * 8]]
    assert bias.tolist() == [[1, 5, 9, 13, 17, 21, 25, 29]]
    with pytest.raises(ValueError, match="no complete"):
        check.load_expert(tmp_path, "model.layers.2.mlp.experts.4")


def test_candidate_calls_both_gmms_for_decode_and_prefill() -> None:
    calls: list[tuple[int, ...]] = []

    def gmm(**kwargs: Any) -> list[torch.Tensor]:
        inp = kwargs["x"][0]
        outputs = kwargs["scale"][0].shape[-1]
        assert kwargs["weight"][0].shape[-1] == outputs // 8
        assert kwargs["group_list"].tolist() == [inp.shape[0]]
        calls.append((inp.shape[0], outputs))
        return [torch.ones(inp.shape[0], outputs, dtype=torch.bfloat16)]

    npu = SimpleNamespace(
        npu_format_cast=lambda data, _: data,
        npu_dynamic_quant=lambda data, **_: (data.to(torch.int8), torch.ones(data.shape[0])),
        npu_grouped_matmul=gmm,
    )
    projection = check.Projection(torch.zeros(4, 8, dtype=torch.int8), torch.ones(8, 1), torch.zeros(8, 1))
    packed = check.kernel.prepare_expert((projection,) * 3, torch.device("cpu"), npu.npu_format_cast)
    for rows in (1, 16):
        result = check.kernel.candidate(npu, packed, torch.ones(rows, 8, dtype=torch.bfloat16), 0)
        assert [tuple(t.shape) for t in result] == [(rows, 16), (rows, 8), (rows, 8)]
    assert calls == [(1, 16), (1, 8), (16, 16), (16, 8)]

def test_kernel_registration_requires_eager_npu() -> None:
    for capabilities in (["cpu"], ["npu"]):
        catalog = KernelCatalog(capabilities)
        for item in check.kernel.registrations():
            catalog.register(item)
        if capabilities == ["npu"]:
            assert catalog.select(check.kernel.OP, {}, backend="ascend").solution == check.kernel.ASCEND
        else:
            with pytest.raises(LookupError, match="backend 'ascend'"):
                catalog.select(check.kernel.OP, {}, backend="ascend")
        with pytest.raises(LookupError, match="capturable"):
            catalog.select(check.kernel.OP, {}, backend="ascend", capture=True)

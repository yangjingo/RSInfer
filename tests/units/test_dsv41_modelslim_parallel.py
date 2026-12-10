"""CPU coverage for the ModelSlim reader and the TP/EP transport contract."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from core.state.weights.unit import safetensors_files
from deploy.dsv41_w4a8_check import kernel
from worker.comm import unit as comm

loader_module = import_module(f"{kernel.__package__}.modelslim")


def test_modelslim_rank_reads(tmp_path: Path) -> None:
    names = {
        "layers.0.attn.wq_b.weight": "language_model.model.layers.0.self_attn.wq_b.weight",
        "layers.0.attn.wo_b.weight": "layers.0.attn.wo_b.weight",
        "layers.0.attn.wo_b.weight_scale": "layers.0.attn.wo_b.weight_scale",
        "layers.0.engram.embed.weight": "layers.0.engram.embed.weight",
        "layers.0.ffn.experts.2.w1.weight": "model.layers.0.mlp.experts.2.gate_proj.weight",
        "layers.0.ffn.experts.1.w1.weight": "model.layers.0.mlp.experts.1.gate_proj.weight",
    }
    width = torch.arange(32, dtype=torch.int8).reshape(8, 4)
    values = {name: width.clone() for name in names.values()}
    save_file(values, tmp_path / "shard.safetensors")
    save_file({"unrelated": width}, tmp_path / "ignored.safetensors")
    index_path = tmp_path / "quant_model_weights.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": dict.fromkeys(values, "shard.safetensors")}))
    (tmp_path / "quant_model_description.json").write_text(json.dumps({
        names["layers.0.attn.wq_b.weight"]: "W8A8_DYNAMIC",
        names["layers.0.ffn.experts.2.w1.weight"]: "W4A8_DYNAMIC",
    }))
    assert safetensors_files(str(tmp_path)) == [str(tmp_path / "shard.safetensors")]
    rank = loader_module.Placement(2, 2, 4)
    loader = loader_module.ModelSlimCheckpoint(tmp_path, rank, 4)
    reads = loader.plan(names)
    assert len(reads) == len(names) - 1
    assert reads[0].scheme == "W8A8_DYNAMIC" and reads[-1].scheme == "W4A8_DYNAMIC"
    actual = dict(loader.iter_tensors(reads))
    torch.testing.assert_close(actual["layers.0.attn.wq_b.weight"], width[:4])
    torch.testing.assert_close(actual["layers.0.attn.wo_b.weight"], width[:, :2])
    torch.testing.assert_close(actual["layers.0.attn.wo_b.weight_scale"], width)
    torch.testing.assert_close(actual["layers.0.engram.embed.weight"], width[4:6])
    targets = {name: torch.empty_like(value) for name, value in actual.items()}
    assert loader.fill(targets) == set(targets)
    for name, value in actual.items():
        torch.testing.assert_close(targets[name], value)

    index_path.write_text(json.dumps({"weight_map": {"a": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="escapes its root"):
        safetensors_files(str(tmp_path))


def test_tp_and_ep_use_separate_collective_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, Any]] = []
    tp = object()

    def collect(out: torch.Tensor, inp: torch.Tensor, group: Any = None) -> None:
        calls.append(("gather", group))
        # Equal byte-coded shards in TP group order.
        out.copy_(torch.cat([inp, inp]))

    def reduce(out: torch.Tensor, group: Any = None) -> None:
        calls.append(("reduce", group))
        out.mul_(2)

    monkeypatch.setattr(comm.dist, "all_gather_into_tensor", collect)
    monkeypatch.setattr(comm.dist, "all_reduce", reduce)
    group = comm.Group(4, 3, tp_size=2, tp_host_group=tp)
    vectors = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.bfloat16)
    torch.testing.assert_close(group.tp_gather(vectors), torch.cat([vectors, vectors], dim=-1))
    torch.testing.assert_close(group.tp_gather(vectors, dim=0), torch.cat([vectors, vectors], dim=0))
    torch.testing.assert_close(group.tp_reduce(vectors.float()), vectors.float() * 2)
    torch.testing.assert_close(group.reduce(vectors.float()), vectors.float() * 2)
    assert calls == [("gather", tp), ("gather", tp), ("reduce", tp), ("reduce", None)]
    assert (group.tp_rank, group.ep_rank) == (1, 3)


def test_hccl_groups_use_world_then_contiguous_tp(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[tuple[tuple[int, ...], str]] = []
    destroyed: list[Any] = []
    reductions: list[Any] = []
    monkeypatch.setattr(comm.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(comm.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(comm.dist, "get_rank", lambda: 2)

    def new_group(ranks: list[int], backend: str, **kwargs: Any) -> object:
        created.append((tuple(ranks), backend))
        return created[-1]

    monkeypatch.setattr(comm.dist, "new_group", new_group)
    monkeypatch.setattr(comm.dist, "destroy_process_group", destroyed.append)
    monkeypatch.setattr(comm.dist, "all_reduce", lambda _, group: reductions.append(group))
    monkeypatch.setattr(comm, "torch", type("FakeTorch", (), {
        "device": staticmethod(lambda kind, index: (kind, index)),
        "zeros": staticmethod(lambda size, device: (size, device)),
    }))
    group = comm.join(4, 2, "env://", "hccl", 20, tp_size=2, device_index=1)
    assert created == [((0, 1, 2, 3), "hccl"), ((0, 1), "gloo"), ((0, 1), "hccl"),
                       ((2, 3), "gloo"), ((2, 3), "hccl")]
    assert reductions == [created[0], created[-1]]
    comm.leave(group)
    assert destroyed == [created[-1], created[-2], created[0]]


def test_modelslim_w8a8_and_int8_engram_arithmetic() -> None:
    ops = import_module(f"{kernel.__package__}.w8a8")
    weight = torch.tensor([[2, -3], [4, 5]], dtype=torch.int8)
    scale = torch.tensor([[0.25], [0.5]])
    linear = ops.Linear.from_tensors({
        "attn.weight": weight, "attn.weight_scale": scale, "attn.weight_offset": torch.zeros_like(scale),
    }, "attn")
    x = torch.tensor([[0., 0.], [127., -127.]])
    expected = (x @ weight.T.float()) * scale.T
    torch.testing.assert_close(linear.reference(x), expected)

    table = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.int8)
    row_values = ops.engram_rows(table, scale.repeat(1, 2), torch.tensor([1, 0, 1]),
                                 group_size=2, dtype=torch.float32)
    torch.testing.assert_close(row_values, torch.stack([table[1] * .5, table[0] * .25, table[1] * .5]))

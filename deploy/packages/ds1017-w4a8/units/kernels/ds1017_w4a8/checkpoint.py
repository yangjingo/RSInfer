"""Read one ModelSlim W4A8 routed expert without materializing other tensors."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path
from typing import cast

import torch

from kernels.ds1017_w4a8.unit import Projection

PROJECTIONS = (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2"))
TENSORS = ("weight", "weight_scale", "weight_offset", "scale_bias")
EXPERT = re.compile(r"^(.+\.experts\.\d+)\.(gate_proj|up_proj|down_proj|w[123])\.weight$")


def read_metadata(root: Path) -> tuple[str, dict[str, str], dict[str, object]]:
    names = ("quant_model_weights.safetensors.index.json", "model.safetensors.index.json")
    index_file = next((root / name for name in names if (root / name).is_file()), None)
    if index_file is None:
        raise FileNotFoundError(f"{root}: no ModelSlim or HF safetensors index ({', '.join(names)})")
    weights = cast(dict[str, str], json.loads(index_file.read_text())["weight_map"])
    description = cast(dict[str, object], json.loads((root / "quant_model_description.json").read_text()))
    return index_file.name, weights, description


def inspect_checkpoint(root: Path) -> dict[str, object]:
    name, weights, description = read_metadata(root)
    shards = set(weights.values())
    schemes: dict[str, Counter[str]] = defaultdict(Counter)
    for key in weights:
        if not key.endswith(".weight"):
            continue
        path = f".{key}"
        if ".shared_experts." in path:
            component = "shared_experts"
        elif EXPERT.fullmatch(key):
            component = "routed_experts"
        elif ".engram." in path:
            component = "engram"
        elif ".attn." in path or ".self_attn." in path:
            component = "attention"
        else:
            component = "other"
        value = description.get(key)
        schemes[component][value if isinstance(value, str) else "unlisted"] += 1
    return {"index": name, "tensor_count": len(weights), "shard_count": len(shards),
            "missing_shards": sorted(shard for shard in shards if not (root / shard).is_file()),
            "weight_schemes": dict(schemes)}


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


def load_expert(root: Path, requested: str | None) -> tuple[str, tuple[Projection, ...]]:
    safe_open = import_module("safetensors").safe_open
    _, index, description = read_metadata(root)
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

    projections: list[Projection] = []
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

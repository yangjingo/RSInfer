"""Rank-local reads of the indexed DS1017 ModelSlim checkpoint.

Reads preserve checkpoint dtypes and quantization metadata. The consumer owns
runtime repacking, collectives on activations, and the lifetime of each tensor.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import torch

from kernels.ds1017_w4a8.checkpoint import read_metadata

ROUTED = re.compile(r"layers\.\d+\.ffn\.experts\.(\d+)\.")


@dataclass(frozen=True)
class Placement:
    rank: int
    tp: int
    ep: int

    def __post_init__(self) -> None:
        if self.tp < 1 or self.ep < 1 or self.ep % self.tp or not 0 <= self.rank < self.ep:
            raise ValueError("expected EP world divisible by TP and a valid global rank")

    @property
    def tp_rank(self) -> int:
        return self.rank % self.tp

    @property
    def dp_rank(self) -> int:
        return self.rank // self.tp


@dataclass(frozen=True)
class Read:
    key: str
    shard: str
    axis: int | None
    rank: int
    size: int
    scheme: str | None
    balanced: bool = False


def canonical(key: str) -> str:
    for prefix in ("language_model.", "model."):
        key = key.removeprefix(prefix)
    if key.startswith("embed_tokens."):
        key = "embed." + key.removeprefix("embed_tokens.")
    elif key.startswith("lm_head."):
        key = "head." + key.removeprefix("lm_head.")
    for source, dest in (
        (".self_attn.", ".attn."), (".mlp.", ".ffn."),
        (".gate_proj.", ".w1."), (".up_proj.", ".w3."), (".down_proj.", ".w2."),
        (".input_layernorm.", ".attn_norm."), (".post_attention_layernorm.", ".ffn_norm."),
    ):
        key = key.replace(source, dest)
    return key


def bounds(extent: int, rank: int, size: int, *, balanced: bool) -> tuple[int, int]:
    if extent % size and not balanced:
        raise ValueError(f"dimension {extent} is not divisible by {size}")
    width = (extent + size - 1) // size
    return min(rank * width, extent), min((rank + 1) * width, extent)


class ModelSlimCheckpoint:
    def __init__(self, root: Path, placement: Placement, experts: int) -> None:
        if experts < 1 or experts % placement.ep:
            raise ValueError(f"{experts} routed experts must be divisible by EP={placement.ep}")
        self.root, self.placement, self.experts = root.resolve(), placement, experts
        _, self.weights, self.description = read_metadata(self.root)
        self.keys: dict[str, str] = {}
        for key in self.weights:
            name = canonical(key)
            if name in self.keys:
                raise ValueError(f"ambiguous checkpoint name {name}")
            self.keys[name] = key

    def owns_expert(self, expert: int) -> bool:
        if not 0 <= expert < self.experts:
            raise ValueError(f"invalid expert {expert} of {self.experts}")
        per_rank = self.experts // self.placement.ep
        return expert // per_rank == self.placement.rank

    def read_for(self, key: str) -> Read | None:
        name = canonical(key)
        routed = ROUTED.match(name)
        if routed and not self.owns_expert(int(routed[1])):
            return None
        # Routed weights stay intact on their expert rank, including offset/bias/scale.
        axis, rank, size, balanced = None, self.placement.tp_rank, self.placement.tp, False
        base, _, field = name.rpartition(".")
        if not routed:
            if name.startswith(("embed.", "head.")) or name.endswith(".attn.attn_sink"):
                axis = 0
                balanced = name.startswith(("embed.", "head."))
            elif base.endswith((".attn.wq_b", ".attn.wo_a", ".ffn.shared_experts.w1", ".ffn.shared_experts.w3")):
                axis = 0
            elif base.endswith((".attn.wo_b", ".ffn.shared_experts.w2")) and field == "weight":
                axis = 1
            elif ".engram.embed." in name:
                # Engram rows are partitioned over the world; consumers fetch by global row ID.
                axis, rank, size, balanced = 0, self.placement.rank, self.placement.ep, True
        raw = self.description.get(key)
        if not isinstance(raw, str):
            raw = self.description.get(name)
        return Read(key, self.weights[key], axis if size > 1 else None, rank, size,
                    raw if isinstance(raw, str) else None, balanced)

    def plan(self, names: Iterable[str]) -> tuple[Read, ...]:
        reads: list[Read] = []
        for name in names:
            key = self.keys[name]
            read = self.read_for(key)
            if read is not None:
                reads.append(read)
        return tuple(reads)

    def iter_tensors(self, reads: Iterable[Read]) -> Iterator[tuple[str, torch.Tensor]]:
        """Open only the referenced shards and slice a shard before moving it to device."""
        by_shard: dict[str, list[Read]] = defaultdict(list)
        for read in reads:
            by_shard[read.shard].append(read)
        safe_open = import_module("safetensors").safe_open
        for shard, selected in by_shard.items():
            path = (self.root / shard).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError(f"checkpoint shard escapes its root: {shard}")
            with safe_open(path, framework="pt", device="cpu") as source:
                for read in selected:
                    if read.axis is None:
                        value = source.get_tensor(read.key)
                    else:
                        view = source.get_slice(read.key)
                        shape = view.get_shape()
                        if read.axis >= len(shape):
                            raise ValueError(f"{read.key}: no axis {read.axis} in {shape}")
                        start, stop = bounds(shape[read.axis], read.rank, read.size, balanced=read.balanced)
                        slices: list[Any] = [slice(None)] * len(shape)
                        slices[read.axis] = slice(start, stop)
                        value = view[tuple(slices)]
                    yield canonical(read.key), value

    def fill(self, targets: Mapping[str, torch.Tensor]) -> set[str]:
        reads = self.plan(targets)
        expected = set(targets)
        owned = {canonical(read.key) for read in reads}
        if owned != expected:
            raise ValueError(f"rank {self.placement.rank} does not own {sorted(expected - owned)[:8]}")
        loaded: set[str] = set()
        for name, tensor in self.iter_tensors(reads):
            target = targets[name]
            if target.shape != tensor.shape or target.dtype != tensor.dtype:
                raise ValueError(f"{name}: checkpoint {tensor.shape}/{tensor.dtype}, "
                                 f"destination {target.shape}/{target.dtype}")
            target.copy_(tensor)
            loaded.add(name)
        return loaded

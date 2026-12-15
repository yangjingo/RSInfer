"""Keep QSA/PLE history in the same ledger item as the corresponding GDN state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import msgspec
import torch

from core.contracts.state import StateDecl


@dataclass(frozen=True)
class Binding:
    generation: int
    tensors: Mapping[str, torch.Tensor]

    def buffers(self) -> Mapping[str, torch.Tensor]:
        return self.tensors


class AuxPool:
    """A single store to the ledger, with GDN buffers owned by the shared GDN unit."""

    def __init__(self, platform: Any, gdn: Any, rows: int, steps: int) -> None:
        self.platform, self.gdn = platform, gdn
        self.rows, self.steps = rows, steps
        self.generation = 0
        self.gdn_layers: set[int] = set()
        self.layout: tuple[int, list[StateDecl]] = (0, [])
        self.layers: dict[int, dict[str, torch.Tensor]] = {}
        self.verify_layers: dict[int, dict[str, torch.Tensor]] = {}
        self.owned: list[Any] = []

    def declare(self, decls: Sequence[StateDecl]) -> None:
        gdn = [msgspec.structs.replace(d, tensors={k: d.tensors[k] for k in ("conv", "temporal")})
               for d in decls if "temporal" in d.tensors]
        self.gdn.declare(gdn)
        self.gdn_layers = {d.layer for d in gdn}
        aux = [msgspec.structs.replace(d, tensors={k: v for k, v in d.tensors.items() if k not in {"conv", "temporal"}})
               for d in decls]
        aux = [d for d in aux if d.tensors]
        size = self.capacity()
        if self.layout == (size, aux):
            return
        self.free()
        try:
            for decl in aux:
                tensors: dict[str, torch.Tensor] = {}
                verify: dict[str, torch.Tensor] = {}
                for name, (shape, dtype) in decl.tensors.items():
                    buffer = self.platform.alloc(0, 0, shape=(size + 1, *shape), dtype=dtype)
                    self.owned.append(buffer)
                    tensors[name] = self.platform.tensor(buffer)
                    if self.steps:
                        tape = self.platform.alloc(0, 0, shape=(self.rows, self.steps, *shape), dtype=dtype)
                        self.owned.append(tape)
                        verify[name] = self.platform.tensor(tape)
                self.layers[decl.layer] = tensors
                self.verify_layers[decl.layer] = verify
        except BaseException:
            self.free()
            raise
        self.layout = size, aux

    def bind(self, layer: int) -> Binding:
        """Expose both constituents for state transfer, checkpointing and graph guards."""
        tensors = dict(self.layers.get(layer, {}))
        if layer in self.gdn_layers:
            state_binding = self.gdn.bind(layer)
            tensors.update(state_binding.buffers())
            return Binding(self.generation + state_binding.generation, tensors)
        return Binding(self.generation, tensors)

    def capacity(self) -> int:
        return int(self.gdn.capacity())

    def verify_history(self, layer: int, name: str) -> torch.Tensor:
        return self.verify_layers[layer][name]

    def scratch(self) -> Sequence[int]:
        return [-1]

    def copy(self, src: Sequence[int], dst: Sequence[int]) -> None:
        self.gdn.copy(src, dst)
        if self.layers and src:
            source, target = self.gdn.indices(src), self.gdn.indices(dst)
            for layer in self.layers.values():
                for tensor in layer.values():
                    tensor[target] = tensor[source]

    def clear(self, items: Sequence[int]) -> None:
        self.gdn.clear(items)
        if self.layers and items:
            indices = self.gdn.indices(items)
            for layer in self.layers.values():
                for tensor in layer.values():
                    tensor.index_fill_(0, indices, 0)

    def invalidate(self) -> None:
        self.gdn.invalidate()

    def free(self) -> None:
        if self.owned:
            self.generation += 1
        for buffer in self.owned:
            self.platform.free(buffer)
        self.layout, self.owned, self.layers, self.verify_layers = (0, []), [], {}, {}


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        steps = int(config["spec.num_draft_tokens"]) if config["spec.algorithm"] else 0
        self.pool = AuxPool(ctx.platform, ctx.use("state.gdn.slots@1"), int(config["batch.max_rows"]), steps)
        ctx.effect(lambda: self.pool.free, label="qwen4 auxiliary state")
        ctx.provide("state.qwen4.aux@1", self.pool)

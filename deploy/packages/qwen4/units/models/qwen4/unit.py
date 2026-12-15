"""TP1 Qwen4 text assembly backed by the RSInfer weight, state and layer units."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from core.contracts.model import Assembly
from models.qwen4_config import Qwen4Config
from models.qwen4_states import PAGED, SLOTS, declarations as state_declarations
from models.qwen4_weights import CheckpointLoader, declarations as weight_declarations, dense_w8_declarations, vocabulary_layout


LAYER = "layers.qwen4@1"


class Qwen4:
    def __init__(self, ctx: Any, config: Any) -> None:
        root: dict[str, Any] = dict(config["model.hf_config"])
        self.cfg = cfg = Qwen4Config.from_hf(root)
        text = root.get("text_config", root)
        dtype, page = config["model.dtype"], config["state.kv.page_size"]
        kv = config["state.kv.dtype"]
        kv_dtype = dtype if kv == "auto" else kv
        ple = vocabulary_layout(cfg, text)
        states = state_declarations(cfg, page, dtype, kv_dtype)
        weights = weight_declarations(cfg, ple, dtype)
        w8_budget = int(config["model.qwen4_dense_w8_bytes"])
        if w8_budget < 0 or (w8_budget and dtype != "bf16"):
            raise ValueError("model.qwen4_dense_w8_bytes must be nonnegative and requires BF16 activations")
        dense_w8, w8_weights = dense_w8_declarations(weights, w8_budget) if w8_budget else ([], [])
        pack_w8 = None
        if dense_w8:
            catalog = ctx.use("kernels.catalog@1")
            choice = catalog.select("qwen4.pack_dense_w8@1", {"bf16": 1}, "rocm")
            pack_w8 = catalog.resolve(choice.solution)
        weights_and_copies = [*weights, *w8_weights]
        self.assembly = Assembly([LAYER] * len(cfg.layers), states, weights_and_copies)
        self.weights = ctx.use("state.weights@1")
        self.embedding = ctx.use("layers.embedding@1")
        self.layer = ctx.use(LAYER)
        self.backends = {LAYER: self.layer}
        self.stores = {PAGED: ctx.use("state.kv.paged@1"), SLOTS: ctx.use("state.qwen4.aux@1")}
        self.loader = CheckpointLoader(cfg, weights, ple, dense_w8, pack_w8)
        ctx.register("state.weights@1", self.loader.load_weights, label="load Qwen4 FP8 weights")
        self.weights.declare(weights_and_copies)
        self.top = self.weights.bind("")
        tensor_bytes = sum(t.numel() * t.element_size() for t in self.top.buffers().values())
        holder = ctx.use("state.holder@1")
        holder.size(states, tensor_bytes)
        for kind, store in self.stores.items():
            store.declare([item for item in states if item.kind == kind])
        self.weights.load()
        self.layer.setup(cfg, text)
        self.views = [self.weights.bind(f"layers.{i}.") for i in range(len(cfg.layers))]
        self.final = self.weights.bind("hyper_connection_mixer.")
        self.cached_generation = -1
        self.layer_weights: list[Mapping[str, torch.Tensor]] = []
        self.output_weights: Mapping[str, torch.Tensor] = {}
        self.mixer_weights: Mapping[str, torch.Tensor] = {}

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor) -> torch.Tensor:
        if self.cached_generation != self.top.generation:
            self.layer_weights = [view.buffers() for view in self.views]
            self.output_weights = self.top.buffers()
            self.mixer_weights = self.final.buffers()
            self.cached_generation = self.top.generation
        hidden = self.embedding.embed(input_ids, self.output_weights["embed_tokens.weight"])
        hidden = hidden[:, None, :].expand(-1, self.cfg.hc, -1)
        for index, weights in enumerate(self.layer_weights):
            hidden = self.layer.forward(index, hidden, positions, input_ids, weights)
        output = self.layer.finish(hidden[last_index], self.mixer_weights)
        return self.layer.linear(output, self.output_weights, "lm_head.weight")


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("model@1", Qwen4(ctx, config))

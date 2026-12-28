"""TP1 Qwen4 text assembly backed by the RSInfer weight, state and layer units."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from core.contracts.model import Assembly, WeightDecl
from models.qwen4_config import Qwen4Config
from models.qwen4_states import PAGED, SLOTS, declarations as state_declarations
from models.qwen4_weights import (PREFILL_KMAJOR, W8_CODES, W8_SCALES, CheckpointLoader,
                                 declarations as weight_declarations, dense_w8_declarations,
                                 prefill_kmajor_declarations, prefill_output_pitch, vocabulary_layout)


LAYER = "layers.qwen4@1"
DRAFT_LAYER = "layers.qwen4_draft@1"


class Qwen4:
    def __init__(self, ctx: Any, config: Any) -> None:
        root: dict[str, Any] = dict(config["model.hf_config"])
        text = root.get("text_config", root)
        native = Qwen4Config.from_hf(root)
        self.target_layers = len(native.layers)
        self.draft_tokens = int(config["spec.num_draft_tokens"]) if config["spec.algorithm"] else 0
        speculative = self.draft_tokens > 0
        self.cfg = cfg = native.with_mtp_layer(text) if speculative else native
        self.draft_layer = self.target_layers
        self.hidden_size = cfg.hidden * cfg.hc
        self.eps = float(text.get("rms_norm_eps", 1e-6))
        draft_vocab = int(config["model.qwen4_mtp_vocab_size"])
        if not 0 <= draft_vocab <= cfg.vocab:
            raise ValueError("model.qwen4_mtp_vocab_size must be within the target vocabulary")
        self.draft_vocab = draft_vocab or cfg.vocab
        dtype, page = config["model.dtype"], config["state.kv.page_size"]
        self.dtype = dtype
        host_ple = bool(config["model.qwen4_ple_host"])
        if host_ple:
            ctx.use("kernels.catalog@1").select("qwen4.ple_lookup@1", {}, "rocm", capture=True)
        kv = config["state.kv.dtype"]
        kv_dtype = dtype if kv == "auto" else kv
        ple = vocabulary_layout(cfg, text)
        states = state_declarations(cfg, page, dtype, kv_dtype, speculative)
        weights = weight_declarations(cfg, ple, dtype, speculative)
        w8_budget = int(config["model.qwen4_dense_w8_bytes"])
        if w8_budget < 0 or (w8_budget and dtype != "bf16"):
            raise ValueError("model.qwen4_dense_w8_bytes must be nonnegative and requires BF16 activations")
        decode_hc = bool(config["model.qwen4_decode_hc_w8"] and w8_budget)
        decode_hc_layers: tuple[int, ...] = ()
        if decode_hc:
            decode_hc_layers = tuple(layer for layer in range(1, self.target_layers) if layer not in cfg.ple_layers)
        dense_w8, w8_weights = dense_w8_declarations(weights, w8_budget, decode_hc_layers) if w8_budget else ([], [])
        kmajor = bool(config["model.qwen4_prefill_kmajor"])
        if kmajor and (dtype != "bf16" or not torch.version.hip):
            raise ValueError("model.qwen4_prefill_kmajor requires ROCm and BF16 activations")
        prefill_kmajor, kmajor_weights = prefill_kmajor_declarations(weights, cfg) if kmajor else ({}, [])
        pack_w8 = None
        if dense_w8:
            catalog = ctx.use("kernels.catalog@1")
            choice = catalog.select("qwen4.pack_dense_w8@1", {"bf16": 1}, "rocm")
            pack_w8 = catalog.resolve(choice.solution)
        weights_and_copies = [*weights, *w8_weights, *kmajor_weights]
        self.assembly = Assembly([LAYER] * self.target_layers + ([DRAFT_LAYER] if speculative else []), states,
                                 weights_and_copies)
        self.weights = ctx.use("state.weights@1")
        self.embedding = ctx.use("layers.embedding@1")
        self.norm = ctx.use("layers.norm@1")
        self.layer = ctx.use(LAYER)
        self.backends = {LAYER: self.layer}
        self.draft = ctx.use(DRAFT_LAYER) if speculative else None
        self.draft_backends = [DRAFT_LAYER] if speculative else []
        if self.draft is not None:
            self.backends[DRAFT_LAYER] = self.draft
        self.stores = {PAGED: ctx.use("state.kv.paged@1"), SLOTS: ctx.use("state.qwen4.aux@1")}
        self.loader = CheckpointLoader(cfg, weights, ple, dense_w8, pack_w8, speculative, prefill_kmajor)
        ctx.register("state.weights@1", self.loader.load_weights, label="load Qwen4 FP8 weights")

        def allocate(decl: WeightDecl) -> torch.Tensor | None:
            if host_ple and decl.name.endswith(".ngram_embedding.weight"):
                return torch.empty(decl.shape, dtype=torch.uint8, device="cpu", pin_memory=True)
            if kmajor and (pitch := prefill_output_pitch(decl)) is not None:
                return torch.empty_strided(decl.shape, (pitch, 1), dtype=torch.bfloat16, device="cuda")
            return None

        self.weights.declare(weights_and_copies, allocate=allocate)
        self.top = self.weights.bind("")
        weight_buffers = self.top.buffers()
        if not kmajor and any(name.endswith(PREFILL_KMAJOR) for name in weight_buffers):
            raise ValueError("Restart the Qwen4 engine to release the prefill K-major weights")
        if torch.version.hip:
            for name, tensor in weight_buffers.items():
                if (name.endswith(".ngram_embedding.weight") and tensor.device.type != "meta"
                        and host_ple != (tensor.device.type == "cpu")):
                    raise ValueError("Restart the Qwen4 engine to change PLE weight placement")
        if kmajor:
            for decl in weights:
                pitch = prefill_output_pitch(decl)
                tensor = weight_buffers[decl.name]
                if pitch is not None and tensor.device.type != "meta" and tensor.stride(0) != pitch:
                    raise ValueError("Restart the Qwen4 engine to change the prefill weight layout")
        # Account for the unused bytes between rows of strided projections.
        tensor_bytes = sum(t.untyped_storage().nbytes() for t in weight_buffers.values()
                           if not host_ple or t.device.type != "cpu")
        holder = ctx.use("state.holder@1")
        holder.size(states, tensor_bytes)
        for kind, store in self.stores.items():
            store.declare([item for item in states if item.kind == kind])
        self.weights.load()
        self.layer.setup(cfg, text, decode_hc=decode_hc)
        if self.draft is not None:
            self.draft.setup(cfg, text)
        self.views = [self.weights.bind(f"layers.{i}.") for i in range(self.target_layers)]
        self.draft_view = self.weights.bind(f"layers.{self.draft_layer}.") if speculative else None
        self.mtp = self.weights.bind("mtp.") if speculative else None
        self.mtp_mixer = self.weights.bind("mtp.hyper_connection_mixer.") if speculative else None
        self.final = self.weights.bind("hyper_connection_mixer.")
        self.cached_generation = -1
        self.layer_weights: list[Mapping[str, torch.Tensor]] = []
        self.output_weights: Mapping[str, torch.Tensor] = {}
        self.mixer_weights: Mapping[str, torch.Tensor] = {}
        self.draft_weights: Mapping[str, torch.Tensor] = {}
        self.mtp_weights: Mapping[str, torch.Tensor] = {}
        self.mtp_mixer_weights: Mapping[str, torch.Tensor] = {}
        self.draft_output_weights: Mapping[str, torch.Tensor] = {}

    def _refresh_weights(self) -> None:
        if self.cached_generation != self.top.generation:
            self.layer_weights = [view.buffers() for view in self.views]
            self.output_weights = self.top.buffers()
            self.mixer_weights = self.final.buffers()
            if self.draft_view is not None and self.mtp is not None and self.mtp_mixer is not None:
                self.draft_weights = self.draft_view.buffers()
                self.mtp_weights = self.mtp.buffers()
                self.mtp_mixer_weights = self.mtp_mixer.buffers()
                head = "lm_head.weight"
                self.draft_output_weights = {key: self.output_weights[key][:self.draft_vocab]
                                             for key in (head, head + W8_CODES, head + W8_SCALES)
                                             if key in self.output_weights}
            self.cached_generation = self.top.generation

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor) -> torch.Tensor:
        return self.forward_hidden(input_ids, positions, last_index)[0]

    def forward_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        output, hidden = self._target_hidden(input_ids, positions, last_index)
        return self.logits_from_hidden(output), hidden

    def forward_verify_greedy_and_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor,
                                         last_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        output, hidden = self._target_hidden(input_ids, positions, last_index)
        return self.logits_from_hidden(output).argmax(dim=-1), output, hidden

    def logits_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.layer.linear(hidden, self.output_weights, "lm_head.weight")

    def _target_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        self._refresh_weights()
        hidden = self.embedding.embed(input_ids, self.output_weights["embed_tokens.weight"])
        hidden = hidden[:, None, :].expand(-1, self.cfg.hc, -1)
        hidden = self.layer.forward_stack(hidden, positions, input_ids, self.layer_weights)
        return self.layer.finish(hidden[last_index], self.mixer_weights), hidden.flatten(-2)

    def draft_forward(self, input_ids: torch.Tensor, positions: torch.Tensor, hidden: torch.Tensor,
                      last_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.draft is None:
            raise RuntimeError("Qwen4 draft weights were not declared")
        self._refresh_weights()
        cfg, weights = self.cfg, self.mtp_weights
        embedded = self.embedding.embed(input_ids, self.output_weights["embed_tokens.weight"])
        embedded = self.norm.gemma_rms(embedded, weights["pre_fc_norm_embedding.weight"], self.eps)
        embedded = self.draft.linear(embedded, weights, "fc_embedding.weight")
        streams = self.norm.gemma_rms(hidden, weights["pre_fc_norm_hidden.weight"], self.eps)
        streams = self.draft.linear(streams.reshape(-1, cfg.hidden), weights, "fc_hidden.weight")
        streams = streams.reshape(-1, cfg.hc, cfg.hidden) + embedded.unsqueeze(1)
        streams = self.draft.forward(self.draft_layer, streams, positions, input_ids, self.draft_weights)[last_index]
        output = self.draft.finish(streams, self.mtp_mixer_weights)
        logits = self.draft.linear(output, self.draft_output_weights, "lm_head.weight")
        return logits, streams.flatten(-2)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("model@1", Qwen4(ctx, config))

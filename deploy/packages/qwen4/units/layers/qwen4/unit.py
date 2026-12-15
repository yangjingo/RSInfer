"""Batch Qwen4's GDN, sparse attention, routed experts and n-gram recurrence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from core.contracts.plan import BatchPlan, PersistentBatch, PlanKey
from core.contracts.records import Column
from core.contracts.state import StateDecl
from layers.qwen4.metadata import Metadata, device_index
from layers.solutions import Kernels  # pyright: ignore[reportMissingImports] - provided by layers-common
from models.qwen4_config import Qwen4Config
from models.qwen4_states import SLOTS
from models.qwen4_weights import PREFILL_KMAJOR, W8_CODES, W8_SCALES


DEFINITIONS = (
    "qwen4.moe_fp8@1", "qwen4.gdn_output_gate@1", "qwen4.linear@1", "qwen4.hc_norm@1", "qwen4.hc_mix@1",
    "qwen4.hc_inject@1", "qwen4.hc_inject_mix@1", "qwen4.ngram_hash@1", "qwen4.ple_lookup@1", "qwen4.ple_gate@1",
    "qwen4.paged_index_score@1", "qwen4.qsa_select@1", "qwen4.qsa_expand@1", "qwen4.paged_sparse_gqa@1",
)
ATTN_HC = "attn_hyper_connection."
MLP_HC = "mlp_hyper_connection."


@dataclass(frozen=True)
class GraphBinding:
    generation: int
    tensors: Mapping[str, torch.Tensor]

    def buffers(self) -> Mapping[str, torch.Tensor]:
        return self.tensors


class Layer:
    def __init__(self, ctx: Any, config: Any, draft: bool = False) -> None:
        self.kernels = Kernels(ctx.use("kernels.catalog@1"), config, "qwen4")
        self.gdn = None if draft else ctx.use("layers.gdn@1")
        self.rope = ctx.use("layers.rope@1")
        self.norm = ctx.use("layers.norm@1")
        self.kv, self.slots = ctx.use("state.kv.paged@1"), ctx.use("state.qwen4.aux@1")
        self.page = int(config["state.kv.page_size"])
        self.max_context = int(config["batch.max_context_len"])
        self.metadata: Metadata | None = None
        self.graph_metadata: dict[tuple[int, int], Metadata] = {}
        self.graph_buffers: dict[str, torch.Tensor] = {}
        self.generation = 0
        self.phase = "prefill"

    def setup(self, cfg: Qwen4Config, text: Mapping[str, Any], *, decode_hc: bool = False) -> None:
        self.cfg = cfg
        self.decode_hc = decode_hc
        self._has_gdn = self.gdn is not None and "linear_attention" in cfg.layers
        self.eps = float(text.get("rms_norm_eps", 1e-6))
        self.activation = str(text.get("hidden_act", "silu"))
        if text.get("output_gate_type", "sigmoid") != "sigmoid":
            raise ValueError("Qwen4 FP8 requires the sigmoid GDN output gate")
        rope = text.get("rope_parameters", {})
        self.theta = float(rope.get("rope_theta", 10_000_000))
        if self.gdn is None:
            self.theta = float(text.get("mtp", {}).get("rope_theta", self.theta))
        fraction = float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 0.25)))
        self.rotary_dim = int(cfg.head_dim * fraction)

    @property
    def binding(self) -> GraphBinding:
        gdn = self.gdn.binding if self.gdn is not None else GraphBinding(0, {})
        return GraphBinding(self.generation + gdn.generation, {**gdn.buffers(), **self.graph_buffers})

    def release_graphs(self) -> None:
        if self.graph_metadata:
            self.graph_metadata.clear()
            self.graph_buffers.clear()
            self.metadata = None
            self.generation += 1
        if self.gdn is not None:
            self.gdn.release_graphs()

    def resolve(self, states: Sequence[StateDecl]) -> Mapping[str, Mapping[str, str]]:
        cfg = self.cfg
        conv_dtype = next(d.tensors["conv"][1] for d in states if "conv" in d.tensors)
        kv_dtype = next((d.tensors["k"][1] for d in states if "k" in d.tensors), "")
        shape = {"hidden": cfg.hidden, "streams": cfg.hc, "hc_rank": cfg.hc_rank,
                 "experts": cfg.experts, "intermediate": cfg.intermediate,
                 "heads": cfg.heads, "kv_heads": cfg.kv_heads, "head_dim": cfg.head_dim,
                 "index_dim": cfg.index_dim, "index_heads": cfg.index_heads, "page": self.page, "gdn_v_dim": cfg.gdn_v_dim,
                 "bf16": int(conv_dtype == "bf16"), "kv_native": int(kv_dtype in ("bf16", "u8")),
                 "ordered_topk": 1}
        calls: dict[str, Mapping[str, int]] = {name: shape for name in DEFINITIONS}
        prefill_calls = {**calls, "qwen4.gdn_prefill@1": shape} if self._has_gdn else calls
        resolved = self.kernels.resolve({"prefill": prefill_calls, "decode": calls})
        if self._has_gdn and self.gdn is not None:
            for phase, selected in self.gdn.resolve(states).items():
                resolved[phase].update({k: v for k, v in selected.items() if k != "backend"})
        return resolved

    def prepare(self, batch: PersistentBatch, plan: BatchPlan, key: PlanKey) -> None:
        if key.bucket:
            layout = (key.bucket, plan.draft_tokens)
            meta = self.graph_metadata.get(layout)
            if meta is None:
                device = batch.binding.buffers()["req_to_token"].device
                meta = Metadata.decode_bucket(key.bucket, self.max_context, self.page, device, plan.draft_tokens)
                self.graph_metadata[layout] = meta
                self.graph_buffers.update({f"qwen4.{key.bucket}.{plan.draft_tokens}.{name}": value
                                           for name, value in vars(meta).items()
                                           if isinstance(value, torch.Tensor)})
                self.generation += 1
            meta.update_decode(batch, plan, self.page)
            self.metadata = meta
        else:
            self.metadata = Metadata.from_batch(batch, plan, self.page)
        self.phase = "graph" if key.bucket else key.phase
        if self._has_gdn and self.gdn is not None:
            self.gdn.prepare(batch, plan, key)

    def can_prepare_spec_dev(self, v_bucket: int, steps: int, d_bucket: int) -> bool:
        return ((v_bucket, steps) in self.graph_metadata
                and (self.gdn is not None or d_bucket == 0 or (d_bucket, 0) in self.graph_metadata))

    def prepare_verify_graph_dev(self, batch: PersistentBatch, size: int, steps: int, rids: Sequence[int],
                                 idx_dev: torch.Tensor, start_dev: torch.Tensor, start_lb: Sequence[int]) -> bool:
        meta = self.graph_metadata.get((size, steps))
        if meta is None or meta.track_slots is None:
            return False
        meta.update_decode_device(batch, idx_dev, start_dev, self.page)
        tracked, destinations, _ = batch.track(SLOTS)
        targets = {row: slot + 1 for row, slot in zip(tracked, destinations, strict=True)}
        updates = [targets.get(row, 0) for row in rids] + [0] * (size - len(rids))
        meta.track_slots.copy_(device_index(updates, start_dev.device))
        if self._has_gdn and self.gdn is not None:
            # GDN verify uses the row-to-slot map; exact positions belong to the QSA/PLE metadata.
            plan = BatchPlan(Column.of("i32", rids), Column.of("i32", [steps] * len(rids)),
                             Column.of("i32", start_lb), Column.of("i64", []),
                             Column.of("u8", [0] * len(rids)), "decode", size, steps)
            self.gdn.prepare(batch, plan, PlanKey("decode", size))
        self.phase, self.metadata = "graph", meta
        return True

    def prepare_draft_graph_dev(self, batch: PersistentBatch, size: int, idx_dev: torch.Tensor,
                                positions: torch.Tensor) -> bool:
        meta = self.graph_metadata.get((size, 0))
        if meta is None or self.gdn is not None:
            return False
        meta.update_decode_device(batch, idx_dev, positions, self.page)
        self.phase, self.metadata = "graph", meta
        return True

    def forward(self, layer: int, streams: torch.Tensor, positions: torch.Tensor, input_ids: torch.Tensor,
                weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.forward_stack(streams, positions, input_ids, (weights,), layer)

    def forward_stack(self, streams: torch.Tensor, positions: torch.Tensor, input_ids: torch.Tensor,
                      layers: Sequence[Mapping[str, torch.Tensor]], first: int = 0) -> torch.Tensor:
        meta = self.metadata
        if meta is None:
            raise RuntimeError("Qwen4 layers ran before prepare")
        mixed = None
        fuse_prefill = self.phase == "prefill" and streams.shape[0] >= 512
        fuse_decode = self.decode_hc and self.phase != "prefill" and streams.shape[0] <= 8
        for offset, weights in enumerate(layers):
            layer = first + offset
            if layer in self.cfg.ple_layers:
                streams = self._ple(layer, meta, streams, input_ids, weights)
            x, normed = self._mix(streams, weights, ATTN_HC) if mixed is None else mixed
            streams, normed, output = self._blocks(layer, meta, streams, x, normed, positions, weights)
            next_layer = layer + 1
            if offset + 1 < len(layers) and next_layer not in self.cfg.ple_layers:
                following = layers[offset + 1]
                if fuse_prefill or (fuse_decode and self._mix_copies(following, ATTN_HC) is not None):
                    inject = weights[MLP_HC + "block_inject_weight.weight"]
                    streams, x, normed = self._inject_mix(streams, normed, output, inject, following, ATTN_HC)
                    mixed = (x, normed)
                    continue
            streams = self._inject(streams, normed, output, weights, MLP_HC)
            mixed = None
        return streams

    def _blocks(self, layer: int, meta: Metadata, streams: torch.Tensor, x: torch.Tensor, normed: torch.Tensor,
                positions: torch.Tensor, weights: Mapping[str, torch.Tensor]
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.cfg.layers[layer] == "linear_attention":
            output = self._gdn(layer, meta, x, weights)
        else:
            output = self._qsa(layer, meta, x, positions, weights)
        inject = weights[ATTN_HC + "block_inject_weight.weight"]
        streams, x, normed = self._inject_mix(streams, normed, output, inject, weights, MLP_HC)
        return streams, normed, self._moe(x, weights)

    def finish(self, streams: torch.Tensor, weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self._mix(streams, weights, "")[0]

    def linear(self, x: torch.Tensor, weights: Mapping[str, torch.Tensor], name: str) -> torch.Tensor:
        project = self.kernels(self.phase, "qwen4.linear@1")
        if self.phase == "prefill":
            return project(x, weights[name], prefill_weight=weights.get(name + PREFILL_KMAJOR))
        codes = weights.get(name + W8_CODES)
        scales = weights.get(name + W8_SCALES) if codes is not None else None
        return project(x, weights[name], codes, scales)

    def _project_parts(self, x: torch.Tensor, weights: Mapping[str, torch.Tensor], name: str,
                       widths: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
        if self.phase == "prefill":
            # Keep the original GEMM shapes while sharing one weight allocation.
            linear = self.kernels(self.phase, "qwen4.linear@1")
            first, *tail = weights[name].split(widths, dim=0)
            first_output = linear(x, first, prefill_weight=weights.get(name + PREFILL_KMAJOR))
            return (first_output, *(linear(x, part) for part in tail))
        return self.linear(x, weights, name).split(widths, dim=-1)

    def _group_norm(self, streams: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return self.kernels(self.phase, "qwen4.hc_norm@1")(streams, weight, self.eps)

    def _mix(self, streams: torch.Tensor, weights: Mapping[str, torch.Tensor], prefix: str
             ) -> tuple[torch.Tensor, torch.Tensor]:
        normed = self._group_norm(streams, weights[prefix + "hc_norm.weight"])
        mixed = self.kernels(self.phase, "qwen4.hc_mix@1")(
            streams, normed, weights[prefix + "input_mix_weight_down.weight"], weights[prefix + "input_mix_weight_up.weight"])
        return mixed.to(streams.dtype), normed

    def _inject(self, streams: torch.Tensor, normed: torch.Tensor, output: torch.Tensor,
                weights: Mapping[str, torch.Tensor], prefix: str) -> torch.Tensor:
        return self.kernels(self.phase, "qwen4.hc_inject@1")(
            streams, normed, output, weights[prefix + "block_inject_weight.weight"]).to(streams.dtype)

    def _mix_copies(self, weights: Mapping[str, torch.Tensor], prefix: str
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        down = prefix + "input_mix_weight_down.weight"
        up = prefix + "input_mix_weight_up.weight"
        if self.phase != "prefill" and down + W8_CODES in weights and up + W8_CODES in weights:
            return weights[down + W8_CODES], weights[down + W8_SCALES], weights[up + W8_CODES], weights[up + W8_SCALES]
        return None

    def _inject_mix(self, streams: torch.Tensor, normed: torch.Tensor, output: torch.Tensor, inject: torch.Tensor,
                    weights: Mapping[str, torch.Tensor], prefix: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        down = prefix + "input_mix_weight_down.weight"
        up = prefix + "input_mix_weight_up.weight"
        return self.kernels(self.phase, "qwen4.hc_inject_mix@1")(
            streams, normed, output, inject, weights[prefix + "hc_norm.weight"], weights[down], weights[up], self.eps,
            self._mix_copies(weights, prefix))

    def _moe(self, x: torch.Tensor, weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
        logits = self.linear(x, weights, "mlp.gate.weight").float()
        picked_logits, picked = logits.topk(self.cfg.topk, dim=-1)
        factors = picked_logits.softmax(dim=-1)
        p = "mlp.experts."
        routed = self.kernels(self.phase, "qwen4.moe_fp8@1")(
            x, picked, factors, weights[p + "gate_up_proj.weight"][..., :self.cfg.hidden],
            weights[p + "gate_up_proj.weight_scale_inv"], weights[p + "down_proj.weight"][..., :self.cfg.intermediate],
            weights[p + "down_proj.weight_scale_inv"])
        prefix = "mlp.shared_expert."
        gate, up = self.linear(x, weights, prefix + "gate_up_proj.weight").chunk(2, dim=-1)
        shared = self.linear(F.silu(gate) * up, weights, prefix + "down_proj.weight")
        return routed + shared * self.linear(x, weights, "mlp.shared_expert_gate.weight").sigmoid()

    def _gdn(self, layer: int, meta: Metadata, x: torch.Tensor, weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if self.gdn is None:
            raise RuntimeError("The Qwen4 draft layer uses QSA")
        cfg, p = self.cfg, "linear_attn."
        qkvz_width = cfg.conv_channels + cfg.gdn_v_heads * cfg.gdn_v_dim
        qkvz, ba = self._project_parts(x, weights, p + "in_proj_qkvzba.weight", (qkvz_width, 2 * cfg.gdn_v_heads))
        conv_weight = weights[p + "conv1d.weight"].squeeze(1)
        a_log, dt_bias = weights[p + "A_log"], weights[p + "dt_bias"]
        prefill = None
        if meta.prefill is not None:
            prefill = self.kernels(self.phase, "qwen4.gdn_prefill@1")(
                qkvz, ba, conv_weight, a_log, dt_bias, cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_k_dim,
                cfg.gdn_v_dim, self.activation, self.slots.bind(layer).buffers(), meta.history_slots, meta.prefill)
        if prefill is None:
            prefill = self.gdn.forward(layer, qkvz, ba, conv_weight, None, self.activation, a_log, dt_bias,
                                       cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_k_dim, cfg.gdn_v_dim)
        out, z = prefill
        normed = self.kernels(self.phase, "qwen4.gdn_output_gate@1")(
            out.squeeze(0), z, weights[p + "norm.weight"], self.eps)
        return self.linear(normed.reshape(x.shape[0], cfg.gdn_v_heads * cfg.gdn_v_dim), weights, p + "out_proj.weight")

    def _index_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        width = self.rotary_dim
        cache = self.rope.cos_sin_cache(width, self.max_context, self.theta, x.device, self.max_context - 1)
        cos, sin = cache[positions.long()].to(x.dtype).unsqueeze(1).chunk(2, dim=-1)
        a, b = x[..., :width].chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin, x[..., width:]), -1)

    def _kv_values(self, values: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
        values = values.reshape(-1, self.cfg.kv_heads, self.cfg.head_dim)
        if pool.dtype == torch.uint8:
            limit = torch.finfo(torch.float8_e4m3fn).max
            return values.clamp(-limit, limit).to(torch.float8_e4m3fn).view(torch.uint8)
        return values.to(pool.dtype)

    def _qsa(self, layer: int, meta: Metadata, x: torch.Tensor, positions: torch.Tensor,
             weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
        cfg, p = self.cfg, "self_attn."
        pool = self.kv.bind(layer).buffers()
        kv_width = cfg.kv_heads * cfg.head_dim
        widths = (2 * cfg.heads * cfg.head_dim, 2 * kv_width, (cfg.index_heads + 1) * cfg.index_dim)
        q_gate, kv, projected = self._project_parts(x, weights, p + "qkv_index_proj.weight", widths)
        k, v = kv.chunk(2, dim=-1)
        q, key, gate = self.rope.qk_norm_rope_gate(positions, q_gate, k, weights[p + "q_norm.weight"],
            weights[p + "k_norm.weight"], self.eps, cfg.heads, cfg.kv_heads, cfg.head_dim, self.rotary_dim,
            self.max_context, self.theta, True)
        pool["k"][meta.write_slots] = self._kv_values(key, pool["k"])
        pool["v"][meta.write_slots] = self._kv_values(v, pool["v"])
        p += "indexer."
        raw = projected[:, -cfg.index_dim:]
        paged_history = pool.get("index_raw")
        history = self.slots.bind(layer).buffers()["index_history"] if paged_history is None else None
        if paged_history is not None:
            paged_history[meta.write_slots] = raw
        tokens = torch.arange(x.shape[0], device=x.device)
        boundary = (meta.positions + 1).remainder(cfg.ratio) == 0
        complete = tokens if self.phase == "graph" else tokens[boundary]
        if complete.numel():
            offsets = torch.arange(1 - cfg.ratio, 1, device=x.device)
            if history is not None:
                raw_context = meta.read_history(raw, history, complete, offsets)
            else:
                assert paged_history is not None
                raw_context = meta.read_pages(paged_history, complete, offsets, self.page)
            pooled = raw_context.float().mean(1).to(x.dtype)
            normalized = self.norm.gemma_rms(pooled, weights[p + "k_layernorm.weight"], self.eps).unsqueeze(1)
            anchors = (meta.positions[complete] + 1 - cfg.ratio).clamp_min(0)
            rotated = self._index_rope(normalized, anchors).squeeze(1)
            slots = meta.write_slots[complete] // cfg.ratio
            if self.phase == "graph":
                # Incomplete groups write only the reserved padding page.
                slots = torch.where(boundary, slots, 0)
            pool["index"][slots] = rotated
        if history is not None:
            meta.save_history(raw, history)
        prefill_rows = meta.prefill.row_lengths if meta.prefill is not None else ()
        if meta.longest <= cfg.budget:
            ids = torch.arange(meta.longest, device=x.device, dtype=torch.int32).expand(x.shape[0], -1)
            ids = torch.where(ids <= meta.positions[:, None], ids, -1)
        else:
            projected_q = projected[:, :-cfg.index_dim].reshape(-1, cfg.index_heads, cfg.index_dim)
            normed_q = self.norm.gemma_rms(projected_q, weights[p + "q_layernorm.weight"], self.eps)
            query = self._index_rope(normed_q, positions)
            score = self.kernels(self.phase, "qwen4.paged_index_score@1")(
                query, pool["index"], meta.pages, meta.lanes, self.page // cfg.ratio, meta.longest // cfg.ratio,
                meta.positions, cfg.ratio, cfg.budget, prefill_rows)
            chosen = self.kernels(self.phase, "qwen4.qsa_select@1")(score, meta.positions, cfg.ratio, cfg.block_topk)
            ids = self.kernels(self.phase, "qwen4.qsa_expand@1")(chosen, meta.positions, cfg.ratio)
            if self.phase == "graph":
                dense = torch.arange(ids.shape[-1], device=x.device, dtype=torch.int32)[None, :]
                dense = torch.where(dense <= meta.positions[:, None], dense, -1)
                ids = torch.where(meta.positions[:, None] < cfg.budget, dense, ids)
        output = self.kernels(self.phase, "qwen4.paged_sparse_gqa@1")(
            q.reshape(-1, cfg.heads, cfg.head_dim), pool["k"], pool["v"], meta.pages, meta.lanes, ids, self.page,
            prefill_rows)
        return self.linear(output.reshape(x.shape[0], cfg.heads * cfg.head_dim) * gate.sigmoid(),
                           weights, "self_attn.o_proj.weight")

    def _ple(self, layer: int, meta: Metadata, streams: torch.Tensor, input_ids: torch.Tensor,
             weights: Mapping[str, torch.Tensor]) -> torch.Tensor:
        cfg, p = self.cfg, "ple."
        hidden = self.slots.bind(layer).buffers()
        tokens = torch.arange(input_ids.numel(), device=input_ids.device)
        offsets = torch.arange(1 - cfg.ngram, 1, device=input_ids.device)
        contexts = meta.read_history(input_ids, hidden["token_history"], tokens, offsets, cfg.eos)
        self._save_ple(layer, "token_history", meta, input_ids, hidden["token_history"], cfg.eos)
        e = p + "ple_embedding."
        ids = self.kernels(self.phase, "qwen4.ngram_hash@1")(
            contexts, weights[e + "layer_multipliers"], weights[e + "ngram_heads_vocab_sizes"],
            weights[e + "ngram_heads_offsets"], cfg.eos)
        table = weights[e + "ngram_embedding.weight"]
        rows = self.kernels(self.phase, "qwen4.ple_lookup@1")(table, ids, self.phase == "prefill")
        looked_up = rows.view(torch.float8_e4m3fn).to(streams.dtype).flatten(1)
        emb = looked_up * weights[e + "ngram_embedding.weight_scale"]
        key = self.linear(emb, weights, p + "key_proj.weight").reshape_as(streams)
        value = self.linear(emb, weights, p + "value_proj.weight")
        key = self._group_norm(key, weights[p + "norm_key.weight"])
        query = self._group_norm(streams, weights[p + "norm_query.weight"])
        gated = self.kernels(self.phase, "qwen4.ple_gate@1")(key, query, value).to(streams.dtype)
        conv_input = self._group_norm(gated, weights[p + "norm_conv.weight"]).flatten(1)
        history = hidden["ple_history"]
        offsets = torch.arange(1 - cfg.ple_conv, 1, device=tokens.device) * cfg.ngram
        context = meta.read_history(conv_input, history, tokens, offsets)
        self._save_ple(layer, "ple_history", meta, conv_input, history)
        coefficients = weights[p + "conv1d.weight"].squeeze(1).T
        conv = (context.float() * coefficients.float()).sum(1).to(streams.dtype)
        gated = gated + F.silu(conv).reshape_as(streams)
        return streams + gated

    def _save_ple(self, layer: int, name: str, meta: Metadata, values: torch.Tensor, history: torch.Tensor,
                  padding: int = 0) -> None:
        if meta.verify_steps:
            tokens = torch.arange(values.shape[0], device=values.device)
            offsets = torch.arange(1 - history.shape[1], 1, device=history.device)
            tape = self.slots.verify_history(layer, name)
            rows = values.shape[0] // meta.verify_steps
            tape[:rows].copy_(meta.read_history(values, history, tokens, offsets, padding).reshape_as(tape[:rows]))
        else:
            meta.save_history(values, history, padding)


class TargetLayer(Layer):
    def commit(self, steps: torch.Tensor, track_steps: torch.Tensor) -> None:
        meta = self.metadata
        if meta is None or not meta.verify_steps or meta.track_slots is None:
            raise RuntimeError("Qwen4 commit requires a verify step")
        if self._has_gdn and self.gdn is not None:
            self.gdn.commit(steps, track_steps)
        n = steps.shape[0]
        lanes = torch.arange(n, device=steps.device)
        track = (track_steps >= 0) & (meta.track_slots[:n] > 0)
        targets = torch.where(track, meta.track_slots[:n], 0)
        for layer in self.cfg.ple_layers:
            buffers = self.slots.bind(layer).buffers()
            for name in ("token_history", "ple_history"):
                history = buffers[name]
                tape = self.slots.verify_history(layer, name)
                history[meta.history_slots[:n]] = tape[lanes, steps]
                history[targets] = tape[lanes, track_steps.clamp_min(0)]


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("layers.qwen4@1", TargetLayer(ctx, config))
        ctx.provide("layers.qwen4_draft@1", Layer(ctx, config, draft=True))

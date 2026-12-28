# Copyright 2023-2026 SGLang Team, and contributors to vLLM.
# SPDX-License-Identifier: Apache-2.0
"""``models.qwen4``: Qwen4-35B-A3B-FP8 text tower, ``model@1``.

Ported from the vLLM Qwen4 implementation (``vllm/models/qwen4_exp/``, image
``vllm/vllm-openai:qwen4``, vLLM ``0.1.dev26393+gf247de72b``; Apache-2.0), text tower only,
one rank (TP1), no sequence parallel. What moved: the parameters are declared to
``state.weights@1`` under their checkpoint names; the layer arithmetic (HyperConnection, QSA,
MoE, PLE) is delegated to ``layers.qwen4@1``, which runs whatever the kernel catalog selects;
the KV/GDN/QSA/PLE state is declared to the storage units.

Scope of this first cut (Stage 1): the assembly, the weight declarations and the forward
skeleton run under ``--dummy --layers N``. The QSA index cache store, PLE history and the FP8
grouped GEMM land in later stages; until then the QSA path uses the reference kernels and the
MoE path a gathered-expert torch loop.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

import msgspec
import torch

from core.contracts.model import Assembly, WeightDecl
from core.contracts.state import StateDecl
from models.qwen4_config import Qwen4Config

DTYPE_BYTES = MappingProxyType({"bf16": 2, "f16": 2, "f32": 4})
STATE_DTYPES = MappingProxyType({"bf16": "bf16", "bfloat16": "bf16", "f16": "f16", "float16": "f16",
                                 "f32": "f32", "float32": "f32"})


def state_dtype(key: str, value: str, auto: str) -> str:
    if value == "auto":
        return auto
    if value not in STATE_DTYPES:
        raise ValueError(f"{key} = {value!r}: states are kept in bf16, f16 or f32 (or auto)")
    return STATE_DTYPES[value]


def states(cfg: Qwen4Config, dtype: str, page_size: int, *, kv_dtype: str | None = None,
           index_dtype: str | None = None) -> list[StateDecl]:
    """The text tower's state that a store backs today: KV per QSA layer, conv+temporal per GDN
    layer.

    The QSA index cache (``qsa.index``), the pending raw-key ring (``qsa.pending``) and the PLE
    history (``ple.slots``) are laid out by ``state_layout`` (``qwen4_config``) but their store units
    are not written yet, so they are not declared: declaring a kind without a store makes the
    ledger's pools and the executor's capacities disagree. They land with the QSA-index and PLE
    steps (RFC Stage 3). The QSA indexer's raw keys live in ``layers.qwen4``'s own buffer meanwhile.
    """
    out: list[StateDecl] = []
    kv_dt = kv_dtype or dtype
    for i, kind in enumerate(cfg.layers):
        if kind == "linear_attention":
            conv = (cfg.conv_channels, cfg.gdn_conv - 1)
            temporal = (cfg.gdn_v_heads, cfg.gdn_v_dim, cfg.gdn_k_dim)
            out.append(StateDecl("gdn.slots", i, {"conv": (conv, dtype), "temporal": (temporal, "f32")}, "slot"))
        else:
            kv = ((page_size, cfg.kv_heads, cfg.head_dim), kv_dt)
            out.append(StateDecl("kv.paged", i, {"k": kv, "v": kv}, "request", tokens_per_item=page_size))
    return out


def params(cfg: Qwen4Config, dtype: str) -> list[WeightDecl]:
    """The text tower's parameters under their checkpoint names (``model.language_model.*``).

    Shapes match the official ``Qwen/Qwen4-35B-A3B-FP8`` checkpoint exactly (verified against its
    ``model.safetensors.index.json``; ``tests/test_shapes.py`` asserts the declarations against the
    real checkpoint). HC streams are ``hc_count * hidden`` wide: ``input_mix_weight_down`` is
    ``[hc_lowrank, hc_count * hidden]``, ``block_inject_weight`` is ``[hc_count, hc_count * hidden]``,
    and ``hc_norm`` is the full ``hc_count * hidden`` (one grouped affine over the multi-stream).
    ``A_log``/``dt_bias`` are bf16 in this checkpoint (not fp32). Routed experts are FP8 with a
    ``weight_scale_inv`` block scale; they are declared here in ``dtype`` and the FP8 layout wired in
    Stage 3.
    """
    h, hyper = cfg.hidden, cfg.hc * cfg.hidden
    out: list[WeightDecl] = [
        WeightDecl("model.language_model.embed_tokens.weight", (cfg.vocab, h), dtype),
        WeightDecl("lm_head.weight", (cfg.vocab, h), dtype),
        WeightDecl("model.language_model.hyper_connection_mixer.hc_norm.weight", (hyper,), dtype),
        WeightDecl("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", (cfg.hc_rank, hyper), dtype),
        WeightDecl("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", (hyper, cfg.hc_rank), dtype),
    ]

    def w(name: str, *shape: int, fmt: str = dtype) -> WeightDecl:
        return WeightDecl(name, shape, fmt)

    def hc_block(p: str) -> list[WeightDecl]:
        return [w(p + "hc_norm.weight", hyper), w(p + "input_mix_weight_down.weight", cfg.hc_rank, hyper),
                w(p + "input_mix_weight_up.weight", hyper, cfg.hc_rank), w(p + "block_inject_weight.weight", cfg.hc, hyper)]

    for i, kind in enumerate(cfg.layers):
        p = f"model.language_model.layers.{i}."
        out += hc_block(p + "attn_hyper_connection.")
        out += hc_block(p + "mlp_hyper_connection.")
        if kind == "linear_attention":
            out += [w(p + "linear_attn.in_proj_qkv.weight", 2 * cfg.gdn_k_heads * cfg.gdn_k_dim + cfg.gdn_v_heads * cfg.gdn_v_dim, h),
                    w(p + "linear_attn.in_proj_z.weight", cfg.gdn_v_heads * cfg.gdn_v_dim, h),
                    w(p + "linear_attn.in_proj_a.weight", cfg.gdn_v_heads, h),
                    w(p + "linear_attn.in_proj_b.weight", cfg.gdn_v_heads, h),
                    w(p + "linear_attn.conv1d.weight", cfg.conv_channels, 1, cfg.gdn_conv),
                    w(p + "linear_attn.dt_bias", cfg.gdn_v_heads),
                    w(p + "linear_attn.A_log", cfg.gdn_v_heads),
                    w(p + "linear_attn.norm.weight", cfg.gdn_v_dim),
                    w(p + "linear_attn.out_proj.weight", h, cfg.gdn_v_heads * cfg.gdn_v_dim)]
        else:
            # QSA q_proj carries the output gate (2x), like the qwen38 attention path.
            out += [w(p + "self_attn.q_proj.weight", 2 * cfg.heads * cfg.head_dim, h),
                    w(p + "self_attn.k_proj.weight", cfg.kv_heads * cfg.head_dim, h),
                    w(p + "self_attn.v_proj.weight", cfg.kv_heads * cfg.head_dim, h),
                    w(p + "self_attn.o_proj.weight", h, cfg.heads * cfg.head_dim),
                    w(p + "self_attn.q_norm.weight", cfg.head_dim),
                    w(p + "self_attn.k_norm.weight", cfg.head_dim),
                    # index_qk_proj = [q (index_heads) | k (index_kv_heads, fixed at 1 by the config)],
                    # both at index_dim.
                    w(p + "self_attn.indexer.index_qk_proj.weight", (cfg.index_heads + 1) * cfg.index_dim, h),
                    w(p + "self_attn.indexer.q_layernorm.weight", cfg.index_dim),
                    w(p + "self_attn.indexer.k_layernorm.weight", cfg.index_dim)]
        out += [w(p + "mlp.gate.weight", cfg.experts, h),
                w(p + "mlp.shared_expert_gate.weight", 1, h),
                w(p + "mlp.shared_expert.gate_proj.weight", cfg.shared_intermediate, h),
                w(p + "mlp.shared_expert.up_proj.weight", cfg.shared_intermediate, h),
                w(p + "mlp.shared_expert.down_proj.weight", h, cfg.shared_intermediate)]
        for j in range(cfg.experts):
            out += [w(f"{p}mlp.experts.{j}.gate_proj.weight", cfg.intermediate, h),
                    w(f"{p}mlp.experts.{j}.up_proj.weight", cfg.intermediate, h),
                    w(f"{p}mlp.experts.{j}.down_proj.weight", h, cfg.intermediate)]
        if i in cfg.ple_layers:
            out += [w(p + "ple.key_proj.weight", hyper, h),
                    w(p + "ple.value_proj.weight", h, h),
                    w(p + "ple.norm_key.weight", hyper),
                    w(p + "ple.norm_query.weight", hyper),
                    w(p + "ple.norm_conv.weight", hyper),
                    w(p + "ple.conv1d.weight", hyper, 1, cfg.ple_conv),
                    w(p + "ple.ple_embedding.layer_multipliers", cfg.ngram),
                    w(p + "ple.ple_embedding.ngram_heads_offsets", (cfg.ngram - 1) * cfg.ngram_heads, fmt="i64"),
                    w(p + "ple.ple_embedding.ngram_heads_vocab_sizes", (cfg.ngram - 1) * cfg.ngram_heads, fmt="i64")]
            for s in range(128):
                # FP8 (e4m3) shard, stored as one byte per element; the platform has no fp8 dtype,
                # so it is declared u8 and the FP8 decode path is wired in Stage 3.
                out.append(w(f"{p}ple.ple_embedding.ngram_embedding.shard_{s}.weight", 1250028, 128, fmt="u8"))
            out.append(w(p + "ple.ple_embedding.ngram_embedding.weight_scale", 1, fmt="f32"))
    return out


NG_EMBED = "ple.ple_embedding.ngram_embedding.shard_"


def _is_offloaded(name: str) -> bool:
    """The PLE n-gram shard tables: offloaded to host memory (see ``start``)."""
    return NG_EMBED in name


def _offload_ngram(d: WeightDecl) -> torch.Tensor | None:
    """Host storage for one declared weight, or ``None`` to keep it on the device (the default).

    The n-gram tables are the only ones large enough to need this at the sizes this serves; their
    rows are gathered per request, so host memory is enough and the device stays for the dense
    weights and the state pools.
    """
    if not _is_offloaded(d.name):
        return None
    return torch.empty(d.shape, dtype=_TORCH_DTYPES[d.format], device="cpu")


_TORCH_DTYPES: Mapping[str, torch.dtype] = MappingProxyType(
    {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32, "i64": torch.int64,
     "i32": torch.int32, "u8": torch.uint8, "i8": torch.int8})


def hf_config(path: str, inline: dict[str, Any]) -> dict[str, Any]:
    if path:
        with open(os.path.join(path, "config.json")) as f:
            return json.load(f)
    if not inline:
        raise ValueError("models.qwen4 needs model.path or model.hf_config")
    return inline


class Qwen4ForCausalLM:
    """``model@1`` for the Qwen4 text tower."""

    def __init__(self, cfg: Qwen4Config, dtype: str, page_size: int, services: Mapping[str, Any],
                 state_dtypes: Mapping[str, str] | None = None, *, draft_tokens: int = 0, lanes: int = 0) -> None:
        self.cfg = cfg
        self._dtype = dtype
        s = services
        self.weights = s["state.weights@1"]
        self.holder = s["state.holder@1"]
        self.embedding = s["layers.embedding@1"]
        self.norm = s["layers.norm@1"]
        self.rope, self.act, self.linear = s["layers.rope@1"], s["layers.activation@1"], s["layers.linear@1"]
        self.gdn = s["layers.gdn@1"]
        self.qwen4 = s["layers.qwen4@1"]
        decls = states(cfg, dtype, page_size, **(state_dtypes or {}))
        # Only the kinds this configuration actually declares: the executor reports one capacity per
        # store, and the ledger's pools come from the same declarations, so they must match (a
        # one-GDN-layer cut has no kv.paged, for instance).
        kinds = {d.kind for d in decls}
        self._stores = {k: s[f"state.{k}@1"] for k in ("kv.paged", "gdn.slots") if k in kinds}
        weights = params(cfg, dtype)
        self.draft_tokens, self.lanes = draft_tokens, lanes
        # One backend per layer: GDN layers run layers.gdn@1; the QSA full-attention layers run
        # layers.qwen4@1, which writes K/V, keeps the indexer's raw keys and attends the selected
        # blocks. Qwen4's HC/MoE arithmetic is also layers.qwen4@1, called from the forward.
        self._assembly = Assembly(["layers.gdn@1" if k == "linear_attention" else "layers.qwen4@1"
                                   for k in cfg.layers], decls, weights)
        self._views: list[Any] = []
        self._cached: tuple[int, list[Mapping[str, torch.Tensor]]] = (-1, [])

    @property
    def assembly(self) -> Assembly:
        return self._assembly

    @property
    def backends(self) -> Mapping[str, Any]:
        """The layer backends ``assembly.layers`` names (``core.plan`` prepares them per step)."""
        return {"layers.gdn@1": self.gdn, "layers.qwen4@1": self.qwen4}

    @property
    def stores(self) -> Mapping[str, Any]:
        """The stores of ``assembly.states`` by kind (the executor clears and sizes them)."""
        return self._stores

    @property
    def hidden_size(self) -> int:
        return self.cfg.hidden

    @property
    def dtype(self) -> str:
        return self._dtype

    def start(self) -> None:
        a = self._assembly
        # The PLE n-gram tables are 128 shards of 1250028 x 128 (19 GiB at fp8) and only their
        # request's rows are read, so they are offloaded to host memory: the store allocates them on
        # the CPU and they are left out of the device weight budget (the rest of the weights, and
        # the state pools, still fit the card). vLLM stages the same rows from host RAM
        # (qwen4_exp/nvidia/host_staged_embedding.py).
        self.weights.declare(a.weights, allocate=_offload_ngram)
        device_bytes = sum(t.numel() * t.element_size() for name, t in self.weights.bind("").buffers().items()
                           if not _is_offloaded(name))
        self.holder.size(a.states, device_bytes)
        # Hand each store the declarations of its kind, so it sizes its pools and reports capacity
        # (qwen38 does the same for kv.paged and gdn.slots).
        for kind, store in self._stores.items():
            store.declare([d for d in a.states if d.kind == kind])
        self.weights.load()
        self._views = [self.weights.bind(f"model.language_model.layers.{i}.") for i in range(len(self.cfg.layers))]
        self._views.append(self.weights.bind(""))
    def _layer_weights(self) -> list[Mapping[str, torch.Tensor]]:
        generation = self.weights.bind("").generation
        if self._cached[0] != generation:
            self._cached = (generation, [v.buffers() for v in self._views])
        return self._cached[1]

    # -------------------------------------------------------------- weights

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]],
                     params_dict: Mapping[str, torch.Tensor]) -> set[str]:
        """Fill the declared parameters from the checkpoint.

        The text tower's checkpoint names match the declarations (``model.language_model.*``), so a
        plain copy covers the bf16 tensors (``modules_to_not_convert``: layer 0/1 projections, the
        shared expert, the attention projections, the HC and PLE tensors). The routed experts are
        FP8 (``float8_e4m3fn``) with a block-128 ``weight_scale_inv``: they are dequantized to the
        declared dtype here. FP8 activations and a native FP8 GEMM are later stages; this makes the
        *weights* correct so a real checkpoint can run (RFC Stage 3).
        """
        loaded: set[str] = set()
        scales: dict[str, torch.Tensor] = {}
        pending: list[tuple[str, torch.Tensor]] = []          # FP8 weights, paired with scales after
        for name, loaded_weight in weights:
            if "visual" in name or "rotary_emb.inv_freq" in name:
                continue
            if name.endswith("weight_scale_inv"):
                scales[name[: -len("_scale_inv")]] = loaded_weight
                continue
            if name not in params_dict:
                continue
            if loaded_weight.dtype == torch.float8_e4m3fn:
                pending.append((name, loaded_weight))          # its scale may come later in the file
                continue
            _fill(params_dict[name], loaded_weight)
            loaded.add(name)
        for name, weight in pending:
            # The PLE n-gram shards share one per-tensor ``ngram_embedding.weight_scale`` and are
            # declared u8 (their FP8 bytes are read by the PLE path later); copy them raw.
            if _is_offloaded(name):
                _fill(params_dict[name], weight.view(torch.uint8))
            else:
                _fill(params_dict[name], _dequant_block_fp8(weight, scales[name]))
            loaded.add(name)
        return loaded

    # -------------------------------------------------------------- forward

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor) -> torch.Tensor:
        return self._logits(self._hidden(input_ids, positions)[last_index])

    def forward_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self._hidden(input_ids, positions)
        return self._logits(hidden[last_index]), hidden

    def _logits(self, pruned: torch.Tensor) -> torch.Tensor:
        top = self._layer_weights()[-1]
        return self.embedding.logits(pruned, top["lm_head.weight"])

    def _hidden(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """The decoder over the step's tokens: HC multi-stream through every layer, the final mixer
        at the end.

        The HyperConnection stream is ``hc_count`` copies of the hidden state (final dim
        ``hc_count * hidden``). Each layer's attention and MLP run through their GatedResidual: mix
        the streams into one block input, run the block, combine the output back into each stream at
        a learned injection weight. The final mixer consumes the last combine into a single stream.
        """
        cfg, eps = self.cfg, 1e-6
        weights = self._layer_weights()
        top = weights[-1]
        hidden = self.embedding.embed(input_ids, top["model.language_model.embed_tokens.weight"])
        hidden = torch.cat([hidden] * cfg.hc, dim=-1)
        for i, kind in enumerate(cfg.layers):
            hidden = self._layer(i, kind, hidden, positions, weights[i])
        return self.qwen4.hc_combine_mix(hidden, _sub(top, "model.language_model.hyper_connection_mixer."),
                                         cfg.hc, cfg.hidden, eps)

    def _layer(self, i: int, kind: str, hidden: torch.Tensor, positions: torch.Tensor,
               w: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """One decoder layer: attn HC mix -> attn block (layers.attn / layers.gdn) -> attn HC combine
        -> mlp HC mix -> MoE block -> mlp HC combine. The residual stream stays ``hc_count *
        hidden`` wide; ``hc_mix`` reduces it for each block and ``hc_combine`` injects back."""
        cfg = self.cfg
        aw = _sub(w, "attn_hyper_connection.")
        block_input, attn_res = self.qwen4.hc_mix(hidden, aw, cfg.hc, cfg.hidden, 1e-6)
        if kind == "linear_attention":
            attn_out = self._linear_attention(i, block_input, w)
        else:
            attn_out = self._self_attention(i, positions, block_input, w)
        combined = self.qwen4.hc_combine(attn_out, attn_res, aw, cfg.hc, cfg.hidden)
        mw = _sub(w, "mlp_hyper_connection.")
        block_input2, mlp_res = self.qwen4.hc_mix(combined, mw, cfg.hc, cfg.hidden, 1e-6)
        mlp_out = self.qwen4.moe(block_input2, w, _moe_dims(cfg))
        return self.qwen4.hc_combine(mlp_out, mlp_res, mw, cfg.hc, cfg.hidden)

    def _self_attention(self, layer_id: int, positions: torch.Tensor, hidden_states: torch.Tensor,
                        w: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """``Qwen4ExpQSAAttention.forward``: QKV projection, QK norm + partial RoPE (with output
        gate), the indexer's query/raw-key projection, then the QSA backend (``layers.qwen4@1``),
        which writes K/V, keeps the raw keys, selects compressed blocks and attends them.

        The output gate multiplies the attention output before the projection (as the qwen38 path).
        """
        cfg = self.cfg
        head_dim, num_heads, kv_heads = cfg.head_dim, cfg.heads, cfg.kv_heads
        q_gate = torch.nn.functional.linear(hidden_states, w["self_attn.q_proj.weight"])
        k = torch.nn.functional.linear(hidden_states, w["self_attn.k_proj.weight"])
        v = torch.nn.functional.linear(hidden_states, w["self_attn.v_proj.weight"])
        q, k, gate = self.rope.qk_norm_rope_gate(
            positions, q_gate, k, w["self_attn.q_norm.weight"], w["self_attn.k_norm.weight"], 1e-6,
            num_heads, kv_heads, head_dim, _rotary_dim(cfg), cfg.max_pos, cfg.rope_theta, True)
        # The indexer's query and raw key: q_layernorm over the query heads, k_layernorm over the
        # single key head; both from one fused index_qk_proj (as the checkpoint stores it).
        qk = torch.nn.functional.linear(hidden_states, w["self_attn.indexer.index_qk_proj.weight"])
        q_idx_raw = qk[..., : cfg.index_heads * cfg.index_dim].view(-1, cfg.index_heads, cfg.index_dim)
        k_idx_raw = qk[..., cfg.index_heads * cfg.index_dim:].view(-1, 1, cfg.index_dim)
        q_idx = _rms(q_idx_raw, w["self_attn.indexer.q_layernorm.weight"]).reshape(hidden_states.shape[0], -1)
        k_idx = _rms(k_idx_raw, w["self_attn.indexer.k_layernorm.weight"]).reshape(hidden_states.shape[0], -1)
        attn_out = self.qwen4.forward(layer_id, q.reshape(hidden_states.shape[0], -1), k, v, q_idx, k_idx,
                                      num_heads, kv_heads, head_dim, head_dim ** -0.5)
        if gate is not None:
            attn_out = self.act.sigmoid_mul(attn_out, gate)
        return torch.nn.functional.linear(attn_out, w["self_attn.o_proj.weight"])

    def _linear_attention(self, layer_id: int, hidden_states: torch.Tensor,
                          w: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """``QwenGatedDeltaNetAttention.forward`` layered on ``layers.gdn@1``: Qwen4 stores the GDN
        projections separately, so they are fused into ``[q|k|v|z]`` and ``[b|a]`` and handed to the
        shared GDN backend (its conv + recurrent kernels come from the catalog)."""
        cfg = self.cfg
        qkv = torch.nn.functional.linear(hidden_states, w["linear_attn.in_proj_qkv.weight"])
        z = torch.nn.functional.linear(hidden_states, w["linear_attn.in_proj_z.weight"])
        b = torch.nn.functional.linear(hidden_states, w["linear_attn.in_proj_b.weight"])
        a = torch.nn.functional.linear(hidden_states, w["linear_attn.in_proj_a.weight"])
        conv_w = w["linear_attn.conv1d.weight"]
        conv_w = conv_w.view(conv_w.size(0), conv_w.size(2))
        core, z = self.gdn.forward(layer_id, torch.cat([qkv, z], dim=-1), torch.cat([b, a], dim=-1), conv_w,
                                   None, "silu", w["linear_attn.A_log"], w["linear_attn.dt_bias"],
                                   cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_k_dim, cfg.gdn_v_dim)
        # Gated RMSNorm (qwen38's coda): flatten (HV, V), gate by silu(z), restore, then flatten to
        # [tokens, HV * V] for the output projection.
        z_shape = z.shape
        core = core.reshape(-1, core.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core = self.norm.rms_gated(core, w["linear_attn.norm.weight"], z, 1e-6)
        core = core.reshape(*z_shape[:-2], z_shape[-2] * z_shape[-1])
        return torch.nn.functional.linear(core, w["linear_attn.out_proj.weight"])


def _sub(w: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in w.items()}


def _qsa_dims(cfg: Qwen4Config) -> dict[str, int]:
    return {"heads": cfg.heads, "kv_heads": cfg.kv_heads, "head_dim": cfg.head_dim, "index_heads": cfg.index_heads,
            "index_dim": cfg.index_dim, "ratio": cfg.ratio, "budget": cfg.budget}


def _rotary_dim(cfg: Qwen4Config) -> int:
    return int(cfg.head_dim * cfg.partial_rotary_factor)


def _moe_dims(cfg: Qwen4Config) -> dict[str, int]:
    return {"experts": cfg.experts, "topk": cfg.topk}


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Gemma RMSNorm over the last dim (the indexer's q/k layernorm)."""
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + weight.float())).to(dt)


def _fill(param: torch.Tensor, weight: torch.Tensor) -> None:
    """Copy a checkpoint tensor into a declared parameter (a scalar fills directly)."""
    if param.numel() == 1 and weight.numel() == 1:
        param.fill_(weight.item())
    elif tuple(param.shape) == tuple(weight.shape):
        param.copy_(weight.to(param.dtype))


def _dequant_block_fp8(w: torch.Tensor, scale: torch.Tensor, block: int = 128) -> torch.Tensor:
    """A block-128 FP8 (e4m3) weight times its ``weight_scale_inv`` -> a bf16-dtype float tensor.

    The scale has one entry per ``block x block`` tile (``ceil(m/block) x ceil(n/block)``); it is
    expanded to the weight's shape and multiplied in, as ``qwen4.fp8_weight_linear``'s reference
    does. A native FP8 GEMM replaces this later; here it makes the weights correct for a real run.
    """
    m, n = w.shape[-2], w.shape[-1]
    s = scale.float().repeat_interleave(block, -2).repeat_interleave(block, -1)[..., :m, :n]
    return (w.float() * s)


class Unit:
    SERVICES = ("state.weights@1", "state.holder@1", "state.kv.paged@1", "state.gdn.slots@1",
                "layers.embedding@1", "layers.norm@1", "layers.rope@1", "layers.activation@1", "layers.linear@1",
                "layers.gdn@1", "layers.qwen4@1")

    def __init__(self, ctx: Any, config: Any) -> None:
        cfg = Qwen4Config.from_hf(hf_config(config["model.path"], dict(config["model.hf_config"])))
        services = {name: ctx.use(name) for name in self.SERVICES}
        dtype = config["model.dtype"]
        state_dtypes = {"kv_dtype": state_dtype("state.kv.dtype", config["state.kv.dtype"], dtype)}
        draft_tokens = config["spec.num_draft_tokens"] if config["spec.algorithm"] else 0
        self.model = Qwen4ForCausalLM(cfg, dtype, config["state.kv.page_size"], services, state_dtypes,
                                      draft_tokens=draft_tokens,
                                      lanes=config["batch.max_rows"] if draft_tokens else 0)
        ctx.register("state.weights@1", self.model.load_weights, label="load_weights")
        self.model.start()
        ctx.provide("model@1", self.model)

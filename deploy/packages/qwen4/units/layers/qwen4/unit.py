# Copyright 2023-2026 SGLang Team, and contributors to vLLM.
# SPDX-License-Identifier: Apache-2.0
"""``layers.qwen4``: Qwen4's own layer arithmetic and the QSA attention backend
(``layers.qwen4@1``).

Ported from the vLLM Qwen4 implementation (``vllm/models/qwen4_exp/``, image
``vllm/vllm-openai:qwen4``, vLLM ``0.1.dev26393+gf247de72b``; Apache-2.0). ``layers.qwen4@1`` is
one object doing two jobs:

- it is the ``Backend`` (``core.plan`` prepares it, records graphs over it) for the QSA layers of
  ``assembly.layers``: it writes K/V to the paged cache, keeps the indexer's raw keys, pools them
  into compressed blocks, scores the blocks and attends only the selected ones (``nvidia/qsa.py``,
  ``nvidia/qsa_indexer.py``);
- it carries Qwen4's HyperConnection and MoE arithmetic as methods the model calls
  (``common/hyperconnection.py``, ``nvidia/model.py``).

The GDN layers of ``assembly.layers`` name the shared ``layers.gdn@1`` instead; the model drives
both. Geometry comes from this unit's own ``[config]`` keys (set by the recipe), not from the
model config, so the manifest stays clean.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from core.contracts.plan import PersistentBatch, PlanKey
from core.contracts.records import BatchPlan
from core.contracts.state import StateDecl
from layers.qwen4.qsa import blocks_to_positions, select_blocks, sparse_attend
from layers.solutions import PHASES, Kernels

KIND = "kv.paged"


@dataclass(frozen=True)
class QSABinding:
    """The fixed buffers a QSA step reads, by address (``core.plan`` graphs over them)."""

    generation: int
    tensors: Mapping[str, torch.Tensor]

    def buffers(self) -> Mapping[str, torch.Tensor]:
        return self.tensors


@dataclass
class QSAMetadata:
    """The step's QSA metadata, built by ``prepare`` (mirrors ``TorchNativeAttnBackend``'s)."""

    decode: bool
    req_to_token: torch.Tensor
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    extend_prefix_lens: torch.Tensor
    extend_seq_lens: torch.Tensor
    out_cache_loc: torch.Tensor


class Qwen4Layer:
    """``layers.qwen4@1``: the QSA backend plus the HyperConnection and MoE arithmetic."""

    def __init__(self, kernels: Kernels, kv: Any, dtype: str, ratio: int, block_topk: int,
                 index_heads: int, index_dim: int) -> None:
        self.kernels = kernels
        self.kv = kv
        self.dtype = dtype
        self.ratio = ratio
        self.block_topk = block_topk
        self.index_heads = index_heads
        self.index_dim = index_dim
        self.forward_metadata: QSAMetadata | None = None
        self._raw_keys: torch.Tensor | None = None
        self.generation = 0

    # ------------------------------------------------------------ Backend

    @property
    def binding(self) -> QSABinding:
        tensors = {"raw_keys": self._raw_keys} if self._raw_keys is not None else {}
        return QSABinding(self.generation, tensors)

    def release_graphs(self) -> None:
        return

    def resolve(self, states: Sequence[StateDecl]) -> Mapping[str, Mapping[str, str]]:
        shape_k, dtype_k = next(d.tensors["k"] for d in states if d.kind == KIND)
        shape = {"head_dim": shape_k[-1], "fp32": int("f32" in (self.dtype, dtype_k)),
                 "kv_as_q": int(dtype_k == self.dtype)}
        calls = {phase: {"kv.store@1": {}, "attn.extend@1" if phase == "prefill" else "attn.decode@1": shape}
                 for phase in PHASES}
        return self.kernels.resolve(calls, shared=frozenset({"kv.store@1"}))

    def prepare(self, batch: PersistentBatch, plan: BatchPlan, key: PlanKey) -> None:
        req_to_token = batch.binding.buffers()["req_to_token"]
        device = req_to_token.device
        rows = torch.tensor(list(plan.rows.values()), dtype=torch.int64)
        prefix = torch.tensor(list(plan.positions.values()), dtype=torch.int64)
        extend = torch.tensor(list(plan.num_tokens.values()), dtype=torch.int64)
        req_pool_indices = rows + 1
        out_cache_loc = torch.cat([req_to_token[int(r), int(p):int(p + n)]
                                   for r, p, n in zip(req_pool_indices, prefix, extend, strict=True)])
        decode = plan.phase == "decode" and not plan.draft_tokens
        self.forward_metadata = QSAMetadata(
            decode, req_to_token, on_device(req_pool_indices, device), on_device(prefix + extend, device),
            on_device(prefix, device), on_device(extend, device), out_cache_loc.to(torch.int64))
        if self._raw_keys is None or self._raw_keys.shape[0] < int(req_to_token.max().item()) + 2:
            slots = int(req_to_token.max().item()) + 2 if req_to_token.numel() else 1
            self._raw_keys = torch.zeros(max(slots, 1), self.index_dim, dtype=torch.float32, device=device)
            self.generation += 1

    def forward(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_idx: torch.Tensor,
                k_idx: torch.Tensor, num_heads: int, num_kv_heads: int, head_dim: int,
                scaling: float) -> torch.Tensor:
        """QSA attention for one layer.

        ``q``/``k``/``v`` ``[tokens, heads * head_dim]`` (main attention); ``q_idx`` ``[tokens,
        index_heads * index_dim]`` and ``k_idx`` ``[tokens, index_dim]`` the indexer's query and raw
        key. Writes K/V and the raw key at the step's token slots, then attends the selected blocks.
        """
        m = self.forward_metadata
        if m is None or self._raw_keys is None:
            raise RuntimeError("layers.qwen4 QSA ran before prepare")
        cache = self.kv.bind(layer).buffers()
        k_cache, v_cache = cache["k"], cache["v"]
        phase = "decode" if m.decode else "prefill"
        self.kernels(phase, "kv.store@1")(k_cache, v_cache, m.out_cache_loc,
                                          k.view(-1, num_kv_heads, head_dim), v.view(-1, num_kv_heads, head_dim))
        self._raw_keys[m.out_cache_loc.long()] = k_idx.float().reshape(-1, self.index_dim)
        return self._attend(q, q_idx, k_cache, v_cache, num_heads, num_kv_heads, head_dim, scaling)

    def _attend(self, q: torch.Tensor, q_idx: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                num_heads: int, num_kv_heads: int, head_dim: int, scaling: float) -> torch.Tensor:
        """Per row: pool the row's raw keys into compressed blocks, select the top visible ones,
        attend those blocks plus the open group's causal tail. At context <= budget every visible
        block is selected, so the result equals the layer's full causal attention over the QSA path."""
        m = self.forward_metadata
        assert m is not None and self._raw_keys is not None
        tokens = q.shape[0]
        out = torch.zeros(tokens, num_heads * head_dim, dtype=q.dtype, device=q.device)
        qh = q.view(tokens, num_heads, head_dim).float()
        qi = q_idx.view(tokens, self.index_heads, self.index_dim).float()
        start = 0
        for r in range(m.seq_lens.shape[0]):
            n, prefix, seq = int(m.extend_seq_lens[r]), int(m.extend_prefix_lens[r]), int(m.seq_lens[r])
            pool_idx = int(m.req_pool_indices[r])
            row_slots = m.req_to_token[pool_idx, :seq].long()
            keys_i = self._raw_keys[row_slots]                          # [seq, index_dim]
            complete = (seq // self.ratio) * self.ratio
            blocks = (keys_i[:complete].view(-1, self.ratio, self.index_dim).mean(1)
                      if complete else keys_i.new_zeros(0, self.index_dim))
            row = slice(start, start + n)
            positions = torch.arange(prefix, seq, device=q.device).float()
            sel = select_blocks(qi[row], blocks, positions, self.ratio, self.block_topk, self.index_dim)
            sel_pos = blocks_to_positions(sel, positions, self.ratio, seq)
            kk = k_cache[row_slots].float().view(seq, num_kv_heads, head_dim)
            vv = v_cache[row_slots].float().view(seq, num_kv_heads, head_dim)
            out[row] = sparse_attend(qh[row], kk, vv, sel_pos, positions, num_kv_heads, scaling).reshape(n, -1).to(q.dtype)
            start += n
        return out

    # ------------------------------------------------- HyperConnection / MoE

    def hc_mix(self, hyper_input: torch.Tensor, w: Mapping[str, torch.Tensor], hc_count: int, hidden: int,
               eps: float) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """``GatedResidual.mix``: per-stream GemmaRMSNorm, low-rank silu->sigmoid gate, gated mean."""
        normed = _grouped_gemma_rms(hyper_input, w["hc_norm.weight"], eps, hc_count, hidden)
        gate = torch.nn.functional.silu(
            torch.nn.functional.linear(normed, w["input_mix_weight_down.weight"]) / hc_count)
        gate = torch.sigmoid(
            torch.nn.functional.linear(gate, w["input_mix_weight_up.weight"])
        ).unflatten(-1, (hc_count, hidden))
        mixed = (gate * normed.unflatten(-1, (hc_count, hidden))).mean(dim=-2)
        return mixed.to(hyper_input.dtype), (hyper_input, normed)

    def hc_combine(self, block_output: torch.Tensor, residuals: tuple[torch.Tensor, torch.Tensor],
                   w: Mapping[str, torch.Tensor], hc_count: int, hidden: int) -> torch.Tensor:
        """``GatedResidual.combine``: inject the block output into each stream at a learned weight."""
        hyper_input, normed = residuals
        residual = hyper_input.unflatten(-1, (hc_count, hidden))
        injection = 2.0 * torch.sigmoid(
            torch.nn.functional.linear(normed, w["block_inject_weight.weight"]) / hc_count)
        output = residual + block_output.unsqueeze(-2) * injection.unsqueeze(-1)
        return output.flatten(-2).to(hyper_input.dtype)

    def hc_combine_mix(self, hidden_states: torch.Tensor, w: Mapping[str, torch.Tensor], hc_count: int,
                       hidden: int, eps: float) -> torch.Tensor:
        """The final mixer (``hyper_connection_mixer``): collapse the last multi-stream to one stream."""
        block_input, _ = self.hc_mix(hidden_states, w, hc_count, hidden, eps)
        return block_input

    def moe(self, hidden_states: torch.Tensor, w: Mapping[str, torch.Tensor], dims: Mapping[str, int]) -> torch.Tensor:
        """``Qwen4ExpSparseMoeBlock.forward``: router -> top-k -> routed experts + shared expert."""
        topk = dims["topk"]
        logits = torch.nn.functional.linear(hidden_states, w["mlp.gate.weight"])
        topk_ids = torch.topk(logits, topk, dim=-1).indices
        gates = torch.softmax(logits.gather(-1, topk_ids), dim=-1)
        out = _routed_experts(hidden_states, topk_ids, gates, w, dims["experts"])
        shared = _shared_expert(hidden_states, w)
        shared_gate = torch.sigmoid(torch.nn.functional.linear(hidden_states, w["mlp.shared_expert_gate.weight"]))
        return out + shared_gate * shared


def on_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        return values.to(device)
    return values.pin_memory().to(device, non_blocking=True)


# ---------------------------------------------------------------------------
# torch helpers (the ``qwen4.qsa_*@1`` definitions a kernel package replaces later)
# ---------------------------------------------------------------------------


def _grouped_gemma_rms(hyper_input: torch.Tensor, weight: torch.Tensor, eps: float,
                       hc_count: int, hidden: int) -> torch.Tensor:
    """``GroupedGemmaRMSNorm`` with per-branch groups over the ``hc_count * hidden`` layout."""
    dt = hyper_input.dtype
    xf = hyper_input.float()
    grouped = xf.unflatten(-1, (hc_count, hidden))
    var = grouped.square().mean(dim=-1, keepdim=True)
    normed = (grouped * torch.rsqrt(var + eps)).flatten(-2)
    return (normed * (1.0 + weight.float())).to(dt)


def _shared_expert(x: torch.Tensor, w: Mapping[str, torch.Tensor]) -> torch.Tensor:
    g = torch.nn.functional.linear(x, w["mlp.shared_expert.gate_proj.weight"])
    u = torch.nn.functional.linear(x, w["mlp.shared_expert.up_proj.weight"])
    return torch.nn.functional.linear(torch.nn.functional.silu(g) * u, w["mlp.shared_expert.down_proj.weight"])


def _routed_experts(x: torch.Tensor, topk_ids: torch.Tensor, gates: torch.Tensor,
                    w: Mapping[str, torch.Tensor], experts: int) -> torch.Tensor:
    """Gather the selected experts' weights and run them; the Stage-1 correctness path."""
    out = torch.zeros_like(x)
    for j in range(experts):
        sel = topk_ids == j
        if not bool(sel.any()):
            continue
        rows = sel.any(dim=-1)
        gate = torch.nn.functional.linear(x[rows], w[f"mlp.experts.{j}.gate_proj.weight"])
        up = torch.nn.functional.linear(x[rows], w[f"mlp.experts.{j}.up_proj.weight"])
        y = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, w[f"mlp.experts.{j}.down_proj.weight"])
        weight = torch.where(sel[rows], gates[rows], torch.zeros_like(gates[rows])).sum(dim=-1, keepdim=True)
        out[rows] += weight.to(y.dtype) * y
    return out


class Unit:
    SERVICES = ("kernels.catalog@1", "state.kv.paged@1")

    def __init__(self, ctx: Any, config: Any) -> None:
        kernels = Kernels(ctx.use("kernels.catalog@1"), config, prefix="qwen4")
        ctx.provide("layers.qwen4@1", Qwen4Layer(
            kernels, ctx.use("state.kv.paged@1"), config["model.dtype"],
            config["qwen4.ratio"], config["qwen4.block_topk"], config["qwen4.index_heads"],
            config["qwen4.index_dim"]))

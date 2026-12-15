"""Map RSInfer's buffers to the libstrix HIP operator ABI.

Uses the public strix operators from libstrix v0.3.4 (b74f33b5e105ebe9).
No server integration code from the upstream adapter is used here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from . import dense, gdn_conv, gdn_recurrent, gdn_track, gdn_verify


def align_routes(picked: torch.Tensor, block: int, experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group flattened route IDs by expert into a fixed, block-aligned buffer."""
    ids = picked.flatten().long()
    total = ids.numel()
    order = torch.argsort(ids, stable=True)
    counts = ids.new_zeros((experts,)).scatter_add_(0, ids, torch.ones_like(ids))
    blocks = (counts + block - 1) // block
    block_ends = blocks.cumsum(0)
    starts = counts.cumsum(0) - counts
    sorted_experts = ids[order]
    rank = torch.arange(total, device=ids.device) - starts[sorted_experts]
    destinations = ((block_ends - blocks)[sorted_experts] * block + rank)
    capacity = min(total, (total + experts * (block - 1) + block - 1) // block)
    sorted_ids = torch.full((capacity * block,), total, device=ids.device, dtype=torch.int32)
    sorted_ids.scatter_(0, destinations, order.int())
    expert_ids = torch.searchsorted(block_ends, torch.arange(capacity, device=ids.device), right=True).int()
    return sorted_ids, expert_ids, (block_ends[-1:] * block).int()


class StrixMoe:
    def __init__(self, abi: Any) -> None:
        self.decode = abi.MOE_FP8_ROUTE_DECODE
        self.gemm = abi.MOE_FP8_ROUTE_GEMM

    def forward(self, x: torch.Tensor, picked: torch.Tensor, factors: torch.Tensor, gate_up: torch.Tensor,
                gate_up_scale: torch.Tensor, down: torch.Tensor, down_scale: torch.Tensor,
                block: int = 128) -> torch.Tensor:
        if not x.shape[0]:
            return torch.empty_like(x)
        first = gate_up.view(torch.float8_e4m3fn)
        second = down.view(torch.float8_e4m3fn)
        picked = picked.int().contiguous()
        factors = factors.float().contiguous()
        x = x.contiguous()
        route, bm, bn, why = torch.ops.strix.moe_fp8_plan(
            x, first, second, gate_up_scale, down_scale, picked, [block, block], "silu", True, True, True, "")
        if route == self.decode:
            sorted_ids = expert_ids = post = None
        elif route == self.gemm:
            sorted_ids, expert_ids, post = align_routes(picked, bm, first.shape[0])
        else:
            raise RuntimeError(f"libstrix rejected the Qwen4 FP8 expert layout: {why}")
        middle = x.new_empty((picked.numel(), second.shape[-1]))
        output = x.new_empty((picked.numel(), second.shape[1]))
        torch.ops.strix.moe_fp8_run(middle, output, x, first, second, gate_up_scale, down_scale, [block, block],
                                   factors, picked, sorted_ids, expert_ids, post, route, bm, bn, "silu", False, True, True)
        return output.reshape(x.shape[0], picked.shape[1], second.shape[1]).sum(1)


def paged_sparse_gqa(query: torch.Tensor, k: torch.Tensor, v: torch.Tensor, page_table: torch.Tensor,
                     lanes: torch.Tensor, selected: torch.Tensor, page: int,
                     prefill_rows: tuple[tuple[int, int], ...] = ()) -> torch.Tensor:
    output = torch.empty_like(query)
    if not query.shape[0]:
        return output
    row_indices, pages, requests = selected.int().contiguous(), page_table.int().contiguous(), lanes.int().contiguous()
    keys, values = k.unflatten(0, (-1, page)), v.unflatten(0, (-1, page))
    fp8 = k.dtype == torch.uint8
    if fp8:
        keys, values = keys.view(torch.float8_e4m3fn), values.view(torch.float8_e4m3fn)
    row_attention = torch.ops.strix.qsa_decode_fp8 if fp8 else torch.ops.strix.qsa_rows_attn_bf16
    min_rows = 512 if fp8 else 128
    pending = begin = 0
    for lane, (count, length) in enumerate(prefill_rows):
        end = begin + count
        if count >= min_rows and length <= 49152:
            if pending < begin:
                row_attention(output[pending:begin], query[pending:begin], keys, values, row_indices[pending:begin],
                              pages, requests[pending:begin])
            torch.ops.strix.qsa_union_attn_bf16(output[begin:end], query[begin:end], keys, values,
                                               row_indices[begin:end], pages[lane, :(length + page - 1) // page],
                                               length if fp8 else 0)
            pending = end
        begin = end
    if pending < query.shape[0]:
        row_attention(output[pending:], query[pending:], keys, values, row_indices[pending:], pages, requests[pending:])
    return output


def gdn_output_gate(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.ops.strix.gdn_gated_rmsnorm(x, z, weight, eps, "sigmoid")


def hc_norm(streams: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    flattened = streams.flatten(-2).contiguous()
    output = torch.empty_like(flattened)
    torch.ops.strix.grouped_gemma_rmsnorm_bf16(output, flattened, weight.flatten(), eps, streams.shape[-2])
    return output.reshape_as(streams)


def hc_mix(residual: torch.Tensor, normed: torch.Tensor, down: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    streams, hidden = residual.shape[-2:]
    flattened = normed.flatten(-2)
    low = dense.linear(flattened, down)
    activated = torch.empty_like(low)
    torch.ops.strix.hc_silu_bf16(activated, low, streams)
    result = low.new_empty((low.shape[0], hidden))
    if streams == 4 and activated.shape[1] % 32 == 0:
        torch.ops.strix.hc_up_gate_mix_bf16(result, flattened, activated, up)
    else:
        gate = dense.linear(activated, up)
        torch.ops.strix.hc_gate_mix_bf16(result, flattened, gate, streams)
    return result


def hc_inject(residual: torch.Tensor, normed: torch.Tensor, output: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    streams = residual.shape[-2]
    logits = dense.linear(normed.flatten(-2), weight)
    flattened = residual.flatten(-2).contiguous()
    result = torch.empty_like(flattened)
    torch.ops.strix.hc_combine_bf16(result, flattened, output.contiguous(), logits, streams)
    return result.reshape_as(residual)


def hc_inject_mix(residual: torch.Tensor, normed: torch.Tensor, output: torch.Tensor, inject: torch.Tensor,
                  norm_weight: torch.Tensor, down: torch.Tensor, up: torch.Tensor, eps: float,
                  w8: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, streams, hidden = residual.shape
    if not rows:
        return residual, output, normed
    logits = dense.linear(normed.flatten(-2), inject)
    flat = residual.flatten(-2).contiguous()
    combined, normalized = torch.empty_like(flat), torch.empty_like(flat)
    if w8 is not None and rows <= 8:
        down_codes, down_scale, up_codes, up_scale = w8
        low = down.shape[0]
        mixed = flat.new_empty((rows, hidden))
        down_values = flat.new_empty((rows, low))
        partials = flat.new_empty((streams, rows, low), dtype=torch.float32)
        torch.ops.strix.hc_dec_mix(combined, normalized, down_values, mixed, partials, flat, output.contiguous(),
                                  logits, norm_weight, down_codes, down_scale, up_codes, up_scale, eps)
        return combined.reshape_as(residual), mixed, normalized.reshape_as(residual)
    torch.ops.strix.hc_combine_norm_bf16(combined, normalized, flat, output.contiguous(), logits, norm_weight, eps, streams)
    combined, normalized = combined.reshape_as(residual), normalized.reshape_as(residual)
    return combined, hc_mix(combined, normalized, down, up), normalized


def gdn_decode_conv(qkvz: torch.Tensor, ba: torch.Tensor, conv_state: torch.Tensor, weight: torch.Tensor,
                    bias: torch.Tensor | None, slots: torch.Tensor, qkv_dim: int, v_dim: int,
                    heads: int, head_dim: int, activation: str | None
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return gdn_conv.fused_qkvzba_causal_conv1d_update_contiguous(
        qkvz, ba, conv_state, weight, bias, slots, qkv_dim=qkv_dim, v_dim=v_dim,
        num_v_heads=heads, head_v_dim=head_dim, activation=activation)


def gdn_prefill_conv(catalog: Any, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, activation: str | None,
                     state: torch.Tensor, seeded: torch.Tensor, slots: torch.Tensor, offsets: torch.Tensor,
                     seq_lens_cpu: Sequence[int] | None = None) -> torch.Tensor:
    rows = x.T
    if (rows.dtype != torch.bfloat16 or state.dtype != rows.dtype or weight.dtype != rows.dtype
            or rows.stride(1) != 1 or rows.stride(0) % 8 or weight.shape[-1] != 4
            or activation not in (None, "silu", "swish")):
        reference = catalog.resolve("reference.gdn.conv1d_fn@1")
        return reference(x, weight, bias, activation, state, seeded, slots, offsets, seq_lens_cpu)
    result = torch.empty_like(rows, memory_format=torch.contiguous_format)
    torch.ops.strix.gdn_causal_conv1d_w4_bf16(result, rows, weight, bias, state, offsets.int(), slots.int(),
                                            seeded.contiguous(), activation is not None)
    return result.T


def gdn_prefill(qkvz: torch.Tensor, ba: torch.Tensor, weight: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor,
                key_heads: int, value_heads: int, key_dim: int, value_dim: int, activation: str | None,
                state: Mapping[str, torch.Tensor], slots: torch.Tensor, batch: Any
                ) -> tuple[torch.Tensor, torch.Tensor] | None:
    conv, temporal = state["conv"], state["temporal"]
    if (qkvz.dtype != torch.bfloat16 or conv.dtype != qkvz.dtype or weight.shape[-1] != 4
            or key_dim != 128 or value_dim != 128 or activation not in (None, "silu", "swish")):
        return None
    tokens = qkvz.shape[0]
    qkv_dim = weight.shape[0]
    x = qkvz[:, :qkv_dim]
    z = qkvz[:, qkv_dim:].view(tokens, value_heads, value_dim)
    b, a = ba.split(value_heads, dim=1)
    q = x.new_empty((tokens, key_heads, key_dim))
    k = torch.empty_like(q)
    v = x.new_empty((tokens, value_heads, value_dim))
    g = x.new_empty((tokens, value_heads), dtype=torch.float32)
    beta = torch.empty_like(g)
    torch.ops.strix.gdn_conv_post_fused_bf16(q, k, v, g, beta, x, weight, None, conv, batch.offsets,
                                            slots.int(), batch.seeded, a, b, a_log.float(), dt_bias,
                                            1e-6, activation is not None)

    initial = temporal[slots]
    final = torch.empty_like(initial)
    out = torch.empty_like(v)
    a_scratch = x.new_empty((batch.chunks, value_heads, 64, 64))
    p_scratch = torch.empty_like(a_scratch)
    g_scratch = g.new_empty((batch.chunks, value_heads, 64))
    scan_args = (a_scratch, p_scratch, g_scratch, q, k, v, g, beta, initial, batch.offsets,
                 batch.chunk_offsets, batch.chunks, key_dim ** -0.5)
    if batch.checkpoints.numel():
        checkpoints = torch.empty_like(initial)
        torch.ops.strix.gdn_chunk_fwd_ckpt_k128_v128_c64_bf16(out, final, checkpoints, batch.cutoffs, *scan_args)
        temporal[batch.checkpoint_slots] = checkpoints[batch.checkpoints]
        tail = torch.arange(1 - weight.shape[-1], 0, device=x.device)
        window = batch.checkpoint_tokens[:, None] + tail[None, :]
        conv[batch.checkpoint_slots] = x[window].transpose(1, 2)
    else:
        torch.ops.strix.gdn_chunk_fwd_k128_v128_c64_bf16(out, final, *scan_args)
    temporal[slots] = final
    if batch.finished.numel():
        temporal[batch.finished_slots] = final[batch.finished]
        conv[batch.finished_slots] = conv[slots[batch.finished]]
    return out.unsqueeze(0), z


def gdn_packed_decode(qkv: torch.Tensor, a: torch.Tensor, b: torch.Tensor, a_log: torch.Tensor,
                      dt_bias: torch.Tensor, scale: float, state: torch.Tensor, slots: torch.Tensor,
                      heads: int, head_dim: int) -> torch.Tensor:
    out = qkv.new_empty(qkv.shape[0], 1, heads, head_dim)
    gdn_recurrent.fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=qkv, a=a, b=b, A_log=a_log, dt_bias=dt_bias, scale=scale, initial_state=state,
        out=out, ssm_state_indices=slots, use_qk_l2norm_in_kernel=True)
    return out.transpose(0, 1)


def gdn_track_states(conv: torch.Tensor, temporal: torch.Tensor, slots: torch.Tensor,
                     mask: torch.Tensor, destinations: torch.Tensor) -> None:
    gdn_track.track_mamba_states_all_layers(conv, temporal, slots, mask, destinations, mask.numel())


def gdn_verify_recurrent(a_log: torch.Tensor, dt_bias: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                         a: torch.Tensor, b: torch.Tensor, temporal: torch.Tensor, slots: torch.Tensor,
                         tape: torch.Tensor, lanes: torch.Tensor, steps: int) -> torch.Tensor:
    offsets = torch.arange(slots.numel() + 1, device=q.device, dtype=torch.int32) * steps
    return gdn_verify.fused_sigmoid_gating_delta_rule_update(
        a_log, a, dt_bias, 1.0, 20.0, q, k, v, b, temporal, slots, offsets,
        use_qk_l2norm_in_kernel=True, disable_state_update=True,
        intermediate_states_buffer=tape, intermediate_state_indices=lanes)


def gdn_commit(conv: torch.Tensor, temporal: torch.Tensor, conv_tape: torch.Tensor, temporal_tape: torch.Tensor,
               slots: torch.Tensor, lanes: torch.Tensor, steps: torch.Tensor, target: torch.Tensor,
               track_steps: torch.Tensor) -> None:
    for pool, tape in ((conv, conv_tape), (temporal, temporal_tape)):
        gdn_track.fused_mamba_state_scatter_with_mask(pool, tape, slots, steps, lanes)
        gdn_track.fused_mamba_state_scatter_with_mask(pool, tape, target, track_steps, lanes)

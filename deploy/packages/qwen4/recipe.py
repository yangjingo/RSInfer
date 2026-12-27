"""Qwen4-35B-A3B-FP8 (``Qwen4MoeForConditionalGeneration``): what the engine's units need to
serve it (``models.qwen4``, ``layers.qwen4``, ``state.gdn_slots`` and the QSA/PLE stores), and
random-weight checkpoints in its layout for tests.

A recipe is what ``rsinfer`` knows about one model family: ``matches`` a ``config.json``,
``add_arguments`` for the flags only it has, ``config`` for the config keys only its units read,
``WORKER_ONLY`` for the worker units only it runs, and ``checkpoint``.

Ported from the vLLM Qwen4 implementation (``vllm/models/qwen4_exp/``, image
``vllm/vllm-openai:qwen4``, vLLM ``0.1.dev26393+gf247de72b``; Apache-2.0). Only the text tower
is served first; the vision tower (``model.visual.*``) is a later stage.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from deploy.models.hf import TOKENIZER_FILES, cut, read_config, text_config

NAME = "qwen4"
SERVED_NAME = "Qwen4-35B-A3B"
PAGE_SIZE = 16
"""``--page-size`` by default. Must be a multiple of ``indexer_compress_ratio`` (QSA stores one
compressed key per ratio tokens at the same logical boundaries as KV)."""
ARCHITECTURES = frozenset({"Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"})
MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text"})
WORKER_ONLY = frozenset({"models.qwen4", "layers.qwen4", "layers.embedding", "layers.norm", "layers.rope",
                         "layers.activation", "layers.linear", "layers.attn", "layers.gdn",
                         "state.gdn_slots", "state.kv_paged", "state.qsa", "state.ple",
                         "kernels.reference", "kernels.qwen4", "kernels.triton", "kernels.flashinfer",
                         "kernels.cuda", "kernels.torch_graph"})
"""Worker units of this family alone: a worker serving another family does not load them."""


def matches(cfg: dict[str, Any]) -> bool:
    return bool(ARCHITECTURES & set(cfg.get("architectures") or [])) or cfg.get("model_type") in MODEL_TYPES


def add_arguments(group: argparse._ArgumentGroup) -> None:
    if "--qwen4-kv-dtype" not in getattr(group, "_option_string_actions", {}):
        group.add_argument("--qwen4-kv-dtype", default="bf16",
                           help="state.kv.dtype for the QSA layers (bf16 for diagnosis; nvfp4 later, "
                                "the baseline's --kv-cache-dtype)")
    group.add_argument("--qwen4-index-dtype", default="bf16",
                       help="QSA indexer compressed-key dtype (baseline: fp8)")
    group.add_argument("--qwen4-ple-async", action="store_true",
                       help="asynchronous PLE prefetch (later stage; synchronous by default)")


def config(args: argparse.Namespace, cfg: dict[str, Any], model: Path) -> dict[str, Any]:
    """The keys of this family's units. ``cfg`` is the config served (cut to ``--layers``)."""
    import msgspec

    from models.qwen4.unit import states
    from models.qwen4_config import Qwen4Config

    cfg = _prune_ple(cfg)
    q = Qwen4Config.from_hf(cfg)
    decls = states(q, args.dtype, args.page_size, kv_dtype=args.qwen4_kv_dtype)
    return {"alloc.states": msgspec.json.decode(msgspec.json.encode(decls)), "model.dtype": args.dtype,
            "state.kv.dtype": args.qwen4_kv_dtype,
            # Qwen4 layer geometry for layers.qwen4@1 (its own config keys, not the model config).
            "qwen4.ratio": q.ratio, "qwen4.block_topk": q.block_topk, "qwen4.index_heads": q.index_heads,
            "qwen4.index_dim": q.index_dim,
            **({"model.hf_config": cfg} if args.layers else {"model.path": str(model)})}


def _prune_ple(cfg: dict[str, Any]) -> dict[str, Any]:
    """Drop ``ple_layer_ids`` past the layer count ``cut`` left, so ``--layers N`` with PLE on a
    later layer does not fail the geometry check."""
    import copy

    out = copy.deepcopy(cfg)
    t = out.get("text_config", out)
    n = t["num_hidden_layers"]
    if "ple_layer_ids" in t:
        t["ple_layer_ids"] = [i for i in t["ple_layer_ids"] if i <= n]
    return out


def checkpoint(args: argparse.Namespace) -> int:
    """Random weights in a Qwen4 checkpoint's layout, config cut to ``--layers``.

    The text tower uses the checkpoint's own tensor names (``model.language_model.layers.N.*``,
    with the fused expert bank ``mlp.experts.{j}.{gate,up,down}_proj.weight`` plus the block-128
    FP8 ``weight_scale_inv`` convention when ``--dtype`` requests it). The vision tower is skipped.
    """
    import torch
    from safetensors.torch import save_file

    source = args.config.resolve()
    cfg = read_config(source)
    if args.layers:
        cfg = cut(cfg, args.layers)
    t = text_config(cfg)
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[args.dtype]
    torch.manual_seed(args.seed)
    tensors = _text_tensors(t, dtype, args.seed)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors)
    nparts = 2
    per = (len(names) + nparts - 1) // nparts
    index: dict[str, str] = {}
    for i in range(nparts):
        part = names[i * per:(i + 1) * per]
        if not part:
            continue
        file = f"model-{i + 1:05d}-of-{nparts:05d}.safetensors"
        save_file({n: tensors[n] for n in part}, str(out / file), metadata={"format": "pt"})
        index |= {n: file for n in part}
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=1))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    tokenizer = (args.tokenizer or source).resolve()
    for name in TOKENIZER_FILES:
        if (tokenizer / name).is_file() and tokenizer != out:
            shutil.copy(tokenizer / name, out / name)
    size = sum(v.numel() * v.element_size() for v in tensors.values())
    print(f"{out}: {t['num_hidden_layers']} layers, {len(tensors)} tensors, "
          f"{size / 2**30:.2f} GiB of {args.dtype} weights", file=sys.stderr)
    return 0


def _text_tensors(t: dict[str, Any], dtype: Any, seed: int) -> dict[str, Any]:
    """Every text-tower tensor of a Qwen4 checkpoint, random, under its checkpoint names.

    Layer 0/1 projections are BF16 (``modules_to_not_convert``); later layers' routed experts are
    FP8 with ``weight_scale_inv``. This generator emits the shapes and names so the weight loader
    and the model units can be exercised before real FP8 layout is wired (Stage 1-3).
    """
    import torch

    g = torch.Generator().manual_seed(seed + 1)
    h = t["hidden_size"]
    heads, kv, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    nk, nv = t["linear_num_key_heads"], t["linear_num_value_heads"]
    kd, vd, conv = t["linear_key_head_dim"], t["linear_value_head_dim"], t["linear_conv_kernel_dim"]
    inter = t["moe_intermediate_size"]
    sinter = t["shared_expert_intermediate_size"]
    experts = t["num_experts"]
    idx_n, idx_hd = t["indexer_n_heads"], t["indexer_head_dim"]
    hc, hc_r = t["hc_count"], t["hc_lowrank"]
    ple_dim, ple_conv, ngram = t["ple_embed_dim"], t["ple_conv_kernel_size"], t["ngram_size"]
    ple_parts = t["split_ngram_parts"]
    v = t["vocab_size"]

    def w(*shape: int) -> Any:
        return (0.02 * torch.randn(*shape, generator=g)).to(dtype).contiguous()

    def norm(n: int) -> Any:
        return (0.1 * torch.randn(n, generator=g)).to(dtype).contiguous()

    def hc_block(p: str) -> dict[str, Any]:
        return {p + "hc_norm.weight": norm(h),
                p + "input_mix_weight_down.weight": w(hc_r, h),
                p + "input_mix_weight_up.weight": w(h, hc_r),
                p + "block_inject_weight.weight": w(h, h)}

    out: dict[str, Any] = {
        "model.language_model.embed_tokens.weight": w(v, h),
        "lm_head.weight": w(v, h),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": norm(h),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": w(hc_r, h),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": w(h, hc_r),
    }
    for i, kind in enumerate(t["layer_types"]):
        p = f"model.language_model.layers.{i}."
        out |= hc_block(p + "attn_hyper_connection.")
        out |= hc_block(p + "mlp_hyper_connection.")
        if kind == "linear_attention":
            out |= {p + "linear_attn.in_proj_qkv.weight": w(2 * nk * kd + nv * vd, h),
                    p + "linear_attn.in_proj_z.weight": w(nv * vd, h),
                    p + "linear_attn.in_proj_a.weight": w(nv, h),
                    p + "linear_attn.in_proj_b.weight": w(nv, h),
                    p + "linear_attn.conv1d.weight": w(2 * nk * kd + nv * vd, 1, conv),
                    p + "linear_attn.dt_bias": (0.1 * torch.randn(nv, generator=g)).to(torch.float32).contiguous(),
                    p + "linear_attn.A_log": (0.1 * torch.randn(nv, generator=g)).to(torch.float32).contiguous(),
                    p + "linear_attn.norm.weight": norm(vd),
                    p + "linear_attn.out_proj.weight": w(h, nv * vd)}
        else:
            out |= {p + "self_attn.q_proj.weight": w(heads * hd, h),
                    p + "self_attn.k_proj.weight": w(kv * hd, h),
                    p + "self_attn.v_proj.weight": w(kv * hd, h),
                    p + "self_attn.o_proj.weight": w(h, heads * hd),
                    p + "self_attn.q_norm.weight": norm(hd),
                    p + "self_attn.k_norm.weight": norm(hd),
                    p + "self_attn.indexer.index_qk_proj.weight": w(idx_n * idx_hd * 2, h),
                    p + "self_attn.indexer.q_layernorm.weight": norm(idx_hd),
                    p + "self_attn.indexer.k_layernorm.weight": norm(idx_hd)}
        out |= {p + "mlp.gate.weight": w(experts, h),
                p + "mlp.shared_expert_gate.weight": w(1, h),
                p + "mlp.shared_expert.gate_proj.weight": w(sinter, h),
                p + "mlp.shared_expert.up_proj.weight": w(sinter, h),
                p + "mlp.shared_expert.down_proj.weight": w(h, sinter)}
        if int(i) in [int(x) - 1 for x in t["ple_layer_ids"]]:
            out |= {p + "ple.key_proj.weight": w(ple_dim, h),
                    p + "ple.value_proj.weight": w(ple_dim, h),
                    p + "ple.norm_key.weight": norm(ple_dim),
                    p + "ple.norm_query.weight": norm(ple_dim),
                    p + "ple.norm_conv.weight": norm(ple_dim),
                    p + "ple.conv1d.weight": w(ple_dim, 1, ple_conv),
                    p + "ple.ple_embedding.layer_multipliers": torch.zeros(1, dtype=dtype),
                    p + "ple.ple_embedding.weight_scale": torch.ones(1, dtype=torch.float32),
                    p + "ple.ple_embedding.ngram_heads_offsets": torch.zeros(t["heads_per_ngram"], dtype=torch.int64),
                    p + "ple.ple_embedding.ngram_heads_vocab_sizes": torch.zeros(t["heads_per_ngram"], dtype=torch.int64)}
            for s in range(ple_parts):
                out[p + f"ple.ple_embedding.ngram_embedding.shard_{s}.weight"] = w(1, ple_dim)
    return out

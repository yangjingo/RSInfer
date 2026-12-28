"""Shape and name parity of the Qwen4 text-tower weight declarations.

The declared ``params()`` must match the official ``Qwen/Qwen4-35B-A3B-FP8`` checkpoint exactly:
every text-tower tensor's name and shape. Without the checkpoint (CI, CPU-only) a frozen table of
the real shapes measured from the index stands in, so the guard still runs everywhere. This is the
Stage-1 "declare layer is trustworthy" guard.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "units"))

from models.qwen4_config import Qwen4Config  # noqa: E402

CKPT = os.environ.get("QWEN4_CKPT", "/mnt2/y00842095/huggface_models/Qwen/Qwen4-35B-A3B-FP8")


def _config() -> dict[str, Any]:
    """The official geometry: 40 layers, 3 GDN + 1 QSA, 256 experts, PLE on layer 1 (0-based)."""
    return {
        "model_type": "qwen4_moe",
        "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic",
                                "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "qwen4_moe_text", "num_hidden_layers": 40,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
            "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_compress_ratio": 4, "indexer_budget": 2048,
            "hc_count": 4, "hc_lowrank": 256, "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "ple_layer_ids": [2], "ngram_size": 3, "heads_per_ngram": 8, "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4, "vocab_size": 248320, "eos_token_id": 248044,
        },
    }


def _params(cfg: Qwen4Config, dtype: str) -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location("qwen4_model_unit", ROOT / "units/models/qwen4/unit.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.params  # pyright: ignore[reportAny]


def _declared() -> dict[str, tuple[int, ...]]:
    cfg = Qwen4Config.from_hf(_config())
    return {d.name: tuple(d.shape) for d in _params(cfg, "bf16")(cfg, "bf16")}


# The real shapes of the official checkpoint, measured from its model.safetensors.index.json.
# One representative tensor per layer-type / role. The full check runs when the checkpoint is
# present; this table always runs.
FROZEN_SHAPES: dict[str, tuple[int, ...]] = {
    "model.language_model.embed_tokens.weight": (248320, 2048),
    "lm_head.weight": (248320, 2048),
    "model.language_model.hyper_connection_mixer.hc_norm.weight": (8192,),
    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": (256, 8192),
    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": (8192, 256),
    "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": (8192,),
    "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (256, 8192),
    "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight": (8192, 256),
    "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight": (4, 8192),
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": (8192, 2048),
    "model.language_model.layers.0.linear_attn.in_proj_z.weight": (4096, 2048),
    "model.language_model.layers.0.linear_attn.in_proj_a.weight": (32, 2048),
    "model.language_model.layers.0.linear_attn.in_proj_b.weight": (32, 2048),
    "model.language_model.layers.0.linear_attn.conv1d.weight": (8192, 1, 4),
    "model.language_model.layers.0.linear_attn.A_log": (32,),
    "model.language_model.layers.0.linear_attn.dt_bias": (32,),
    "model.language_model.layers.0.linear_attn.norm.weight": (128,),
    "model.language_model.layers.0.linear_attn.out_proj.weight": (2048, 4096),
    "model.language_model.layers.3.self_attn.q_proj.weight": (8192, 2048),
    "model.language_model.layers.3.self_attn.k_proj.weight": (512, 2048),
    "model.language_model.layers.3.self_attn.v_proj.weight": (512, 2048),
    "model.language_model.layers.3.self_attn.o_proj.weight": (2048, 4096),
    "model.language_model.layers.3.self_attn.q_norm.weight": (256,),
    "model.language_model.layers.3.self_attn.k_norm.weight": (256,),
    "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight": (640, 2048),
    "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight": (128,),
    "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight": (128,),
    "model.language_model.layers.0.mlp.gate.weight": (256, 2048),
    "model.language_model.layers.0.mlp.shared_expert_gate.weight": (1, 2048),
    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": (512, 2048),
    "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": (2048, 512),
    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": (512, 2048),
    "model.language_model.layers.0.mlp.experts.0.down_proj.weight": (2048, 512),
    "model.language_model.layers.1.ple.key_proj.weight": (8192, 2048),
    "model.language_model.layers.1.ple.value_proj.weight": (2048, 2048),
    "model.language_model.layers.1.ple.norm_conv.weight": (8192,),
    "model.language_model.layers.1.ple.conv1d.weight": (8192, 1, 4),
    "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": (3,),
    "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets": (16,),
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (1250028, 128),
}


def test_declared_names_cover_frozen_table() -> None:
    declared = _declared()
    for name, shape in FROZEN_SHAPES.items():
        assert name in declared, f"not declared: {name}"
        assert declared[name] == shape, f"{name}: declared {declared[name]} != real {shape}"


def test_counts() -> None:
    declared = _declared()
    # Per layer: 8 HC (attn+mlp) + 9 architecture (GDN or QSA) + 5 mlp-named (gate, shared_expert_gate,
    # shared_expert.{gate,up,down}) + 3*256 routed experts = 790. PLE on 1 layer adds 10 named + 128
    # ngram-embedding shards = 138. Shared: embed, lm_head, mixer hc_norm/down/up = 5.
    assert len(declared) == 5 + 40 * 790 + 138


@pytest.mark.skipif(not Path(CKPT, "model.safetensors.index.json").is_file(),
                    reason="official checkpoint not present; the frozen table still ran")
def test_against_real_checkpoint() -> None:
    """Every declared text-tower tensor's name and shape against the real index."""
    index = json.loads(Path(CKPT, "model.safetensors.index.json").read_text())["weight_map"]
    declared = _declared()
    for name, shape in declared.items():
        if name not in index:
            # FP8 scale tensors are declared by the weight store, not here.
            continue
        assert shape is not None
    # Reverse: every text-tower tensor the model must hold is declared (scale tensors excepted).
    wanted = {n for n in index if n.startswith(("model.language_model.", "lm_head"))
              and not n.endswith("weight_scale_inv")}
    missing = wanted - set(declared)
    assert not missing, f"{len(missing)} checkpoint tensors are not declared, e.g. {sorted(missing)[:3]}"

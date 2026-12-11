"""Assemble a native RSInfer DS1017 serving fixture for the W4A8 expert check."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from importlib import import_module
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PACKAGES_URL = "https://github.com/open-agent-infra/rsinfer-packages.git"
PACKAGES_REV = "1abf82b1577acef24f4c74dcda6f4d9b8e81a42e"
KERNEL = ROOT / "deploy/packages/ds1017-w4a8"
# Packages tested by this fixture on eager; the staged modifications are local to the fixture.
EAGER_PACKAGES = {
    "ds1017", "state-kv-paged", "state-swa-slots", "state-expert-placement", "layers-common",
    "kernels-ds1017", "kernels-reference", "policy-fcfs", "policy-prefill-first", "policy-eplb",
}


def stage_registry(source: Path, dest: Path) -> None:
    packages = source / "packages"
    staged: set[str] = set()
    for manifest in sorted(packages.glob("*/*/package.toml")):
        name = tomllib.loads(manifest.read_text())["package"]["name"]
        if name not in EAGER_PACKAGES:
            continue
        staged.add(name)
        path = dest / manifest.parent.relative_to(packages)
        shutil.copytree(manifest.parent, path, ignore=shutil.ignore_patterns("__pycache__", ".git"))
        text = manifest.read_text()
        text, count = re.subn(r'^devices\s*=\s*\["cpu", "cuda"\]', 'devices = ["cpu", "cuda", "npu"]',
                              text, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"unexpected device manifest in {manifest}")
        (path / "package.toml").write_text(text)
    if missing := EAGER_PACKAGES - staged:
        raise ValueError(
            f"{source}: missing DS1017 packages ({', '.join(sorted(missing))}); "
            f"use the rsinfer-packages checkout at {PACKAGES_REV}"
        )


def tiny_config(width: int, limit: float) -> dict[str, Any]:
    return {
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text", "vocab_size": 128, "hidden_size": width,
            "moe_intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
            "head_dim": 32, "qk_rope_head_dim": 16, "q_lora_rank": 32, "o_lora_rank": 32, "o_groups": 2,
            "n_routed_experts": 1, "n_shared_experts": 1, "num_experts_per_tok": 1,
            "scoring_func": "sqrtsoftplus", "routed_scaling_factor": 1.0, "swiglu_limit": limit,
            "rms_norm_eps": 1e-6, "sliding_window": 8, "compress_ratios": [2, 1],
            "kv_source_layer_ids": [0, 1], "index_source_layer_ids": [0, 1],
            "index_n_heads": 2, "index_head_dim": 32, "index_topk": 4, "rope_theta": 10000,
            "compress_rope_theta": 160000, "hc_mult": 4, "hc_sinkhorn_iters": 2, "hc_eps": 1e-6,
            "engram_layer_ids": [0], "engram_max_ngram_size": 3, "engram_vocab_size": 50,
            "engram_n_heads": 2, "engram_head_dim": 32, "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": 100,
        },
    }


def write_checkpoint(workspace: Path, model: Path, width: int, limit: float) -> None:
    config = tiny_config(width, limit)
    text = config["text_config"]
    ds = import_module("models.ds1017_config")
    primes, offsets, _ = ds.engram_layout(ds.DSConfig.from_hf({**text, "engram_num_embeddings": [0]}))
    text["engram_num_embeddings"] = [o[-1] + p[-1][-1] for o, p in zip(offsets, primes, strict=True)]
    recipes = import_module("deploy.pkg.recipes")
    recipes.load_recipe("ds1017", workspace).write(config, model, 7)

    tokenizers = import_module("tokenizers")
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, **{f"w{i}": i + 3 for i in range(125)}}
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    raw.decoder = tokenizers.decoders.WordPiece(prefix="##", cleanup=False)
    transformers = import_module("transformers")
    transformers.PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>",
                                         unk_token="<unk>", pad_token="<pad>").save_pretrained(model)
    (model / "config.json").write_text(json.dumps({**config, "eos_token_id": 1}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, default=os.getenv("RSINFER_DS1017_PACKAGES"),
                        help="local package checkout; defaults to fetching the pinned revision")
    parser.add_argument("--out", type=Path, required=True, help="new fixture directory")
    parser.add_argument("--model", type=Path, help="real ModelSlim W4A8 checkpoint; omit for the CPU fixture")
    parser.add_argument("--expert", default="", help="exact checkpoint routed-expert prefix")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error("--out must be a new directory")
    model_path = args.model.resolve() if args.model else None
    registry, workspace = out / "registry", out / "workspace"
    try:
        if args.packages is None:
            print(f"Fetching rsinfer-packages at {PACKAGES_REV[:7]}", file=sys.stderr, flush=True)
            with tempfile.TemporaryDirectory(prefix="rsinfer-packages-") as temp:
                git = ["git", "-C", temp]
                subprocess.run([*git, "init", "--quiet"], check=True)
                subprocess.run([*git, "fetch", "--quiet", "--depth=1", PACKAGES_URL, PACKAGES_REV], check=True)
                subprocess.run([*git, "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
                stage_registry(Path(temp), registry)
        else:
            stage_registry(args.packages.resolve(), registry)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"error: could not prepare DS1017 package registry: {exc}\n")
    command = [
        sys.executable, str(ROOT / "deploy/rsinfer.py"), "pkg", "install", "ds1017",
        "--registry", str(registry), "-w", str(workspace), "--no-recommends", "--mode", "copy",
        "--device", "npu" if model_path is not None else "cpu",
    ]
    if model_path is not None:
        command.insert(5, str(KERNEL))
    subprocess.run(command, check=True, env={**os.environ, "PYTHONPATH": str(ROOT / "engine")})
    sys.path[:0] = [str(workspace / "engine"), str(ROOT)]
    width, limit = 64, 10.0
    selection = args.expert
    if model_path is not None:
        load_expert = import_module("kernels.ds1017_w4a8.checkpoint").load_expert
        selection, projections = load_expert(model_path, selection or None)
        width = projections[0].weight.shape[1]
        config = json.loads((model_path / "config.json").read_text())
        limit = float(config.get("text_config", config).get("swiglu_limit") or 0)
    write_checkpoint(workspace, out / "model", width, limit)
    (out / "fixture.json").write_text(json.dumps({
        "checkpoint": str(model_path) if model_path else "", "expert": selection,
    }, indent=2))


if __name__ == "__main__":
    main()

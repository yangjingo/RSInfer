"""Qwen4 text checkpoint declarations and byte-preserving FP8 loading."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isqrt
from typing import Any

import torch

from core.contracts.model import WeightDecl
from models.qwen4_config import Qwen4Config


LANGUAGE = "model.language_model."
BLOCK = 128
W8_CODES = ".w8_codes"
W8_SCALES = ".w8_scales"
PREFILL_KMAJOR = ".prefill_kmajor"


def padded_columns(width: int) -> int:
    """Apply the 16-byte off-stride layout used by libstrix on a 512-byte row pitch."""
    return width + 16 if width % 512 == 0 else width


def packed_projections(cfg: Qwen4Config) -> dict[str, tuple[tuple[str, int], ...]]:
    """The row ranges of projections that share the same input."""
    q = cfg.heads * cfg.head_dim
    kv = cfg.kv_heads * cfg.head_dim
    return {
        "in_proj_qkvzba": (("in_proj_qkv", cfg.conv_channels), ("in_proj_z", cfg.gdn_v_heads * cfg.gdn_v_dim),
                           ("in_proj_b", cfg.gdn_v_heads), ("in_proj_a", cfg.gdn_v_heads)),
        "qkv_index_proj": (("q_proj", 2 * q), ("k_proj", kv), ("v_proj", kv),
                           ("indexer.index_qk_proj", (cfg.index_heads + 1) * cfg.index_dim)),
        "gate_up_proj": (("gate_proj", cfg.shared_intermediate), ("up_proj", cfg.shared_intermediate)),
    }


def dense_w8_declarations(weights: Sequence[WeightDecl], byte_budget: int,
                         decode_hc_layers: Sequence[int] = ()) -> tuple[list[str], list[WeightDecl]]:
    """Reserve off-stride uint8 codes and separate 128-element group scales for the largest projections."""
    eligible = {d.name: d for d in weights if d.format == "bf16" and len(d.shape) == 2
                and d.shape[0] >= 16 and d.shape[1] % BLOCK == 0}
    candidates = (d for d in eligible.values() if not d.name.endswith("embed_tokens.weight")
                  and ("hyper_connection" not in d.name or ".mlp_hyper_connection.input_mix_weight_" in d.name))
    groups: list[tuple[WeightDecl, ...]] = [
        (d,) for d in sorted(candidates, key=lambda d: d.shape[0] * d.shape[1], reverse=True)
    ]
    for layer in decode_hc_layers:
        prefix = f"layers.{layer}.attn_hyper_connection.input_mix_weight_"
        down, up = eligible.get(prefix + "down.weight"), eligible.get(prefix + "up.weight")
        if down is not None and up is not None:
            groups.append((down, up))
    names: list[str] = []
    packed: list[WeightDecl] = []
    for group in groups:
        size = 0
        layouts = []
        for decl in group:
            rows, width = decl.shape
            pitch = width + (128 if width % 1024 == 0 else 0)
            size += rows * (pitch + 2 * (width // BLOCK))
            layouts.extend((WeightDecl(decl.name + W8_CODES, (rows, pitch), "u8"),
                            WeightDecl(decl.name + W8_SCALES, (rows, width // BLOCK), "bf16")))
        if size <= byte_budget:
            names.extend(decl.name for decl in group)
            packed.extend(layouts)
            byte_budget -= size
    return names, packed


def prefill_output_pitch(decl: WeightDecl) -> int | None:
    """Apply vLLM's ROCm 128-byte row padding to the profiled GDN and QSA output projections."""
    if (decl.format == "bf16" and decl.name.endswith((".linear_attn.out_proj.weight", ".self_attn.o_proj.weight"))
            and len(decl.shape) == 2 and decl.shape[1] % 1024 == 0):
        return decl.shape[1] + 64
    return None


def prefill_kmajor_declarations(
    weights: Sequence[WeightDecl], cfg: Qwen4Config,
) -> tuple[dict[str, int], list[WeightDecl]]:
    """Lay out the profiled prefill weight slices as contiguous [K, N] BF16 matrices."""
    widths = {
        "in_proj_qkvzba.weight": cfg.conv_channels + cfg.gdn_v_heads * cfg.gdn_v_dim,
        "qkv_index_proj.weight": 2 * cfg.heads * cfg.head_dim,
        "shared_expert.down_proj.weight": cfg.hidden,
    }
    slices: dict[str, int] = {}
    layouts: list[WeightDecl] = []
    for decl in weights:
        if not decl.name.startswith("layers.") or decl.format != "bf16":
            continue
        rows = widths.get(decl.name.split(".", 3)[-1])
        if rows is not None:
            slices[decl.name] = rows
            layouts.append(WeightDecl(decl.name + PREFILL_KMAJOR, (decl.shape[1], rows), "bf16"))
    return slices, layouts


@dataclass(frozen=True)
class PLELayout:
    """Checkpoint vocabulary geometry for one PLE layer."""

    sizes: tuple[int, ...]
    rows: int
    parts: int
    width: int

    @property
    def shard_rows(self) -> int:
        return (self.rows + self.parts - 1) // self.parts


def vocabulary_layout(cfg: Qwen4Config, text: Mapping[str, Any]) -> dict[int, PLELayout]:
    """Match the consecutive primes and padding of Qwen4's n-gram table."""
    if not cfg.ple_layers:
        return {}
    count = (cfg.ngram - 1) * cfg.ngram_heads
    part_count = int(text["split_ngram_parts"])
    divisor = int(text["make_ngram_vocab_size_divisible_by"])
    candidate = int(text["ngram_vocab_size_base"])
    if candidate < 2 or part_count < 1 or divisor < 1:
        raise ValueError("invalid PLE vocabulary parameters")
    layouts: dict[int, PLELayout] = {}
    for layer in sorted(cfg.ple_layers):
        sizes: list[int] = []
        while len(sizes) < count:
            if all(candidate % d for d in range(2, isqrt(candidate) + 1)):
                sizes.append(candidate)
            candidate += 1
        rows = ((sum(sizes) + divisor - 1) // divisor) * divisor
        if part_count > rows:
            raise ValueError("more PLE shards than rows")
        layouts[layer] = PLELayout(tuple(sizes), rows, part_count, cfg.ple_dim // count)
    return layouts


def declarations(cfg: Qwen4Config, ple: Mapping[int, PLELayout], dtype: str, speculative: bool = False) -> list[WeightDecl]:
    """Declare full-precision tensors, raw FP8 payloads and separate scales for TP1."""
    result: list[WeightDecl] = []

    def add(name: str, *shape: int, fmt: str = dtype) -> None:
        result.append(WeightDecl(name, shape, fmt))

    hidden = cfg.hidden
    streams = cfg.hc * hidden
    packed = packed_projections(cfg)

    def add_projection(prefix: str, name: str) -> None:
        add(prefix + name + ".weight", sum(size for _, size in packed[name]), hidden)

    def hc(prefix: str, *, inject: bool = True) -> None:
        add(prefix + "hc_norm.weight", streams)
        add(prefix + "input_mix_weight_down.weight", cfg.hc_rank, streams)
        add(prefix + "input_mix_weight_up.weight", streams, cfg.hc_rank)
        if inject:
            add(prefix + "block_inject_weight.weight", cfg.hc, streams)

    add("embed_tokens.weight", cfg.vocab, hidden)
    add("lm_head.weight", cfg.vocab, hidden)
    hc("hyper_connection_mixer.", inject=False)
    if speculative:
        for name in ("fc_embedding", "fc_hidden"):
            add(f"mtp.{name}.weight", hidden, hidden)
        add("mtp.pre_fc_norm_embedding.weight", hidden)
        add("mtp.pre_fc_norm_hidden.weight", streams)
        hc("mtp.hyper_connection_mixer.", inject=False)
    for layer, kind in enumerate(cfg.layers):
        prefix = f"layers.{layer}."
        hc(prefix + "attn_hyper_connection.")
        hc(prefix + "mlp_hyper_connection.")
        if kind == "linear_attention":
            p = prefix + "linear_attn."
            vd = cfg.gdn_v_heads * cfg.gdn_v_dim
            add_projection(p, "in_proj_qkvzba")
            for key in ("A_log", "dt_bias"):
                add(p + key, cfg.gdn_v_heads)
            add(p + "conv1d.weight", cfg.conv_channels, 1, cfg.gdn_conv)
            add(p + "norm.weight", cfg.gdn_v_dim)
            add(p + "out_proj.weight", hidden, vd)
        else:
            p = prefix + "self_attn."
            q = cfg.heads * cfg.head_dim
            add_projection(p, "qkv_index_proj")
            add(p + "o_proj.weight", hidden, q)
            add(p + "q_norm.weight", cfg.head_dim)
            add(p + "k_norm.weight", cfg.head_dim)
            add(p + "indexer.q_layernorm.weight", cfg.index_dim)
            add(p + "indexer.k_layernorm.weight", cfg.index_dim)
        p = prefix + "mlp."
        add(p + "gate.weight", cfg.experts, hidden)
        add(p + "shared_expert_gate.weight", 1, hidden)
        for projection in ("gate_up_proj", "down_proj"):
            down = projection == "down_proj"
            out, inner = (hidden, cfg.intermediate) if down else (2 * cfg.intermediate, hidden)
            groups = (hidden + BLOCK - 1) // BLOCK if down else 2 * ((cfg.intermediate + BLOCK - 1) // BLOCK)
            add(p + f"experts.{projection}.weight", cfg.experts, out, padded_columns(inner), fmt="u8")
            add(p + f"experts.{projection}.weight_scale_inv", cfg.experts, groups, (inner + BLOCK - 1) // BLOCK, fmt="f32")
        add_projection(p + "shared_expert.", "gate_up_proj")
        add(p + "shared_expert.down_proj.weight", hidden, cfg.shared_intermediate)
        if layer in ple:
            layout = ple[layer]
            p = prefix + "ple."
            add(p + "key_proj.weight", streams, cfg.ple_dim)
            add(p + "value_proj.weight", hidden, cfg.ple_dim)
            add(p + "conv1d.weight", streams, 1, cfg.ple_conv)
            for norm in ("norm_key", "norm_query", "norm_conv"):
                add(p + f"{norm}.weight", streams)
            p += "ple_embedding."
            add(p + "layer_multipliers", cfg.ngram, fmt="i64")
            add(p + "ngram_heads_offsets", len(layout.sizes), fmt="i64")
            add(p + "ngram_heads_vocab_sizes", len(layout.sizes), fmt="i64")
            add(p + "ngram_embedding.weight_scale", 1)
            add(p + "ngram_embedding.weight", layout.rows, layout.width, fmt="u8")
    return result


@dataclass(frozen=True)
class Destination:
    name: str
    start: int | None = None
    stop: int | None = None
    rows: tuple[int, int] | None = None
    columns: int | None = None

    def shape(self, logical: tuple[int, ...]) -> tuple[int, ...]:
        if self.start is not None:
            logical = logical[1:] if self.stop is None else (self.stop - self.start, *logical[1:])
        if self.rows is not None:
            logical = (self.rows[1] - self.rows[0], *logical[1:])
        if self.columns is not None:
            logical = (*logical[:-1], self.columns)
        return logical

    def view(self, buffers: Mapping[str, torch.Tensor]) -> torch.Tensor:
        tensor = buffers[self.name]
        if self.start is not None:
            tensor = tensor[self.start] if self.stop is None else tensor[self.start:self.stop]
        if self.rows is not None:
            tensor = tensor[self.rows[0]:self.rows[1]]
        if self.columns is not None:
            tensor = tensor[..., :self.columns]
        return tensor


class CheckpointLoader:
    """Map HF expert tensors and PLE shards onto their own slices of stable buffers."""

    def __init__(self, cfg: Qwen4Config, decls: Sequence[WeightDecl], ple: Mapping[int, PLELayout],
                 dense_w8: Sequence[str] = (),
                 quantize_w8: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
                 speculative: bool = False, prefill_kmajor: Mapping[str, int] | None = None) -> None:
        self.sources: dict[str, Destination] = {}
        self.dense_w8 = tuple(dense_w8)
        self.quantize_w8 = quantize_w8
        self.prefill_kmajor = dict(prefill_kmajor or {})
        packed = packed_projections(cfg)
        draft_prefix = f"layers.{len(cfg.layers) - 1}."
        for decl in decls:
            name = decl.name
            source = name if name == "lm_head.weight" else LANGUAGE + name
            if speculative and name.startswith(draft_prefix):
                source = "mtp.layers.0." + name.removeprefix(draft_prefix)
            elif speculative and name.startswith("mtp."):
                source = name
            if ".experts." in name:
                prefix, field = source.split(".experts.", 1)
                for index in range(decl.shape[0]):
                    fused = field.startswith("gate_up_proj.")
                    columns = (cfg.hidden if fused else cfg.intermediate) if decl.format == "u8" else None
                    if fused:
                        size = decl.shape[1] // 2
                        for part, proj in enumerate(("gate_proj", "up_proj")):
                            key = f"{prefix}.experts.{index}.{field.replace('gate_up_proj', proj, 1)}"
                            self.sources[key] = Destination(name, index, rows=(part * size, (part + 1) * size),
                                                            columns=columns)
                    else:
                        self.sources[f"{prefix}.experts.{index}.{field}"] = Destination(name, index, columns=columns)
            elif name.endswith(".ngram_embedding.weight"):
                layout = ple[int(name.split(".")[1])]
                for index in range(layout.parts):
                    start = index * layout.shard_rows
                    stop = min(start + layout.shard_rows, layout.rows)
                    if start < stop:
                        key = source.removesuffix(".weight") + f".shard_{index}.weight"
                        self.sources[key] = Destination(name, start, stop)
            else:
                prefix, _, field = source.removesuffix(".weight").rpartition(".")
                parts = packed.get(field, ()) if source.endswith(".weight") else ()
                if not parts:
                    self.sources[source] = Destination(name)
                    continue
                start = 0
                for original, size in parts:
                    self.sources[f"{prefix}.{original}.weight"] = Destination(name, rows=(start, start + size))
                    start += size

    def wants_weight(self, name: str) -> bool:
        return name in self.sources

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], buffers: Mapping[str, torch.Tensor]) -> set[str]:
        seen: set[str] = set()
        for source, tensor in weights:
            destination = self.sources.get(source)
            if destination is None:
                continue
            if source in seen:
                raise ValueError(f"duplicate Qwen4 tensor {source}")
            target = destination.view(buffers)
            if tensor.shape != target.shape:
                raise ValueError(f"Qwen4 tensor {source}: expected {tuple(target.shape)}, got {tuple(tensor.shape)}")
            if target.dtype == torch.uint8:
                if tensor.dtype != torch.float8_e4m3fn:
                    raise ValueError(f"Qwen4 tensor {source}: expected E4M3FN, got {tensor.dtype}")
                tensor = tensor.view(torch.uint8)
            target.copy_(tensor)
            seen.add(source)
        missing = self.sources.keys() - seen
        if missing:
            raise ValueError(f"Qwen4 checkpoint is missing {len(missing)} tensors: {sorted(missing)[:4]}")
        loaded = {entry.name for entry in self.sources.values()}
        for name, rows in self.prefill_kmajor.items():
            packed = name + PREFILL_KMAJOR
            buffers[packed].copy_(buffers[name][:rows].T)
            loaded.add(packed)
        if self.quantize_w8 is not None:
            for name in self.dense_w8:
                codes, scales = self.quantize_w8(buffers[name])
                buffers[name + W8_CODES][:, :codes.shape[1]].copy_(codes)
                buffers[name + W8_SCALES].copy_(scales)
                loaded.update((name + W8_CODES, name + W8_SCALES))
        return loaded

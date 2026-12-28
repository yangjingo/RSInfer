"""Qwen4 text configuration and proposed RSInfer state geometry.

Not an installed model or state store. Config fields follow the official FP8
config; PLE layer IDs are one-based (SGLang qwen4_exp.py, blob 4f245b3a).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Qwen4Config:
    layers: tuple[str, ...]
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    gdn_k_heads: int
    gdn_v_heads: int
    gdn_k_dim: int
    gdn_v_dim: int
    gdn_conv: int
    index_heads: int
    index_dim: int
    ratio: int
    budget: int
    hc: int
    hc_rank: int
    experts: int
    topk: int
    intermediate: int
    shared_intermediate: int
    ple_layers: tuple[int, ...]
    ngram: int
    ngram_heads: int
    ple_dim: int
    ple_conv: int
    vocab: int
    eos: int
    max_pos: int = 1 << 20
    rope_theta: float = 1e7
    partial_rotary_factor: float = 0.25

    @classmethod
    def from_hf(cls, root: dict[str, Any]) -> Qwen4Config:
        if root.get('model_type') not in ('qwen4_moe', 'qwen4_moe_text'):
            raise ValueError('not an official Qwen4 MoE config')
        t = root.get('text_config', root)
        if t.get('model_type') != 'qwen4_moe_text':
            raise ValueError('invalid text model type')
        q = root.get('quantization_config') or t.get('quantization_config')
        if not q or q.get('quant_method') != 'fp8' or q.get('activation_scheme') != 'dynamic' or q.get('weight_block_size') != [128,128]:
            raise ValueError('expected dynamic block-128 FP8 checkpoint')
        layers = tuple(t['layer_types'])
        # The official checkpoint names the QSA layers 'full_attention'; HF calls them
        # 'indexed_attention'. Both are the same layer kind here.
        layers = tuple('full_attention' if k == 'indexed_attention' else k for k in layers)
        if not layers or len(layers) != t['num_hidden_layers'] or any(k not in ('linear_attention', 'full_attention') for k in layers):
            raise ValueError('invalid layer schedule')
        if int(t['indexer_kv_heads']) != 1:
            raise ValueError('only MQA indexer supported')
        ple = tuple(int(i)-1 for i in t['ple_layer_ids'])
        rope = t.get('rope_parameters') or t.get('rope_scaling') or {}
        c = cls(layers, int(t['hidden_size']), int(t['num_attention_heads']), int(t['num_key_value_heads']), int(t['head_dim']),
            int(t['linear_num_key_heads']), int(t['linear_num_value_heads']), int(t['linear_key_head_dim']), int(t['linear_value_head_dim']), int(t['linear_conv_kernel_dim']),
            int(t['indexer_n_heads']), int(t['indexer_head_dim']), int(t['indexer_compress_ratio']), int(t['indexer_budget']),
            int(t['hc_count']), int(t['hc_lowrank']), int(t['num_experts']), int(t['num_experts_per_tok']), int(t['moe_intermediate_size']), int(t['shared_expert_intermediate_size']),
            ple, int(t['ngram_size']), int(t['heads_per_ngram']), int(t['ple_embed_dim']), int(t['ple_conv_kernel_size']), int(t['vocab_size']), int(t['eos_token_id']),
            int(t.get('max_position_embeddings', 1 << 20)), float(rope.get('rope_theta', t.get('rope_theta', 1e7))),
            float(t.get('partial_rotary_factor', rope.get('partial_rotary_factor', 1.0))))
        positive = (c.hidden,c.heads,c.kv_heads,c.head_dim,c.gdn_k_heads,c.gdn_v_heads,c.gdn_k_dim,c.gdn_v_dim,c.gdn_conv,c.index_heads,c.index_dim,c.ratio,c.budget,c.hc,c.hc_rank,c.experts,c.topk,c.intermediate,c.shared_intermediate,c.ngram,c.ngram_heads,c.ple_dim,c.ple_conv,c.vocab)
        if any(n <= 0 for n in positive):
            raise ValueError('nonpositive model dimension')
        if c.heads % c.kv_heads or c.gdn_v_heads % c.gdn_k_heads or c.topk > c.experts or c.ratio < 2 or c.budget % c.ratio:
            raise ValueError('invalid head/router/indexer geometry')
        if c.ngram < 2 or c.ple_dim % ((c.ngram-1)*c.ngram_heads) or len(set(ple)) != len(ple) or any(i < 0 or i >= len(layers) for i in ple) or not 0 <= c.eos < c.vocab:
            raise ValueError('invalid PLE geometry')
        return c

    @property
    def block_topk(self) -> int:
        return self.budget // self.ratio

    @property
    def conv_channels(self) -> int:
        return 2*self.gdn_k_heads*self.gdn_k_dim + self.gdn_v_heads*self.gdn_v_dim

    def validate_35b(self) -> None:
        if self.layers != ('linear_attention','linear_attention','linear_attention','full_attention')*10 or (self.hidden,self.heads,self.kv_heads,self.head_dim,self.hc,self.experts,self.topk,self.ratio,self.block_topk,self.ple_layers) != (2048,16,2,256,4,256,8,4,512,(1,)):
            raise ValueError('not the Qwen4-35B-A3B text geometry')


@dataclass(frozen=True)
class StateSpec:
    kind: str
    layer: int
    tensors: dict[str, tuple[tuple[int, ...], str]]
    lifetime: str
    tokens_per_item: int = 0
    checkpoint_mode: str = 'auto'


def state_layout(cfg: Qwen4Config, page_size: int, dtype: str = 'bf16') -> list[StateSpec]:
    """CPU reference layout plan. QSA/PLE stores still require implementation.

    Index cache is paged at the same logical boundaries as KV, storing one
    compressed key per ratio tokens; a separate slot owns pending raw keys.
    Text-only positions; 3 axes kept to preserve future MRoPE compatibility.
    """
    if page_size <= 0 or page_size % cfg.ratio or dtype not in ('bf16','f32'):
        raise ValueError('reference page size must align to QSA compression ratio')
    out: list[StateSpec] = []
    for i, kind in enumerate(cfg.layers):
        if kind == 'linear_attention':
            out.append(StateSpec('gdn.slots',i,{'conv':((cfg.conv_channels,cfg.gdn_conv-1),dtype),'temporal':((cfg.gdn_v_heads,cfg.gdn_v_dim,cfg.gdn_k_dim),'f32')},'slot'))
        else:
            kv = ((page_size,cfg.kv_heads,cfg.head_dim),dtype)
            out.append(StateSpec('kv.paged',i,{'k':kv,'v':kv},'request',page_size))
            out.append(StateSpec('qsa.index',i,{'key':((page_size//cfg.ratio,1,cfg.index_dim),dtype)},'request',page_size))
            out.append(StateSpec('qsa.pending',i,{'raw_key':((cfg.ratio,1,cfg.index_dim),dtype),'rope_positions':((cfg.ratio,3),'i64')},'slot',checkpoint_mode='snapshot'))
        if i in cfg.ple_layers:
            out.append(StateSpec('ple.slots',i,{'tokens':((cfg.ngram-1,),'i64'),'conv':((cfg.hc*cfg.hidden,(cfg.ple_conv-1)*cfg.ngram),dtype)},'slot',checkpoint_mode='snapshot'))
    return out

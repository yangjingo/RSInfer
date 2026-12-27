"""Alignment of the Qwen4 QSA arithmetic against the reference oracles.

``units/layers/qwen4/qsa.py`` (pure torch, no framework imports) must match the registered
``kernels-qwen4`` definitions: ``qwen4.qsa_index_score@1`` + ``qwen4.qsa_select@1`` (selection),
``qwen4.qsa_expand@1`` (block expansion) and ``qwen4.sparse_gqa@1`` (attention). Those are the CPU
oracles for the QSA path; the paged engine path is checked separately.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT.parent / "kernels-qwen4" / "units" / "kernels" / "qwen4"
sys.path.insert(0, str(ROOT.parent / "kernels-qwen4" / "units"))   # for `kernels.qwen4.ops`


def _load(name: str, path: Path) -> object:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_qsa = _load("qwen4_qsa", ROOT / "units/layers/qwen4/qsa.py")
_ops = _load("qwen4_ref_ops", REF / "ops.py")
_quant = _load("qwen4_ref_index_quant", REF / "index_quant.py")


def test_select_blocks_matches_reference() -> None:
    """The layer's block selection equals ``qsa_index_score`` + ``qsa_select``."""
    torch.manual_seed(0)
    n, heads, dim, nb, ratio, topk = 5, 4, 128, 40, 4, 8
    q = torch.randn(n, heads, dim)
    blocks = torch.randn(nb, dim)
    positions = torch.tensor([3, 17, 64, 130, 200])
    mine = _qsa.select_blocks(q, blocks, positions.float(), ratio, topk, dim)  # pyright: ignore[reportAny]
    scores = _quant.qsa_index_score(q, blocks.unsqueeze(0).expand(n, -1, -1))  # pyright: ignore[reportAny]
    ref = _quant.qsa_select(scores, positions, ratio, topk)  # pyright: ignore[reportAny]
    assert torch.equal(mine.to(torch.int64), ref.to(torch.int64)), (mine, ref)


def test_expand_matches_reference() -> None:
    """The layer's block->position expansion equals ``qsa_expand``, clipped to the row."""
    torch.manual_seed(1)
    n, ratio, seq = 4, 4, 24
    blocks = torch.tensor([[0, 1, -1, -1, -1, -1], [2, 3, 4, -1, -1, -1],
                           [0, -1, -1, -1, -1, -1], [5, -1, -1, -1, -1, -1]], dtype=torch.int32)
    positions = torch.tensor([7, 19, 3, 22])
    mine = _qsa.blocks_to_positions(blocks, positions.float(), ratio, seq)  # pyright: ignore[reportAny]
    ref = _ops.qsa_expand(blocks, positions, ratio).to(torch.int64)  # pyright: ignore[reportAny]
    ref = torch.where(ref < seq, ref, -1)
    assert torch.equal(mine.to(torch.int64), ref), (mine, ref)


def test_sparse_attend_matches_reference() -> None:
    """The layer's per-row sparse attention equals ``qwen4.sparse_gqa@1``."""
    torch.manual_seed(2)
    b, seq, heads, kv_heads, dim, s = 3, 30, 8, 2, 16, 12
    q = torch.randn(b, heads, dim)
    k = torch.randn(b, seq, kv_heads, dim)
    v = torch.randn(b, seq, kv_heads, dim)
    idx = torch.randint(0, seq, (b, s))
    idx[0, ::3] = -1
    positions = torch.tensor([seq - 1, seq - 2, 5])
    mine = torch.stack([_qsa.sparse_attend(q[i:i + 1], k[i], v[i], idx[i:i + 1], positions[i:i + 1], kv_heads,  # pyright: ignore[reportAny]
                                           dim ** -0.5)[0] for i in range(b)])
    ref = _ops.sparse_gqa(q, k, v, idx, positions)  # pyright: ignore[reportAny]
    assert torch.allclose(mine, ref, atol=1e-5), (mine - ref).abs().max()


def test_sparsity_drops_blocks_beyond_budget() -> None:
    """Past ``topk`` visible blocks the selection keeps only ``topk`` — the sparse path drops the
    rest (the property a long-context run relies on)."""
    dim, nb, ratio, topk = 128, 3000, 4, 512          # 3000 blocks > 512 budget
    q = torch.randn(1, 4, dim)
    blocks = torch.randn(nb, dim)
    pos = torch.tensor([nb * ratio - 1])
    sel = _qsa.select_blocks(q, blocks, pos.float(), ratio, topk, dim)  # pyright: ignore[reportAny]
    kept = int((sel.to(torch.int64) >= 0).sum())
    assert kept == topk, kept

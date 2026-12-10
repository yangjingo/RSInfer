"""Correctness oracles for native Qwen4 units; not a serving model."""
import torch

def block_dequant(weight, scale, block=128):
    """E4M3 block weights, multiplicative inverse-quantization scales."""
    if weight.ndim != 2 or scale.shape != tuple((n+block-1)//block for n in weight.shape):
        raise ValueError("invalid block scale geometry")
    s = scale.float().repeat_interleave(block, 0).repeat_interleave(block, 1)
    return weight.float() * s[:weight.shape[0], :weight.shape[1]]

def expert_reference(x, ids, routing, gate_up, down, gate_scale, down_scale, block=128):
    """One routed expert per selected slot; shared expert is separate."""
    if ids.shape != routing.shape or ids.shape[0] != x.shape[0]:
        raise ValueError("routing shape mismatch")
    out = torch.zeros_like(x, dtype=torch.float32)
    for row in range(x.shape[0]):
        for slot in range(ids.shape[1]):
            e = int(ids[row, slot])
            gu = block_dequant(gate_up[e], gate_scale[e], block)
            d = block_dequant(down[e], down_scale[e], block)
            g, u = (gu @ x[row].float()).chunk(2)
            out[row] += routing[row, slot].float() * (d @ (torch.nn.functional.silu(g)*u))
    return out

def causal_sparse_reference(q, k, v, blocks, position, block=4):
    """QSA attention oracle for already-selected logical blocks, one query.
    q: [Hq,D], k/v: [T,Hkv,D]. Excludes future tokens and deduplicates blocks.
    """
    if q.shape[0] % k.shape[1] or not 0 <= position < k.shape[0]:
        raise ValueError("invalid GQA geometry or position")
    indices = sorted({i for b in blocks for i in range(int(b)*block, (int(b)+1)*block)
                      if 0 <= i <= position} | set(range(position//block*block, position+1)))
    kk = k[indices].float().repeat_interleave(q.shape[0]//k.shape[1], dim=1)
    vv = v[indices].float().repeat_interleave(q.shape[0]//k.shape[1], dim=1)
    scores = torch.einsum("hd,thd->ht", q.float(), kk) / q.shape[-1]**0.5
    return torch.einsum("ht,thd->hd", scores.softmax(-1), vv)

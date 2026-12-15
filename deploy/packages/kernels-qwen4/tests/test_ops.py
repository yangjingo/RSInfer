"""CPU differential tests for Qwen4 reference kernels."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'units'))
from kernels.qwen4 import decoder, ops


def test_fp8_tail_and_linear():
    w = torch.arange(30.).reshape(5,6).to(torch.float8_e4m3fn)
    s = torch.arange(1.,7.).reshape(3,2)
    torch.testing.assert_close(ops.block_dequant(w,torch.arange(1.,10.).reshape(3,3),2), torch.tensor([[float(w[i,j])*(1+(i//2)*3+j//2) for j in range(6)] for i in range(5)]))
    scales = torch.ones(3,3)
    x = torch.randn(4,6)
    torch.testing.assert_close(ops.fp8_linear(x,w,scales,2), x @ w.float().T)
    with pytest.raises(ValueError):
        ops.block_dequant(w,s,2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hc_mix_and_inject(dtype: torch.dtype) -> None:
    torch.manual_seed(3)
    r = torch.randn(3,4,8)
    n = (F.normalize(r, dim=-1) * 8 ** 0.5).to(dtype)
    r = r.to(dtype)
    down, up, inject = (torch.randn(shape).to(dtype) for shape in ((6, 32), (32, 6), (4, 32)))
    expected = []
    for row in n:
        activated = F.silu((down @ row.flatten()).float() / 4).to(dtype)
        gates = (up @ activated).float().sigmoid().reshape(4, 8)
        expected.append(((gates * row.float()).sum(0) / 4).to(dtype))
    mixed = ops.hc_mix(r,n,down,up)
    torch.testing.assert_close(mixed,torch.stack(expected))
    y = ops.hc_inject(r,n,mixed,inject)
    for i in range(3):
        gate = 2 * ((inject @ n[i].flatten()).float() / 4).sigmoid()
        torch.testing.assert_close(y[i], (r[i].float() + gate[:, None] * mixed[i]).to(dtype))


def test_gdn_output_gate_is_sigmoid_after_normalization() -> None:
    x = torch.tensor([[1.0, -3.0], [2.0, -2.0]], dtype=torch.bfloat16)
    z = torch.tensor([[-2.0, 0.0], [1.0, -1.0]], dtype=x.dtype)
    weight = torch.tensor([0.5, 2.0], dtype=x.dtype)
    output = decoder.gdn_output_gate(x, z, weight, 1e-6)
    value = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    expected = (value * weight.float() * z.float().sigmoid()).to(x.dtype)
    torch.testing.assert_close(output, expected)
    assert output[0, 1] != 0


def test_ngram_eos_and_row_isolation():
    contexts = torch.tensor([[0,1,2],[9,0,2],[8,0,2],[7,1,2],[0,0,2]])
    mult,sizes,offsets = torch.tensor([3,5,7]),torch.tensor([11,13,17,19]),torch.tensor([0,11,24,41])
    actual = ops.ngram_hash(contexts,mult,sizes,offsets,0)
    expected = []
    for a,b,c in contexts.tolist():
        if b == 0:
            a = 0
        mix2 = c*3 ^ b*5
        mix3 = mix2 ^ a*7
        expected.append([mix2%11,mix2%13+11,mix3%17+24,mix3%19+41])
    torch.testing.assert_close(actual,torch.tensor(expected))
    torch.testing.assert_close(actual[1],actual[2])
    torch.testing.assert_close(actual[1],actual[4])


@pytest.mark.parametrize('dilation',[1,3])
def test_ple_conv_chunk_decode_and_rollback(dilation):
    torch.manual_seed(4)
    x = torch.randn(2,13,8)
    w = torch.randn(8,1,4)
    initial = torch.zeros(2,3*dilation,8)
    whole,last = ops.ple_conv(x,initial,w,dilation)
    oracle = F.conv1d(F.pad(x.transpose(1,2),(3*dilation,0)),w,dilation=dilation,groups=8).transpose(1,2)
    torch.testing.assert_close(whole,oracle)
    y,checkpoint = ops.ple_conv(x[:,:5],initial,w,dilation)
    untouched = checkpoint.clone()
    pieces = [y]
    for t in range(5,13):
        yi,checkpoint = ops.ple_conv(x[:,t:t+1],checkpoint,w,dilation)
        pieces.append(yi)
    torch.testing.assert_close(torch.cat(pieces,1),whole)
    torch.testing.assert_close(checkpoint,last)
    replay,replay_state = ops.ple_conv(x[:,5:],untouched,w,dilation)
    torch.testing.assert_close(replay,whole[:,5:])
    torch.testing.assert_close(replay_state,last)
    assert initial.count_nonzero() == 0
    empty,same = ops.ple_conv(x[:,:0],last,w,dilation)
    assert empty.shape[1] == 0
    torch.testing.assert_close(same,last)


def test_ple_gate():
    k = torch.tensor([[[1.,1.],[-1.,-1.]]]); q = torch.ones_like(k); v = torch.tensor([[2.,3.]])
    expected = torch.sigmoid(torch.tensor([2**.25,-2**.25])).view(1,2,1)*v[:,None]
    torch.testing.assert_close(ops.ple_gate(k,q,v),expected)


def test_ple_gate_materializes_bf16_intermediates():
    generator = torch.Generator().manual_seed(33)
    key = torch.randn(2, 4, 128, generator=generator).bfloat16()
    query = torch.randn(2, 4, 128, generator=generator).bfloat16()
    value = torch.randn(2, 128, generator=generator).bfloat16()
    dot = (key * query).sum(-1, keepdim=True) / 128 ** 0.5
    expected = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid() * value[:, None]
    result = ops.ple_gate(key, query, value)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    assert not torch.equal(result, ops.ple_gate(key.float(), query.float(), value.float()).bfloat16())


@pytest.mark.parametrize('pos',[0,2,3,4,7,8,15])
def test_qsa_expansion_boundary(pos):
    blocks = torch.tensor([[0,1,2,-1]])
    ids = ops.qsa_expand(blocks,torch.tensor([pos]),4)[0]
    actual = ids[ids>=0].tolist()
    expected = [i for b in [0,1,2] if (b+1)*4<=pos+1 for i in range(b*4,(b+1)*4)]
    expected += list(range((pos+1)//4*4,pos+1))
    assert actual == expected
    assert ids[:len(actual)].tolist() == expected
    assert (ids[len(actual):] == -1).all()
    assert len(actual) == len(set(actual))


def test_sparse_gqa_against_dense_per_request():
    torch.manual_seed(8)
    q = torch.randn(3,4,8); k = torch.randn(3,12,2,8); v = torch.randn_like(k)
    ids = torch.tensor([[0,1,4,7,9,-1],[0,2,5,8,10,12],[-1,-1,-1,-1,-1,-1]])
    p = torch.tensor([7,8,-1])
    got = ops.sparse_gqa(q,k,v,ids,p)
    for i in range(2):
        j = ids[i][(ids[i]>=0)&(ids[i]<=p[i])]
        kk = k[i,j].repeat_interleave(2,1); vv = v[i,j].repeat_interleave(2,1)
        ref = (torch.einsum('hd,shd->hs',q[i],kk)/8**.5).softmax(-1)
        torch.testing.assert_close(got[i],torch.einsum('hs,shd->hd',ref,vv))
    assert got[2].count_nonzero()==0
    changed = k.clone(); changed[1] *= 200
    torch.testing.assert_close(ops.sparse_gqa(q,changed,v,ids,p)[0],got[0])

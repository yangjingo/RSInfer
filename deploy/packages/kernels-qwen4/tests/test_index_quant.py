"""Differential CPU tests; no GPU execution or real-checkpoint parity implied."""
import sys
from pathlib import Path
import torch
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'units'))
from kernels.qwen4.index_quant import quantize_rows, fp8_dynamic_linear, qsa_index_score, qsa_select
from kernels.qwen4.ops import qsa_expand

@pytest.mark.parametrize('block', [2, 4, 128])
def test_activation_fp8(block):
    x = torch.tensor([[0., 0., 0., 0., 0.], [1., -2., 3., -4., 5.]])
    q,s = quantize_rows(x,block)
    assert q.dtype == torch.float8_e4m3fn and torch.isfinite(s).all()
    ref = torch.zeros_like(x)
    for row in range(2):
        for start in range(0,5,block):
            chunk = x[row,start:start+block]
            scale = chunk.abs().max().item()/448 or 1.
            ref[row,start:start+block] = (chunk/scale).clamp(-448,448).to(torch.float8_e4m3fn).float()*scale
    torch.testing.assert_close(q.float()*s.repeat_interleave(block,1)[:,:5],ref)
    w = torch.ones(3,5).to(torch.float8_e4m3fn)
    scale = torch.ones((3+block-1)//block,(5+block-1)//block)
    torch.testing.assert_close(fp8_dynamic_linear(x,w,scale,block),ref @ w.float().T)


def test_qsa_score_and_select():
    q = torch.tensor([[[1.,0.],[0.,1.]],[[2.,0.],[0.,-1.]]])
    k = torch.tensor([[[1.,2.],[-1.,1.],[100.,100.]],[[3.,1.],[-1.,-2.],[100.,-100.]]])
    score = qsa_index_score(q,k)
    oracle = torch.tensor([[3.,1.,200.],[6.,2.,300.]])/2**0.5
    torch.testing.assert_close(score,oracle)
    ids = qsa_select(score,torch.tensor([8,2]),4,4)
    torch.testing.assert_close(ids,torch.tensor([[0,1,-1,-1],[-1,-1,-1,-1]],dtype=torch.int32))
    tokens = qsa_expand(ids,torch.tensor([8,2]),4)
    assert tokens[0,:9].tolist() == list(range(9))
    assert tokens[1,:3].tolist() == [0,1,2]
    assert (tokens[1,3:]==-1).all()


def test_qsa_empty_and_ties():
    assert qsa_select(torch.empty(2,0),torch.tensor([0,7]),4,3).tolist()==[[-1,-1,-1],[-1,-1,-1]]
    assert qsa_select(torch.ones(1,5),torch.tensor([15]),4,2).tolist()==[[0,1]]
    assert qsa_select(torch.tensor([[1.,3.,5.]]),torch.tensor([3]),4,2).tolist()==[[0,-1]]


def test_empty_activation_rows():
    x = torch.empty(0,5)
    q,s = quantize_rows(x,4)
    assert q.shape == (0,5) and s.shape == (0,2)
    w = torch.ones(3,5).to(torch.float8_e4m3fn)
    assert fp8_dynamic_linear(x,w,torch.ones(1,2),4).shape == (0,3)

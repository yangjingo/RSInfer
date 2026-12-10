import importlib.util
from pathlib import Path
import pytest
import torch

spec = importlib.util.spec_from_file_location("qwen4_reference", Path(__file__).with_name("reference.py"))
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)

def test_block_dequant_tail():
    w = torch.ones(3, 5).to(torch.float8_e4m3fn)
    s = torch.tensor([[2., 3., 4.], [5., 6., 7.]])
    torch.testing.assert_close(ref.block_dequant(w,s,2), torch.tensor([[2.,2.,3.,3.,4.],[2.,2.,3.,3.,4.],[5.,5.,6.,6.,7.]]))

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU unavailable"))])
def test_sparse_causal(device):
    q = torch.zeros(4,2,device=device)
    k = torch.zeros(12,2,2,device=device)
    v = torch.arange(12.,device=device)[:,None,None].expand_as(k)
    result = ref.causal_sparse_reference(q,k,v,[0,0,2],5)
    torch.testing.assert_close(result, torch.full_like(q,2.5))

def test_routed_expert():
    x=torch.ones(1,2)
    gu=torch.ones(1,4,2).to(torch.float8_e4m3fn)
    d=torch.ones(1,2,2).to(torch.float8_e4m3fn)
    y=ref.expert_reference(x,torch.tensor([[0]]),torch.ones(1,1),gu,d,torch.ones(1,2,1),torch.ones(1,1,1),2)
    torch.testing.assert_close(y,torch.full_like(x, 4*torch.nn.functional.silu(torch.tensor(2.)).item()))

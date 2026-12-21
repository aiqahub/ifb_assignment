import pytest
import torch
from flash_attention.reference import dense_attention
from flash_attention.triton_forward import flash_attention

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")

@pytest.mark.parametrize("n",[1,17,32,33,65,129,257])
@pytest.mark.parametrize("d",[32,64,128])
@pytest.mark.parametrize("causal",[False,True])
@pytest.mark.parametrize("norm",[False,True])
def test_gpu(n,d,causal,norm):
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    q,k,v=[torch.randn((2,2,n,d),device="cuda",dtype=torch.float16) for _ in range(3)]
    expected,el=dense_attention(q,k,v,causal,True)
    actual,al=flash_attention(q,k,v,causal,True,normalize_each=norm)
    without_lse=flash_attention(q,k,v,causal,False,normalize_each=norm)
    torch.testing.assert_close(actual.float(),expected,atol=3e-3,rtol=2e-2)
    torch.testing.assert_close(without_lse.float(),expected,atol=3e-3,rtol=2e-2)
    torch.testing.assert_close(al,el,atol=2e-3,rtol=1e-3)

def test_causal_skip():
    torch.manual_seed(42)
    q,k,v=[torch.randn((1,2,65,64),device="cuda",dtype=torch.float16) for _ in range(3)]
    torch.testing.assert_close(
        flash_attention(q,k,v,True,skip_future=True),
        flash_attention(q,k,v,True,skip_future=False),
        atol=3e-3,rtol=2e-2
    )

def test_future_invariance():
    torch.manual_seed(42)
    q,k,v=[torch.randn((1,1,65,32),device="cuda",dtype=torch.float16) for _ in range(3)]
    a=flash_attention(q,k,v,True)
    v[:,:,40:,:]=v[:,:,40:,:]*10
    b=flash_attention(q,k,v,True)
    torch.testing.assert_close(a[:,:,:40],b[:,:,:40],atol=3e-3,rtol=2e-2)

def test_constant_values():
    q,k,v=[torch.randn((1,1,33,32),device="cuda",dtype=torch.float16) for _ in range(3)]
    v.fill_(1)
    torch.testing.assert_close(flash_attention(q,k,v,True),v,atol=3e-3,rtol=2e-2)


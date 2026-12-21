import pytest
import torch
from flash_attention.reference import dense_attention,online_attention

@pytest.mark.parametrize("n",[1,3,17,65])
@pytest.mark.parametrize("causal",[False,True])
@pytest.mark.parametrize("tile",[(1,7),(7,11),(32,64)])
def test_reference(n,causal,tile):
    g=torch.Generator().manual_seed(42)
    q,k,v=[torch.randn((1,2,n,16),generator=g,dtype=torch.float64) for _ in range(3)]
    a,al=dense_attention(q,k,v,causal,True)
    b,bl=online_attention(q,k,v,causal,*tile,return_lse=True)
    torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(al,bl,atol=1e-10,rtol=1e-10)


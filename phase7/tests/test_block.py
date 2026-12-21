import copy
import pytest
import torch
from phase7 import CausalSelfAttention, TransformerBlock


def test_block_cpu_shape_and_parameters():
    block=TransformerBlock().eval()
    x=torch.randn(2,9,256)
    with torch.inference_mode():
        out=block(x)
        assert out.shape==x.shape and torch.isfinite(out).all()
    assert sum(p.numel() for p in block.parameters())==787456


def test_triton_rejects_training_and_cpu():
    layer=CausalSelfAttention(backend="triton")
    x=torch.randn(1,8,256)
    with pytest.raises(RuntimeError,match="forward-only"):
        layer(x)
    layer.eval()
    with torch.inference_mode(), pytest.raises(ValueError,match="CUDA FP16"):
        layer(x)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
@pytest.mark.parametrize("n",[128,1024])
def test_attention_and_block_backend_equivalence(n):
    torch.manual_seed(42)
    ref=TransformerBlock().cuda().half().eval()
    custom=copy.deepcopy(ref)
    custom.attention.backend="triton"
    x=torch.randn(1,n,256,device="cuda",dtype=torch.float16)
    with torch.inference_mode():
        torch.testing.assert_close(custom.attention(x),ref.attention(x),atol=3e-3,rtol=2e-2)
        actual=custom(x)
        expected=ref(x)
        torch.testing.assert_close(actual,expected,atol=4e-3,rtol=2e-2)
        assert actual.shape==x.shape and torch.isfinite(actual).all()


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA required")
def test_custom_block_causal_prefix():
    torch.manual_seed(42)
    block=TransformerBlock(backend="triton").cuda().half().eval()
    x=torch.randn(1,128,256,device="cuda",dtype=torch.float16)
    with torch.inference_mode():
        first=block(x)
        x[:,64:]=torch.randn_like(x[:,64:])
        second=block(x)
        torch.testing.assert_close(first[:,:64],second[:,:64],atol=4e-3,rtol=2e-2)

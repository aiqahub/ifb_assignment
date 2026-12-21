import pytest
import torch

from phase7.attention import AttentionConfig, CausalSelfAttention


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_attention_layer(device):
    torch.manual_seed(42)
    dtype = torch.float16 if device == "cuda" else torch.float32
    layer = CausalSelfAttention().to(device=device, dtype=dtype).eval()
    x = torch.randn(2, 17, 256, device=device, dtype=dtype)
    with torch.inference_mode():
        q, k, v = layer.project_qkv(x)
        assert all(t.shape == (2, 4, 17, 64) and t.is_contiguous() for t in (q, k, v))
        scores = q.float() @ k.float().transpose(-2, -1) / 8
        future = torch.ones(17, 17, device=device, dtype=torch.bool).triu(1)
        expected_heads = scores.masked_fill(future, -torch.inf).softmax(dim=-1) @ v.float()
        expected = layer.out_proj(layer.combine_heads(expected_heads.to(dtype)))
        actual = layer(x)
        assert actual.shape == x.shape
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_causal_prefix(device):
    torch.manual_seed(42)
    dtype = torch.float16 if device == "cuda" else torch.float32
    layer = CausalSelfAttention().to(device=device, dtype=dtype).eval()
    x = torch.randn(1, 8, 256, device=device, dtype=dtype)
    with torch.inference_mode():
        y = layer(x)
        x[:, 4:] = torch.randn_like(x[:, 4:])
        changed = layer(x)
        torch.testing.assert_close(y[:, :4], changed[:, :4], atol=2e-3, rtol=2e-2)


def test_invalid_config_and_shape():
    with pytest.raises(ValueError):
        AttentionConfig(d_model=256, num_heads=3)
    layer = CausalSelfAttention()
    with pytest.raises(ValueError):
        layer(torch.randn(1, 8, 255))

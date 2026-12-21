from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from flash_attention import dense_attention, flash_attention_tuned
from flash_attention.configs import select_config


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("n,causal,expected", [
    (128, False, (32,64,4,2)), (128, True, (32,64,4,2)),
    (256, False, (64,32,4,3)), (256, True, (64,32,4,3)),
    (512, False, (64,64,4,3)), (512, True, (64,32,4,3)),
    (1024, False, (64,64,4,3)), (1024, True, (64,64,4,3)),
    (2048, False, (64,32,2,2)), (2048, True, (64,64,4,3)),
    (4096, False, (64,32,4,3)), (4096, True, (64,64,4,3)),
])
def test_config_selection(n,causal,expected,return_lse):
    q = SimpleNamespace(is_cuda=True, dtype=torch.float16,
                        shape=(1, 4, n, 64), device="cuda:0")
    if not return_lse:
        expected = {
            (128,False): (64,64,4,3), (128,True): (64,64,4,3),
            (1024,True): (64,64,4,2), (4096,False): (64,32,2,2),
        }.get((n,causal),expected)
    with patch("torch.cuda.get_device_name", return_value="NVIDIA GeForce RTX 2050"):
        assert select_config(q, causal, return_lse) == dict(zip(("bm","bn","num_warps","num_stages"),expected))


@pytest.mark.parametrize("shape,dtype,is_cuda,gpu", [
    ((1,4,513,64), torch.float16, True, "NVIDIA GeForce RTX 2050"),
    ((2,4,1024,64), torch.float16, True, "NVIDIA GeForce RTX 2050"),
    ((1,8,1024,64), torch.float16, True, "NVIDIA GeForce RTX 2050"),
    ((1,4,1024,128), torch.float16, True, "NVIDIA GeForce RTX 2050"),
    ((1,4,1024,64), torch.float32, True, "NVIDIA GeForce RTX 2050"),
    ((1,4,1024,64), torch.float16, False, "NVIDIA GeForce RTX 2050"),
    ((1,4,1024,64), torch.float16, True, "Other GPU"),
])
def test_config_fallback(shape,dtype,is_cuda,gpu):
    q = SimpleNamespace(is_cuda=is_cuda, dtype=dtype, shape=shape, device="cuda:0")
    with patch("torch.cuda.get_device_name", return_value=gpu):
        for causal in (False,True):
            for return_lse in (False,True):
                assert select_config(q, causal, return_lse) == dict(bm=32, bn=32, num_warps=4, num_stages=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n", [128, 256, 512, 513, 1024, 2048, 4096])
@pytest.mark.parametrize("causal", [False, True])
def test_tuned_gpu(n, causal):
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    q,k,v = [torch.randn((1,4,n,64), device="cuda", dtype=torch.float16) for _ in range(3)]
    expected, el = dense_attention(q,k,v,causal,True)
    actual, al = flash_attention_tuned(q,k,v,causal,True)
    without_lse = flash_attention_tuned(q,k,v,causal)
    torch.testing.assert_close(actual.float(), expected, atol=3e-3, rtol=2e-2)
    torch.testing.assert_close(without_lse.float(), expected, atol=3e-3, rtol=2e-2)
    torch.testing.assert_close(al, el, atol=2e-3, rtol=1e-3)

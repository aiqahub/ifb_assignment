"""Host-side allocation and launch contract, independent of GPU compilation."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from flash_attention.triton_forward import flash_attention


@pytest.mark.parametrize("store", [False, True])
def test_optional_lse_allocation(store):
    q = SimpleNamespace(shape=(1,4,128,64), is_cuda=True, dtype=torch.float16,
                        device="cuda:0", is_contiguous=lambda: True)
    out, lse = object(), object()
    with (patch("flash_attention.triton_forward.validate"),
          patch("torch.empty_like", return_value=out) as empty_like,
          patch("torch.empty", return_value=lse) as empty,
          patch("torch.cuda.device"),
          patch("flash_attention.triton_forward._kernel", new_callable=MagicMock) as kernel):
        result = flash_attention(q,q,q,return_lse=store)
        empty_like.assert_called_once_with(q)
        if store:
            empty.assert_called_once_with((1,4,128),device=q.device,dtype=torch.float32)
            assert result == (out,lse)
        else:
            empty.assert_not_called()
            assert result is out
        args, kwargs = kernel.__getitem__.return_value.call_args
        assert args[4] is (lse if store else None)
        assert args[-1] is store

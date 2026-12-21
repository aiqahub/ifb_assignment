from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from phase7.pretrained import repeat_kv_for_query_heads,qwen_flash_forward,tokenize_question,validate_causal_mask


def test_gqa_head_mapping():
    q=torch.zeros(1,14,3,64)
    k=torch.stack((torch.ones(3,64),torch.full((3,64),2.))).unsqueeze(0)
    v=k*10
    _,ke,ve=repeat_kv_for_query_heads(q,k,v)
    assert ke.shape==ve.shape==q.shape
    assert ke.is_contiguous() and ve.is_contiguous()
    assert ke[0,:,0,0].tolist()==[1]*7+[2]*7
    assert ve[0,:,0,0].tolist()==[10]*7+[20]*7


def test_gqa_expansion_matches_torch_grouped_attention():
    torch.manual_seed(42)
    q=torch.randn(1,14,13,64)
    k,v=[torch.randn(1,2,13,64) for _ in range(2)]
    expanded=repeat_kv_for_query_heads(q,k,v)
    expected=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
    actual=F.scaled_dot_product_attention(*expanded,is_causal=True)
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-4)


def test_gqa_rejects_unequal_lengths():
    q=torch.zeros(1,14,1,64)
    k=torch.zeros(1,2,3,64)
    with pytest.raises(ValueError):
        repeat_kv_for_query_heads(q,k,k)


def test_adapter_rejects_explicit_mask_and_training():
    m=SimpleNamespace(training=False,is_causal=True)
    q=torch.zeros(1,14,3,64)
    k=torch.zeros(1,2,3,64)
    with pytest.raises(RuntimeError,match="forward-only"):
        qwen_flash_forward(m,q,k,k,None)
    with torch.inference_mode(), pytest.raises(ValueError,match="explicit mask"):
        qwen_flash_forward(m,q,k,k,torch.ones(1,1,3,3,dtype=torch.bool))


def test_canonical_causal_mask():
    allowed=torch.ones(1,1,168,168,dtype=torch.bool).tril()
    validate_causal_mask(None,168)
    validate_causal_mask(allowed,168)
    validate_causal_mask(torch.zeros_like(allowed,dtype=torch.float32).masked_fill(~allowed,-torch.inf),168)


def test_noncausal_padding_and_additive_bias_rejected():
    allowed=torch.ones(1,1,4,4,dtype=torch.bool).tril()
    padding=allowed.clone()
    padding[:,:,:,0]=False
    with pytest.raises(ValueError,match="explicit mask"):
        validate_causal_mask(padding,4)
    with pytest.raises(ValueError,match="explicit mask"):
        validate_causal_mask(torch.ones_like(allowed),4)
    additive=torch.zeros_like(allowed,dtype=torch.float32).masked_fill(~allowed,-torch.inf)
    additive[0,0,3,0]=0.1
    with pytest.raises(ValueError,match="explicit mask"):
        validate_causal_mask(additive,4)
    with pytest.raises(ValueError,match="explicit mask shape"):
        validate_causal_mask(allowed,3)


def test_tokenizer_contract_with_stub():
    class Stub:
        def apply_chat_template(self,messages,tokenize,add_generation_prompt):
            assert not tokenize and add_generation_prompt
            assert "CREATE TABLE employees" in messages[0]["content"]
            return "rendered prompt"
        def __call__(self,text,add_special_tokens,return_tensors):
            assert text=="rendered prompt" and not add_special_tokens and return_tensors=="pt"
            return SimpleNamespace(input_ids=torch.tensor([[1,2]]),attention_mask=torch.ones(1,2))
    rendered,ids=tokenize_question(Stub(),"List employees")
    assert rendered=="rendered prompt" and ids.shape==(1,2)

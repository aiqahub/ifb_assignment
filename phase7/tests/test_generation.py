from types import SimpleNamespace
import pytest
import torch
from phase7.generation import (buffer_length,make_buffer,buffered_logits,greedy_generate,extract_sql_candidate)


def test_buffer_length_and_prefix():
    ids=torch.tensor([[1,2,3]])
    buffer=make_buffer(ids,2,9)
    assert buffer.shape==(1,32)
    assert buffer[0,:3].tolist()==[1,2,3]
    assert (buffer[:,3:]==9).all()
    assert buffer_length(168,80)==256
    with pytest.raises(ValueError):
        buffer_length(2048,1)


def test_greedy_stops_and_reads_prefix_not_filler():
    class Model:
        training=False
        generation_config=SimpleNamespace(eos_token_id=[9])
        calls=[]
        def __call__(self,input_ids,use_cache,logits_to_keep):
            assert not use_cache and input_ids.shape==(1,32)
            pos=logits_to_keep.item()
            self.calls.append((pos,input_ids[0,:pos+1].tolist()))
            token={2:4,3:5,4:9}[pos]
            logits=torch.zeros(1,1,10)
            logits[0,0,token]=10
            return SimpleNamespace(logits=logits)
    class Tok:
        def decode(self,ids,**kwargs):
            assert ids==[4,5]
            return "```sql\nSELECT 1;\n```"
    model=Model()
    first=[]
    result=greedy_generate(model,Tok(),torch.tensor([[1,2,3]]),5,on_first_token=first.append)
    assert first==[4]
    assert result.token_ids==(4,5) and result.steps==3 and result.stop_reason=="eos"
    assert result.sql_candidate=="SELECT 1;"
    assert model.calls==[(2,[1,2,3]),(3,[1,2,3,4]),(4,[1,2,3,4,5])]


def test_causal_suffix_invariance_small_qwen():
    hf=pytest.importorskip("transformers")
    torch.manual_seed(42)
    config=hf.Qwen2Config(vocab_size=32,hidden_size=128,intermediate_size=256,
                          num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1)
    config._attn_implementation="sdpa"
    model=hf.Qwen2ForCausalLM(config).eval()
    ids=torch.tensor([[1,2,3,4]])
    with torch.inference_mode():
        ref=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[:,0,:]
        buffer=make_buffer(ids,4,5)
        a=buffered_logits(model,buffer,4)
        buffer[:,4:]=torch.randint(0,32,buffer[:,4:].shape)
        b=buffered_logits(model,buffer,4)
    torch.testing.assert_close(a,ref,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(b,ref,atol=1e-6,rtol=1e-5)


def test_sql_fences_and_raw_text():
    assert extract_sql_candidate("```sql\nSELECT 1;\n```")=="SELECT 1;"
    assert extract_sql_candidate("SELECT 1;")=="SELECT 1;"
    assert extract_sql_candidate("```sql\nSELECT 1;")=="```sql\nSELECT 1;"

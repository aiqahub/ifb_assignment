"""Lesson 7.8: greedy SQL generation without a KV cache.

Use a constant-size right-filled causal sequence, and request logits only at
the last real position. Future filler positions cannot influence that prefix.
No padding mask is discarded: the model deliberately attends causally to the
whole buffer. We never read logits from the filler suffix.
"""
from dataclasses import dataclass
import re
import torch


@dataclass(frozen=True)
class GenerationResult:
    text: str
    sql_candidate: str
    token_ids: tuple
    steps: int
    stop_reason: str


def buffer_length(prompt_length,max_new_tokens):
    if prompt_length < 1 or max_new_tokens < 1 or prompt_length+max_new_tokens > 2048:
        raise ValueError("Prompt and generation budget must fit within 2048 tokens")
    return max(32,1<<(prompt_length+max_new_tokens-1).bit_length())


def extract_sql_candidate(text):
    """Remove an entire SQL/plain Markdown fence; do not execute or sanitize SQL."""
    text=text.strip()
    match=re.fullmatch(r"```(?:sql|sqlite)?[ \t]*\r?\n(.*?)\r?\n?```",text,re.IGNORECASE|re.DOTALL)
    return match.group(1).strip() if match else text


@torch.inference_mode()
def buffered_logits(model,buffer,real_length):
    if buffer.ndim!=2 or buffer.shape[0]!=1 or not 1<=real_length<=buffer.shape[1]<=2048:
        raise ValueError("Expected one causal buffer and a valid real prefix length")
    if model.training:
        raise RuntimeError("Call model.eval() first")
    index=torch.tensor([real_length-1],device=buffer.device,dtype=torch.long)
    output=model(input_ids=buffer,use_cache=False,logits_to_keep=index)
    return output.logits[:,0,:]


def make_buffer(ids,max_new_tokens,filler_id):
    if ids.ndim!=2 or ids.shape[0]!=1 or ids.dtype!=torch.long:
        raise ValueError("Expected exactly one rank-two token-ID sequence")
    n=ids.shape[1]
    buffer=torch.full((1,buffer_length(n,max_new_tokens)),int(filler_id),device=ids.device,dtype=torch.long)
    buffer[:,:n].copy_(ids)
    return buffer


def eos_ids(model,tokenizer):
    eos=model.generation_config.eos_token_id
    if eos is None:
        eos=tokenizer.eos_token_id
    return set(eos if isinstance(eos,(list,tuple)) else [eos])-{None}


@torch.inference_mode()
def greedy_generate(model,tokenizer,ids,max_new_tokens=80,*,on_first_token=None):
    """Return a candidate only. No database access or claim of SQL validity."""
    stops=eos_ids(model,tokenizer)
    if not stops:
        raise ValueError("No EOS token configured")
    buffer=make_buffer(ids,max_new_tokens,min(stops))
    real_length=ids.shape[1]
    generated=[]
    steps=0
    reason="max_new_tokens"
    for _ in range(max_new_tokens):
        scores=buffered_logits(model,buffer,real_length)
        if not torch.isfinite(scores).all().item():
            raise RuntimeError("Non-finite next-token logits")
        token=int(scores.argmax(dim=-1).item())
        steps+=1
        if token in stops:
            reason="eos"
            break
        generated.append(token)
        if len(generated)==1 and on_first_token is not None:
            on_first_token(token)
        buffer[0,real_length]=token
        real_length+=1
    text=tokenizer.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return GenerationResult(text,extract_sql_candidate(text),tuple(generated),steps,reason)

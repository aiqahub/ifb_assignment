"""Lesson 7.7: Qwen2.5-Coder tokenizer/model and guarded GQA adapter.

This adapter supports only a single, unpadded, full-sequence causal inference
request without KV cache. It preserves Qwen's own projections, RoPE, norms,
MLP and output projection. Transformers is imported only when needed.
"""
import math
import torch

from .text2sql_data import build_prompt

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
BACKEND_NAME = "lesson_flash_forward"
TRANSFORMERS_VERSION = "4.57.1"
ADAPTER_REVISION = "causal-mask-verified-v2"


def repeat_kv_for_query_heads(query,key,value):
    """Expand grouped KV heads in the same contiguous groups as Qwen GQA."""
    if query.ndim != 4 or key.ndim != 4 or value.shape != key.shape:
        raise ValueError("Expected Q/K/V rank-four tensors with equal K/V shapes")
    b,h,n,d = query.shape
    kb,kh,kn,kd = key.shape
    if (b,n,d) != (kb,kn,kd) or kh < 1 or h % kh:
        raise ValueError("Expected equal batch/sequence/head dimensions and divisible head counts")
    if any(t.device != query.device or t.dtype != query.dtype for t in (key,value)):
        raise ValueError("Q/K/V must have matching dtype and device")
    groups = h // kh
    return (query.contiguous(),key.repeat_interleave(groups,dim=1).contiguous(),
            value.repeat_interleave(groups,dim=1).contiguous())


def validate_causal_mask(mask,n):
    """Permit only the exact ordinary causal mask already enforced by our kernel.

    SDPA bool masks use True for allowed positions. Additive floating masks
    must be exactly 0 for allowed positions and -inf for blocked positions.
    Never silently drop padding, packed-sequence or custom attention masks.
    """
    if mask is None:
        return
    if not isinstance(mask,torch.Tensor) or tuple(mask.shape)!=(1,1,n,n):
        raise ValueError("Unsupported explicit mask shape; expected [1,1,N,N]")
    allowed=torch.ones((1,1,n,n),device=mask.device,dtype=torch.bool).tril()
    if mask.dtype==torch.bool:
        valid=torch.equal(mask,allowed)
    elif mask.is_floating_point():
        expected=torch.zeros_like(mask).masked_fill(~allowed,-torch.inf)
        valid=torch.equal(mask,expected)
    else:
        valid=False
    if not valid:
        raise ValueError("Unsupported explicit mask: only the exact lower-triangular causal mask is supported")


def qwen_flash_forward(module,query,key,value,attention_mask,dropout=0.0,scaling=None,sliding_window=None,**kwargs):
    """HF v4.57.1 attention callback; return [B,N,H,D] plus optional weights."""
    if module.training or torch.is_grad_enabled():
        raise RuntimeError("Our attention is forward-only; use eval/inference_mode")
    if not getattr(module,"is_causal",False) or kwargs.get("is_causal") is False:
        raise ValueError("Only causal attention is supported")
    if query.ndim != 4 or query.shape[0] != 1 or query.shape[-1] not in (32,64,128):
        raise ValueError("Expected single-batch query with supported head dimension")
    validate_causal_mask(attention_mask,query.shape[2])
    if dropout != 0.0 or sliding_window is not None or kwargs.get("softcap") is not None:
        raise ValueError("Dropout, sliding windows and score soft-capping are unsupported")
    if kwargs.get("output_attentions"):
        raise ValueError("Attention weights are not materialized")
    if not query.is_cuda or query.dtype != torch.float16:
        raise ValueError("Custom attention requires CUDA FP16")
    if scaling is not None and not math.isclose(scaling,query.shape[-1]**-0.5,rel_tol=1e-6):
        raise ValueError("Unexpected score scaling")
    q,k,v = repeat_kv_for_query_heads(query,key,value)
    from flash_attention import flash_attention_tuned
    context = flash_attention_tuned(q,k,v,causal=True)
    return context.transpose(1,2).contiguous(),None


def require_transformers():
    try:
        import transformers
    except ImportError as exc:
        raise RuntimeError("Install phase7/pretrained_requirements.txt in the existing virtual environment") from exc
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(f"This adapter targets transformers=={TRANSFORMERS_VERSION}; found {transformers.__version__}")
    return transformers


def register_backend():
    """Register an SDPA mask formatter that verifies a canonical mask once."""
    require_transformers()
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask
    calls = {"count":0}
    def counted(*args,**kwargs):
        output = qwen_flash_forward(*args,**kwargs)
        calls["count"] += 1
        return output
    def checked_mask(batch_size,cache_position,kv_length,kv_offset=0,**kwargs):
        n=cache_position.numel()
        if batch_size!=1 or kv_length!=n or kv_offset!=0:
            raise ValueError("Only one full-sequence causal request without KV cache is supported")
        if not torch.equal(cache_position,torch.arange(n,device=cache_position.device,dtype=cache_position.dtype)):
            raise ValueError("Only standard zero-based cache positions are supported")
        mask=sdpa_mask(batch_size=batch_size,cache_position=cache_position,kv_length=kv_length,
                       kv_offset=kv_offset,**kwargs)
        if mask is not None:
            # This registered formatter is called before the decoder layers.
            # Once verified, avoid carrying or rechecking a redundant mask.
            validate_causal_mask(mask,n)
        return None
    AttentionInterface.register(BACKEND_NAME,counted)
    AttentionMaskInterface.register(BACKEND_NAME,checked_mask)
    return calls


def tokenize_question(tokenizer,question):
    """Use the pretrained tokenizer's chat template rather than handmade IDs."""
    messages = [{"role":"user","content":build_prompt(question)}]
    rendered = tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    batch = tokenizer(rendered,add_special_tokens=False,return_tensors="pt")
    if batch.input_ids.shape[0] != 1 or not bool(batch.attention_mask.all().item()):
        raise ValueError("Only one unpadded prompt is supported")
    return rendered,batch.input_ids


def load_pretrained(local_files_only=False):
    hf = require_transformers()
    tokenizer = hf.AutoTokenizer.from_pretrained(MODEL_ID,trust_remote_code=False,local_files_only=local_files_only)
    model = hf.AutoModelForCausalLM.from_pretrained(
        MODEL_ID,dtype=torch.float16,attn_implementation="sdpa",use_safetensors=True,
        trust_remote_code=False,local_files_only=local_files_only)
    if model.config.model_type != "qwen2" or getattr(model.config,"use_sliding_window",False):
        raise ValueError("Unexpected pretrained model architecture")
    return tokenizer,model.cuda().eval()


@torch.inference_mode()
def last_logits(model,input_ids):
    """Full-sequence forward; never create/use cache or an explicit padding mask."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not 1 <= input_ids.shape[1] <= 2048:
        raise ValueError("Expected one unpadded sequence of 1–2048 tokens")
    if model.training:
        raise RuntimeError("Call model.eval() first")
    return model(input_ids=input_ids.cuda(),use_cache=False,logits_to_keep=1).logits[:, -1, :]

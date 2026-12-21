"""Lessons 7.1–7.4: causal multi-head attention with interchangeable backends."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AttentionConfig:
    d_model: int = 256
    num_heads: int = 4

    def __post_init__(self):
        if self.d_model <= 0 or self.num_heads <= 0 or self.d_model % self.num_heads:
            raise ValueError("d_model and num_heads must be positive; num_heads must divide d_model")

    @property
    def head_dim(self):
        return self.d_model // self.num_heads


class CausalSelfAttention(nn.Module):
    """X [B,N,d_model] -> Y [B,N,d_model] with an isolated attention backend.

    PyTorch SDPA is the reference; Triton is a forward-only inference backend. No padding mask,
    cross-attention or KV cache. Projection weights are ordinary nn.Linear
    parameters; newly initialized weights do not implement a trained SQL model.
    """

    def __init__(self, config=AttentionConfig(), backend="sdpa"):
        super().__init__()
        if backend not in ("sdpa", "triton"):
            raise ValueError("backend must be 'sdpa' or 'triton'")
        self.backend = backend
        self.config = config
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def _split_heads(self, x):
        b, n, _ = x.shape
        return x.reshape(b, n, self.config.num_heads, self.config.head_dim).transpose(1, 2).contiguous()

    def project_qkv(self, x):
        """Apply linear projections and return contiguous [B,H,N,D] tensors."""
        if x.ndim != 3 or x.shape[-1] != self.config.d_model or x.shape[0] < 1 or x.shape[1] < 1:
            raise ValueError("Expected nonempty [B,N,d_model] input")
        return tuple(self._split_heads(proj(x)) for proj in (self.q_proj, self.k_proj, self.v_proj))

    def attend(self, q, k, v):
        """Both paths consume identical projected Q/K/V representations."""
        if self.backend == "triton":
            if self.training or torch.is_grad_enabled():
                raise RuntimeError("Triton backend is forward-only; use eval() and inference_mode()")
            if not q.is_cuda or q.dtype != torch.float16 or q.shape[-1] not in (32,64,128):
                raise ValueError("Triton backend requires CUDA FP16 and head_dim in {32,64,128}")
            from flash_attention import flash_attention_tuned
            return flash_attention_tuned(q,k,v,causal=True)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)

    def combine_heads(self, context):
        b, _, n, _ = context.shape
        return context.transpose(1, 2).contiguous().reshape(b, n, self.config.d_model)

    def forward(self, x):
        q, k, v = self.project_qkv(x)
        context = self.attend(q, k, v)
        merged = self.combine_heads(context)
        return self.out_proj(merged)

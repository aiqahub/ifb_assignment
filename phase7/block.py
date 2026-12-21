"""Lesson 7.5: one pre-normalized decoder-only Transformer block."""
from torch import nn
from .attention import AttentionConfig, CausalSelfAttention


class TransformerBlock(nn.Module):
    """No position encoding or token embedding here; input is hidden states."""

    def __init__(self, config=AttentionConfig(), backend="sdpa", expansion=4):
        super().__init__()
        if not isinstance(expansion,int) or expansion < 1:
            raise ValueError("expansion must be a positive integer")
        d = config.d_model
        self.norm1 = nn.LayerNorm(d)
        self.attention = CausalSelfAttention(config,backend=backend)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d,expansion*d,bias=False),
            nn.GELU(),
            nn.Linear(expansion*d,d,bias=False),
        )

    def forward(self,x):
        x = x + self.attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

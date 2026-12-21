"""Lessons 7.3–7.5: compare identical Transformer block weights."""
import argparse
import copy
import torch

from .block import TransformerBlock


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--length",type=int,default=128)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args()
    if args.length < 1:
        p.error("length must be positive")
    torch.manual_seed(42)
    dtype=torch.float16 if args.device=="cuda" else torch.float32
    ref=TransformerBlock().to(device=args.device,dtype=dtype).eval()
    x=torch.randn(1,args.length,256,device=args.device,dtype=dtype)
    with torch.inference_mode():
        normalized=ref.norm1(x)
        q,k,v=ref.attention.project_qkv(normalized)
        context=ref.attention.attend(q,k,v)
        merged=ref.attention.combine_heads(context)
        attn=ref.attention.out_proj(merged)
        residual=x+attn
        ff_hidden=ref.ffn[0](ref.norm2(residual))
        expected=ref(x)
        for name,t in [("Input",x),("Q/K/V (each)",q),("Head context",context),
                       ("Merged heads",merged),("Attention output",attn),
                       ("FFN hidden",ff_hidden),("Block output",expected)]:
            print(f"{name:18s}: {tuple(t.shape)}")
        print(f"Block parameters: {sum(p.numel() for p in ref.parameters()):,}")
        if args.device=="cuda":
            custom=copy.deepcopy(ref)
            custom.attention.backend="triton"
            actual=custom(x)
            torch.testing.assert_close(actual,expected,atol=4e-3,rtol=2e-2)
            print("SDPA vs custom Triton: PASS")
            print(f"Max absolute block output difference: {(actual.float()-expected.float()).abs().max().item():.8f}")
        else:
            print("CPU reference only; custom kernel requires CUDA FP16")


if __name__ == "__main__":
    main()

"""Execute the Lesson 7.1 shape walkthrough with deterministic sample inputs."""
import argparse

import torch

from .attention import AttentionConfig, CausalSelfAttention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--length", type=int, default=8)
    args = parser.parse_args()
    if args.length <= 0:
        parser.error("length must be positive")
    torch.manual_seed(42)
    config = AttentionConfig(d_model=256, num_heads=4)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    layer = CausalSelfAttention(config).to(device=args.device, dtype=dtype).eval()
    x = torch.randn(1, args.length, config.d_model, device=args.device, dtype=dtype)
    with torch.inference_mode():
        q, k, v = layer.project_qkv(x)
        context = layer.attend(q, k, v)
        merged = layer.combine_heads(context)
        output = layer(x)
    print(f"Backend: PyTorch SDPA | device: {args.device} | dtype: {dtype}")
    for name, tensor in [("Input X", x), ("Q", q), ("K", k), ("V", v),
                         ("Head context", context), ("Merged heads", merged), ("Final output", output)]:
        print(f"{name:14s}: {tuple(tensor.shape)}")
    print(f"All finite: {torch.isfinite(output).all().item()}")
    print(f"Attention projection parameters: {sum(p.numel() for p in layer.parameters()):,}")


if __name__ == "__main__":
    main()

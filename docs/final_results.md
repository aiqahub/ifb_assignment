# FlashAttention forward pass — final validation

## Scope and environment

Forward-only FA2-inspired Triton implementation of mathematically exact scaled dot-product attention (subject to floating-point rounding). NVIDIA RTX 2050, Ampere SM 8.6, 4 GiB, Windows, PyTorch 2.9.1+cu128, Triton 3.5.1. Benchmark workload: contiguous FP16 `[1,4,N,64]`, N=128–4096, causal and non-causal. Q/K/V projections are not included in the attention benchmark.

The implementation fuses tiled score calculation, numerically stable base-2 online softmax and value accumulation with FP32 accumulators, deferred output normalization, future-tile skipping in causal mode, and optional natural-log LSE output. The FA1-style recurrence is an ablation, not the original FA1 kernel. The two measured configuration tables distinguish LSE-enabled and forward-only specializations; other supported shapes use a baseline launch configuration. No online search is performed at inference time.

## Correctness and tuning

- Final regression: **164 tests passed**, including actual GPU tests and host-side dispatch checks. This includes the user's prior 152-test suite plus 12 additional specialization-dispatch checks.
- LSE-enabled sweep: 120 passing configuration evaluations (`results/tuning_extended.csv`).
- Forward-only retuning: 120 passing evaluations, each checking both output modes against the FP32 reference (`results/tuning_forward_only.csv`). Three timing trials per configuration; four of twelve selected configurations changed.
- At 128, 1024 and 4096 tokens, both causal modes showed maximum observed output difference of zero between LSE-enabled and disabled kernels (`results/lse_comparison.csv`). The latter saved 2, 16 and 64 KiB of extra peak allocated memory respectively. Timing impact from LSE removal alone was mixed.

## Independent final benchmark with selected forward-only dispatch

Median latency in milliseconds, from `results/final_noncausal.csv` and `results/final_causal.csv`. Fixed and tuned are both output-only kernels. Speedup is SDPA latency / tuned latency.

| N | Causal | Dense FP32 | SDPA auto | FA2 fixed | FA2 tuned | Speedup |
|---:|:---:|---:|---:|---:|---:|---:|
| 128 | no | 0.070656 | 0.014336 | 0.011264 | 0.010240 | 1.40x |
| 256 | no | 0.117760 | 0.021504 | 0.019456 | 0.013312 | 1.62x |
| 512 | no | 0.350208 | 0.041984 | 0.041984 | 0.031744 | 1.32x |
| 1024 | no | 1.212416 | 0.120784 | 0.136192 | 0.094208 | 1.28x |
| 2048 | no | 4.706304 | 0.430080 | 0.474112 | 0.338944 | 1.27x |
| 4096 | no | 19.210240 | 1.629184 | 1.816576 | 1.307648 | 1.25x |
| 128 | yes | 0.178688 | 0.014336 | 0.011264 | 0.010240 | 1.40x |
| 256 | yes | 0.169984 | 0.022016 | 0.019456 | 0.014336 | 1.54x |
| 512 | yes | 0.537600 | 0.041984 | 0.041984 | 0.031744 | 1.32x |
| 1024 | yes | 1.926656 | 0.116736 | 0.096256 | 0.073728 | 1.58x |
| 2048 | yes | 7.548928 | 0.288256 | 0.290304 | 0.212992 | 1.35x |
| 4096 | yes | 30.532096 | 0.947712 | 1.011712 | 0.747520 | 1.27x |

The final comparison recorded 1.25–1.62x speedup over automatic SDPA for non-causal attention (rounding the minimum 1.246x) and 1.27–1.58x for causal attention. The separate forward-only configuration sweep observed a peak 1.77x, which is selection-stage data, not the independent final benchmark. All 12 final comparisons favor the tuned implementation on this one system; no universal superiority is implied.

### Extra peak allocated memory (MiB)

| N | Dense non-causal | Dense causal | SDPA and tuned FA2 (either mode) |
|---:|---:|---:|---:|
| 128 | 1.0000 | 1.0010 | 0.0625 |
| 256 | 3.0000 | 3.0020 | 0.1250 |
| 512 | 10.0000 | 10.0039 | 0.2500 |
| 1024 | 36.0000 | 36.0078 | 0.5000 |
| 2048 | 136.0000 | 138.0156 | 1.0000 |
| 4096 | 528.0000 | 540.0312 | 2.0000 |

These are PyTorch allocator deltas above preallocated inputs, not total GPU memory or DRAM traffic. At N=4096, causal dense consumes about 270x as much extra allocated memory and takes about 40.84x the tuned latency. Dense FP32 is a correctness reference with higher internal precision and is not an optimized like-for-like FP16 competitor.

## Reproducibility

Run in a normal GPU-enabled PowerShell terminal with the specified environment:

```powershell
python -m pytest tests -q
python -m benchmarks.tune --lengths 128 256 512 1024 2048 4096 --mode both --trials 3 --out results/retune.csv
python -m benchmarks.run --lengths 128 256 512 1024 2048 4096 --final-only --memory --out results/reproduce_noncausal.csv
python -m benchmarks.run --lengths 128 256 512 1024 2048 4096 --final-only --causal --memory --out results/reproduce_causal.csv
```

## Limitations

Only equal-length contiguous finite FP16 Q/K/V on CUDA with head dimensions 32, 64 or 128 are supported. No backward, dropout, padding mask, cross-attention, GQA/MQA, KV-cache decoding, arbitrary attention bias or trained Text-to-SQL model is supplied. The memory and speed measurements are not cross-GPU guarantees, and SDPA's automatically selected backend was not separately identified. Hardware counters such as achieved occupancy and Tensor Core utilization were not collected. Historical resource profiling before LSE removal reports only static resource data and estimated occupancy bounds. See `design.md`.

## References

- FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness, https://arxiv.org/abs/2205.14135
- FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning, https://arxiv.org/abs/2307.08691
- Official library reference: https://github.com/Dao-AILab/flash-attention

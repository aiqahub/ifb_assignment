# FlashAttention Forward Research Project
Interview-ready forward-only research implementation. Original papers: https://arxiv.org/abs/2205.14135 and https://arxiv.org/abs/2307.08691. See [final results](docs/final_results.md) for the final regression, measured speed and memory comparison, reproduction commands and limitations.
## Environment
Windows RTX 2050, Python 3.12, CUDA PyTorch 2.9.1+cu128 and Triton 3.5.1 were reported working in the user's terminal. Reuse the existing virtual environment; no reinstall needed.
## Run from this project directory
```powershell
python -m pytest tests/test_reference.py -q
python -m pytest tests/test_gpu.py -q
python -m benchmarks.run --lengths 128 512 1024 --memory
python -m benchmarks.run --lengths 128 512 1024 --causal --memory --out results/causal.csv
```
Start with small lengths on the 4 GiB GPU. The GPU tests may take time to compile on first use. No performance claims before actual execution. The supplied GPU kernel is forward only. See docs/design.md for limitations and comparison methodology.

## Offline tuning and opt-in tuned dispatch

The user's RTX 2050 extended sweep passed all 120 configuration checks. The `flash_attention_tuned` entry point looks up measured winners for lengths 128, 256, 512, 1024, 2048 and 4096, separately for causal and non-causal modes, for FP16 `[1,4,N,64]`. Untested lengths, shapes and GPUs use the original 32x32 configuration (subject to the kernel's existing supported inputs). This is an offline lookup, not runtime autotuning. Measured on PyTorch 2.9.1+cu128 and Triton 3.5.1; other environments may differ.

```powershell
python -m pytest tests/test_tuned.py -q
python -m benchmarks.run --lengths 128 256 512 1024 2048 4096 --include-tuned --memory --out results/tuned_extended_noncausal.csv
python -m benchmarks.run --lengths 128 256 512 1024 2048 4096 --causal --include-tuned --memory --out results/tuned_extended_causal.csv
```

See `results/tuning.csv` for the original configuration sweep and `results/tuning_extended.csv` for the extended sweep. Tied winners retain the first measured minimum. Small timing differences may reflect noise; winning one sweep does not establish optimality for other shapes or environments. Verify the updated wrapper separately.

## Kernel resource profiling

```powershell
python -m benchmarks.profile --lengths 1024 4096 --mode both --trials 3 --out results/profile.csv
```

The script launches the same Triton kernel with preallocated outputs, reports driver/compiler resource metadata and measures kernel-launch timings separately from the public wrapper. The reported occupancy ceiling is only a resource-based upper bound; it omits hardware allocation granularity and block limits. Local bytes per thread is not a count of dynamic spill instructions. This is not a measurement of achieved occupancy, DRAM bandwidth or Tensor Core utilization. Use NVIDIA Nsight Compute for hardware counters. `--single-launch` with exactly one length, mode and variant provides a warm launch followed by a capture launch for a profiler.

## Optional LSE output

`flash_attention` and `flash_attention_tuned` return only the attention output by default. The kernel now specializes on `STORE_LSE` so the default path neither allocates an LSE tensor nor computes and stores the final log-sum-exp. Set `return_lse=True` to obtain `(output, lse)`. Both paths retain the running maximum and softmax denominator.

```powershell
python -m pytest tests -q
python -m benchmarks.lse --lengths 128 1024 4096 --trials 3 --out results/lse_comparison.csv
```

The historical `tuning_extended.csv` and `profile.csv` were measured with LSE enabled. The final `tuning_forward_only.csv` includes 120 passing evaluations and four changes to the measured winning configurations. The selector uses separate tables for both LSE modes. New tuning runs validate both output modes and time only the no-LSE path for parity with SDPA. Use a new CSV filename when retuning so the historical measurements are preserved. The profiler defaults to no LSE; use `--store-lse` to reproduce the previous profiling mode. The LSE comparison benchmark holds the selected tile configuration fixed across both cases.

```mermaid
flowchart TD
    MAIN["demo_block.py<br/>main()"] --> INIT["block.py<br/>TransformerBlock.__init__()"]
    INIT --> AI["attention.py<br/>CausalSelfAttention.__init__()"]

    MAIN --> CALL["ref(x) or custom(x)"]
    CALL --> BLOCK["block.py<br/>TransformerBlock.forward()"]

    BLOCK --> N1["norm1(x)"]
    N1 --> AF["attention.py<br/>CausalSelfAttention.forward()"]
    AF --> QKV["project_qkv()"]
    QKV --> SPLIT["_split_heads() for Q, K, V"]
    SPLIT --> ATTEND["attend()"]

    ATTEND --> BACKEND{"backend"}
    BACKEND -->|sdpa| SDPA["PyTorch<br/>scaled_dot_product_attention()"]
    BACKEND -->|triton| TRITON["triton_forward.py<br/>flash_attention_tuned()"]

    SDPA --> COMBINE["attention.py<br/>combine_heads()"]
    TRITON --> COMBINE
    COMBINE --> PROJ["out_proj()"]
    PROJ --> R1["Add first residual"]
    R1 --> N2["norm2()"]
    N2 --> FFN["ffn()<br/>Linear → GELU → Linear"]
    FFN --> R2["Add second residual"]
    R2 --> OUTPUT["Return block output"]
```
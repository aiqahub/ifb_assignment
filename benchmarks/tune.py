"""Offline tile sweep. Run from a normal GPU-enabled PowerShell terminal."""
import argparse
import csv
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from triton.testing import do_bench

from flash_attention.reference import dense_attention
from flash_attention.triton_forward import flash_attention


CONFIGS = [
    (32, 32, 4, 2),
    (32, 64, 4, 2),
    (64, 32, 4, 2),
    (64, 64, 4, 2),
    (64, 128, 4, 2),
    (128, 32, 8, 2),
    (128, 64, 8, 2),
    (64, 64, 4, 3),
    (64, 32, 4, 3),
    (64, 32, 2, 2),
]


def measure(fn, trials):
    return statistics.median(
        do_bench(fn, warmup=25, rep=50, return_mode="median")
        for _ in range(trials)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[1024])
    parser.add_argument("--mode", choices=["both", "causal", "noncausal"], default="both")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out", default="results/tuning.csv")
    args = parser.parse_args()
    if args.trials < 1 or min(args.lengths) < 1:
        parser.error("lengths and trials must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch required")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    modes = [False, True] if args.mode == "both" else [args.mode == "causal"]
    rows = []
    for n in args.lengths:
        q, k, v = [torch.randn((1, 4, n, 64), device="cuda", dtype=torch.float16) for _ in range(3)]
        for causal in modes:
            ref, ref_lse = dense_attention(q, k, v, causal, True)
            sdpa = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, dropout_p=0.0)
            torch.testing.assert_close(sdpa().float(), ref, atol=3e-3, rtol=2e-2)
            sdpa_ms = measure(sdpa, args.trials)
            valid = []
            print(f"\nN={n}, causal={causal}, SDPA={sdpa_ms:.6f} ms", flush=True)
            for bm, bn, warps, stages in CONFIGS:
                row = dict(gpu=torch.cuda.get_device_name(), n=n, causal=causal, store_lse=False, bm=bm, bn=bn,
                           num_warps=warps, num_stages=stages, trials=args.trials, latency_ms=None,
                           sdpa_ms=sdpa_ms, speedup_vs_sdpa=None, max_abs_error=None, status="", error="")
                def fn(return_lse=False):
                    return flash_attention(q, k, v, causal=causal, bm=bm, bn=bn,
                                           num_warps=warps, num_stages=stages, return_lse=return_lse)
                try:
                    out, lse = fn(True)
                    torch.testing.assert_close(out.float(), ref, atol=3e-3, rtol=2e-2)
                    torch.testing.assert_close(lse, ref_lse, atol=2e-3, rtol=1e-3)
                    torch.testing.assert_close(fn().float(), ref, atol=3e-3, rtol=2e-2)
                    row["max_abs_error"] = (out.float()-ref).abs().max().item()
                    del out, lse
                    torch.cuda.synchronize()
                    ms = measure(fn, args.trials)
                    row.update(latency_ms=ms, speedup_vs_sdpa=sdpa_ms/ms, status="PASS")
                    valid.append(row)
                    print(f"BM={bm:3} BN={bn:3} warps={warps} stages={stages}: {ms:.6f} ms PASS", flush=True)
                except Exception as exc:
                    row.update(status="REJECTED", error=str(exc))
                    print(f"BM={bm} BN={bn} warps={warps} stages={stages}: REJECTED: {exc}", flush=True)
                    if any(s in str(exc).lower() for s in ("illegal memory access", "device-side assert", "launch failure")):
                        rows.append(row)
                        save(rows, args.out)
                        raise
                rows.append(row)
                save(rows, args.out)
            if valid:
                best = min(valid, key=lambda row: row["latency_ms"])
                print("BEST:", {k: best[k] for k in ("bm", "bn", "num_warps", "num_stages", "latency_ms", "speedup_vs_sdpa")}, flush=True)
            else:
                print("No valid configuration", flush=True)


def save(rows, filename):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

"""Compare compiled kernel resources and GPU timings, without Nsight.

Run from a normal GPU-enabled terminal. Resource metadata is not a hardware
counter measurement. --single-launch makes a warm launch and one capture launch
per selected case for external profilers (select one length/mode/variant).
"""
import argparse
import csv
import statistics
from pathlib import Path

import torch
import triton
from triton.testing import do_bench

from flash_attention.configs import select_config
from flash_attention.triton_forward import _kernel


def geometry(n, bh, bm, bn, causal):
    """Exact loop trip counts for the kernel's skip-future schedule."""
    query_blocks = triton.cdiv(n, bm)
    per_head = sum(triton.cdiv(min(n, (i+1)*bm) if causal else n, bn)
                   for i in range(query_blocks))
    return bh * query_blocks, bh * per_head


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", nargs="+", type=int, default=[1024, 4096])
    p.add_argument("--mode", choices=["both", "causal", "noncausal"], default="both")
    p.add_argument("--variant", choices=["both", "fixed", "tuned"], default="both")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--single-launch", action="store_true")
    p.add_argument("--store-lse", action="store_true", help="Profile the optional LSE-output path")
    p.add_argument("--out", default="results/profile.csv")
    args = p.parse_args()
    if min(args.lengths) < 1 or args.trials < 1:
        p.error("lengths and trials must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    modes = [False, True] if args.mode == "both" else [args.mode == "causal"]
    variants = ["fixed", "tuned"] if args.variant == "both" else [args.variant]
    if args.single_launch and len(args.lengths)*len(modes)*len(variants) != 1:
        p.error("--single-launch requires one length, one mode, and one variant")
    props = torch.cuda.get_device_properties(0)
    torch.manual_seed(42)
    rows = []
    with torch.cuda.device(0), torch.no_grad():
        for n in args.lengths:
            q,k,v = [torch.randn((1,4,n,64), device="cuda:0", dtype=torch.float16) for _ in range(3)]
            out = torch.empty_like(q)
            lse = torch.empty((1,4,n), device=q.device, dtype=torch.float32) if args.store_lse else None
            for causal in modes:
                for variant in variants:
                    cfg = select_config(q,causal,args.store_lse) if variant == "tuned" else dict(bm=32,bn=32,num_warps=4,num_stages=2)
                    bm,bn,w,s = (cfg[key] for key in ("bm","bn","num_warps","num_stages"))
                    def launch():
                        return _kernel[(triton.cdiv(n,bm),4)](
                            q,k,v,out,lse,n,64,causal,False,True,bm,bn,args.store_lse,
                            num_warps=w,num_stages=s)
                    compiled = launch()
                    torch.cuda.synchronize()
                    if args.single_launch:
                        launch()
                        torch.cuda.synchronize()
                        ms = None
                    else:
                        ms = statistics.median(do_bench(launch,warmup=25,rep=50,return_mode="median")
                                               for _ in range(args.trials))
                    programs,tiles = geometry(n,4,bm,bn,causal)
                    threads = w * props.warp_size
                    regs = compiled.n_regs
                    shared = compiled.metadata.shared
                    # NVIDIA backend's n_spills is LOCAL_SIZE_BYTES / 4, not
                    # a count of executed spill instructions.
                    local_bytes = compiled.n_spills * 4
                    # Resource-only ceiling, ignoring allocation granularity,
                    # architectural block limits and scheduling. Not achieved occupancy.
                    limits = [props.max_threads_per_multi_processor // threads]
                    if regs:
                        limits.append(props.regs_per_multiprocessor // (regs*threads))
                    if shared:
                        limits.append(props.shared_memory_per_multiprocessor // shared)
                    ceiling = 100 * min(limits)*threads/props.max_threads_per_multi_processor
                    row = dict(gpu=props.name, n=n, causal=causal, variant=variant, store_lse=args.store_lse, **cfg,
                               kernel_name=compiled.name, sm_count=props.multi_processor_count,
                               threads_per_program=threads, programs=programs, kv_tile_iterations=tiles,
                               registers_per_thread=regs, shared_bytes_per_program=shared,
                               local_bytes_per_thread=local_bytes, resource_occupancy_ceiling_pct=ceiling,
                               kernel_latency_ms=ms)
                    print(row,flush=True)
                    rows.append(row)
    path=Path(args.out)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

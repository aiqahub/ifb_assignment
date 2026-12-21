"""Compare identical tuned configurations with and without LSE output."""
import argparse
import csv
import statistics
from pathlib import Path

import torch
from triton.testing import do_bench
from flash_attention import dense_attention, flash_attention
from flash_attention.configs import select_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", nargs="+", type=int, default=[128,1024,4096])
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--out", default="results/lse_comparison.csv")
    args = p.parse_args()
    if min(args.lengths) < 1 or args.trials < 1:
        p.error("lengths and trials must be positive")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    rows = []
    for n in args.lengths:
        q,k,v = [torch.randn((1,4,n,64),device="cuda",dtype=torch.float16) for _ in range(3)]
        for causal in (False,True):
            ref, ref_lse = dense_attention(q,k,v,causal,True)
            # Keep launch parameters identical to isolate the LSE specialization.
            cfg = select_config(q,causal,return_lse=False)
            def run(store):
                return flash_attention(q,k,v,causal,return_lse=store,**cfg)
            out, lse = run(True)
            only_out = run(False)
            for result in (out,only_out):
                torch.testing.assert_close(result.float(),ref,atol=3e-3,rtol=2e-2)
            torch.testing.assert_close(lse,ref_lse,atol=2e-3,rtol=1e-3)
            diff = (out.float()-only_out.float()).abs().max().item()
            del ref, ref_lse, out, lse, only_out, result
            times = {True:[],False:[]}
            for trial in range(args.trials):
                for store in ((True,False) if trial % 2 == 0 else (False,True)):
                    times[store].append(do_bench(lambda:run(store),warmup=25,rep=50,return_mode="median"))
            for store in (True,False):
                torch.cuda.synchronize()
                start = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                result = run(store)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()-start
                del result
                row = dict(gpu=torch.cuda.get_device_name(),n=n,causal=causal,store_lse=store,
                           **cfg,latency_ms=statistics.median(times[store]),
                           peak_extra_bytes=peak,peak_extra_mib=peak/2**20,max_output_diff=diff)
                print(row,flush=True)
                rows.append(row)
    path = Path(args.out)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

"""Run in a regular terminal: python -m benchmarks.run --lengths 128 512."""
import argparse,csv
from pathlib import Path
import torch
import torch.nn.functional as F
from triton.testing import do_bench
from flash_attention.reference import dense_attention
from flash_attention.triton_forward import flash_attention, flash_attention_tuned
from flash_attention.configs import select_config

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--lengths",nargs="+",type=int,default=[128,512,1024])
    p.add_argument("--heads",type=int,default=4)
    p.add_argument("--bm",type=int,choices=[16,32,64,128],default=32)
    p.add_argument("--bn",type=int,choices=[16,32,64,128],default=32)
    p.add_argument("--num-warps",type=int,choices=[2,4,8],default=4)
    p.add_argument("--num-stages",type=int,choices=[1,2,3,4],default=2)
    p.add_argument("--causal",action="store_true")
    p.add_argument("--memory",action="store_true")
    p.add_argument("--include-tuned",action="store_true")
    p.add_argument("--final-only",action="store_true",help="Compare dense, SDPA, fixed FA2 and tuned FA2 only")
    p.add_argument("--out",default="results/benchmark.csv")
    args=p.parse_args()
    config=dict(bm=args.bm,bn=args.bn,num_warps=args.num_warps,num_stages=args.num_stages)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    rows=[]
    for n in args.lengths:
        q,k,v=[torch.randn((1,args.heads,n,64),device="cuda",dtype=torch.float16) for _ in range(3)]
        ref=dense_attention(q,k,v,args.causal)
        providers={
            "dense_fp32":lambda:dense_attention(q,k,v,args.causal).to(q.dtype),
            "torch_sdpa_auto":lambda:F.scaled_dot_product_attention(q,k,v,is_causal=args.causal,dropout_p=0.0),
            "fa1_recurrence":lambda:flash_attention(q,k,v,args.causal,normalize_each=True,**config),
            "fa2_no_skip":lambda:flash_attention(q,k,v,args.causal,skip_future=False,**config),
            "fa2_fixed":lambda:flash_attention(q,k,v,args.causal,**config),
        }
        if args.include_tuned or args.final_only:
            providers["fa2_tuned"]=lambda:flash_attention_tuned(q,k,v,args.causal)
        if args.final_only:
            providers.pop("fa1_recurrence")
            providers.pop("fa2_no_skip")
        for name,fn in providers.items():
            result=fn()
            torch.testing.assert_close(result.float(),ref,atol=3e-3,rtol=2e-2)
            del result
        del ref
        for name,fn in providers.items():
            ms=do_bench(fn,return_mode="median")
            peak=None
            if args.memory:
                torch.cuda.synchronize()
                initial=torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                result=fn()
                torch.cuda.synchronize()
                peak=(torch.cuda.max_memory_allocated()-initial)/2**20
                del result
            pairs=n*(n+1)//2 if args.causal else n*n
            tflops=4*args.heads*pairs*64/(ms*1e9)
            row=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,n=n,heads=args.heads,
                     causal=args.causal,provider=name,latency_ms=ms,effective_tflops=tflops,peak_extra_mib=peak,
                     **(select_config(q,args.causal) if name=="fa2_tuned" else
                        config if name.startswith("fa") else dict.fromkeys(config)))
            print(row)
            rows.append(row)
    path=Path(args.out)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__=="__main__":
    main()


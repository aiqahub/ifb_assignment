F"""Generate and evaluate each question with both backends; save JSON evidence."""
import argparse
import json
from pathlib import Path
import torch

from .text2sql_data import load_cases
from .pretrained import BACKEND_NAME,load_pretrained,register_backend,tokenize_question
from .generation import greedy_generate,buffer_length
from .evaluation import evaluate_sql


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",choices=["sdpa","triton","both"],default="both")
    p.add_argument("--case",choices=[c["id"] for c in load_cases()])
    p.add_argument("--max-new-tokens",type=int,default=80)
    p.add_argument("--local-files-only",action="store_true")
    p.add_argument("--out",default="results/text2sql_evaluation.json")
    args=p.parse_args()
    if not torch.cuda.is_available():
        p.error("CUDA required")
    cases=[c for c in load_cases() if args.case is None or c["id"]==args.case]
    tokenizer,model=load_pretrained(args.local_files_only)
    modes=("sdpa","triton") if args.backend=="both" else (args.backend,)
    path=Path(args.out)
    path.parent.mkdir(parents=True,exist_ok=True)
    records=[]
    def save():
        path.write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding="utf-8")
    for mode in modes:
        calls=register_backend() if mode=="triton" else None
        model.set_attn_implementation(BACKEND_NAME if mode=="triton" else "sdpa")
        for case in cases:
            _,ids=tokenize_question(tokenizer,case["question"])
            before=calls["count"] if calls is not None else 0
            result=greedy_generate(model,tokenizer,ids.cuda(),args.max_new_tokens)
            n_calls=calls["count"]-before if calls is not None else 0
            if calls is not None:
                assert n_calls==model.config.num_hidden_layers*result.steps
            evaluation=evaluate_sql(case,result.sql_candidate,result.stop_reason)
            row={"backend":mode,"id":case["id"],"question":case["question"],"gold_sql":case["expected_sql"],
                 "sql_candidate":result.sql_candidate,"raw_text":result.text,"token_ids":result.token_ids,
                 "prompt_tokens":ids.shape[1],"buffer_length":buffer_length(ids.shape[1],args.max_new_tokens),
                 "generated_tokens":len(result.token_ids),"steps":result.steps,"stop_reason":result.stop_reason,
                 "kernel_calls":n_calls,**evaluation}
            records.append(row)
            print(f"{mode:7s} | {case['id']:23s} | {row['status']:12s} | tokens={row['generated_tokens']} | calls={n_calls}",flush=True)
            print(result.sql_candidate,flush=True)
            save()
    for mode in modes:
        subset=[r for r in records if r["backend"]==mode]
        correct=sum(r["status"]=="pass" for r in subset)
        primary=sum(any(f["fixture"]=="seed.sql" and f["status"]=="pass" for f in r["fixtures"]) for r in subset)
        print(f"{mode}: primary {primary}/{len(subset)}; both fixtures {correct}/{len(subset)} ({100*correct/len(subset):.1f}%)",flush=True)
    if len(modes)==2:
        a={r["id"]:r for r in records if r["backend"]=="sdpa"}
        b={r["id"]:r for r in records if r["backend"]=="triton"}
        print(f"Exact generated token agreement: {sum(a[k]['token_ids']==b[k]['token_ids'] for k in a)}/{len(a)}",flush=True)
        print(f"Exact SQL candidate agreement: {sum(a[k]['sql_candidate']==b[k]['sql_candidate'] for k in a)}/{len(a)}",flush=True)
    print("Saved:",path,flush=True)


if __name__=="__main__":
    main()

"""Lesson 7.8: generate actual SQL with SDPA and our Triton implementation."""
import argparse
import torch

from .text2sql_data import load_cases
from .pretrained import (BACKEND_NAME,load_pretrained,register_backend,tokenize_question,last_logits)
from .generation import buffer_length,make_buffer,buffered_logits,greedy_generate,eos_ids


def main():
    p=argparse.ArgumentParser(description=__doc__)
    questions=p.add_mutually_exclusive_group()
    questions.add_argument("--case",default="filter_gt",choices=[c["id"] for c in load_cases()])
    questions.add_argument("--question")
    p.add_argument("--backend",choices=["sdpa","triton","both"],default="both")
    p.add_argument("--max-new-tokens",type=int,default=80)
    p.add_argument("--local-files-only",action="store_true")
    args=p.parse_args()
    if not torch.cuda.is_available():
        p.error("CUDA required")
    case=next(c for c in load_cases() if c["id"]==args.case)
    question=args.question if args.question is not None else case["question"]
    tokenizer,model=load_pretrained(args.local_files_only)
    _,ids=tokenize_question(tokenizer,question)
    ids=ids.cuda()
    size=buffer_length(ids.shape[1],args.max_new_tokens)
    print("Question:",question,flush=True)
    print(f"Prompt tokens: {ids.shape[1]} | fixed causal buffer: {size}",flush=True)
    # Verify that the selected real-position logit is unaffected by the suffix,
    # up to floating-point differences in shape-specific implementations.
    ref=last_logits(model,ids).float()
    buffer=make_buffer(ids,args.max_new_tokens,min(eos_ids(model,tokenizer)))
    buffered=buffered_logits(model,buffer,ids.shape[1]).float()
    print("SDPA plain vs buffered first-token max logit difference:",(ref-buffered).abs().max().item(),flush=True)
    print("SDPA plain vs buffered top token match:",bool((ref.argmax(-1)==buffered.argmax(-1)).all()),flush=True)
    results={}
    modes=("sdpa","triton") if args.backend=="both" else (args.backend,)
    for mode in modes:
        if mode=="triton":
            calls=register_backend()
            model.set_attn_implementation(BACKEND_NAME)
        else:
            model.set_attn_implementation("sdpa")
        result=greedy_generate(model,tokenizer,ids,args.max_new_tokens)
        results[mode]=result
        print(f"\n=== {mode.upper()} ===",flush=True)
        print("Raw generated text:\n"+result.text,flush=True)
        print("SQL candidate:\n"+result.sql_candidate,flush=True)
        print(f"Generated tokens: {len(result.token_ids)} | steps: {result.steps} | stop: {result.stop_reason}",flush=True)
        if mode=="triton":
            assert calls["count"]==model.config.num_hidden_layers*result.steps
            print("Custom kernel calls:",calls["count"],flush=True)
    if len(results)==2:
        print("\nGenerated token IDs equal:",results["sdpa"].token_ids==results["triton"].token_ids,flush=True)
        print("SQL candidates equal:",results["sdpa"].sql_candidate==results["triton"].sql_candidate,flush=True)
    print("SQL candidates are not executed in this lesson.",flush=True)


if __name__=="__main__":
    main()

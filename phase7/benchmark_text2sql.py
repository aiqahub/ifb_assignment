"""Lesson 7.10: warm, paired full-request benchmarks on both attention backends."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .evaluation import evaluate_sql
from .generation import greedy_generate,buffer_length
from .pretrained import BACKEND_NAME,MODEL_ID,load_pretrained,register_backend,tokenize_question
from .text2sql_data import load_cases


MIB=1024**2


def rate(tokens,seconds):
    return tokens/seconds if seconds>0 else None


def summarize(records):
    """Median request metrics; pooled throughput counts actual emitted tokens."""
    result={}
    for mode in ('sdpa','triton'):
        rows=[r for r in records if r['backend']==mode]
        if not rows:
            continue
        ttft=[r['ttft_ms'] for r in rows if r['ttft_ms'] is not None]
        result[mode]={
            'requests':len(rows),
            'execution_passes':sum(r['status']=='pass' for r in rows),
            'tokens':sum(r['generated_tokens'] for r in rows),
            'median_e2e_ms':statistics.median(r['e2e_ms'] for r in rows),
            'median_generation_ms':statistics.median(r['generation_ms'] for r in rows),
            'median_ttft_ms':statistics.median(ttft) if ttft else None,
            'generation_tokens_per_s':rate(sum(r['generated_tokens'] for r in rows),sum(r['generation_ms'] for r in rows)/1000),
            'request_tokens_per_s':rate(sum(r['generated_tokens'] for r in rows),sum(r['e2e_ms'] for r in rows)/1000),
            'total_e2e_ms':sum(r['e2e_ms'] for r in rows),
            'max_peak_allocated_mib':max(r['peak_allocated_mib'] for r in rows),
            'max_extra_allocated_mib':max(r['peak_extra_allocated_mib'] for r in rows),
        }
    if len(result)==2:
        a,b=result['sdpa'],result['triton']
        pairs={(r['trial'],r['id']):r for r in records if r['backend']=='sdpa'}
        other={(r['trial'],r['id']):r for r in records if r['backend']=='triton'}
        if pairs.keys()==other.keys():
            result['comparison']={
                'e2e_speedup_sdpa_over_triton':a['total_e2e_ms']/b['total_e2e_ms'],
                'generation_throughput_ratio':b['generation_tokens_per_s']/a['generation_tokens_per_s'] if a['generation_tokens_per_s'] else None,
                'identical_token_pairs':sum(pairs[k]['token_ids']==other[k]['token_ids'] for k in pairs),
                'pairs':len(pairs),
                'same_step_pairs':sum(pairs[k]['steps']==other[k]['steps'] for k in pairs),
            }
    return result


def measure(model,tokenizer,case,mode,trial,calls,budget):
    # Exclude model loading, compilation, backend switching, printing and file I/O.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline=torch.cuda.memory_allocated()
    before=calls['count']
    started=time.perf_counter()
    _,ids=tokenize_question(tokenizer,case['question'])
    ids=ids.cuda()
    torch.cuda.synchronize()
    prepared=time.perf_counter()
    first=None
    def on_first_token(token):
        nonlocal first
        # argmax().item() has already waited for the chosen token ID.
        first=time.perf_counter()
    result=greedy_generate(model,tokenizer,ids,budget,on_first_token=on_first_token)
    torch.cuda.synchronize()
    generated=time.perf_counter()
    evaluation=evaluate_sql(case,result.sql_candidate,result.stop_reason)
    ended=time.perf_counter()
    peak=torch.cuda.max_memory_allocated()
    n_calls=calls['count']-before
    if n_calls!=(model.config.num_hidden_layers*result.steps if mode=='triton' else 0):
        raise RuntimeError('Unexpected custom kernel call count')
    return {'backend':mode,'trial':trial,'id':case['id'],
            'prompt_tokens':ids.shape[1],'buffer_length':buffer_length(ids.shape[1],budget),
            'generated_tokens':len(result.token_ids),'steps':result.steps,'stop_reason':result.stop_reason,
            'token_ids':result.token_ids,'sql_candidate':result.sql_candidate,'kernel_calls':n_calls,
            'preparation_ms':(prepared-started)*1000,'ttft_ms':(first-started)*1000 if first is not None else None,
            'generation_ms':(generated-prepared)*1000,'evaluation_ms':(ended-generated)*1000,
            'e2e_ms':(ended-started)*1000,'baseline_allocated_mib':baseline/MIB,
            'peak_allocated_mib':peak/MIB,'peak_extra_allocated_mib':(peak-baseline)/MIB,
            'peak_reserved_mib':torch.cuda.max_memory_reserved()/MIB,**evaluation}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials',type=int,default=3)
    p.add_argument('--case',choices=[c['id'] for c in load_cases()])
    p.add_argument('--max-new-tokens',type=int,default=80)
    p.add_argument('--local-files-only',action='store_true')
    p.add_argument('--out',default='results/text2sql_benchmark.json')
    args=p.parse_args()
    if args.trials<1 or args.max_new_tokens<1 or not torch.cuda.is_available():
        p.error('Positive trials and token budget and CUDA are required')
    cases=[c for c in load_cases() if args.case is None or c['id']==args.case]
    tokenizer,model=load_pretrained(args.local_files_only)
    calls=register_backend()
    def select(mode):
        model.set_attn_implementation(BACKEND_NAME if mode=='triton' else 'sdpa')
    # Warm each distinct compiled buffer shape on each backend, with full generation.
    representatives={}
    for case in cases:
        _,ids=tokenize_question(tokenizer,case['question'])
        representatives.setdefault(buffer_length(ids.shape[1],args.max_new_tokens),case)
    for mode in ('sdpa','triton'):
        select(mode)
        for n,case in representatives.items():
            print(f'Warm-up {mode}, buffer={n}',flush=True)
            measure(model,tokenizer,case,mode,0,calls,args.max_new_tokens)
    import triton
    metadata={'model':MODEL_ID,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,
              'triton':triton.__version__,'trials':args.trials,'max_new_tokens':args.max_new_tokens,
              'dtype':'float16','kv_cache':False,'warmup_buffers':list(representatives),'batch_size':1,
              'timing':'synchronized host wall clock; request includes tokenization, H2D, generation, SQL evaluation on both fixtures'}
    path=Path(args.out); path.parent.mkdir(parents=True,exist_ok=True)
    records=[]
    def save(complete):
        path.write_text(json.dumps({'metadata':metadata,'complete':complete,'records':records,'summary':summarize(records)},indent=2),encoding='utf-8')
    for trial in range(1,args.trials+1):
        for index,case in enumerate(cases):
            # Alternate order every pair to reduce systematic thermal/order bias.
            modes=('sdpa','triton') if (trial+index)%2 else ('triton','sdpa')
            for mode in modes:
                select(mode)
                row=measure(model,tokenizer,case,mode,trial,calls,args.max_new_tokens)
                records.append(row)
                print(f"trial={trial} {mode:6s} {case['id']:23s} e2e={row['e2e_ms']:8.2f} ms tokens={row['generated_tokens']:2d} {row['status']}",flush=True)
            save(False)
    save(True)
    print(json.dumps(summarize(records),indent=2),flush=True)
    print('Saved:',path,flush=True)


if __name__=='__main__':
    main()

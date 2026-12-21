import pytest

from phase7.benchmark_text2sql import rate,summarize


def row(mode,trial,ms,tokens,steps,ttft):
    return dict(backend=mode,trial=trial,id='filter_gt',status='pass',generated_tokens=len(tokens),
                token_ids=tokens,steps=steps,ttft_ms=ttft,e2e_ms=ms,generation_ms=ms-20,
                peak_allocated_mib=1000,peak_extra_allocated_mib=20)


def test_paired_summary_uses_total_wall_time_and_actual_tokens():
    r=summarize([row('sdpa',1,120,[1,2],3,30),row('triton',1,100,[1,2],3,25),
                 row('sdpa',2,220,[1,2,3],4,50),row('triton',2,180,[1,4,3],4,35)])
    assert r['sdpa']['median_e2e_ms']==170
    assert r['sdpa']['generation_tokens_per_s']==pytest.approx(5/.3)
    assert r['sdpa']['median_ttft_ms']==40
    assert r['comparison']['e2e_speedup_sdpa_over_triton']==pytest.approx(340/280)
    assert r['comparison']['identical_token_pairs']==1
    assert r['comparison']['same_step_pairs']==2


def test_partial_or_empty_output_summary():
    r=summarize([row('sdpa',1,100,[],1,None),row('triton',2,120,[1],2,25)])
    assert 'comparison' not in r
    assert r['sdpa']['median_ttft_ms'] is None
    assert r['sdpa']['generation_tokens_per_s']==0
    assert rate(2,0) is None

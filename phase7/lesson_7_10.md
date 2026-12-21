# Lesson 7.10 - End-to-end Text-to-SQL performance benchmarking

## Objective

Our standalone attention kernel was faster than SDPA for the tested synthetic shapes in Phase 6. In Lesson 7.9, both Qwen attention backends passed seven of eight questions on two databases. Neither observation establishes an application-level speedup. This lesson measures the complete warm inference request with model weights, prompts, generation settings and SQL evaluation held constant.

```text
Question -> schema/chat prompt construction -> tokenization -> GPU transfer
         -> Qwen inference (24 layers; SDPA or custom Triton attention)
         -> repeated greedy next-token generation -> decode/extract SQL
         -> execute SQL on two fixtures -> compare actual and expected rows
```

## Metrics

- **End-to-end latency (ms)**: elapsed host-wall time from prompt preparation until the SQL is evaluated on both fixtures. Includes CPU/GPU synchronization and generation/decode overhead. Excludes loading model weights, compilation/warm-up, backend selection, print/file I/O. This is the exercise's evaluated request path, not a web service response time.
- **Time to first token (TTFT, ms)**: elapsed time from request start until the first non-EOS token ID is selected by argmax and available on host. Not time until a streamed text fragment is displayed. A first-token code fence is still a model token, not completed SQL.
- **Generation latency (ms)**: time after prompt transfer until generated SQL is decoded. Includes buffer creation and EOS checks.
- **Generation throughput (tokens/s)**: total actual new non-EOS tokens divided by total generation time. Counts code fences and other generated tokens; excludes prompt and filler tokens. Request throughput divides by total end-to-end time instead.
- **Peak allocated GPU memory (MiB)**: maximum PyTorch CUDA allocator tensor memory in the measured request, including resident model. Extra allocation subtracts the starting allocation. Peak reserved memory is also recorded, but is influenced by caching and run order. Neither captures all driver/context/library allocations or total device VRAM.
- **Speedup**: sum of matched SDPA request times divided by sum of corresponding Triton request times. A ratio below 1 means Triton is slower. The unit is dimensionless.

GPU kernels run asynchronously. Host-wall time is measured with `perf_counter` and synchronized boundaries; first-token ID extraction already synchronizes the relevant device work. Using just elapsed time around an unsynchronized launch would not measure actual completion latency.

## Fair comparison

- Same RTX 2050, model instance, FP16 weights, schema, eight questions and two evaluation fixtures.
- Greedy generation, batch size one, max 80 new tokens, no KV cache, same 256-position buffer for the eight questions.
- Both backends warmed for each distinct buffer size before measurement. Three trials per question per backend, alternating backend order per pair (48 timed requests).
- Record accuracy, emitted IDs, generated-token counts, generation steps and custom kernel calls. All Triton generation steps must invoke the custom kernel exactly 24 times. This detects silent fallback or unequal work.
- Preserve all individual observations and compare paired totals, not just the best run. The median request metric is across mixed question lengths; it is not a per-question speedup.

## How to run

```powershell
python -m pytest phase7/tests -q
python -m phase7.benchmark_text2sql --trials 3 --local-files-only --out results/text2sql_benchmark.json
```

Quick single-question check:

```powershell
python -m phase7.benchmark_text2sql --case filter_gt --trials 1 --local-files-only --out results/text2sql_benchmark_single.json
```

Keep the original forward-only assignment, earlier Phase 7 demos and accuracy JSON intact. `benchmark_text2sql.py` is new; `generation.py` adds an optional first-token observer without changing default generation behavior.

## Measured results - RTX 2050, 19 December 2026

PyTorch 2.9.1+cu128, Triton 3.5.1, Qwen2.5-Coder-0.5B-Instruct, 24 decoder layers. All 54 Phase 7 unit tests passed in 16.16 seconds. The benchmark JSON contains all 48 timed request records and marked the run complete.

| Metric | PyTorch SDPA | Custom Triton |
|---|---:|---:|
| Timed requests | 24 | 24 |
| Execution passes | 21/24 | 21/24 |
| Execution accuracy | 87.5% | 87.5% |
| Total end-to-end time | 33.657 s | 35.132 s |
| Median end-to-end time | 1253.31 ms | 1293.50 ms |
| Median generation time | 1248.92 ms | 1286.88 ms |
| Median TTFT | 42.24 ms | 43.54 ms |
| Generation throughput | 22.26 tokens/s | 21.32 tokens/s |
| Request throughput | 22.19 tokens/s | 21.26 tokens/s |
| Total emitted tokens | 747 | 747 |
| Baseline allocated memory | 959.29 MiB | 959.29 MiB |
| Maximum peak allocated memory | 971.59 MiB | 971.52 MiB |
| Maximum extra allocated memory | 12.30 MiB | 12.23 MiB |

Paired total-time speedup = 33.657 / 35.132 = **0.958x**. Custom Triton took **4.38% more time** overall. All 24 paired runs had the same number of generation steps; 21/24 matched generated token IDs exactly. Triton performed 18,504 custom kernel calls (771 forward steps x 24 layers). All runs reached EOS, and both backends failed only the same empty-department-count question in each trial. The small memory difference (0.0625 MiB) is not a material application memory saving.

### Per-question end-to-end medians (three trials, ms)

| Question | SDPA | Triton | SDPA/Triton |
|---|---:|---:|---:|
| filter_gt | 1166.59 | 1215.67 | 0.960x |
| join_department | 1481.33 | 1428.59 | 1.037x |
| count_filtered | 864.20 | 1206.38 | 0.716x |
| average_finance | 1115.32 | 1119.20 | 0.997x |
| all_department_counts | 1883.32 | 1958.23 | 0.962x |
| highest_salary | 1054.87 | 943.88 | 1.118x |
| group_having | 1994.48 | 2136.15 | 0.934x |
| inclusive_range | 1469.52 | 1478.41 | 0.994x |

Per-trial aggregate ratios: 0.929x, 0.961x and 0.985x. Run-to-run variation is visible, and the three trials do not establish statistical significance or precisely isolate the slowdown. There is **no demonstrated end-to-end speedup** in this experiment; the standalone Phase 6 kernel speedup and this model-level result are distinct. The adapter overhead and small buffer length are plausible contributors, not measured causal attribution. A profiler would be required to quantify them.

## Interpreting the result

Attention is only one part of a decoder. Q/K/V projections, RoPE, output projections, MLPs, RMSNorm, logits, Python overhead, allocation, and SQL execution all contribute. The custom adapter also repeats grouped K/V heads and validates causal inputs. A faster isolated attention kernel can still yield slower complete requests. Amdahl's law illustrates this: if attention accounts for 20% of latency and becomes twice as fast, total ideal speedup is only `1 / (0.8 + 0.2/2) = 1.11x`, before additional overhead. This is an illustrative fraction, not a measured profile of this model.

The experiment uses full-sequence recomputation for both backends; production cached decoding is outside scope. Results are local to this model, prompt set, device, software stack and power/thermal state. No claim of universal speedup or production readiness is made. For production deployment, native GQA without KV replication, cached non-square decoding, mask integration, and profiling would be next steps.

# Lessons 7.1–7.5 — Transformer attention and block integration

Run from the existing `flash-attention-forward` project with the virtual environment active:

```powershell
python -m phase7.demo_attention --device cuda --length 8
python -m pytest phase7/tests -q
```

CPU alternative: `python -m phase7.demo_attention --device cpu --length 8`.

Default `d_model=256`, `num_heads=4`, `head_dim=64`. Input `[B,N,256]`; separate Q/K/V projections, each `[B,N,256]`; split and transpose to contiguous `[B,4,N,64]`; causal PyTorch SDPA reference or our custom forward-only Triton kernel; merge heads; final output projection `[B,N,256]`. The attention backend is isolated in `attend`. The Transformer block applies pre-normalization, attention and its residual, then pre-normalization, GELU feed-forward (256→1024→256) and its residual. Random initial weights seeded in the demo are for shape and numerical checks, not trained text-to-SQL generation. The module has no padding mask, position encoding, cross-attention or KV cache. Those constraints must be addressed in the wider model integration.

## Lessons 7.2–7.5 demonstrations

```powershell
python -m phase7.demo_qkv
python -m phase7.demo_block --device cuda --length 128
python -m phase7.demo_block --device cuda --length 1024
python -m pytest phase7/tests -q
```

The Triton backend requires `eval()` and `torch.inference_mode()` (or no-grad), FP16 CUDA inputs, and head dimensions 32/64/128. No silent fallback is used. The demo compares copies of the same block weights with different backends. At arbitrary lengths the kernel can compile a new specialization; the measured lookup applies only to the profiled shape/length/device. This comparison validates inference outputs, not trained SQL accuracy or speed of the complete model. The finalized interview assignment ZIP remains unchanged.

## Lesson 7.6 — SQL schema and natural language input

See [Lesson 7.6](lesson_7_6.md). Run `python -m phase7.demo_text2sql_inputs` to inspect the schema-aware prompt and verify eight trusted reference queries on the synthetic SQLite database. This lesson performs data preparation, not model generation.

## Lesson 7.7 — Pretrained tokenizer and model integration

See [Lesson 7.7](lesson_7_7.md) for the optional pinned dependency installation, tokenizer demo, pretrained forward demo, GQA expansion, comparison procedure and current validation limitations.

## Lesson 7.8 — SQL generation

See [Lesson 7.8](lesson_7_8.md). Run `python -m phase7.demo_generate_sql --backend both --local-files-only` for greedy generation using both attention backends. The default first case produced identical SQL and token IDs on both backends. Candidate SQL is not executed by this demo.

## Lesson 7.9 - SQL execution and accuracy evaluation

See [Lesson 7.9](lesson_7_9.md). Run `python -m phase7.demo_evaluate_sql --backend both --local-files-only --out results/text2sql_evaluation.json`. All eight questions are scored on two isolated synthetic SQLite fixtures; both backends achieve 7/8 execution passes, with the same inner-join error. The JSON preserves actual SQL, token IDs, expected and actual rows, and per-fixture status. This is a small execution test, not a proof of SQL equivalence or a production sandbox.

## Lesson 7.10 - End-to-end Text-to-SQL benchmarking

See [Lesson 7.10](lesson_7_10.md). Run `python -m phase7.benchmark_text2sql --trials 3 --local-files-only --out results/text2sql_benchmark.json`. Compare warm, paired single-request latency, time to first generated token ID, token throughput, and PyTorch allocated memory. Requests include prompt preparation, GPU transfer, full-sequence generation without cache, and SQLite evaluation on both fixtures. Model loading, warm-up, backend selection and logging are excluded. The original standalone kernel results and Phase 7.9 accuracy results remain separate.

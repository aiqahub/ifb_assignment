# Lesson 7.8 — Autoregressive SQL token generation

The model input is the official Qwen chat-template encoding of a schema-aware question. We greedily select `argmax(logits)` at each step, append its token ID, and stop at a configured EOS or token budget. The model weights are unchanged; the two attention backends share the same model instance.

Our kernel cannot decode from a KV cache; it recomputes full sequence attention. Because N is a compile-time parameter, a different N at every step may require a separate compilation. We choose a power-of-two fixed causal buffer large enough for both the prompt and the generation budget. For the first case, 168 prompt tokens + 80 maximum new tokens fit within 256 positions. Unused future positions are filled with a valid EOS token ID, and no explicit padding mask is passed. This is correct for the strictly causal, per-token Qwen operations because earlier positions cannot attend to the filler suffix. We evaluate logits only at the last real position (`logits_to_keep=[real_length-1]`) and overwrite the next filler position with each generated token. The extra positions still cost computation; numeric differences may occur due to shape-dependent floating-point implementation. This is not native KV caching or native padding-mask support.

The output is decoded only from newly generated IDs. A complete SQL Markdown fence is stripped if present. Candidate strings are not executed or validated as SQL here. SQL validity, safety and execution equivalence follow in 7.9.

## Observed first-case result on RTX 2050

Both backends generated the exact same 27 token IDs and terminated with EOS after 28 forward steps. The custom backend made 672 calls (28 x 24 layers). Plain vs buffered SDPA first-token max logit difference was 0.03125; top token matched. Both returned the following candidate:

```sql
SELECT name, salary
FROM employees
WHERE salary > 50000
ORDER BY employee_id;
```

The query was not executed as part of this generation demo. No end-to-end speedup was measured. The Phase 7 suite passed 32 tests, including a causal suffix invariance check using a small Qwen model.

## Run

```powershell
python -m phase7.demo_generate_sql --backend both --local-files-only
python -m phase7.demo_generate_sql --backend triton --case join_department --local-files-only
python -m pytest phase7/tests -q
```

CLI includes `--question`, `--case`, `--backend`, `--max-new-tokens` and `--local-files-only`. The current implementation caps each full buffer at 2048 tokens, requires CUDA FP16 for the actual model demo, and uses single-example inference. Cache compilation may be required for new buffer sizes.

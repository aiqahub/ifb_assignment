# Lesson 7.7 — Tokenization and pretrained model integration

Selected candidate: Qwen/Qwen2.5-Coder-0.5B-Instruct. Official model configuration specifies 896 hidden features, 14 query heads, 2 KV heads, 24 layers, intermediate dimension 4864, RMSNorm, SiLU, and tied vocabulary size 151936. Its 64-dimensional heads are supported by our kernel, but the previous tuned lookup for 4 heads does not apply. We repeat the two grouped KV heads seven times each, preserving head ordering and correctness but increasing KV storage. No native GQA claim. The 0.49B weights require roughly 0.98 GB at two bytes/parameter, excluding runtime allocations.

Use the official tokenizer chat template and encode without duplicated special tokens. Keep the original model architecture and weights, including trained projections, RoPE, RMSNorm, gated MLP, output projection and vocabulary head. Register our attention implementation and a checked SDPA mask formatter. Hugging Face can materialize a boolean lower-triangular mask even without padding. Verify that any explicit mask is exactly standard causal (boolean or additive 0/-inf), then use the kernel's built-in causal mask. Reject padding, packing, noncausal masks, additive biases, and nonstandard positions. Only single unpadded full-sequence causal CUDA FP16 inference, `use_cache=False`, is supported. Subsequent decoding must recompute the prefix or explicitly extend the kernel to support a cache. The model retains only last-token logits in the demo.

From the current project directory with the existing virtual environment activated:

```powershell
python -m pip install -r phase7/pretrained_requirements.txt --index-url https://pypi.org/simple
python -m phase7.demo_pretrained --tokenize-only
python -m phase7.demo_pretrained
python -m phase7.demo_pretrained --compare
```

The tokenizer-only command downloads a tokenizer, and the full demo downloads about 1 GB of model weights if absent. The original model weights are not distributed in this project. After the first download, use `--local-files-only` for offline reuse. The selected package version is pinned for the documented attention interface and Qwen2 forward signature. Do not substitute package versions without revalidation. The user's tokenizer/model download and SDPA forward passed (168 input tokens, 494,032,768 parameters and 151,936 logits). The initial custom backend rejected a materialized causal mask; the revised mask guard verifies it before omitting the redundant mask. The 28-test Phase 7 suite passed (including new mask tests, GQA expansion against independent PyTorch grouped attention and a mock tokenizer contract). No pretrained SQL accuracy or claimed GPU speedup for this new head count has been established.

References:
- https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct
- https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/blob/main/config.json
- https://huggingface.co/docs/transformers/v4.57.1/attention_interface
- https://huggingface.co/docs/transformers/v4.57.1/model_doc/qwen2

## Real pretrained model validation (user terminal, RTX 2050)

The user successfully ran `python -m phase7.demo_pretrained --compare --local-files-only` with adapter revision `causal-mask-verified-v2`.

| Metric | Observed result |
|---|---:|
| Input IDs shape | (1, 168) |
| Trained parameters | 494,032,768 |
| Custom kernel calls | 24 / 24 layers |
| SDPA and custom logits shape | (1, 151936) |
| Maximum absolute logit difference | 0.0234375 |
| Mean absolute logit difference | 0.004117025062441826 |
| Top-token agreement | True |
| Predicted token (both backends) | three backticks |

This confirms dispatch through all Qwen layers and matching greedy next-token choice on one prompt, not exact equality of all logits, generated SQL accuracy, or performance equivalence. Actual generation and execution-based validation follow in lessons 7.8 and 7.9.

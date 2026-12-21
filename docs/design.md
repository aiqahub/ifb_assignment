# Architecture
Inputs are finite, equal-length contiguous [B,H,N,D] tensors. The baseline accepts FP16 on CUDA, D in {32,64,128}. Causal self-attention is top-left aligned. No arbitrary padding mask, cross-attention, GQA/MQA, dropout or backward.
- Dense reference materializes scores in FP32 (FP64 if inputs are double).
- Online reference uses tiled FP64 query-stationary recurrence.
- Triton kernel assigns each program a query block and batch/head; maximum and denominator use base-2 units, accumulation is FP32, probabilities cast to FP16 for value matmul. Output FP16; LSE natural logarithm FP32.
- normalize_each is an FA1-style recurrence ablation, not the original FA1 CUDA kernel. skip_future is a controlled causal optimization.
- Fixed BM/BN=32, 4 warps, 2 stages is a baseline, not claimed optimal. Offline tuning supplies separate lookup tables for optional LSE modes. Only the RTX 2050 FP16 B=1, H=4, D=64 workload at measured lengths is tuned. Other supported shapes fall back to baseline.
- The no-LSE specialization omits the final logarithm, LSE allocation and store, but retains the online maximum and denominator. Inference only: no autograd/backward.
Benchmarks report median latency, estimated useful TFLOPs/s and optional PyTorch allocated memory delta, not DRAM traffic. Dense uses higher internal precision; PyTorch SDPA auto chooses backend.

The project implements FA2-inspired forward attention, not the complete official Dao-AILab library. For text-to-SQL, use the attention kernel as a component of a compatible trained model. The equal-length interface supports full-sequence causal prefill/recomputation, not unequal-length KV-cache decoding. Tokenization, trained weights, SQL generation and execution validation are not implemented here.


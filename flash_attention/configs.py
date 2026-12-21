"""Offline-measured launch configuration, with a conservative fallback."""
import torch


# Measured in results/tuning_extended.csv on RTX 2050, FP16, B=1, H=4, D=64.
# Keys: (sequence length, causal). Values: (BM, BN, warps, stages).
# When multiple configurations tie, retain the first measured winner.
# Log-Sum-Exp, which is a numerical technique used to compute the logarithm of the sum of exponentials of input values in a stable manner.
# In the context of attention mechanisms, it is often used to compute the normalization factor for attention scores, 
# ensuring numerical stability and preventing overflow or underflow issues during computation.
_MEASURED_WITH_LSE = {
    (128, False): (32, 64, 4, 2), 
    # 128 represents the sequence length, 
    # False indicates that causal masking is not applied, 
    # and (32, 64, 4, 2) represents the measured optimal configuration for this specific workload.
    (128, True): (32, 64, 4, 2),
    (256, False): (64, 32, 4, 3),
    (256, True): (64, 32, 4, 3),
    (512, False): (64, 64, 4, 3),
    (512, True): (64, 32, 4, 3),
    (1024, False): (64, 64, 4, 3),
    (1024, True): (64, 64, 4, 3),
    (2048, False): (64, 32, 2, 2),
    (2048, True): (64, 64, 4, 3),
    (4096, False): (64, 32, 4, 3),
    (4096, True): (64, 64, 4, 3),
}
# Forward-only sweep in results/tuning_forward_only.csv. Keep the separate
# LSE-enabled table because the kernel specialization can change the winner.
_MEASURED_FORWARD_ONLY = {
    **_MEASURED_WITH_LSE,
    (128, False): (64, 64, 4, 3),
    (128, True): (64, 64, 4, 3),
    (1024, True): (64, 64, 4, 2),
    (4096, False): (64, 32, 2, 2),
}
_BASELINE = (32, 32, 4, 2)


def select_config(q, causal=False, return_lse=False):
    """Select a measured winner only for the exact profiled workload."""
    shape = tuple(q.shape)
    config = _BASELINE
    if (q.is_cuda and q.dtype == torch.float16 and len(shape) == 4
            and (shape[0], shape[1], shape[3]) == (1, 4, 64)):
        table = _MEASURED_WITH_LSE if return_lse else _MEASURED_FORWARD_ONLY
        candidate = table.get((shape[2], causal))
        if candidate is not None and torch.cuda.get_device_name(q.device) == "NVIDIA GeForce RTX 2050":
            config = candidate
    return dict(zip(("bm", "bn", "num_warps", "num_stages"), config))

import torch
import numpy as np


def _l2_flush_and_time(fn, warmup: int = 10, runs: int = 35) -> float:
    """Measure median GPU latency (ms) with 64 MB L2 cache flush before each run."""
    l2_buf = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device="cuda")  # 64 MB
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()

    lats = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(runs):
        l2_buf.zero_()
        start.record()
        _ = fn()
        end.record()
        torch.cuda.synchronize()
        lats.append(start.elapsed_time(end))
    return float(np.median(lats))


def benchmark_cublas_fp16(M: int, N: int, K: int) -> float:
    a = torch.randn((M, K), dtype=torch.float16, device="cuda")
    b = torch.randn((K, N), dtype=torch.float16, device="cuda")
    return _l2_flush_and_time(lambda: torch.matmul(a, b))


def benchmark_torch_compile_max_autotune(M: int, N: int, K: int) -> float:
    """Benchmark torch.compile(mode='max-autotune') on GEMM (M, N, K)."""
    a = torch.randn((M, K), dtype=torch.float16, device="cuda")
    b = torch.randn((K, N), dtype=torch.float16, device="cuda")
    compiled_mm = torch.compile(lambda x, y: torch.matmul(x, y), mode="max-autotune")
    return _l2_flush_and_time(lambda: compiled_mm(a, b))

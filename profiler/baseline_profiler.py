"""Baseline operator and model profiler with CUDA event timing, percentiles, cold-start, and CPU simulation fallback."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from schemas.experiment_schema import GPUHardwareInfo, utc_now_iso


def collect_gpu_hardware_info(gpu_index: int = 0) -> GPUHardwareInfo:
    """Collect hardware metadata for a single CUDA device or return CPU fallback metadata."""
    if not torch.cuda.is_available():
        return GPUHardwareInfo(
            gpu_index=0,
            gpu_name="CPU-only (simulation)",
            compute_capability="0.0",
            sm_count=0,
            total_memory_mb=0.0,
            shared_memory_limit_bytes=0,
            l2_cache_size_bytes=None,
            memory_bandwidth_gbps=None,
            multi_gpu_mode="single-GPU",
        )

    count = torch.cuda.device_count()
    props = torch.cuda.get_device_properties(gpu_index)
    smem_limit = getattr(props, "shared_memory_per_block_optin", None) or getattr(props, "shared_memory_per_block", 49152)
    l2_bytes = getattr(props, "L2_cache_size", None)
    return GPUHardwareInfo(
        gpu_index=gpu_index,
        gpu_name=props.name,
        compute_capability=f"{props.major}.{props.minor}",
        sm_count=int(props.multi_processor_count),
        total_memory_mb=round(props.total_memory / (1024.0 * 1024.0), 2),
        shared_memory_limit_bytes=int(smem_limit),
        l2_cache_size_bytes=int(l2_bytes) if l2_bytes is not None else None,
        memory_bandwidth_gbps=None,
        multi_gpu_mode="multi-GPU" if count > 1 else "single-GPU",
    )


def compute_latency_stats(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
    }


def benchmark_callable(
    fn: Callable[[], Any],
    device: str = "cuda",
    warmup_iters: int = 10,
    bench_iters: int = 30,
    flush_l2: bool = True,
) -> Dict[str, Any]:
    """Measure cold-start latency, repeated samples, percentiles, and peak memory."""
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()

    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        _ = fn()
        torch.cuda.synchronize()
        cold_ms = (time.perf_counter() - t0) * 1000.0

        l2_buf = torch.empty(int(8e6), dtype=torch.int32, device=device) if flush_l2 else None
        for _ in range(warmup_iters):
            _ = fn()
        torch.cuda.synchronize()

        times: List[float] = []
        for _ in range(bench_iters):
            if l2_buf is not None:
                l2_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = fn()
            e.record()
            torch.cuda.synchronize()
            times.append(float(s.elapsed_time(e)))
        peak_mem_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    else:
        t0 = time.perf_counter()
        _ = fn()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(min(3, warmup_iters)):
            _ = fn()
        times = []
        for _ in range(min(10, bench_iters)):
            s = time.perf_counter()
            _ = fn()
            times.append((time.perf_counter() - s) * 1000.0)
        peak_mem_mb = 0.0

    stats = compute_latency_stats(times)
    stats["cold_start_ms"] = float(cold_ms)
    stats["peak_memory_mb"] = peak_mem_mb
    stats["samples_ms"] = times
    stats["simulation"] = not is_cuda
    return stats


def measure_operator_baseline(
    operator_type: str,
    M: int,
    N: int,
    K: int,
    dtype: torch.dtype = torch.float16,
    device: str = "cuda",
    warmup_iters: int = 10,
    bench_iters: int = 30,
    conv_details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Measure PyTorch baseline for GEMM, Softmax, LayerNorm, FusedGEMM_GELU, Attention, or Convolution."""
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    run_device = device if use_cuda else "cpu"
    run_dtype = dtype if use_cuda else torch.float32
    elem_bytes = 2 if run_dtype == torch.float16 else 4

    if operator_type == "GEMM":
        a = torch.randn((M, K), device=run_device, dtype=run_dtype)
        b = torch.randn((K, N), device=run_device, dtype=run_dtype)
        fn = lambda: torch.matmul(a, b)
        flops = 2.0 * M * N * K
        bytes_rw = 0.0
    elif operator_type == "FusedGEMM_GELU":
        a = torch.randn((M, K), device=run_device, dtype=run_dtype)
        b = torch.randn((K, N), device=run_device, dtype=run_dtype)
        bias = torch.zeros((N,), device=run_device, dtype=run_dtype)
        fn = lambda: torch.nn.functional.gelu(torch.matmul(a, b) + bias, approximate="tanh")
        flops = 2.0 * M * N * K
        bytes_rw = 0.0
    elif operator_type == "Softmax":
        x = torch.randn((M, N), device=run_device, dtype=run_dtype)
        fn = lambda: torch.softmax(x, dim=-1)
        flops = 0.0
        bytes_rw = 2.0 * M * N * elem_bytes
    elif operator_type == "LayerNorm":
        x = torch.randn((M, N), device=run_device, dtype=run_dtype)
        ln = nn.LayerNorm(N, device=run_device, dtype=run_dtype)
        fn = lambda: ln(x)
        flops = 0.0
        bytes_rw = 2.0 * M * N * elem_bytes
    elif operator_type == "Attention":
        # M = B * H * N_CTX, N = N_CTX, K = HEAD_DIM (or default B=1, H=1, N_CTX=M, HEAD_DIM=max(K, 64))
        head_dim = K if K in (32, 64, 128) else 64
        n_ctx = N if N > 1 else 128
        bh = max(1, M // n_ctx)
        q = torch.randn((1, bh, n_ctx, head_dim), device=run_device, dtype=run_dtype)
        k_t = torch.randn((1, bh, n_ctx, head_dim), device=run_device, dtype=run_dtype)
        v = torch.randn((1, bh, n_ctx, head_dim), device=run_device, dtype=run_dtype)
        fn = lambda: torch.nn.functional.scaled_dot_product_attention(q, k_t, v)
        flops = 4.0 * bh * n_ctx * n_ctx * head_dim
        bytes_rw = 0.0
    elif operator_type == "Convolution":
        cd = conv_details or {}
        b = int(cd.get("batch_size", 1))
        ci = int(cd.get("in_channels", 32))
        co = int(cd.get("out_channels", max(N, 32)))
        h = int(cd.get("height", 28))
        w = int(cd.get("width", 28))
        ks = tuple(cd.get("kernel_size", [3, 3]))
        st = tuple(cd.get("stride", [1, 1]))
        pd = tuple(cd.get("padding", [1, 1]))
        gr = int(cd.get("groups", 1))
        x = torch.randn((b, ci, h, w), device=run_device, dtype=run_dtype)
        conv = nn.Conv2d(ci, co, kernel_size=ks, stride=st, padding=pd, groups=gr, bias=False, device=run_device, dtype=run_dtype)
        fn = lambda: conv(x)
        flops = 2.0 * M * N * max(K, 1)
        bytes_rw = 0.0
    else:
        raise ValueError(f"Unsupported operator for baseline profiling: {operator_type}")

    stats = benchmark_callable(fn, device=run_device, warmup_iters=warmup_iters, bench_iters=bench_iters)
    med_s = max(stats["median_ms"] * 1e-3, 1e-9)
    if flops > 0:
        throughput = (flops / med_s) / 1e12  # TFLOPS
    else:
        throughput = (bytes_rw / med_s) / 1e9  # GB/s

    stats["throughput"] = float(throughput)
    stats["timestamp"] = utc_now_iso()
    return stats

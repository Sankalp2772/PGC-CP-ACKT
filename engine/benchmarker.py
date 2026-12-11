import time
import torch
import torch.nn as nn
from typing import Dict, Any, Tuple
from gpu_kernels.triton_gemm import launch_triton_gemm
from gpu_kernels.triton_mem_ops import launch_triton_softmax, launch_triton_layernorm

class KernelBenchmarker:
    def __init__(self, warmup_iters: int = 15, bench_iters: int = 50):
        self.warmup_iters = warmup_iters
        self.bench_iters = bench_iters
        self._l2_flush_buffer = torch.empty(int(16e6), dtype=torch.int32, device="cuda")

    def _flush_l2(self):
        self._l2_flush_buffer.zero_()

    def evaluate_candidate(
        self,
        operator: str,
        M: int,
        N: int,
        K: int,
        config: Dict[str, Any],
        dtype: torch.dtype = torch.float16
    ) -> Tuple[bool, float, float, float]:
        """
        Validates correctness and benchmarks a candidate kernel configuration.
        Returns: (is_valid, median_latency_ms, throughput_metric, compile_time_ms)
        """
        elem_bytes = 2 if dtype == torch.float16 else 4

        if operator == "GEMM":
            a = torch.randn((M, K), device="cuda", dtype=dtype)
            b = torch.randn((K, N), device="cuda", dtype=dtype)
            ref = torch.matmul(a, b)
            run_fn = lambda: launch_triton_gemm(a, b, config)
            atol, rtol = 5e-2, 2e-2
        elif operator == "Softmax":
            x = torch.randn((M, N), device="cuda", dtype=dtype)
            ref = torch.softmax(x, dim=-1)
            run_fn = lambda: launch_triton_softmax(x, config)
            atol, rtol = 1e-2, 1e-2
        elif operator == "LayerNorm":
            x = torch.randn((M, N), device="cuda", dtype=dtype)
            w = torch.ones((N,), device="cuda", dtype=dtype)
            b_vec = torch.zeros((N,), device="cuda", dtype=dtype)
            ref = nn.functional.layer_norm(x, (N,), w, b_vec, eps=1e-5)
            run_fn = lambda: launch_triton_layernorm(x, w, b_vec, config, eps=1e-5)
            atol, rtol = 1e-2, 1e-2
        else:
            raise ValueError(f"Unknown operator: {operator}")

        # 1. Compile + Numerical Validation Pass
        try:
            t0 = time.perf_counter()
            out = run_fn()
            torch.cuda.synchronize()
            compile_ms = (time.perf_counter() - t0) * 1000.0

            if torch.isnan(out).any() or not torch.allclose(out, ref, atol=atol, rtol=rtol):
                return False, float("inf"), 0.0, compile_ms
        except Exception:
            return False, float("inf"), 0.0, 0.0

        # 2. Warmup
        for _ in range(self.warmup_iters):
            _ = run_fn()
        torch.cuda.synchronize()

        # 3. Timed Benchmark Loop with L2 Flush
        times = []
        for _ in range(self.bench_iters):
            self._flush_l2()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = run_fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))

        median_ms = float(torch.tensor(times).median().item())

        if operator == "GEMM":
            throughput = (2.0 * M * N * K) / (median_ms * 1e-3) / 1e12  # TFLOPS
        else:
            bytes_rw = 2.0 * M * N * elem_bytes
            throughput = (bytes_rw / (median_ms * 1e-3)) / 1e9  # GB/s

        return True, median_ms, throughput, compile_ms

"""Common TunableOperator interface and registry for GEMM, Softmax, LayerNorm, Fused GEMM+GELU, Attention, and Convolution."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.predictor import prune_by_hardware_limits
from gpu_kernels.triton_flash_attn import generate_flash_attn_search_space, triton_flash_attention
from gpu_kernels.triton_gemm import generate_gemm_search_space, launch_triton_gemm
from gpu_kernels.triton_gemm_epilogue import triton_gemm_bias_gelu
from gpu_kernels.triton_mem_ops import (
    generate_mem_op_search_space,
    launch_triton_layernorm,
    launch_triton_softmax,
)


def _hardware_smem_limit() -> int:
    if not torch.cuda.is_available():
        return 98304
    props = torch.cuda.get_device_properties(0)
    return int(getattr(props, "shared_memory_per_block_optin", None) or getattr(props, "shared_memory_per_block", 98304))


def _percentile_stats(times_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "median_latency_ms": float(np.median(arr)),
        "p50_latency_ms": float(np.percentile(arr, 50)),
        "p90_latency_ms": float(np.percentile(arr, 90)),
        "p99_latency_ms": float(np.percentile(arr, 99)),
        "std_ms": float(np.std(arr)),
    }


class TunableOperator(ABC):
    """Unified interface for candidate generation, compilation, validation, and benchmarking."""

    operator_type: str = "BASE"

    @abstractmethod
    def generate_candidates(
        self, M: int, N: int, K: int, max_smem_bytes: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Generate hardware-pruned candidate configurations."""

    @abstractmethod
    def prepare_inputs(
        self, M: int, N: int, K: int, dtype: torch.dtype, device: str, seed: int = 42, **kwargs
    ) -> Dict[str, Any]:
        """Allocate inputs and compute PyTorch reference output."""

    @abstractmethod
    def run_candidate(self, inputs: Dict[str, Any], config: Dict[str, Any]) -> torch.Tensor:
        """Execute the candidate kernel on prepared inputs."""

    def compile_candidate(
        self, inputs: Dict[str, Any], config: Dict[str, Any]
    ) -> Tuple[bool, Optional[torch.Tensor], float, Optional[str]]:
        """Compile and run once to measure compile+cold-start time and catch JIT/resource errors."""
        t0 = time.perf_counter()
        try:
            out = self.run_candidate(inputs, config)
            if torch.cuda.is_available() and out.is_cuda:
                torch.cuda.synchronize()
            compile_ms = (time.perf_counter() - t0) * 1000.0
            return True, out, compile_ms, None
        except Exception as exc:
            compile_ms = (time.perf_counter() - t0) * 1000.0
            return False, None, compile_ms, f"{type(exc).__name__}: {exc}"

    def validate_candidate(
        self, out: torch.Tensor, inputs: Dict[str, Any], atol: float = 5e-2, rtol: float = 2e-2
    ) -> Tuple[bool, Optional[float], Optional[str]]:
        """Validate numerical equivalence against PyTorch reference."""
        ref = inputs["reference"]
        if out is None:
            return False, None, "null_output"
        if out.shape != ref.shape:
            return False, None, f"shape_mismatch:{tuple(out.shape)}!={tuple(ref.shape)}"
        if out.device != ref.device:
            return False, None, f"device_mismatch:{out.device}!={ref.device}"
        if out.dtype != ref.dtype:
            return False, None, f"dtype_mismatch:{out.dtype}!={ref.dtype}"
        if torch.isnan(out).any() or torch.isinf(out).any():
            return False, None, "nan_or_inf_output"
        diff = (out.float() - ref.float()).abs()
        max_err = float(diff.max().item())
        if not math.isfinite(max_err):
            return False, None, "non_finite_error"
        passed = bool(torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol))
        return passed, max_err, None if passed else f"max_abs_error={max_err:.5f}"

    def compute_throughput(self, M: int, N: int, K: int, median_ms: float, elem_bytes: int = 2) -> float:
        med_s = max(median_ms * 1e-3, 1e-9)
        return (2.0 * M * N * K) / med_s / 1e12

    def benchmark_candidate(
        self,
        M: int,
        N: int,
        K: int,
        config: Dict[str, Any],
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        warmup_iters: int = 10,
        bench_iters: int = 30,
        seed: int = 42,
        **kwargs,
    ) -> Dict[str, Any]:
        """Full compile -> validate -> cold-start -> warmup -> CUDA event benchmark pass."""
        use_cuda = device.startswith("cuda") and torch.cuda.is_available()
        run_device = device if use_cuda else "cpu"
        run_dtype = dtype if use_cuda else torch.float32
        elem_bytes = 2 if run_dtype == torch.float16 else 4

        inputs = self.prepare_inputs(M, N, K, run_dtype, run_device, seed=seed, **kwargs)

        if not use_cuda:
            # Explicit CPU simulation fallback (runs PyTorch reference on CPU and marks simulation=True)
            t0 = time.perf_counter()
            out = inputs["reference_fn"]()
            cold_ms = (time.perf_counter() - t0) * 1000.0
            times = []
            for _ in range(min(10, bench_iters)):
                s = time.perf_counter()
                _ = inputs["reference_fn"]()
                times.append((time.perf_counter() - s) * 1000.0)
            stats = _percentile_stats(times)
            return {
                "compile_time_ms": cold_ms,
                "validation_passed": True,
                "max_abs_error": 0.0,
                "cold_start_latency_ms": cold_ms,
                **stats,
                "throughput": self.compute_throughput(M, N, K, stats["median_latency_ms"], elem_bytes),
                "memory_used_mb": 0.0,
                "failure_reason": None,
                "simulation": True,
            }

        torch.cuda.reset_peak_memory_stats()
        ok, out, compile_ms, err = self.compile_candidate(inputs, config)
        if not ok:
            return {
                "compile_time_ms": compile_ms,
                "validation_passed": False,
                "max_abs_error": None,
                "cold_start_latency_ms": None,
                "median_latency_ms": None,
                "p50_latency_ms": None,
                "p90_latency_ms": None,
                "p99_latency_ms": None,
                "std_ms": None,
                "throughput": 0.0,
                "memory_used_mb": 0.0,
                "failure_reason": err or "compile_failure",
                "simulation": False,
            }

        atol = inputs.get("atol", 5e-2)
        rtol = inputs.get("rtol", 2e-2)
        valid, max_err, val_err = self.validate_candidate(out, inputs, atol=atol, rtol=rtol)
        if not valid:
            return {
                "compile_time_ms": compile_ms,
                "validation_passed": False,
                "max_abs_error": max_err,
                "cold_start_latency_ms": compile_ms,
                "median_latency_ms": None,
                "p50_latency_ms": None,
                "p90_latency_ms": None,
                "p99_latency_ms": None,
                "std_ms": None,
                "throughput": 0.0,
                "memory_used_mb": float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)),
                "failure_reason": val_err or "validation_failure",
                "simulation": False,
            }

        # Warmup
        for _ in range(warmup_iters):
            _ = self.run_candidate(inputs, config)
        torch.cuda.synchronize()

        l2_flush = torch.empty(int(8e6), dtype=torch.int32, device=run_device)
        times: List[float] = []
        for _ in range(bench_iters):
            l2_flush.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = self.run_candidate(inputs, config)
            e.record()
            torch.cuda.synchronize()
            times.append(float(s.elapsed_time(e)))

        stats = _percentile_stats(times)
        mem_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        return {
            "compile_time_ms": compile_ms,
            "validation_passed": True,
            "max_abs_error": max_err,
            "cold_start_latency_ms": compile_ms,
            **stats,
            "throughput": self.compute_throughput(M, N, K, stats["median_latency_ms"], elem_bytes),
            "memory_used_mb": mem_mb,
            "failure_reason": None,
            "simulation": False,
        }


class GEMMOperator(TunableOperator):
    operator_type = "GEMM"

    def generate_candidates(self, M: int, N: int, K: int, max_smem_bytes: Optional[int] = None) -> List[Dict[str, Any]]:
        limit = max_smem_bytes or _hardware_smem_limit()
        return prune_by_hardware_limits(generate_gemm_search_space(), max_smem_bytes=limit)

    def prepare_inputs(self, M: int, N: int, K: int, dtype: torch.dtype, device: str, seed: int = 42, **kwargs):
        rng = torch.Generator(device=device).manual_seed(seed)
        a = torch.randn((M, K), generator=rng, device=device, dtype=dtype)
        b = torch.randn((K, N), generator=rng, device=device, dtype=dtype)
        ref = torch.matmul(a, b)
        return {
            "a": a, "b": b, "reference": ref,
            "reference_fn": lambda: torch.matmul(a, b),
            "atol": 5e-2, "rtol": 2e-2,
        }

    def run_candidate(self, inputs: Dict[str, Any], config: Dict[str, Any]) -> torch.Tensor:
        return launch_triton_gemm(inputs["a"], inputs["b"], config)


class SoftmaxOperator(TunableOperator):
    operator_type = "Softmax"

    def generate_candidates(self, M: int, N: int, K: int, max_smem_bytes: Optional[int] = None) -> List[Dict[str, Any]]:
        return generate_mem_op_search_space(N)

    def prepare_inputs(self, M: int, N: int, K: int, dtype: torch.dtype, device: str, seed: int = 42, **kwargs):
        rng = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((M, N), generator=rng, device=device, dtype=dtype)
        ref = torch.softmax(x, dim=-1)
        return {
            "x": x, "reference": ref,
            "reference_fn": lambda: torch.softmax(x, dim=-1),
            "atol": 1e-2, "rtol": 1e-2,
        }

    def run_candidate(self, inputs: Dict[str, Any], config: Dict[str, Any]) -> torch.Tensor:
        return launch_triton_softmax(inputs["x"], config)

    def compute_throughput(self, M: int, N: int, K: int, median_ms: float, elem_bytes: int = 2) -> float:
        med_s = max(median_ms * 1e-3, 1e-9)
        return (2.0 * M * N * elem_bytes / med_s) / 1e9  # GB/s


class LayerNormOperator(TunableOperator):
    operator_type = "LayerNorm"

    def generate_candidates(self, M: int, N: int, K: int, max_smem_bytes: Optional[int] = None) -> List[Dict[str, Any]]:
        return generate_mem_op_search_space(N)

    def prepare_inputs(self, M: int, N: int, K: int, dtype: torch.dtype, device: str, seed: int = 42, **kwargs):
        rng = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((M, N), generator=rng, device=device, dtype=dtype)
        w = torch.ones((N,), device=device, dtype=dtype)
        b = torch.zeros((N,), device=device, dtype=dtype)
        ref = F.layer_norm(x, (N,), w, b, eps=1e-5)
        return {
            "x": x, "w": w, "b": b, "reference": ref,
            "reference_fn": lambda: F.layer_norm(x, (N,), w, b, eps=1e-5),
            "atol": 1e-2, "rtol": 1e-2,
        }

    def run_candidate(self, inputs: Dict[str, Any], config: Dict[str, Any]) -> torch.Tensor:
        return launch_triton_layernorm(inputs["x"], inputs["w"], inputs["b"], config, eps=1e-5)

    def compute_throughput(self, M: int, N: int, K: int, median_ms: float, elem_bytes: int = 2) -> float:
        med_s = max(median_ms * 1e-3, 1e-9)
        return (2.0 * M * N * elem_bytes / med_s) / 1e9  # GB/s


class FusedGEMMGELUOperator(TunableOperator):
    operator_type = "FusedGEMM_GELU"

    def generate_candidates(self, M: int, N: int, K: int, max_smem_bytes: Optional[int] = None) -> List[Dict[str, Any]]:
        limit = max_smem_bytes or _hardware_smem_limit()
        return prune_by_hardware_limits(generate_gemm_search_space(), max_smem_bytes=limit)

    def prepare_inputs(self, M: int, N: int, K: int, dtype: torch.dtype, device: str, seed: int = 42, **kwargs):
        rng = torch.Generator(device=device).manual_seed(seed)
        a = torch.randn((M, K), generator=rng, device=device, dtype=dtype)
        b = torch.randn((K, N), generator=rng, device=device, dtype=dtype)
        bias = torch.randn((N,), generator=rng, device=device, dtype=dtype) * 0.1
        ref = F.gelu(torch.matmul(a, b) + bias, approximate="tanh")
        return {
            "a": a, "b": b, "bias": bias, "reference": ref,
            "reference_fn": lambda: F.gelu(torch.matmul(a, b) + bias, approximate="tanh"),
            "atol": 6e-2, "rtol": 2e-2,
        }

    def run_candidate(self, inputs: Dict[str, Any], config: Dict[str, Any]) -> torch.Tensor:
        return triton_gemm_bias_gelu(inputs["a"], inputs["b"], inputs["bias"], config, apply_gelu=True)


class AttentionOperator(TunableOperator):
    operator_type = "Attention"

    def generate_candidates(self, M: int, N: int, K: int, max_smem_bytes: Optional[int] = None) -> List[Dict[str, Any]]:
        return generate_flash_attn_search_space()

    def prepare_inputs(self, M: int, N: int, K: int, dtype: torch.dtype, device: str, seed: int = 42, **kwargs):
        head_dim = K if K in (32, 64, 128) else 64
        n_ctx = N if N > 1 else 128
        bh = max(1, M // n_ctx)
        rng = torch.Generator(device=device).manual_seed(seed)
        q = torch.randn((1, bh, n_ctx, head_dim), generator=rng, device=device, dtype=dtype)
        k_t = torch.randn((1, bh, n_ctx, head_dim), generator=rng, device=device, dtype=dtype)
        v = torch.randn((1, bh, n_ctx, head_dim), generator=rng, device=device, dtype=dtype)

        # Explicit step-by-step PyTorch reference: Q @ K^T -> softmax -> softmax @ V
        scale = 1.0 / math.sqrt(head_dim)
        qk = torch.matmul(q, k_t.transpose(-2, -1)) * scale
        probs = torch.softmax(qk.float(), dim=-1).to(dtype)
        ref = torch.matmul(probs, v)

        return {
            "q": q, "k": k_t, "v": v, "qk_ref": qk, "probs_ref": probs, "reference": ref,
            "reference_fn": lambda: F.scaled_dot_product_attention(q, k_t, v),
            "atol": 3e-2, "rtol": 2e-2,
        }

    def run_candidate(self, inputs: Dict[str, Any], config: Dict[str, Any]) -> torch.Tensor:
        return triton_flash_attention(inputs["q"], inputs["k"], inputs["v"], config)

    def compute_throughput(self, M: int, N: int, K: int, median_ms: float, elem_bytes: int = 2) -> float:
        head_dim = K if K in (32, 64, 128) else 64
        n_ctx = N if N > 1 else 128
        bh = max(1, M // n_ctx)
        flops = 4.0 * bh * n_ctx * n_ctx * head_dim
        med_s = max(median_ms * 1e-3, 1e-9)
        return (flops / med_s) / 1e12


class ConvolutionOperator(TunableOperator):
    """
    Im2col-to-GEMM Triton convolution when groups == 1;
    explicitly falls back to PyTorch/cuDNN for grouped convolutions.
    """

    operator_type = "Convolution"

    def generate_candidates(self, M: int, N: int, K: int, max_smem_bytes: Optional[int] = None) -> List[Dict[str, Any]]:
        limit = max_smem_bytes or _hardware_smem_limit()
        return prune_by_hardware_limits(generate_gemm_search_space(), max_smem_bytes=limit)

    def prepare_inputs(self, M: int, N: int, K: int, dtype: torch.dtype, device: str, seed: int = 42, **kwargs):
        cd = kwargs.get("conv_details") or {}
        b = int(cd.get("batch_size", 1))
        ci = int(cd.get("in_channels", 32))
        co = int(cd.get("out_channels", max(N, 32)))
        h = int(cd.get("height", 28))
        w = int(cd.get("width", 28))
        ks = tuple(cd.get("kernel_size", [3, 3]))
        st = tuple(cd.get("stride", [1, 1]))
        pd = tuple(cd.get("padding", [1, 1]))
        gr = int(cd.get("groups", 1))

        rng = torch.Generator(device=device).manual_seed(seed)
        x = torch.randn((b, ci, h, w), generator=rng, device=device, dtype=dtype)
        weight = torch.randn((co, ci // gr, ks[0], ks[1]), generator=rng, device=device, dtype=dtype) * 0.05
        ref = F.conv2d(x, weight, stride=st, padding=pd, groups=gr)
        return {
            "x": x, "weight": weight, "stride": st, "padding": pd, "groups": gr,
            "kernel_size": ks, "out_shape": tuple(ref.shape),
            "reference": ref,
            "reference_fn": lambda: F.conv2d(x, weight, stride=st, padding=pd, groups=gr),
            "atol": 5e-2, "rtol": 2e-2,
        }

    def run_candidate(self, inputs: Dict[str, Any], config: Dict[str, Any]) -> torch.Tensor:
        if inputs["groups"] != 1:
            # Explicit PyTorch/cuDNN fallback for grouped/depthwise convolutions
            return F.conv2d(
                inputs["x"], inputs["weight"],
                stride=inputs["stride"], padding=inputs["padding"], groups=inputs["groups"]
            )
        # Real im2col -> Triton GEMM implementation
        x = inputs["x"]
        w = inputs["weight"]
        b_sz, c_out, h_out, w_out = inputs["out_shape"]
        cols = F.unfold(x, kernel_size=inputs["kernel_size"], padding=inputs["padding"], stride=inputs["stride"])
        # cols: (B, K, H_out*W_out) -> (B*H_out*W_out, K)
        a_2d = cols.transpose(1, 2).reshape(-1, w.numel() // c_out).contiguous()
        b_2d = w.reshape(c_out, -1).t().contiguous()
        c_2d = launch_triton_gemm(a_2d, b_2d, config)
        return c_2d.reshape(b_sz, h_out, w_out, c_out).permute(0, 3, 1, 2).contiguous()


OPERATOR_REGISTRY: Dict[str, TunableOperator] = {
    "GEMM": GEMMOperator(),
    "Softmax": SoftmaxOperator(),
    "LayerNorm": LayerNormOperator(),
    "FusedGEMM_GELU": FusedGEMMGELUOperator(),
    "Attention": AttentionOperator(),
    "Convolution": ConvolutionOperator(),
}


def get_operator(operator_type: str) -> TunableOperator:
    if operator_type not in OPERATOR_REGISTRY:
        raise ValueError(f"Unknown tunable operator: {operator_type}. Available: {list(OPERATOR_REGISTRY)}")
    return OPERATOR_REGISTRY[operator_type]

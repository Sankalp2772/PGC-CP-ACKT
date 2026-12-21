"""Safe baseline fallback policy for selective kernel patching."""

from __future__ import annotations

from typing import Any, Dict, Optional

from schemas.experiment_schema import FallbackDecisionRecord


DEFAULT_SPEEDUP_THRESHOLD = 1.02
DEFAULT_MAX_REL_STD = 0.35


def evaluate_fallback_policy(
    workload_id: str,
    operator_type: str,
    M: int,
    N: int,
    K: int,
    baseline_latency_ms: float,
    custom_kernel_is_correct: bool,
    custom_kernel_confirmed_latency_ms: Optional[float],
    selected_config: Optional[Dict[str, Any]] = None,
    layer_name: Optional[str] = None,
    gpu_name: str = "unknown",
    speedup_threshold: float = DEFAULT_SPEEDUP_THRESHOLD,
    compile_failed: bool = False,
    runtime_failed: bool = False,
    measurement_cv: Optional[float] = None,
    max_rel_std: float = DEFAULT_MAX_REL_STD,
    confidence_ok: bool = True,
) -> FallbackDecisionRecord:
    """
    Decide whether to select a custom kernel or retain the PyTorch/cuBLAS baseline.
    Never selects an unvalidated, unstable, or slower kernel.
    """
    if compile_failed:
        return FallbackDecisionRecord(
            workload_id=workload_id,
            operator_type=operator_type,
            layer_name=layer_name,
            M=M, N=N, K=K,
            custom_kernel_is_correct=False,
            custom_kernel_confirmed_latency_ms=None,
            baseline_latency_ms=baseline_latency_ms,
            custom_kernel_speedup=None,
            speedup_threshold=speedup_threshold,
            selected_custom_kernel=False,
            decision_reason="baseline_fallback_compile_failure",
            selected_config=None,
            gpu_name=gpu_name,
        )

    if runtime_failed:
        return FallbackDecisionRecord(
            workload_id=workload_id,
            operator_type=operator_type,
            layer_name=layer_name,
            M=M, N=N, K=K,
            custom_kernel_is_correct=False,
            custom_kernel_confirmed_latency_ms=None,
            baseline_latency_ms=baseline_latency_ms,
            custom_kernel_speedup=None,
            speedup_threshold=speedup_threshold,
            selected_custom_kernel=False,
            decision_reason="baseline_fallback_runtime_failure",
            selected_config=None,
            gpu_name=gpu_name,
        )

    if not custom_kernel_is_correct or custom_kernel_confirmed_latency_ms is None or custom_kernel_confirmed_latency_ms <= 0:
        return FallbackDecisionRecord(
            workload_id=workload_id,
            operator_type=operator_type,
            layer_name=layer_name,
            M=M, N=N, K=K,
            custom_kernel_is_correct=False,
            custom_kernel_confirmed_latency_ms=custom_kernel_confirmed_latency_ms,
            baseline_latency_ms=baseline_latency_ms,
            custom_kernel_speedup=None,
            speedup_threshold=speedup_threshold,
            selected_custom_kernel=False,
            decision_reason="baseline_fallback_invalid_output",
            selected_config=None,
            gpu_name=gpu_name,
        )

    if measurement_cv is not None and measurement_cv > max_rel_std:
        speedup = baseline_latency_ms / custom_kernel_confirmed_latency_ms
        return FallbackDecisionRecord(
            workload_id=workload_id,
            operator_type=operator_type,
            layer_name=layer_name,
            M=M, N=N, K=K,
            custom_kernel_is_correct=True,
            custom_kernel_confirmed_latency_ms=custom_kernel_confirmed_latency_ms,
            baseline_latency_ms=baseline_latency_ms,
            custom_kernel_speedup=speedup,
            speedup_threshold=speedup_threshold,
            selected_custom_kernel=False,
            decision_reason="baseline_fallback_unstable_measurement",
            selected_config=None,
            gpu_name=gpu_name,
        )

    if not confidence_ok:
        speedup = baseline_latency_ms / custom_kernel_confirmed_latency_ms
        return FallbackDecisionRecord(
            workload_id=workload_id,
            operator_type=operator_type,
            layer_name=layer_name,
            M=M, N=N, K=K,
            custom_kernel_is_correct=True,
            custom_kernel_confirmed_latency_ms=custom_kernel_confirmed_latency_ms,
            baseline_latency_ms=baseline_latency_ms,
            custom_kernel_speedup=speedup,
            speedup_threshold=speedup_threshold,
            selected_custom_kernel=False,
            decision_reason="baseline_fallback_insufficient_confidence",
            selected_config=None,
            gpu_name=gpu_name,
        )

    custom_kernel_speedup = baseline_latency_ms / custom_kernel_confirmed_latency_ms

    if (
        custom_kernel_is_correct
        and custom_kernel_confirmed_latency_ms < baseline_latency_ms
        and custom_kernel_speedup >= speedup_threshold
    ):
        return FallbackDecisionRecord(
            workload_id=workload_id,
            operator_type=operator_type,
            layer_name=layer_name,
            M=M, N=N, K=K,
            custom_kernel_is_correct=True,
            custom_kernel_confirmed_latency_ms=custom_kernel_confirmed_latency_ms,
            baseline_latency_ms=baseline_latency_ms,
            custom_kernel_speedup=custom_kernel_speedup,
            speedup_threshold=speedup_threshold,
            selected_custom_kernel=True,
            decision_reason="selected_custom_kernel",
            selected_config=selected_config,
            gpu_name=gpu_name,
        )

    return FallbackDecisionRecord(
        workload_id=workload_id,
        operator_type=operator_type,
        layer_name=layer_name,
        M=M, N=N, K=K,
        custom_kernel_is_correct=True,
        custom_kernel_confirmed_latency_ms=custom_kernel_confirmed_latency_ms,
        baseline_latency_ms=baseline_latency_ms,
        custom_kernel_speedup=custom_kernel_speedup,
        speedup_threshold=speedup_threshold,
        selected_custom_kernel=False,
        decision_reason="baseline_fallback_slower",
        selected_config=None,
        gpu_name=gpu_name,
    )

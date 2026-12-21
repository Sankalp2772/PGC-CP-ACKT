"""Typed Pydantic schemas for workload extraction, tuning trials, fallback decisions, and end-to-end evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class GPUHardwareInfo(BaseModel):
    gpu_index: int = 0
    gpu_name: str
    compute_capability: str
    sm_count: int = 0
    total_memory_mb: float = 0.0
    shared_memory_limit_bytes: int = 0
    l2_cache_size_bytes: Optional[int] = None
    memory_bandwidth_gbps: Optional[float] = None
    multi_gpu_mode: Literal["single-GPU", "multi-GPU"] = "single-GPU"


class ConvDetails(BaseModel):
    batch_size: int
    in_channels: int
    out_channels: int
    height: int
    width: int
    kernel_size: List[int]
    stride: List[int]
    padding: List[int]
    groups: int
    equivalent_gemm_M: Optional[int] = None
    equivalent_gemm_N: Optional[int] = None
    equivalent_gemm_K: Optional[int] = None


class ExtractedOperatorRecord(BaseModel):
    workload_id: str = ""
    model_name: str
    model_version: str
    layer_name: str
    operator_type: str
    input_shapes: List[List[int]]
    output_shapes: List[List[int]]
    M: int
    N: int
    K: int
    dtype: str
    batch_size: int
    sequence_length: Optional[int] = None
    frequency: int = 1
    baseline_latency_ms: float = 0.0
    peak_memory_mb: float = 0.0
    gpu_name: str
    compute_capability: str
    timestamp: str = Field(default_factory=utc_now_iso)
    extraction_method: str = "forward_hooks"
    weight_provenance: Literal["pretrained", "randomly_initialized", "synthetic_fallback"] = "randomly_initialized"
    conv_details: Optional[ConvDetails] = None
    simulation: bool = False


class TuningTrialRecord(BaseModel):
    workload_id: str
    operator_type: str
    configuration: Dict[str, Any]
    search_strategy: str
    trial_index: int
    compile_time_ms: float = 0.0
    validation_passed: bool = False
    max_abs_error: Optional[float] = None
    median_latency_ms: Optional[float] = None
    p50_latency_ms: Optional[float] = None
    p90_latency_ms: Optional[float] = None
    p99_latency_ms: Optional[float] = None
    cold_start_latency_ms: Optional[float] = None
    throughput: float = 0.0
    memory_used_mb: float = 0.0
    search_wall_time_s: float = 0.0
    confirmation_latency_ms: Optional[float] = None
    baseline_latency_ms: Optional[float] = None
    speedup: Optional[float] = None
    selected: bool = False
    fallback_used: bool = False
    failure_reason: Optional[str] = None
    gpu_name: str = "unknown"
    compute_capability: str = "0.0"
    simulation: bool = False


class FallbackDecisionRecord(BaseModel):
    workload_id: str
    operator_type: str
    layer_name: Optional[str] = None
    M: int
    N: int
    K: int
    custom_kernel_is_correct: bool
    custom_kernel_confirmed_latency_ms: Optional[float]
    baseline_latency_ms: float
    custom_kernel_speedup: Optional[float]
    speedup_threshold: float = 1.02
    selected_custom_kernel: bool
    decision_reason: Literal[
        "selected_custom_kernel",
        "baseline_fallback_invalid_output",
        "baseline_fallback_compile_failure",
        "baseline_fallback_runtime_failure",
        "baseline_fallback_slower",
        "baseline_fallback_unstable_measurement",
        "baseline_fallback_insufficient_confidence",
    ]
    selected_config: Optional[Dict[str, Any]] = None
    gpu_name: str = "unknown"
    timestamp: str = Field(default_factory=utc_now_iso)


class SearchStrategySummary(BaseModel):
    workload_id: str
    operator_type: str
    strategy: str
    requested_strategy: Optional[str] = None
    executed_strategy: Optional[str] = None
    strategy_fallback_reason: Optional[str] = None
    training_row_count: int = 0
    training_device_cohort: Optional[str] = None
    split_id: Optional[str] = None
    candidate_budget: int
    valid_trials: int
    failed_trials: int
    best_latency_ms: Optional[float] = None
    best_throughput: float = 0.0
    search_wall_time_s: float = 0.0
    compilation_time_s: float = 0.0
    best_trial_index: Optional[int] = None
    regret_pct: Optional[float] = None
    transfer_performance: Optional[Dict[str, Any]] = None
    seed: int = 42


class EndToEndBenchmarkRecord(BaseModel):
    model_name: str
    model_version: str
    weight_provenance: Literal["pretrained", "randomly_initialized", "synthetic_fallback"]
    gpu_name: str
    compute_capability: str
    batch_size: int
    sequence_length: Optional[int] = None
    dtype: str
    baseline_total_latency_ms: float
    baseline_p50_ms: float
    baseline_p90_ms: float
    baseline_p99_ms: float
    baseline_throughput: float
    tuned_total_latency_ms: float
    tuned_p50_ms: float
    tuned_p90_ms: float
    tuned_p99_ms: float
    tuned_throughput: float
    speedup: float
    training_step_baseline_ms: Optional[float] = None
    training_step_tuned_ms: Optional[float] = None
    peak_gpu_memory_baseline_mb: float = 0.0
    peak_gpu_memory_tuned_mb: float = 0.0
    operators_extracted: int
    operators_tuned: int
    operators_patched: int
    baseline_fallbacks: int
    numerical_output_error: Optional[float] = None
    accuracy_metric_name: Optional[str] = None
    accuracy_baseline: Optional[float] = None
    accuracy_tuned: Optional[float] = None
    tuning_overhead_s: float = 0.0
    break_even_inferences: Optional[int] = None
    simulation: bool = False
    timestamp: str = Field(default_factory=utc_now_iso)


class ExperimentMetadata(BaseModel):
    experiment_id: str
    seed: int = 42
    mode: Literal["cuda_live", "cpu_simulation"] = "cuda_live"
    multi_gpu_mode: Literal["single-GPU", "multi-GPU"] = "single-GPU"
    gpus: List[GPUHardwareInfo] = Field(default_factory=list)
    python_version: str
    torch_version: str
    triton_version: Optional[str] = None
    speedup_threshold: float = 1.02
    timestamp: str = Field(default_factory=utc_now_iso)
    notes: Optional[str] = None

"""Comprehensive test suite for PGC-CP-ACKT (CPU-safe + CUDA integration when GPU is available)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from db.knowledge_base import KnowledgeBase
from engine.fallback_policy import evaluate_fallback_policy
from engine.operator_registry import OPERATOR_REGISTRY, get_operator
from engine.predictor import prune_by_hardware_limits
from engine.tuning_pipeline import tune_workload_operator
from profiler.model_workload_extractor import extract_model_workloads
from schemas.experiment_schema import (
    EndToEndBenchmarkRecord,
    ExperimentMetadata,
    ExtractedOperatorRecord,
    FallbackDecisionRecord,
    TuningTrialRecord,
)


def test_workload_extraction_and_gemm_shape_conversion(tmp_path: Path):
    for model_key in ["bert", "resnet18", "mobilenet_v2", "llama_mlp"]:
        records, meta = extract_model_workloads(
            model_key,
            device="cpu",
            dtype=torch.float32,
            batch_size=2,
            seq_len=16,
            profile_baselines=False,
            output_dir=tmp_path,
        )
        assert len(records) > 0
        assert meta["weight_provenance"] in ("pretrained", "randomly_initialized", "synthetic_fallback")
        json_file = tmp_path / f"{meta['model_name']}_workloads.json"
        assert json_file.is_file()
        parsed = json.loads(json_file.read_text(encoding="utf-8"))
        assert parsed["operator_count"] == len(records)

        if model_key == "llama_mlp":
            gemms = [r for r in records if r.operator_type == "GEMM"]
            assert any(r.M == 2 * 16 and r.K == 1024 and r.N == 2816 for r in gemms)
        if model_key == "resnet18":
            convs = [r for r in records if r.operator_type == "Convolution"]
            assert any(r.conv_details is not None and r.conv_details.equivalent_gemm_N == r.N for r in convs)


def test_candidate_generation_and_hardware_pruning():
    for op_name in OPERATOR_REGISTRY:
        op = get_operator(op_name)
        cands = op.generate_candidates(64, 128, 64, max_smem_bytes=49152)
        assert len(cands) > 0

    full_gemm = get_operator("GEMM").generate_candidates(128, 128, 128, max_smem_bytes=1024 * 1024)
    tight_gemm = prune_by_hardware_limits(full_gemm, max_smem_bytes=16384)
    assert len(tight_gemm) < len(full_gemm)


def test_numerical_validation():
    op = get_operator("GEMM")
    inputs = op.prepare_inputs(16, 16, 16, torch.float32, "cpu", seed=42)
    ok, err, reason = op.validate_candidate(inputs["reference"].clone(), inputs)
    assert ok is True
    assert err == 0.0
    assert reason is None

    bad = inputs["reference"].clone()
    bad[0, 0] = float("nan")
    ok_nan, _, reason_nan = op.validate_candidate(bad, inputs)
    assert ok_nan is False
    assert reason_nan == "nan_or_inf_output"


def test_fallback_policy_all_reasons():
    d_sel = evaluate_fallback_policy("w1", "GEMM", 64, 64, 64, 1.0, True, 0.80, {"BLOCK_M": 64})
    assert d_sel.selected_custom_kernel is True
    assert d_sel.decision_reason == "selected_custom_kernel"

    d_inv = evaluate_fallback_policy("w1", "GEMM", 64, 64, 64, 1.0, False, 0.80)
    assert d_inv.selected_custom_kernel is False
    assert d_inv.decision_reason == "baseline_fallback_invalid_output"

    d_cmp = evaluate_fallback_policy("w1", "GEMM", 64, 64, 64, 1.0, False, None, compile_failed=True)
    assert d_cmp.decision_reason == "baseline_fallback_compile_failure"

    d_rt = evaluate_fallback_policy("w1", "GEMM", 64, 64, 64, 1.0, False, None, runtime_failed=True)
    assert d_rt.decision_reason == "baseline_fallback_runtime_failure"

    d_slow = evaluate_fallback_policy("w1", "GEMM", 64, 64, 64, 1.0, True, 1.01, speedup_threshold=1.02)
    assert d_slow.selected_custom_kernel is False
    assert d_slow.decision_reason == "baseline_fallback_slower"

    d_unst = evaluate_fallback_policy("w1", "GEMM", 64, 64, 64, 1.0, True, 0.5, measurement_cv=0.9)
    assert d_unst.decision_reason == "baseline_fallback_unstable_measurement"

    d_conf = evaluate_fallback_policy("w1", "GEMM", 64, 64, 64, 1.0, True, 0.5, confidence_ok=False)
    assert d_conf.decision_reason == "baseline_fallback_insufficient_confidence"


def test_search_budget_and_cpu_simulation_graceful(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rec = ExtractedOperatorRecord(
        workload_id="sim_gemm_1",
        model_name="llama_mlp",
        model_version="test",
        layer_name="layers.0.gate_proj",
        operator_type="GEMM",
        input_shapes=[[2, 16, 64]],
        output_shapes=[[2, 16, 64]],
        M=32, N=64, K=64,
        dtype="float32",
        batch_size=2,
        sequence_length=16,
        frequency=1,
        baseline_latency_ms=0.5,
        peak_memory_mb=0.0,
        gpu_name="CPU-only (simulation)",
        compute_capability="0.0",
        extraction_method="forward_hooks",
        simulation=True,
    )
    trials, summary, decision = tune_workload_operator(
        rec, strategy="random", budget=3, seed=42, warmup_iters=1, bench_iters=3, output_dir=tmp_path
    )
    assert len(trials) == 3
    assert summary.candidate_budget == 3
    assert all(t.simulation is True for t in trials)
    assert decision.workload_id == "sim_gemm_1"


def test_database_persistence_and_schemas(tmp_path: Path):
    db_file = tmp_path / "test.db"
    kb = KnowledgeBase(str(db_file))
    rec = ExtractedOperatorRecord(
        workload_id="w_db_1",
        model_name="bert-base",
        model_version="test",
        layer_name="encoder.0",
        operator_type="GEMM",
        input_shapes=[[2, 16, 64]],
        output_shapes=[[2, 16, 64]],
        M=32, N=64, K=64,
        dtype="float16",
        batch_size=2,
        sequence_length=16,
        frequency=1,
        baseline_latency_ms=0.1,
        peak_memory_mb=1.0,
        gpu_name="TestGPU",
        compute_capability="8.6",
    )
    kb.upsert_extracted_workload(rec)
    trial = TuningTrialRecord(
        workload_id="w_db_1",
        operator_type="GEMM",
        configuration={"BLOCK_M": 32},
        search_strategy="grid",
        trial_index=0,
        validation_passed=True,
        median_latency_ms=0.08,
    )
    kb.insert_tuning_trial(trial)
    dec = FallbackDecisionRecord(
        workload_id="w_db_1",
        operator_type="GEMM",
        M=32, N=64, K=64,
        custom_kernel_is_correct=True,
        custom_kernel_confirmed_latency_ms=0.08,
        baseline_latency_ms=0.1,
        custom_kernel_speedup=1.25,
        selected_custom_kernel=True,
        decision_reason="selected_custom_kernel",
    )
    kb.insert_selected_kernel(dec)
    e2e = EndToEndBenchmarkRecord(
        model_name="bert-base",
        model_version="test",
        weight_provenance="randomly_initialized",
        gpu_name="TestGPU",
        compute_capability="8.6",
        batch_size=2,
        sequence_length=16,
        dtype="float16",
        baseline_total_latency_ms=2.0,
        baseline_p50_ms=2.0,
        baseline_p90_ms=2.1,
        baseline_p99_ms=2.2,
        baseline_throughput=1000.0,
        tuned_total_latency_ms=1.8,
        tuned_p50_ms=1.8,
        tuned_p90_ms=1.9,
        tuned_p99_ms=2.0,
        tuned_throughput=1111.0,
        speedup=1.11,
        operators_extracted=4,
        operators_tuned=2,
        operators_patched=1,
        baseline_fallbacks=1,
    )
    kb.insert_end_to_end_benchmark(e2e)
    meta = ExperimentMetadata(
        experiment_id="exp_test",
        python_version="3.14",
        torch_version="2.15",
    )
    kb.upsert_experiment_metadata(meta)

    row_count = kb.conn.execute("SELECT COUNT(*) FROM extracted_workloads").fetchone()[0]
    assert row_count == 1
    assert kb.conn.execute("SELECT COUNT(*) FROM tuning_trials").fetchone()[0] == 1
    assert kb.conn.execute("SELECT COUNT(*) FROM selected_kernels").fetchone()[0] == 1
    assert kb.conn.execute("SELECT COUNT(*) FROM end_to_end_benchmarks").fetchone()[0] == 1
    assert kb.conn.execute("SELECT COUNT(*) FROM experiment_metadata").fetchone()[0] == 1


def test_dashboard_compiles():
    root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-m", "py_compile", str(root / "dashboard" / "app.py")],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_live_small_operators():
    shapes = [
        ("GEMM", 64, 64, 64),
        ("Softmax", 64, 64, 1),
        ("LayerNorm", 64, 64, 1),
        ("FusedGEMM_GELU", 64, 64, 64),
        ("Attention", 64, 64, 64),
    ]
    for op_name, M, N, K in shapes:
        op = get_operator(op_name)
        cfg = op.generate_candidates(M, N, K)[0]
        res = op.benchmark_candidate(M, N, K, cfg, dtype=torch.float16, device="cuda", warmup_iters=2, bench_iters=5)
        assert res["simulation"] is False
        assert "compile_time_ms" in res

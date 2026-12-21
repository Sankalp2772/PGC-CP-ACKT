"""Phase 1 integrity tests: strategy identity, leakage prevention, reversible patching, and regression rollback."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from db.knowledge_base import KnowledgeBase, TuningRecord
from engine.model_patcher import ReversiblePatcher
from engine.tuning_pipeline import tune_workload_operator
from schemas.experiment_schema import ExtractedOperatorRecord


def _make_dummy_workload(wid: str = "w_test", M: int = 32, N: int = 64, K: int = 64) -> ExtractedOperatorRecord:
    return ExtractedOperatorRecord(
        workload_id=wid,
        model_name="llama_mlp",
        model_version="test",
        layer_name="layers.0.gate_proj",
        operator_type="GEMM",
        input_shapes=[[2, 16, K]],
        output_shapes=[[2, 16, N]],
        M=M, N=N, K=K,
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


def test_insufficient_history_marks_cold_start_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    kb = KnowledgeBase(str(tmp_path / "test.db"))
    rec = _make_dummy_workload()
    _, summary, _ = tune_workload_operator(
        rec, strategy="xgboost", budget=2, seed=42, warmup_iters=1, bench_iters=2, kb=kb
    )
    assert summary.requested_strategy == "xgboost"
    assert summary.executed_strategy == "cold_start_random_fallback"
    assert summary.strategy_fallback_reason is not None
    assert "insufficient_cohort_training_rows" in summary.strategy_fallback_reason


def test_held_out_shape_and_cohort_leakage_excluded(tmp_path: Path):
    kb = KnowledgeBase(str(tmp_path / "leak.db"))
    # Plant target shape row + wrong GPU cohort row + valid other-shape row
    for gpu, M, N, K, lat in [
        ("RTX 2050", 32, 64, 64, 0.001),   # held-out target shape -> MUST be excluded
        ("RTX 5060 Ti", 64, 64, 64, 0.01), # wrong GPU cohort -> MUST be excluded
        ("RTX 2050", 128, 64, 64, 0.2),    # valid training shape -> MUST be included
    ]:
        kb.insert_tuning_record(TuningRecord(
            gpu_name=gpu,
            compute_capability="8.6",
            operator="GEMM",
            M=M, N=N, K=K,
            dtype="float16",
            config_json=json.dumps({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 1, "num_warps": 4, "num_stages": 2}),
            search_strategy="grid",
            trial_index=0,
            latency_ms=lat,
            throughput_metric=10.0,
            valid=True,
        ))
    rows = kb.fetch_all_valid("GEMM", gpu_name="RTX 2050", dtype="float16", exclude_shape=(32, 64, 64))
    assert len(rows) == 1
    assert (rows[0]["M"], rows[0]["N"], rows[0]["K"]) == (128, 64, 64)


def test_reversible_patcher_restores_exact_output_and_blocks_training():
    model = nn.Sequential(nn.Linear(16, 16), nn.LayerNorm(16)).eval()
    x = torch.randn(4, 16)
    with torch.no_grad():
        ref = model(x).clone()

    class SlowWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, t):
            return self.inner(t) * 2.0 + 1.0  # deliberate discrepancy

    patcher = ReversiblePatcher()
    patcher.patch_module(model, "1", SlowWrapper(model[1]))
    with torch.no_grad():
        modified = model(x)
    assert not torch.allclose(modified, ref)

    restored_count = patcher.restore(model)
    assert restored_count == 1
    with torch.no_grad():
        restored = model(x)
    assert torch.allclose(restored, ref, atol=0.0, rtol=0.0)

    model.train()
    try:
        patcher.patch_module(model, "0", SlowWrapper(model[0]))
        assert False, "Expected RuntimeError in training mode"
    except RuntimeError:
        pass

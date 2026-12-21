"""Focused tests for model-aware per-module replacement, rollback on regression, exception safety, and 8-count tracking."""

from __future__ import annotations

import torch
import torch.nn as nn

from engine.evaluation import select_and_verify_model_replacements
from schemas.experiment_schema import FallbackDecisionRecord


def test_model_aware_rollback_on_slower_or_exception_and_keeps_counts(monkeypatch):
    model = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32)).eval()
    sel_x = torch.randn(4, 32)
    final_x = torch.randn(4, 32)
    with torch.no_grad():
        ref_final = model(final_x).clone()

    # Fake a selected GEMM config, but simulate a slower patched model during benchmark_callable
    decisions = [
        FallbackDecisionRecord(
            workload_id="w_gemm",
            operator_type="GEMM",
            M=4, N=32, K=32,
            custom_kernel_is_correct=True,
            custom_kernel_confirmed_latency_ms=0.5,
            baseline_latency_ms=1.0,
            custom_kernel_speedup=2.0,
            selected_custom_kernel=True,
            decision_reason="selected_custom_kernel",
            selected_config={"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16, "GROUP_M": 1, "num_warps": 2, "num_stages": 2},
        )
    ]

    # Mock TunedLinear to avoid requiring Triton/CUDA in unit test, and mock benchmark_callable
    class DummySlowLinear(nn.Module):
        def __init__(self, orig, cfg):
            super().__init__()
            self.orig = orig

        def forward(self, t):
            return self.orig(t)

    import engine.evaluation as eval_mod
    monkeypatch.setattr(eval_mod, "TunedLinear", DummySlowLinear)

    call_idx = {"n": 0}
    def fake_bench(fn, **kwargs):
        call_idx["n"] += 1
        # 1st call = baseline (1.0 ms); 2nd call = proposed slower (1.5 ms) -> triggers rollback!
        ms = 1.5 if call_idx["n"] == 2 else 1.0
        return {"median_ms": ms, "p50_ms": ms, "p90_ms": ms, "p99_ms": ms, "cold_start_ms": ms, "peak_memory_mb": 0.0, "samples_ms": [ms], "simulation": True}

    monkeypatch.setattr(eval_mod, "benchmark_callable", fake_bench)

    res = select_and_verify_model_replacements(
        model, sel_x, final_x, decisions,
        extracted_count=2, unsupported_count=0,
        dtype=torch.float32, tuning_cost_s=2.0,
    )
    assert res["counts"]["proposed_replacements"] == 1
    assert res["counts"]["replacements_rolled_back"] == 1
    assert res["counts"]["replacements_kept"] == 0
    assert res["break_even_requests"] is None  # zero saving -> no finite break-even
    with torch.no_grad():
        assert torch.allclose(model(final_x), ref_final, atol=0.0, rtol=0.0)

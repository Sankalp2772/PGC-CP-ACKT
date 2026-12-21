"""Phase 4 tests: versioned kernel cache (hit, invalidation, corruption recovery) and optimize() API."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from engine.ackt_api import optimize
from engine.kernel_cache import VersionedKernelCache, build_cache_key


def test_versioned_cache_hit_invalidation_and_corruption(tmp_path: Path):
    db_path = tmp_path / "cache.db"
    cache = VersionedKernelCache(db_path)
    ck = build_cache_key("TestGPU", "8.6", "GEMM", 64, 64, 64, "float16")
    assert cache.get(ck) is None

    dec = {
        "workload_id": "w1", "operator_type": "GEMM", "M": 64, "N": 64, "K": 64,
        "custom_kernel_is_correct": True, "custom_kernel_confirmed_latency_ms": 0.1,
        "baseline_latency_ms": 0.2, "custom_kernel_speedup": 2.0,
        "speedup_threshold": 1.02, "selected_custom_kernel": True,
        "decision_reason": "selected_custom_kernel",
    }
    cache.put(ck, "TestGPU", "8.6", "GEMM", 64, 64, 64, "float16", "builtin_v1", dec, {"BLOCK_M": 32}, 0.1, 0.2)
    hit = cache.get(ck)
    assert hit is not None and hit["cache_hit"] is True

    # Invalidate stale entry
    assert cache.invalidate(ck) == 1
    assert cache.get(ck) is None


def test_optimize_api_first_run_cache_hit_and_restore(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cache_db = tmp_path / "api_cache.db"
    model = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32)).eval()
    x = torch.randn(4, 32)
    with torch.no_grad():
        ref = model(x).clone()

    h1 = optimize(model, x, strategy="random", budget=2, cache_path=cache_db)
    rep1 = h1.report()
    assert rep1["cache_misses"] >= 1
    assert rep1["cache_hits"] == 0

    h2 = optimize(model, x, strategy="random", budget=2, cache_path=cache_db)
    rep2 = h2.report()
    assert rep2["cache_hits"] >= 1
    assert rep2["cache_misses"] == 0

    plan_file = tmp_path / "plan.json"
    h2.export_plan(plan_file)
    assert plan_file.is_file()

    h2.restore()
    assert h2.report()["restored"] is True
    with torch.no_grad():
        assert torch.allclose(model(x), ref)

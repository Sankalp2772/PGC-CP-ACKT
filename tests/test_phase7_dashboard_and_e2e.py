"""Phase 7 tests: Streamlit AppTest smoke check and offline research analyzer recomputation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from scripts.analyze_research import analyze_run_directory


def test_streamlit_dashboard_apptest():
    root = Path(__file__).resolve().parents[1]
    at = AppTest.from_file(str(root / "dashboard" / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Dashboard raised exception: {at.exception}"


def test_offline_analyzer_recomputes_metrics(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    sample = {
        "summaries": [
            {"strategy": "grid", "executed_strategy": "grid", "regret_pct": 10.0},
            {"strategy": "random", "executed_strategy": "random", "regret_pct": 0.0},
        ],
        "decisions": [
            {"selected_custom_kernel": False, "custom_kernel_speedup": 0.90},
            {"selected_custom_kernel": True, "custom_kernel_speedup": 1.50},
        ],
    }
    (raw_dir / "GEMM_64x64x64_s42.json").write_text(json.dumps(sample), encoding="utf-8")
    out = analyze_run_directory(tmp_path)
    assert out["files_analyzed"] == 1
    assert (tmp_path / "summary_tables.md").is_file()
    by_s = {r["strategy"]: r for r in out["strategies"]}
    assert abs(by_s["random"]["geomean_speedup"] - 1.50) < 1e-6
    assert by_s["grid"]["fallback_count"] == 1

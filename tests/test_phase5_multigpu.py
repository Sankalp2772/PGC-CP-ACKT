"""Phase 5 tests: MultiGPUCoordinator scheduling, retries, deduplication, scaling metrics, and manifest integrity."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.multi_gpu_tuner import MultiGPUCoordinator


def test_coordinator_dedup_retry_and_scaling(tmp_path: Path):
    coord = MultiGPUCoordinator(device_ids=[0, 1], max_retries=1)
    attempts = {"j2": 0}

    def worker(dev_id: int, job: dict):
        if job["job_id"] == "j2" and attempts["j2"] == 0:
            attempts["j2"] += 1
            raise RuntimeError("transient worker failure")
        return {"dev": dev_id, "lat": 1.0}

    jobs = [
        {"job_id": "j1", "M": 64},
        {"job_id": "j1", "M": 64},  # duplicate
        {"job_id": "j2", "M": 128},
    ]
    out = coord.schedule_jobs(jobs, worker)
    assert out["total_jobs"] == 2
    assert out["retries_used"] == 1
    assert all(r["status"] == "ok" for r in out["results"])

    scale = coord.compute_scaling_metrics(t1_s=10.0, tp_s=5.5, p=2)
    assert abs(scale["speedup_T1_Tp"] - (10.0 / 5.5)) < 1e-6
    assert abs(scale["efficiency"] - (10.0 / 11.0)) < 1e-6

    mpath = tmp_path / "manifest.json"
    coord.export_manifest(mpath, out)
    loaded = coord.import_manifest(mpath)
    assert loaded["total_jobs"] == 2

    # Corrupt manifest check
    txt = mpath.read_text(encoding="utf-8").replace('"total_jobs": 2', '"total_jobs": 99')
    mpath.write_text(txt, encoding="utf-8")
    with pytest.raises(ValueError):
        coord.import_manifest(mpath)

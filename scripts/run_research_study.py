"""Resumable research study runner (smoke, pilot, full) with isolated run directories and manifest."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch

from db.knowledge_base import KnowledgeBase
from engine.hardware_profiler import profile_hardware
from engine.research_economics import compute_break_even_requests, compute_lifetime_cost
from engine.tuning_pipeline import compare_search_strategies
from schemas.experiment_schema import ExtractedOperatorRecord


PROFILES = {
    "smoke": {
        "shapes": [("GEMM", 64, 64, 64), ("LayerNorm", 64, 64, 1)],
        "seeds": [42],
        "budget": 3,
    },
    "pilot": {
        "shapes": [
            ("GEMM", 128, 256, 64),
            ("GEMM", 512, 768, 768),
            ("Softmax", 512, 128, 1),
            ("LayerNorm", 512, 768, 1),
        ],
        "seeds": [42, 43],
        "budget": 4,
    },
    "full": {
        "shapes": [
            ("GEMM", 1024, 768, 768),
            ("GEMM", 1024, 3072, 768),
            ("GEMM", 512, 768, 3072),
            ("GEMM", 127, 259, 65),
            ("Softmax", 1024, 128, 1),
            ("LayerNorm", 1024, 768, 1),
        ],
        "seeds": [42, 43, 44, 45, 46],
        "budget": 8,
    },
}


def _git_info() -> Dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--short"], text=True).strip())
        return {"commit": sha, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "dirty": None}


def main():
    parser = argparse.ArgumentParser(description="PGC-CP-ACKT Research Study Runner")
    parser.add_argument("--profile", choices=["smoke", "pilot", "full"], default="smoke")
    parser.add_argument("--devices", type=str, default="0", help="Comma-separated CUDA device IDs")
    parser.add_argument("--run-dir", type=str, default=None, help="Output directory (unique by default)")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and write manifest without running kernels")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed shape/seed pairs in run-dir")
    args = parser.parse_args()

    run_id = f"{args.profile}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("results") / "research" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    prof = PROFILES[args.profile]
    hw = profile_hardware(0)
    manifest = {
        "run_id": run_id,
        "profile": args.profile,
        "devices": [int(x) for x in args.devices.split(",") if x.strip()],
        "git": _git_info(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "hardware": hw.__dict__,
        "cuda_available": torch.cuda.is_available(),
        "simulation": not torch.cuda.is_available(),
        "seeds": prof["seeds"],
        "budget": prof["budget"],
        "shapes": prof["shapes"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.dry_run:
        print(f"[DRY-RUN] Manifest written to {run_dir / 'manifest.json'}")
        return

    kb = KnowledgeBase(str(run_dir / "study.db"))
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(exist_ok=True)

    results: List[Dict[str, Any]] = []
    for op_type, M, N, K in prof["shapes"]:
        for seed in prof["seeds"]:
            item_file = raw_dir / f"{op_type}_{M}x{N}x{K}_s{seed}.json"
            if args.resume and item_file.is_file():
                results.append(json.loads(item_file.read_text(encoding="utf-8")))
                continue

            rec = ExtractedOperatorRecord(
                workload_id=f"{op_type}_{M}x{N}x{K}_s{seed}",
                model_name=args.profile,
                model_version="study_v3",
                layer_name=f"{op_type}_{M}x{N}x{K}",
                operator_type=op_type,
                input_shapes=[[M, K]],
                output_shapes=[[M, N]],
                M=M, N=N, K=K,
                dtype="float16" if torch.cuda.is_available() else "float32",
                batch_size=1,
                gpu_name=hw.gpu_name,
                compute_capability=hw.compute_capability,
                simulation=not torch.cuda.is_available(),
            )
            comp = compare_search_strategies(
                rec,
                strategies=["grid", "random", "bayesian", "xgboost", "neural_ranker"],
                budget=prof["budget"],
                seed=seed,
                kb=kb,
            )
            comp["shape"] = [M, N, K]
            comp["operator_type"] = op_type
            comp["seed"] = seed
            comp["simulation"] = not torch.cuda.is_available()
            item_file.write_text(json.dumps(comp, indent=2), encoding="utf-8")
            results.append(comp)

    (run_dir / "all_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Research study ({args.profile}) complete -> {run_dir}")


if __name__ == "__main__":
    main()

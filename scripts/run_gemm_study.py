"""Collect a CUDA measurement panel and compare fixed-budget search orderings."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from engine.gemm_experiment import FIXED_CONFIG, WORKLOADS, candidate_space, measure_panel
from engine.predictor import PerformancePredictor


BUDGETS = (1, 4, 8, 16)
RANDOM_SEEDS = (7, 19, 42, 73, 101)


def evaluate(panels):
    records = [
        dict(M=m, N=n, K=k, config=trial["config"],
             throughput=2 * m * n * k / (trial["search"]["median_ms"] * 1e9))
        for panel in panels
        for m, n, k in [panel["shape"]]
        for trial in panel["trials"] if trial["valid"]
    ]
    outcomes = []
    for panel in panels:
        m, n, k = panel["shape"]
        predictor = PerformancePredictor(sm_count=panel["metadata"]["sm_count"])
        predictor.model.set_params(n_jobs=1)
        train = [row for row in records if (row["M"], row["N"], row["K"]) != (m, n, k)]
        if not predictor.fit(train):
            raise RuntimeError("Too few valid training trials in the other shapes.")
        trials = panel["trials"]
        by_config = {tuple(sorted(t["config"].items())): t for t in trials}
        ranked = predictor.rank_candidates(m, n, k, [t["config"] for t in trials])
        orderings = [("XGBoost LOSO", None, [by_config[tuple(sorted(c.items()))] for c in ranked])]
        orderings += [("Random", seed, Random(seed).sample(trials, len(trials))) for seed in RANDOM_SEEDS]
        valid = [t for t in trials if t["valid"]]
        if not valid:
            raise RuntimeError(f"All CUDA candidates failed for {(m, n, k)}.")
        oracle = min(t["confirmation"]["median_ms"] for t in valid)
        baseline = panel["baseline"]["confirmation"]["median_ms"]
        for budget in BUDGETS:
            grid = [trials[i * len(trials) // budget] for i in range(budget)]
            for policy, seed, ordering in [*orderings, ("Grid", None, grid)]:
                subset = ordering[:budget]
                winner = min((t for t in subset if t["valid"]),
                             key=lambda t: t["search"]["median_ms"], default=None)
                confirmed = winner["confirmation"]["median_ms"] if winner else None
                outcomes.append({
                    "workload": panel["workload"], "policy": policy, "seed": seed, "budget": budget,
                    "attempted_trials": [t["trial"] for t in subset],
                    "winner_trial": winner["trial"] if winner else None,
                    "confirmed_ms": confirmed,
                    "speedup_vs_pytorch": baseline / confirmed if winner else None,
                    "regret_pct": 100 * (confirmed / oracle - 1) if winner else None,
                })
    return outcomes


def summarize(outcomes):
    summary = []
    rng = np.random.default_rng(42)
    for policy in ("Grid", "Random", "XGBoost LOSO"):
        for budget in BUDGETS:
            group = [r for r in outcomes if r["policy"] == policy and r["budget"] == budget]
            workloads = sorted({r["workload"] for r in group})
            by_shape = [
                [r["regret_pct"] for r in group if r["workload"] == name and r["regret_pct"] is not None]
                for name in workloads
            ]
            values = np.asarray([mean(shape) for shape in by_shape if shape])
            interval = (None, None)
            if len(values) > 1:
                draws = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
                interval = np.percentile(draws, [2.5, 97.5]).tolist()
            summary.append({
                "policy": policy, "budget": budget, "successful_runs": sum(map(len, by_shape)),
                "total_runs": len(group), "successful_shapes": len(values), "total_shapes": len(workloads),
                "mean_regret_pct": float(values.mean()) if len(values) else None,
                "bootstrap_95_pct": interval,
            })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=int, default=32, help="Panel size, including a fixed reference tile")
    parser.add_argument("--samples", type=int, default=15, help="CUDA event samples per candidate per pass")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/gemm_study.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable on this host.")
    space = candidate_space(torch.device("cuda", torch.cuda.current_device()))
    if not max(BUDGETS) <= args.candidates <= len(space) or args.samples < 3:
        parser.error(f"use {max(BUDGETS)}–{len(space)} candidates and at least three samples")
    rng = Random(args.seed)
    panel_configs = [FIXED_CONFIG] + rng.sample([c for c in space if c != FIXED_CONFIG], args.candidates - 1)
    # Canonical lexicographic order for grid. Measurement uses a different order per shape.
    panel_configs.sort(key=lambda cfg: tuple(cfg.values()))
    panels = []
    started = perf_counter()
    for index, (workload, shape) in enumerate(WORKLOADS.items()):
        print(f"Measuring {workload} {shape} ({index + 1}/{len(WORKLOADS)})", flush=True)
        shuffled = rng.sample(panel_configs, len(panel_configs))
        panel = measure_panel(shape, shuffled, args.seed + index, args.samples, confirm_all=True)
        panel["workload"] = workload
        panel["trials"].sort(key=lambda trial: panel_configs.index(trial["config"]))
        panels.append(panel)
        print(f"{workload} {shape}: {sum(t['valid'] for t in panel['trials'])}/{args.candidates} valid", flush=True)
    outcomes = evaluate(panels)
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "panel_seed": args.seed, "candidate_count": args.candidates, "space_size": len(space),
        "random_seeds": RANDOM_SEEDS, "budgets": BUDGETS, "fixed_config": FIXED_CONFIG,
        "collection_and_analysis_seconds": perf_counter() - started,
        "panels": panels, "outcomes": outcomes, "summary": summarize(outcomes),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

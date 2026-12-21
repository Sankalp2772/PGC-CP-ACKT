"""CLI entrypoint for workload extraction, multi-operator tuning, fallback selection, and end-to-end evaluation."""

from __future__ import annotations

import argparse
import os
import platform
import uuid
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch

from db.knowledge_base import KnowledgeBase
from engine.evaluation import evaluate_end_to_end_model
from engine.fallback_policy import DEFAULT_SPEEDUP_THRESHOLD
from engine.operator_registry import OPERATOR_REGISTRY
from engine.tuning_pipeline import compare_search_strategies, tune_workload_operator
from profiler.baseline_profiler import collect_gpu_hardware_info
from profiler.model_workload_extractor import extract_model_workloads
from schemas.experiment_schema import ExperimentMetadata


SUPPORTED_MODELS = ["bert", "resnet18", "mobilenet_v2", "llama_mlp"]


def main():
    parser = argparse.ArgumentParser(description="PGC-CP-ACKT Workload-Level Autotuning Pipeline")
    parser.add_argument("--model", type=str, default="bert", choices=SUPPORTED_MODELS, help="Target model to evaluate")
    parser.add_argument("--all-models", action="store_true", help="Run pipeline across all supported models")
    parser.add_argument("--extract-only", action="store_true", help="Only extract workloads and baseline measurements")
    parser.add_argument("--strategy", type=str, default="random",
                        choices=["grid", "random", "bayesian", "xgboost", "neural_ranker", "hybrid", "all"],
                        help="Search strategy or 'all' to compare all 5 strategies")
    parser.add_argument("--budget", type=int, default=6, help="Trial budget per operator")
    parser.add_argument("--budget-seconds", type=float, default=None, help="Optional wall-time budget in seconds")
    parser.add_argument("--expected-executions", type=int, default=10000, help="Expected future inference calls R")
    parser.add_argument("--confirm-e2e", action="store_true", help="Run paired E2E confirmation and regression gate")
    parser.add_argument("--research", action="store_true", help="Isolate DB and artifacts under results/research/<run_id>/")
    parser.add_argument("--dry-run", action="store_true", help="Print execution plan and exit without running")
    parser.add_argument("--max-ops", type=int, default=4, help="Max unique tunable operators to tune per model")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed")
    parser.add_argument("--speedup-threshold", type=float, default=DEFAULT_SPEEDUP_THRESHOLD,
                        help="Minimum confirmed speedup to patch custom kernel")
    parser.add_argument("--db", type=str, default="pgc_autotuner.db", help="SQLite DB path")
    args = parser.parse_args()

    if args.dry_run:
        print(f"[DRY-RUN] model={args.model} all_models={args.all_models} strategy={args.strategy} "
              f"budget={args.budget} budget_seconds={args.budget_seconds} R={args.expected_executions} "
              f"research={args.research}")
        return

    torch.manual_seed(args.seed)
    root = Path(__file__).resolve().parents[1]
    if args.research:
        run_id = f"pipeline_{uuid.uuid4().hex[:8]}"
        results_dir = root / "results" / "research" / run_id
        db_path = results_dir / "research.db"
    else:
        results_dir = root / "results"
        db_path = root / args.db
    workloads_dir = results_dir / "workloads"
    tuning_dir = results_dir / "tuning"
    e2e_dir = results_dir / "end_to_end"

    kb = KnowledgeBase(str(db_path))
    use_cuda = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if use_cuda else 0
    gpus = [collect_gpu_hardware_info(i) for i in range(max(1, gpu_count))]

    try:
        import triton
        triton_ver = triton.__version__
    except Exception:
        triton_ver = None

    exp_meta = ExperimentMetadata(
        experiment_id=f"exp_{uuid.uuid4().hex[:10]}",
        seed=args.seed,
        mode="cuda_live" if use_cuda else "cpu_simulation",
        multi_gpu_mode="multi-GPU" if gpu_count > 1 else "single-GPU",
        gpus=gpus,
        python_version=platform.python_version(),
        torch_version=str(torch.__version__),
        triton_version=triton_ver,
        speedup_threshold=args.speedup_threshold,
    )
    kb.upsert_experiment_metadata(exp_meta)

    models_to_run = SUPPORTED_MODELS if args.all_models else [args.model]
    print(f"=== PGC-CP-ACKT Pipeline | mode={exp_meta.mode} | gpu_mode={exp_meta.multi_gpu_mode} | models={models_to_run} ===")

    for m_key in models_to_run:
        records, meta = extract_model_workloads(
            m_key,
            device="cuda" if use_cuda else "cpu",
            dtype=torch.float16 if use_cuda else torch.float32,
            profile_baselines=True,
            kb=kb,
            output_dir=workloads_dir,
        )
        print(f"\n[Extracted] {meta['model_name']} ({meta['weight_provenance']}) -> {len(records)} unique operators")
        if args.extract_only:
            continue

        tunable_recs = [r for r in records if r.operator_type in OPERATOR_REGISTRY][:args.max_ops]
        decisions = []
        total_tuning_s = 0.0

        for rec in tunable_recs:
            if args.strategy == "all":
                comp = compare_search_strategies(
                    rec, budget=args.budget, seed=args.seed, kb=kb, output_dir=tuning_dir
                )
                for s in comp["summaries"]:
                    total_tuning_s += s["search_wall_time_s"]
                # Pick best decision among strategies
                decs = comp["decisions"]
                best_dec = min(
                    decs,
                    key=lambda d: d["custom_kernel_confirmed_latency_ms"]
                    if d["custom_kernel_confirmed_latency_ms"] is not None else float("inf"),
                )
                from schemas.experiment_schema import FallbackDecisionRecord
                decisions.append(FallbackDecisionRecord(**best_dec))
            else:
                strat_to_run = "bayesian" if args.strategy == "hybrid" else args.strategy
                _, summ, dec = tune_workload_operator(
                    rec,
                    strategy=strat_to_run,
                    budget=args.budget,
                    seed=args.seed,
                    speedup_threshold=args.speedup_threshold,
                    kb=kb,
                    output_dir=tuning_dir,
                )
                total_tuning_s += summ.search_wall_time_s
                decisions.append(dec)
                print(
                    f"  [Tuned] {rec.operator_type} ({rec.M}x{rec.N}x{rec.K}) -> "
                    f"{dec.decision_reason} (speedup={dec.custom_kernel_speedup})"
                )

        e2e_rec = evaluate_end_to_end_model(
            m_key,
            extracted_workloads=records,
            decisions=decisions,
            tuning_overhead_s=total_tuning_s,
            dtype=torch.float16 if use_cuda else torch.float32,
            kb=kb,
            output_dir=e2e_dir,
        )
        print(
            f"[E2E] {e2e_rec.model_name}: baseline={e2e_rec.baseline_total_latency_ms:.3f} ms, "
            f"tuned={e2e_rec.tuned_total_latency_ms:.3f} ms, speedup={e2e_rec.speedup:.2f}x, "
            f"patched={e2e_rec.operators_patched}, fallbacks={e2e_rec.baseline_fallbacks}, "
            f"simulation={e2e_rec.simulation}"
        )


if __name__ == "__main__":
    main()

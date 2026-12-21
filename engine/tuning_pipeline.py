"""Unified workload-level tuning pipeline: candidate search, confirmation, fallback selection, and persistence."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import optuna
import torch

from db.knowledge_base import KnowledgeBase
from engine.fallback_policy import DEFAULT_SPEEDUP_THRESHOLD, evaluate_fallback_policy
from engine.neural_ranker import NeuralRanker
from engine.operator_registry import get_operator
from engine.predictor import PerformancePredictor
from profiler.baseline_profiler import collect_gpu_hardware_info, measure_operator_baseline
from schemas.experiment_schema import (
    ExtractedOperatorRecord,
    FallbackDecisionRecord,
    SearchStrategySummary,
    TuningTrialRecord,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _select_candidates_for_strategy(
    strategy: str,
    operator_type: str,
    M: int,
    N: int,
    K: int,
    space: List[Dict[str, Any]],
    budget: int,
    seed: int = 42,
    surrogate: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    if not space:
        return []
    budget = min(budget, len(space))
    strat = strategy.lower()
    if strat == "grid":
        step = max(1, len(space) // budget)
        return space[::step][:budget]
    if strat == "random":
        rng = random.Random(seed)
        return rng.sample(space, budget)
    if strat in ("xgboost", "ml_guided") and surrogate is not None and getattr(surrogate, "is_trained", False):
        return surrogate.rank_candidates(M, N, K, space)[:budget]
    if strat in ("neural_ranker", "neural_ranked") and surrogate is not None and getattr(surrogate, "is_trained", False):
        return surrogate.rank_candidates(M, N, K, space)[:budget]
    # Fallback deterministic sample if surrogate isn't trained yet
    rng = random.Random(seed)
    return rng.sample(space, budget)


def tune_workload_operator(
    workload: ExtractedOperatorRecord,
    strategy: str = "random",
    budget: int = 8,
    seed: int = 42,
    speedup_threshold: float = DEFAULT_SPEEDUP_THRESHOLD,
    warmup_iters: int = 8,
    bench_iters: int = 20,
    kb: Optional[KnowledgeBase] = None,
    surrogate: Optional[Any] = None,
    output_dir: Optional[Path] = None,
) -> Tuple[List[TuningTrialRecord], SearchStrategySummary, FallbackDecisionRecord]:
    """
    Tune a single extracted operator workload using a given search strategy,
    run an independent confirmation pass on the search winner, apply the safe
    fallback policy, and persist all records.
    """
    op = get_operator(workload.operator_type)
    hw = collect_gpu_hardware_info(0)
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if (use_cuda and workload.dtype == "float16") else torch.float32
    device = "cuda" if use_cuda else "cpu"

    cd_dict = workload.conv_details.model_dump() if workload.conv_details else None

    # Ensure we have a baseline measurement
    baseline_ms = workload.baseline_latency_ms
    if baseline_ms <= 0:
        b_stats = measure_operator_baseline(
            workload.operator_type, workload.M, workload.N, workload.K,
            dtype=dtype, device=device, warmup_iters=5, bench_iters=bench_iters, conv_details=cd_dict
        )
        baseline_ms = b_stats["median_ms"]

    space = op.generate_candidates(
        workload.M, workload.N, workload.K,
        max_smem_bytes=hw.shared_memory_limit_bytes or None,
    )

    requested_strategy = strategy.lower()
    executed_strategy = requested_strategy
    strategy_fallback_reason: Optional[str] = None
    training_row_count = 0
    training_device_cohort: Optional[str] = None
    split_id: Optional[str] = None

    # Auto-train cohort-isolated surrogate when requested_strategy is xgboost or neural_ranker and no surrogate passed
    if requested_strategy in ("xgboost", "ml_guided", "neural_ranker", "neural_ranked"):
        if surrogate is None and kb is not None:
            hist = kb.fetch_all_valid(
                workload.operator_type,
                gpu_name=hw.gpu_name,
                dtype=workload.dtype,
                exclude_shape=(workload.M, workload.N, workload.K),
                exclude_simulation=True,
            )
            training_row_count = len(hist)
            training_device_cohort = hw.gpu_name
            split_id = f"excl_{workload.M}x{workload.N}x{workload.K}"
            if len(hist) >= 15:
                if requested_strategy in ("xgboost", "ml_guided"):
                    surrogate = PerformancePredictor(workload.operator_type, sm_count=hw.sm_count or 16)
                    surrogate.fit(hist)
                else:
                    surrogate = NeuralRanker(workload.operator_type, epochs=40, seed=seed)
                    surrogate.fit(hist)
            else:
                executed_strategy = "cold_start_random_fallback"
                strategy_fallback_reason = f"insufficient_cohort_training_rows ({len(hist)} < 15)"
        elif surrogate is None or not getattr(surrogate, "is_trained", False):
            executed_strategy = "cold_start_random_fallback"
            strategy_fallback_reason = "surrogate_untrained_or_missing"

    t_search_start = time.perf_counter()
    trials: List[TuningTrialRecord] = []
    best_idx: Optional[int] = None
    best_lat = float("inf")
    best_tput = 0.0
    best_cfg: Optional[Dict[str, Any]] = None
    total_compile_ms = 0.0
    valid_count = 0
    failed_count = 0

    if strategy.lower() == "bayesian" and len(space) > 1:
        def _run_trial(idx: int, cfg: Dict[str, Any]) -> Dict[str, Any]:
            return op.benchmark_candidate(
                workload.M, workload.N, workload.K, cfg,
                dtype=dtype, device=device,
                warmup_iters=warmup_iters, bench_iters=bench_iters,
                seed=seed + idx, conv_details=cd_dict,
            )

        tried_indices = []

        def objective(trial: optuna.Trial) -> float:
            nonlocal best_idx, best_lat, best_tput, best_cfg, total_compile_ms, valid_count, failed_count
            idx_choice = trial.suggest_int("cfg_idx", 0, len(space) - 1)
            cfg = space[idx_choice]
            t_idx = len(trials)
            tried_indices.append(idx_choice)
            res = _run_trial(t_idx, cfg)
            total_compile_ms += res["compile_time_ms"]
            ok = bool(res["validation_passed"])
            lat = res["median_latency_ms"]
            if ok and lat is not None:
                valid_count += 1
                if lat < best_lat:
                    best_lat = lat
                    best_tput = res["throughput"]
                    best_cfg = cfg
                    best_idx = t_idx
            else:
                failed_count += 1

            trials.append(TuningTrialRecord(
                workload_id=workload.workload_id,
                operator_type=workload.operator_type,
                configuration=cfg,
                search_strategy=executed_strategy,
                trial_index=t_idx,
                compile_time_ms=res["compile_time_ms"],
                validation_passed=ok,
                max_abs_error=res["max_abs_error"],
                median_latency_ms=lat,
                p50_latency_ms=res["p50_latency_ms"],
                p90_latency_ms=res["p90_latency_ms"],
                p99_latency_ms=res["p99_latency_ms"],
                cold_start_latency_ms=res["cold_start_latency_ms"],
                throughput=res["throughput"],
                memory_used_mb=res["memory_used_mb"],
                search_wall_time_s=time.perf_counter() - t_search_start,
                baseline_latency_ms=baseline_ms,
                speedup=(baseline_ms / lat) if (ok and lat and lat > 0) else None,
                failure_reason=res["failure_reason"],
                gpu_name=hw.gpu_name,
                compute_capability=hw.compute_capability,
                simulation=bool(res["simulation"]),
            ))
            return lat if (ok and lat is not None) else 1e6

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=min(budget, len(space)))
    else:
        candidates = _select_candidates_for_strategy(
            strategy, workload.operator_type, workload.M, workload.N, workload.K,
            space, budget=budget, seed=seed, surrogate=surrogate,
        )
        for t_idx, cfg in enumerate(candidates):
            res = op.benchmark_candidate(
                workload.M, workload.N, workload.K, cfg,
                dtype=dtype, device=device,
                warmup_iters=warmup_iters, bench_iters=bench_iters,
                seed=seed + t_idx, conv_details=cd_dict,
            )
            total_compile_ms += res["compile_time_ms"]
            ok = bool(res["validation_passed"])
            lat = res["median_latency_ms"]
            if ok and lat is not None:
                valid_count += 1
                if lat < best_lat:
                    best_lat = lat
                    best_tput = res["throughput"]
                    best_cfg = cfg
                    best_idx = t_idx
            else:
                failed_count += 1

            trials.append(TuningTrialRecord(
                workload_id=workload.workload_id,
                operator_type=workload.operator_type,
                configuration=cfg,
                search_strategy=executed_strategy,
                trial_index=t_idx,
                compile_time_ms=res["compile_time_ms"],
                validation_passed=ok,
                max_abs_error=res["max_abs_error"],
                median_latency_ms=lat,
                p50_latency_ms=res["p50_latency_ms"],
                p90_latency_ms=res["p90_latency_ms"],
                p99_latency_ms=res["p99_latency_ms"],
                cold_start_latency_ms=res["cold_start_latency_ms"],
                throughput=res["throughput"],
                memory_used_mb=res["memory_used_mb"],
                search_wall_time_s=time.perf_counter() - t_search_start,
                baseline_latency_ms=baseline_ms,
                speedup=(baseline_ms / lat) if (ok and lat and lat > 0) else None,
                failure_reason=res["failure_reason"],
                gpu_name=hw.gpu_name,
                compute_capability=hw.compute_capability,
                simulation=bool(res["simulation"]),
            ))

    search_wall_s = time.perf_counter() - t_search_start

    # Independent confirmation pass on the winning candidate (separate from search pass!)
    conf_lat: Optional[float] = None
    conf_valid = False
    conf_cv: Optional[float] = None
    compile_failed = False
    runtime_failed = False

    if best_cfg is not None:
        conf_res = op.benchmark_candidate(
            workload.M, workload.N, workload.K, best_cfg,
            dtype=dtype, device=device,
            warmup_iters=warmup_iters, bench_iters=bench_iters,
            seed=seed + 999, conv_details=cd_dict,
        )
        conf_valid = bool(conf_res["validation_passed"])
        conf_lat = conf_res["median_latency_ms"]
        if conf_lat and conf_lat > 0 and conf_res.get("std_ms") is not None:
            conf_cv = float(conf_res["std_ms"] / conf_lat)
        if not conf_valid and conf_res.get("failure_reason"):
            reason = str(conf_res["failure_reason"])
            if "CompilationError" in reason or "OutOfResources" in reason:
                compile_failed = True
    else:
        # All trials failed
        if trials and all(t.failure_reason and ("CompilationError" in t.failure_reason or "OutOfResources" in t.failure_reason) for t in trials):
            compile_failed = True

    decision = evaluate_fallback_policy(
        workload_id=workload.workload_id,
        operator_type=workload.operator_type,
        M=workload.M, N=workload.N, K=workload.K,
        baseline_latency_ms=baseline_ms,
        custom_kernel_is_correct=conf_valid,
        custom_kernel_confirmed_latency_ms=conf_lat,
        selected_config=best_cfg,
        layer_name=workload.layer_name,
        gpu_name=hw.gpu_name,
        speedup_threshold=speedup_threshold,
        compile_failed=compile_failed,
        runtime_failed=runtime_failed,
        measurement_cv=conf_cv,
    )

    # Annotate trials with confirmation & selection outcome
    for t in trials:
        if best_idx is not None and t.trial_index == best_idx:
            t.confirmation_latency_ms = conf_lat
            t.selected = decision.selected_custom_kernel
            t.fallback_used = not decision.selected_custom_kernel
        if kb is not None:
            kb.insert_tuning_trial(t)

    if kb is not None:
        kb.insert_selected_kernel(decision)

    valid_lats = [t.median_latency_ms for t in trials if t.validation_passed and t.median_latency_ms is not None]
    fastest_search_lat = min(valid_lats) if valid_lats else None
    regret_pct = 0.0 if (conf_lat and fastest_search_lat) else None

    summary = SearchStrategySummary(
        workload_id=workload.workload_id,
        operator_type=workload.operator_type,
        strategy=executed_strategy,
        requested_strategy=requested_strategy,
        executed_strategy=executed_strategy,
        strategy_fallback_reason=strategy_fallback_reason,
        training_row_count=training_row_count,
        training_device_cohort=training_device_cohort,
        split_id=split_id,
        candidate_budget=budget,
        valid_trials=valid_count,
        failed_trials=failed_count,
        best_latency_ms=conf_lat if conf_lat is not None else (best_lat if best_lat < float("inf") else None),
        best_throughput=best_tput,
        search_wall_time_s=search_wall_s,
        compilation_time_s=total_compile_ms / 1000.0,
        best_trial_index=best_idx,
        regret_pct=regret_pct,
        seed=seed,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_dir / f"{workload.workload_id}_{strategy}.json"
        out_file.write_text(json.dumps({
            "workload": workload.model_dump(),
            "summary": summary.model_dump(),
            "decision": decision.model_dump(),
            "trials": [t.model_dump() for t in trials],
        }, indent=2), encoding="utf-8")

    return trials, summary, decision


def compare_search_strategies(
    workload: ExtractedOperatorRecord,
    strategies: Optional[List[str]] = None,
    budget: int = 8,
    seed: int = 42,
    kb: Optional[KnowledgeBase] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run all requested search strategies on the same workload under identical budgets."""
    strategies = strategies or ["grid", "random", "bayesian", "xgboost", "neural_ranker"]
    summaries: List[SearchStrategySummary] = []
    decisions: List[FallbackDecisionRecord] = []

    # Optional surrogates trained ONLY on cohort-matched, shape-excluded history
    from profiler.baseline_profiler import collect_gpu_hardware_info
    hw = collect_gpu_hardware_info(0)
    xgb_pred = None
    nn_ranker = None
    if kb is not None:
        hist = kb.fetch_all_valid(
            workload.operator_type,
            gpu_name=hw.gpu_name,
            dtype=workload.dtype,
            exclude_shape=(workload.M, workload.N, workload.K),
            exclude_simulation=True,
        )
        if len(hist) >= 15:
            xgb_pred = PerformancePredictor(workload.operator_type, sm_count=hw.sm_count or 16)
            xgb_pred.fit(hist)
            nn_ranker = NeuralRanker(workload.operator_type, epochs=40, seed=seed)
            nn_ranker.fit(hist)

    for strat in strategies:
        surrogate = xgb_pred if strat == "xgboost" else (nn_ranker if strat == "neural_ranker" else None)
        _, summ, dec = tune_workload_operator(
            workload, strategy=strat, budget=budget, seed=seed,
            kb=kb, surrogate=surrogate, output_dir=output_dir,
        )
        summaries.append(summ)
        decisions.append(dec)

    valid_bests = [s.best_latency_ms for s in summaries if s.best_latency_ms is not None]
    oracle_best = min(valid_bests) if valid_bests else None
    if oracle_best is not None and oracle_best > 0:
        for s in summaries:
            if s.best_latency_ms is not None:
                s.regret_pct = 100.0 * (s.best_latency_ms / oracle_best - 1.0)

    return {
        "workload_id": workload.workload_id,
        "summaries": [s.model_dump() for s in summaries],
        "decisions": [d.model_dump() for d in decisions],
    }

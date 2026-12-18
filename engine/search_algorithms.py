import json
import random
import time
import optuna
import torch
from typing import Dict, Any, List
from db.knowledge_base import KnowledgeBase, TuningRecord
from engine.benchmarker import KernelBenchmarker
from engine.predictor import PerformancePredictor

optuna.logging.set_verbosity(optuna.logging.WARNING)

class AutotuningEngine:
    def __init__(self, kb: KnowledgeBase, benchmarker: KernelBenchmarker):
        self.kb = kb
        self.benchmarker = benchmarker
        self.gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        self.cc = f"{cap[0]}.{cap[1]}"

    def _log_trial(
        self, operator: str, M: int, N: int, K: int, cfg: Dict[str, Any],
        strategy: str, idx: int, valid: bool, lat: float, tput: float
    ):
        rec = TuningRecord(
            gpu_name=self.gpu_name,
            compute_capability=self.cc,
            operator=operator,
            M=M, N=N, K=K, dtype="float16",
            config_json=json.dumps(cfg),
            search_strategy=strategy,
            trial_index=idx,
            latency_ms=lat,
            throughput_metric=tput,
            valid=valid
        )
        self.kb.insert_tuning_record(rec)

    def run_grid_search(
        self, operator: str, M: int, N: int, K: int, space: List[Dict], budget: int = 25
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()
        step = max(1, len(space) // budget)
        candidates = space[::step][:budget]

        best_lat, best_tput, best_cfg = float("inf"), 0.0, None
        total_compile_ms = 0.0

        for idx, cfg in enumerate(candidates):
            valid, lat, tput, comp_ms = self.benchmarker.evaluate_candidate(operator, M, N, K, cfg)
            total_compile_ms += comp_ms
            self._log_trial(operator, M, N, K, cfg, "grid", idx, valid, lat, tput)
            if valid and lat < best_lat:
                best_lat, best_tput, best_cfg = lat, tput, cfg

        return {
            "strategy": "grid", "best_latency_ms": best_lat, "best_throughput": best_tput,
            "best_config": best_cfg, "trials": len(candidates),
            "tuning_time_s": time.perf_counter() - start_time, "compile_time_s": total_compile_ms / 1000.0
        }

    def run_random_search(
        self, operator: str, M: int, N: int, K: int, space: List[Dict], budget: int = 25, seed: int = 42
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()
        rng = random.Random(seed)
        candidates = rng.sample(space, min(budget, len(space)))

        best_lat, best_tput, best_cfg = float("inf"), 0.0, None
        total_compile_ms = 0.0

        for idx, cfg in enumerate(candidates):
            valid, lat, tput, comp_ms = self.benchmarker.evaluate_candidate(operator, M, N, K, cfg)
            total_compile_ms += comp_ms
            self._log_trial(operator, M, N, K, cfg, "random", idx, valid, lat, tput)
            if valid and lat < best_lat:
                best_lat, best_tput, best_cfg = lat, tput, cfg

        return {
            "strategy": "random", "best_latency_ms": best_lat, "best_throughput": best_tput,
            "best_config": best_cfg, "trials": len(candidates),
            "tuning_time_s": time.perf_counter() - start_time, "compile_time_s": total_compile_ms / 1000.0
        }

    def run_bayesian_search(
        self, operator: str, M: int, N: int, K: int, space: List[Dict], budget: int = 25, seed: int = 42
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()
        best_lat, best_tput, best_cfg = float("inf"), 0.0, None
        total_compile_ms = 0.0
        trial_idx = 0

        def objective(trial: optuna.Trial) -> float:
            nonlocal best_lat, best_tput, best_cfg, total_compile_ms, trial_idx
            if operator == "GEMM":
                cfg = {
                    "BLOCK_M": trial.suggest_categorical("BLOCK_M", [16, 32, 64, 128]),
                    "BLOCK_N": trial.suggest_categorical("BLOCK_N", [16, 32, 64, 128, 256]),
                    "BLOCK_K": trial.suggest_categorical("BLOCK_K", [16, 32, 64]),
                    "GROUP_M": trial.suggest_categorical("GROUP_M", [1, 4, 8]),
                    "num_warps": trial.suggest_categorical("num_warps", [2, 4, 8]),
                    "num_stages": trial.suggest_categorical("num_stages", [2, 3, 4]),
                }
            else:
                idx_choice = trial.suggest_int("cfg_idx", 0, len(space) - 1)
                cfg = space[idx_choice]

            valid, lat, tput, comp_ms = self.benchmarker.evaluate_candidate(operator, M, N, K, cfg)
            total_compile_ms += comp_ms
            self._log_trial(operator, M, N, K, cfg, "bayesian", trial_idx, valid, lat, tput)
            trial_idx += 1

            if valid and lat < best_lat:
                best_lat, best_tput, best_cfg = lat, tput, cfg
            return lat if valid else 1e6

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=budget)

        return {
            "strategy": "bayesian", "best_latency_ms": best_lat, "best_throughput": best_tput,
            "best_config": best_cfg, "trials": budget,
            "tuning_time_s": time.perf_counter() - start_time, "compile_time_s": total_compile_ms / 1000.0
        }

    def run_ml_guided_search(
        self, operator: str, M: int, N: int, K: int, space: List[Dict],
        predictor: PerformancePredictor, budget: int = 15, seed: int = 42
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()
        ranked = predictor.rank_candidates(M, N, K, space)
        warm_seeds = ranked[:min(5, budget)]

        best_lat, best_tput, best_cfg = float("inf"), 0.0, None
        total_compile_ms = 0.0
        trial_idx = 0

        def objective(trial: optuna.Trial) -> float:
            nonlocal best_lat, best_tput, best_cfg, total_compile_ms, trial_idx
            if operator == "GEMM":
                cfg = {
                    "BLOCK_M": trial.suggest_categorical("BLOCK_M", [16, 32, 64, 128]),
                    "BLOCK_N": trial.suggest_categorical("BLOCK_N", [16, 32, 64, 128, 256]),
                    "BLOCK_K": trial.suggest_categorical("BLOCK_K", [16, 32, 64]),
                    "GROUP_M": trial.suggest_categorical("GROUP_M", [1, 4, 8]),
                    "num_warps": trial.suggest_categorical("num_warps", [2, 4, 8]),
                    "num_stages": trial.suggest_categorical("num_stages", [2, 3, 4]),
                }
            else:
                idx_choice = trial.suggest_int("cfg_idx", 0, len(space) - 1)
                cfg = space[idx_choice]

            valid, lat, tput, comp_ms = self.benchmarker.evaluate_candidate(operator, M, N, K, cfg)
            total_compile_ms += comp_ms
            self._log_trial(operator, M, N, K, cfg, "ml_guided", trial_idx, valid, lat, tput)
            trial_idx += 1

            if valid and lat < best_lat:
                best_lat, best_tput, best_cfg = lat, tput, cfg
            return lat if valid else 1e6

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        for seed_cfg in warm_seeds:
            if operator == "GEMM":
                study.enqueue_trial(seed_cfg)
        study.optimize(objective, n_trials=budget)

        return {
            "strategy": "ml_guided", "best_latency_ms": best_lat, "best_throughput": best_tput,
            "best_config": best_cfg, "trials": budget,
            "tuning_time_s": time.perf_counter() - start_time, "compile_time_s": total_compile_ms / 1000.0
        }

    def run_neural_ranked_search(
        self, operator: str, M: int, N: int, K: int, space: List[Dict],
        ranker: Any, budget: int = 15, seed: int = 42
    ) -> Dict[str, Any]:
        """Warm-starts Optuna TPE using top-k configs from a NeuralRanker surrogate."""
        res = self.run_ml_guided_search(operator, M, N, K, space, ranker, budget=budget, seed=seed)
        res["strategy"] = "neural_ranked"
        return res

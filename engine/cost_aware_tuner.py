import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Callable
from engine.benchmarker import KernelBenchmarker


class CostAwareTuner:
    """Overlaps parallel CPU JIT compilation with serial GPU benchmarking."""

    def __init__(self, benchmarker: KernelBenchmarker, max_compile_workers: int = 4):
        self.benchmarker = benchmarker
        self.max_compile_workers = max_compile_workers

    def run_cost_aware_search(
        self,
        operator: str,
        M: int,
        N: int,
        K: int,
        ranked_candidates: List[Dict[str, Any]],
        compile_fn: Callable[[str, int, int, int, Dict[str, Any]], None] = None,
        budget: int = 15,
        early_stop_patience: int = 6,
    ) -> Dict[str, Any]:
        """Compiles top candidates in parallel on CPU, then benchmarks serially on GPU with early stopping."""
        t0 = time.perf_counter()
        selected = ranked_candidates[:budget]

        if compile_fn is not None:
            with ThreadPoolExecutor(max_workers=self.max_compile_workers) as pool:
                list(pool.map(lambda cfg: compile_fn(operator, M, N, K, cfg), selected))

        best_lat, best_tput, best_cfg = float("inf"), 0.0, None
        no_improve = 0
        history = []

        for idx, cfg in enumerate(selected):
            valid, lat, tput, comp_ms = self.benchmarker.evaluate_candidate(operator, M, N, K, cfg)
            if valid and lat < best_lat:
                best_lat, best_tput, best_cfg = lat, tput, cfg
                no_improve = 0
            else:
                no_improve += 1

            history.append({
                "trial": idx + 1,
                "wall_time_s": time.perf_counter() - t0,
                "best_lat_ms": best_lat,
                "compile_ms": comp_ms,
            })

            if no_improve >= early_stop_patience and best_cfg is not None:
                break

        return {
            "strategy": "cost_aware_ranked",
            "best_latency_ms": best_lat,
            "best_throughput": best_tput,
            "best_config": best_cfg,
            "trials_run": len(history),
            "wall_clock_s": time.perf_counter() - t0,
            "history": history,
        }

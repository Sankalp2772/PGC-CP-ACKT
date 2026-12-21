import json
import time
import torch
import torch.multiprocessing as mp
from typing import List, Dict, Any
from db.knowledge_base import KnowledgeBase, TuningRecord
from engine.benchmarker import KernelBenchmarker


def _worker_tune(
    gpu_id: int,
    operator: str,
    M: int,
    N: int,
    K: int,
    candidates: List[Dict[str, Any]],
    start_idx: int,
    out_queue: mp.Queue,
):
    """Worker process pinned to a single GPU to benchmark a shard of kernel configs."""
    torch.cuda.set_device(gpu_id)
    props = torch.cuda.get_device_properties(gpu_id)
    gpu_name = props.name
    cc = f"{props.major}.{props.minor}"
    sm_count = props.multi_processor_count
    l2_mb = getattr(props, "L2_cache_size", 0) / (1024.0 * 1024.0)

    benchmarker = KernelBenchmarker()
    results = []
    for offset, cfg in enumerate(candidates):
        valid, lat, tput, _ = benchmarker.evaluate_candidate(operator, M, N, K, cfg)
        results.append({
            "gpu_id": gpu_id,
            "gpu_name": gpu_name,
            "cc": cc,
            "sm_count": sm_count,
            "l2_cache_mb": l2_mb,
            "trial_index": start_idx + offset,
            "config": cfg,
            "valid": valid,
            "latency_ms": lat,
            "throughput": tput,
        })
    out_queue.put(results)


class MultiGPUTuner:
    """Distributes kernel autotuning trials across all available GPUs in parallel."""

    def __init__(self, kb: KnowledgeBase, num_gpus: int = None):
        self.kb = kb
        avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.num_gpus = min(num_gpus, avail) if num_gpus else avail

    def run_parallel_tuning(
        self, operator: str, M: int, N: int, K: int, candidates: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        if self.num_gpus < 1:
            raise RuntimeError("No CUDA GPUs available for MultiGPUTuner.")

        start_time = time.perf_counter()
        ctx = mp.get_context("spawn")
        out_queue = ctx.Queue()

        shards = [candidates[i::self.num_gpus] for i in range(self.num_gpus)]
        procs = []
        offset = 0
        for gpu_id, shard in enumerate(shards):
            if not shard:
                continue
            p = ctx.Process(
                target=_worker_tune,
                args=(gpu_id, operator, M, N, K, shard, offset, out_queue),
            )
            p.start()
            procs.append(p)
            offset += len(shard)

        all_results = []
        for _ in procs:
            all_results.extend(out_queue.get())
        for p in procs:
            p.join()

        best_lat, best_tput, best_cfg = float("inf"), 0.0, None
        for r in all_results:
            self.kb.insert_tuning_record(TuningRecord(
                gpu_name=r["gpu_name"],
                compute_capability=r["cc"],
                operator=operator,
                M=M, N=N, K=K, dtype="float16",
                config_json=json.dumps(r["config"]),
                search_strategy=f"multi_gpu_{self.num_gpus}x",
                trial_index=r["trial_index"],
                latency_ms=r["latency_ms"],
                throughput_metric=r["throughput"],
                valid=r["valid"],
                sm_count=r["sm_count"],
                l2_cache_mb=r["l2_cache_mb"],
            ))
            if r["valid"] and r["latency_ms"] < best_lat:
                best_lat, best_tput, best_cfg = r["latency_ms"], r["throughput"], r["config"]

        return {
            "strategy": f"multi_gpu_{self.num_gpus}x",
            "multi_gpu_mode": "multi-GPU" if self.num_gpus > 1 else "single-GPU",
            "num_gpus": self.num_gpus,
            "best_latency_ms": best_lat,
            "best_throughput": best_tput,
            "best_config": best_cfg,
            "trials": len(all_results),
            "tuning_time_s": time.perf_counter() - start_time,
        }


def run_independent_per_gpu_tuning(
    kb: KnowledgeBase,
    operator: str,
    M: int,
    N: int,
    K: int,
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Tune independently on every available GPU, preserving GPU identity on every result.
    Works cleanly when only 1 GPU is present (labelled 'single-GPU').
    """
    from profiler.baseline_profiler import collect_gpu_hardware_info

    avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if avail == 0:
        hw = collect_gpu_hardware_info(0)
        return {
            "multi_gpu_mode": "single-GPU",
            "gpu_count": 0,
            "per_gpu": [{"hardware": hw.model_dump(), "status": "cpu_simulation_no_cuda"}],
        }

    mode = "multi-GPU" if avail > 1 else "single-GPU"
    per_gpu_results = []
    for gpu_id in range(avail):
        hw = collect_gpu_hardware_info(gpu_id)
        torch.cuda.set_device(gpu_id)
        benchmarker = KernelBenchmarker(warmup_iters=5, bench_iters=15)
        best_lat, best_tput, best_cfg = float("inf"), 0.0, None
        for idx, cfg in enumerate(candidates):
            valid, lat, tput, _ = benchmarker.evaluate_candidate(operator, M, N, K, cfg)
            kb.insert_tuning_record(TuningRecord(
                gpu_name=hw.gpu_name,
                compute_capability=hw.compute_capability,
                operator=operator,
                M=M, N=N, K=K, dtype="float16",
                config_json=json.dumps(cfg),
                search_strategy=f"per_gpu_{mode}",
                trial_index=idx,
                latency_ms=lat,
                throughput_metric=tput,
                valid=valid,
                sm_count=hw.sm_count,
                l2_cache_mb=(hw.l2_cache_size_bytes or 0) / (1024.0 * 1024.0),
            ))
            if valid and lat < best_lat:
                best_lat, best_tput, best_cfg = lat, tput, cfg
        per_gpu_results.append({
            "hardware": hw.model_dump(),
            "best_latency_ms": best_lat if best_lat < float("inf") else None,
            "best_throughput": best_tput,
            "best_config": best_cfg,
            "trials": len(candidates),
        })

    return {
        "multi_gpu_mode": mode,
        "gpu_count": avail,
        "per_gpu": per_gpu_results,
    }

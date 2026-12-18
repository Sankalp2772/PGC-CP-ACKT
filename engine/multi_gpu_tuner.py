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
            "num_gpus": self.num_gpus,
            "best_latency_ms": best_lat,
            "best_throughput": best_tput,
            "best_config": best_cfg,
            "trials": len(all_results),
            "tuning_time_s": time.perf_counter() - start_time,
        }

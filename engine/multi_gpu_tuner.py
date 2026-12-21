import json
import time
import torch
import torch.multiprocessing as mp
from pathlib import Path
from typing import List, Dict, Any, Optional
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


class MultiGPUCoordinator:
    """
    Dynamic job coordinator supporting job IDs, retries, deduplication,
    scaling metrics (T1/Tp, efficiency), and portable versioned job manifests.
    """

    def __init__(self, device_ids: Optional[List[int]] = None, max_retries: int = 1):
        self.device_ids = device_ids if device_ids is not None else ([0] if not torch.cuda.is_available() else list(range(torch.cuda.device_count())))
        self.max_retries = max_retries

    def schedule_jobs(
        self,
        jobs: List[Dict[str, Any]],
        worker_fn: Any,
    ) -> Dict[str, Any]:
        """
        Execute jobs across device_ids (in-process for single-GPU, or round-robin dynamic
        dispatch with retry & deduplication).
        """
        t0 = time.perf_counter()
        seen_job_ids = set()
        results: Dict[str, Dict[str, Any]] = {}
        worker_times = {d: 0.0 for d in self.device_ids}
        retries_used = 0

        for idx, job in enumerate(jobs):
            jid = str(job.get("job_id", f"job_{idx}"))
            if jid in seen_job_ids:
                continue
            seen_job_ids.add(jid)
            dev = self.device_ids[idx % len(self.device_ids)]
            attempt = 0
            while attempt <= self.max_retries:
                ws = time.perf_counter()
                try:
                    res = worker_fn(dev, job)
                    worker_times[dev] += time.perf_counter() - ws
                    results[jid] = {"job_id": jid, "device_id": dev, "status": "ok", "result": res}
                    break
                except Exception as exc:
                    worker_times[dev] += time.perf_counter() - ws
                    attempt += 1
                    if attempt <= self.max_retries:
                        retries_used += 1
                    else:
                        results[jid] = {"job_id": jid, "device_id": dev, "status": "failed", "error": str(exc)}

        wall_s = time.perf_counter() - t0
        p = max(len(self.device_ids), 1)
        return {
            "multi_gpu_mode": "multi-GPU" if p > 1 else "single-GPU",
            "device_ids": self.device_ids,
            "total_jobs": len(seen_job_ids),
            "retries_used": retries_used,
            "wall_time_s": wall_s,
            "worker_times_s": worker_times,
            "results": list(results.values()),
        }

    @staticmethod
    def compute_scaling_metrics(t1_s: float, tp_s: float, p: int) -> Dict[str, float]:
        speedup = t1_s / max(tp_s, 1e-9)
        efficiency = speedup / float(max(p, 1))
        return {"speedup_T1_Tp": speedup, "efficiency": efficiency, "num_gpus": p}

    @staticmethod
    def export_manifest(path: Path, payload: Dict[str, Any]) -> None:
        import hashlib
        body = json.dumps(payload, sort_keys=True)
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        envelope = {"manifest_version": 1, "sha256": digest, "payload": payload}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")

    @staticmethod
    def import_manifest(path: Path) -> Dict[str, Any]:
        import hashlib
        envelope = json.loads(path.read_text(encoding="utf-8"))
        body = json.dumps(envelope["payload"], sort_keys=True)
        expected = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if envelope.get("sha256") != expected:
            raise ValueError("Manifest integrity check failed (sha256 mismatch).")
        return envelope["payload"]

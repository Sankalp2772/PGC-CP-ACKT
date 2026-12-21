"""Shared hardware profiler, GEMM launch geometry/resource estimator, Roofline model, and Nsight CSV importer."""

from __future__ import annotations

import csv
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


@dataclass
class DetailedHardwareProfile:
    gpu_index: int
    gpu_name: str
    gpu_uuid: Optional[str]
    compute_capability: str
    sm_count: int
    warp_size: int
    max_threads_per_block: int
    max_threads_per_sm: int
    regs_per_multiprocessor: Optional[int]
    shared_memory_per_block_bytes: int
    shared_memory_per_block_optin_bytes: int
    shared_memory_per_sm_bytes: int
    l2_cache_size_bytes: Optional[int]
    total_memory_mb: float
    sm_clock_mhz: Optional[int] = None
    mem_clock_mhz: Optional[int] = None
    power_draw_w: Optional[float] = None
    peak_fp16_tflops_est: Optional[float] = None
    peak_dram_bw_gbps_est: Optional[float] = None
    source: str = "torch.cuda"


def _query_nvidia_smi(gpu_index: int = 0) -> Dict[str, Any]:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=uuid,clocks.current.sm,clocks.current.memory,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=3, check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {}
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 4:
            return {}
        def _num(val: str, cast):
            try:
                return cast(val)
            except Exception:
                return None
        return {
            "uuid": parts[0] if parts[0] and "N/A" not in parts[0] else None,
            "sm_clock_mhz": _num(parts[1], int),
            "mem_clock_mhz": _num(parts[2], int),
            "power_draw_w": _num(parts[3], float),
        }
    except Exception:
        return {}


def profile_hardware(gpu_index: int = 0) -> DetailedHardwareProfile:
    """Detect actual GPU properties at runtime without hardcoding RTX 2050 or 5060 Ti."""
    if not torch.cuda.is_available():
        return DetailedHardwareProfile(
            gpu_index=0,
            gpu_name="CPU-only (simulation)",
            gpu_uuid=None,
            compute_capability="0.0",
            sm_count=0,
            warp_size=32,
            max_threads_per_block=0,
            max_threads_per_sm=0,
            regs_per_multiprocessor=None,
            shared_memory_per_block_bytes=0,
            shared_memory_per_block_optin_bytes=0,
            shared_memory_per_sm_bytes=0,
            l2_cache_size_bytes=None,
            total_memory_mb=0.0,
            source="cpu_fallback",
        )

    props = torch.cuda.get_device_properties(gpu_index)
    smi = _query_nvidia_smi(gpu_index)
    smem_block = int(getattr(props, "shared_memory_per_block", 49152))
    smem_optin = int(getattr(props, "shared_memory_per_block_optin", smem_block))
    smem_sm = int(getattr(props, "shared_memory_per_multiprocessor", smem_optin))
    l2_bytes = getattr(props, "L2_cache_size", None)
    return DetailedHardwareProfile(
        gpu_index=gpu_index,
        gpu_name=props.name,
        gpu_uuid=smi.get("uuid"),
        compute_capability=f"{props.major}.{props.minor}",
        sm_count=int(props.multi_processor_count),
        warp_size=int(getattr(props, "warp_size", 32)),
        max_threads_per_block=int(getattr(props, "max_threads_per_block", 1024)),
        max_threads_per_sm=int(getattr(props, "max_threads_per_multi_processor", 1536)),
        regs_per_multiprocessor=getattr(props, "regs_per_multiprocessor", None),
        shared_memory_per_block_bytes=smem_block,
        shared_memory_per_block_optin_bytes=smem_optin,
        shared_memory_per_sm_bytes=smem_sm,
        l2_cache_size_bytes=int(l2_bytes) if l2_bytes is not None else None,
        total_memory_mb=round(props.total_memory / (1024.0 * 1024.0), 2),
        sm_clock_mhz=smi.get("sm_clock_mhz"),
        mem_clock_mhz=smi.get("mem_clock_mhz"),
        power_draw_w=smi.get("power_draw_w"),
        source="torch.cuda+nvidia-smi" if smi else "torch.cuda",
    )


def estimate_gemm_geometry(
    M: int, N: int, K: int, cfg: Dict[str, Any], sm_count: int = 16, dtype_bytes: int = 2
) -> Dict[str, Any]:
    """
    Compute logical grid, blocks, threads/block, warps, K iterations, tail utilization,
    estimated operand buffering, and tensor traffic arithmetic intensity.
    Note: logical blocks != per-SM physical scheduling; compiler determines actual registers/residency.
    """
    bm = int(cfg["BLOCK_M"])
    bn = int(cfg["BLOCK_N"])
    bk = int(cfg["BLOCK_K"])
    warps = int(cfg["num_warps"])
    stages = int(cfg["num_stages"])

    grid_m = math.ceil(M / bm)
    grid_n = math.ceil(N / bn)
    logical_blocks = grid_m * grid_n
    threads_per_block = warps * 32
    logical_threads = logical_blocks * threads_per_block
    k_iterations = math.ceil(K / bk)

    m_util = M / (grid_m * bm)
    n_util = N / (grid_n * bn)
    k_util = K / (k_iterations * bk)
    tail_utilization = m_util * n_util * k_util

    estimated_smem_bytes = dtype_bytes * bk * (bm + bn) * stages
    flops = 2.0 * M * N * K
    tensor_traffic_bytes_estimate = float(dtype_bytes) * (M * K + K * N + M * N)
    arithmetic_intensity_est = flops / max(tensor_traffic_bytes_estimate, 1.0)
    predicted_waves = logical_blocks / float(max(sm_count, 1))

    return {
        "grid_dims": (grid_m, grid_n),
        "logical_blocks": logical_blocks,
        "threads_per_block": threads_per_block,
        "logical_threads": logical_threads,
        "warps_per_block": warps,
        "k_iterations": k_iterations,
        "tail_utilization": tail_utilization,
        "estimated_smem_bytes": estimated_smem_bytes,
        "flops": flops,
        "tensor_traffic_bytes_estimate": tensor_traffic_bytes_estimate,
        "arithmetic_intensity_est": arithmetic_intensity_est,
        "predicted_waves": predicted_waves,
        "field_provenance": "analytical_estimate",
    }


def audit_and_prune_gemm_space(
    space: List[Dict[str, Any]],
    hw: DetailedHardwareProfile,
    dtype_bytes: int = 2,
    allow_heuristics: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Separate provably illegal configs from heuristic exclusions with explicit audit reasons.
    Returns: (kept_configs, rejected_audit_records)
    """
    max_smem = hw.shared_memory_per_block_optin_bytes or 98304
    max_threads = hw.max_threads_per_block or 1024
    kept: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for cfg in space:
        bm, bn, bk = int(cfg["BLOCK_M"]), int(cfg["BLOCK_N"]), int(cfg["BLOCK_K"])
        warps = int(cfg["num_warps"])
        stages = int(cfg["num_stages"])
        smem_est = dtype_bytes * bk * (bm + bn) * stages
        threads = warps * 32

        if threads > max_threads:
            rejected.append({"config": cfg, "kind": "illegal", "reason": f"threads={threads}>{max_threads}"})
            continue
        if smem_est > max_smem:
            rejected.append({"config": cfg, "kind": "illegal", "reason": f"smem_est={smem_est}>{max_smem}"})
            continue
        if allow_heuristics and (bm * bn <= 512 and warps > 4):
            rejected.append({"config": cfg, "kind": "heuristic", "reason": "tiny_tile_excess_warps"})
            continue
        kept.append(cfg)

    return kept, rejected


def compute_roofline_metrics(
    flops: float,
    tensor_traffic_bytes_estimate: float,
    latency_ms: float,
    measured_dram_bytes: Optional[float] = None,
    peak_tflops: Optional[float] = None,
    peak_bw_gbps: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute Roofline operational intensity and achieved TFLOPS/BW without inferring definitive bottlenecks from shape alone."""
    lat_s = max(latency_ms * 1e-3, 1e-9)
    achieved_tflops = (flops / lat_s) / 1e12
    est_bw_gbps = (tensor_traffic_bytes_estimate / lat_s) / 1e9
    measured_bw_gbps = (measured_dram_bytes / lat_s) / 1e9 if measured_dram_bytes else None

    ridge_point = (peak_tflops * 1000.0 / peak_bw_gbps) if (peak_tflops and peak_bw_gbps) else None
    oi_est = flops / max(tensor_traffic_bytes_estimate, 1.0)
    regime_est = None
    if ridge_point is not None:
        regime_est = "compute_bound_est" if oi_est >= ridge_point else "memory_bound_est"

    return {
        "achieved_tflops": achieved_tflops,
        "estimated_tensor_traffic_gbps": est_bw_gbps,
        "measured_dram_bw_gbps": measured_bw_gbps,
        "operational_intensity_est": oi_est,
        "ridge_point_flops_per_byte": ridge_point,
        "estimated_regime": regime_est,
        "note": "Shape-based traffic is an ideal lower bound; use Nsight Compute DRAM bytes for measured bottleneck attribution.",
    }


def nsight_commands(script_cmd: str) -> Dict[str, str]:
    return {
        "ncu": f"ncu --set full --csv --log-file ncu_profile.csv {script_cmd}",
        "nsys": f"nsys profile -o nsys_trace --stats=true {script_cmd}",
    }


def import_nsight_compute_csv(csv_path: Path) -> List[Dict[str, Any]]:
    """Parse an Nsight Compute CSV export when available."""
    if not csv_path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows

"""Phase 2 tests: hardware profiler, GEMM geometry hand-check, pruning audit, Roofline, and CUDA GEMM variants."""

from __future__ import annotations

import torch

from engine.hardware_profiler import (
    audit_and_prune_gemm_space,
    compute_roofline_metrics,
    estimate_gemm_geometry,
    profile_hardware,
)
from gpu_kernels.cuda_gemm_variants import SUPPORTED_CUDA_GEMM_VARIANTS, run_cuda_gemm_variant
from gpu_kernels.triton_gemm import generate_gemm_search_space


def test_gemm_geometry_hand_check_gate():
    """
    Gate check: M=1024, N=3072, K=768 with BM=128, BN=64, BK=32, GM=1, 8 warps, 2 stages.
    Expected: grid (8, 48), 384 blocks, 256 threads/block, 98,304 logical threads, 24 K iters, 24 KiB smem.
    """
    cfg = {
        "BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32,
        "GROUP_M": 1, "num_warps": 8, "num_stages": 2,
    }
    geom = estimate_gemm_geometry(1024, 3072, 768, cfg, sm_count=16, dtype_bytes=2)
    assert geom["grid_dims"] == (8, 48)
    assert geom["logical_blocks"] == 384
    assert geom["threads_per_block"] == 256
    assert geom["logical_threads"] == 98304
    assert geom["k_iterations"] == 24
    assert geom["estimated_smem_bytes"] == 24 * 1024
    assert geom["tail_utilization"] == 1.0


def test_pruning_separates_illegal_and_heuristic():
    hw = profile_hardware(0)
    space = generate_gemm_search_space()
    kept_heur, rej_heur = audit_and_prune_gemm_space(space, hw, allow_heuristics=True)
    kept_no_heur, rej_no_heur = audit_and_prune_gemm_space(space, hw, allow_heuristics=False)
    assert len(kept_heur) > 0
    assert len(kept_no_heur) >= len(kept_heur)
    assert all(r["kind"] in ("illegal", "heuristic") for r in rej_heur)
    assert all(r["kind"] == "illegal" for r in rej_no_heur)


def test_roofline_and_cuda_variants():
    roof = compute_roofline_metrics(
        flops=2.0 * 1024 * 3072 * 768,
        tensor_traffic_bytes_estimate=2.0 * (1024 * 768 + 768 * 3072 + 1024 * 3072),
        latency_ms=1.0,
        peak_tflops=10.0,
        peak_bw_gbps=192.0,
    )
    assert roof["achieved_tflops"] > 0
    assert roof["estimated_regime"] == "compute_bound_est"

    a = torch.randn(32, 32)
    b = torch.randn(32, 32)
    for var in SUPPORTED_CUDA_GEMM_VARIANTS:
        out, backend = run_cuda_gemm_variant(a, b, variant=var)
        assert torch.allclose(out, a @ b)
        assert backend

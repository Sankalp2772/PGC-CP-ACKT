"""Phase 1 diagnostic: reproduce and isolate causes of llama_mlp end-to-end regression."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import torch.nn as nn

from engine.model_patcher import CUDAGraphWrapper, ReversiblePatcher, TunedLayerNorm
from engine.operator_registry import get_operator
from profiler.baseline_profiler import benchmark_callable
from profiler.model_workload_extractor import load_supported_model


class NoOpLayerNormWrapper(nn.Module):
    def __init__(self, orig_ln: nn.LayerNorm):
        super().__init__()
        self.orig = orig_ln

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.orig(x)


def main():
    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping live llama_mlp diagnosis.")
        return

    out_dir = Path("results/research/phase1_diag")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    model, x, meta = load_supported_model("llama_mlp", device="cuda", dtype=torch.float16, batch_size=4, seq_len=128)
    base_stats = benchmark_callable(lambda: model(x), device="cuda", warmup_iters=8, bench_iters=25)

    # 1. No-op wrapper overhead
    patcher_noop = ReversiblePatcher()
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.LayerNorm):
            patcher_noop.patch_module(model, name, NoOpLayerNormWrapper(mod))
    noop_stats = benchmark_callable(lambda: model(x), device="cuda", warmup_iters=8, bench_iters=25)
    patcher_noop.restore(model)

    # 2. Tune LayerNorm (512, 1024, 1) and patch TunedLayerNorm
    ln_op = get_operator("LayerNorm")
    cands = ln_op.generate_candidates(512, 1024, 1)
    best_cfg = cands[0]
    best_ms = float("inf")
    for cfg in cands[:4]:
        res = ln_op.benchmark_candidate(512, 1024, 1, cfg, dtype=torch.float16, device="cuda", warmup_iters=4, bench_iters=10)
        if res["validation_passed"] and res["median_latency_ms"] < best_ms:
            best_ms = res["median_latency_ms"]
            best_cfg = cfg

    patcher_ln = ReversiblePatcher()
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.LayerNorm):
            patcher_ln.patch_module(model, name, TunedLayerNorm(mod, best_cfg).to("cuda", dtype=torch.float16))
    ln_eager_stats = benchmark_callable(lambda: model(x), device="cuda", warmup_iters=8, bench_iters=25)

    # 3. CUDA Graph comparison (baseline vs TunedLayerNorm)
    cg_tuned = CUDAGraphWrapper(model, x, warmup_iters=3)
    cg_tuned_stats = benchmark_callable(lambda: cg_tuned(), device="cuda", warmup_iters=5, bench_iters=25, flush_l2=False)

    patcher_ln.restore(model)
    cg_base = CUDAGraphWrapper(model, x, warmup_iters=3)
    cg_base_stats = benchmark_callable(lambda: cg_base(), device="cuda", warmup_iters=5, bench_iters=25, flush_l2=False)

    # 4. torch.profiler kernel launch count (baseline vs TunedLayerNorm)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof_base:
        with torch.no_grad():
            _ = model(x)
    base_events = len(prof_base.key_averages())

    report = {
        "model": meta,
        "best_layernorm_config": best_cfg,
        "isolated_layernorm_ms": best_ms,
        "eager_baseline_ms": base_stats["median_ms"],
        "eager_noop_wrapper_ms": noop_stats["median_ms"],
        "eager_tuned_layernorm_ms": ln_eager_stats["median_ms"],
        "cuda_graph_baseline_ms": cg_base_stats["median_ms"],
        "cuda_graph_tuned_layernorm_ms": cg_tuned_stats["median_ms"],
        "profiler_key_averages_count_base": base_events,
    }
    (out_dir / "llama_mlp_diagnosis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

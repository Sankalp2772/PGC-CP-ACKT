"""Opt-in Python API: optimize(model, example_inputs), report(), restore(), and export_plan()."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from engine.evaluation import apply_selective_patching
from engine.fallback_policy import DEFAULT_SPEEDUP_THRESHOLD
from engine.hardware_profiler import profile_hardware
from engine.kernel_cache import VersionedKernelCache, build_cache_key
from engine.model_patcher import ReversiblePatcher
from engine.operator_registry import OPERATOR_REGISTRY
from engine.tuning_pipeline import tune_workload_operator
from schemas.experiment_schema import ExtractedOperatorRecord, FallbackDecisionRecord


class OptimizedModelHandle:
    """Handle returned by optimize(model, example_inputs) exposing report(), restore(), and export_plan()."""

    def __init__(
        self,
        model: nn.Module,
        patcher: ReversiblePatcher,
        decisions: List[FallbackDecisionRecord],
        cache_hits: int,
        cache_misses: int,
        patched_count: int,
        fallback_count: int,
    ):
        self.model = model
        self.patcher = patcher
        self.decisions = decisions
        self.cache_hits = cache_hits
        self.cache_misses = cache_misses
        self.patched_count = patched_count
        self.fallback_count = fallback_count
        self.restored = False

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def report(self) -> Dict[str, Any]:
        return {
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "patched_modules": self.patched_count,
            "fallback_modules": self.fallback_count,
            "restored": self.restored,
            "decisions": [d.model_dump() for d in self.decisions],
        }

    def restore(self) -> int:
        count = self.patcher.restore(self.model)
        self.restored = True
        return count

    def export_plan(self, output_path: Optional[Path] = None) -> Dict[str, Any]:
        plan = self.report()
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        return plan


def optimize(
    model: nn.Module,
    example_inputs: Any,
    strategy: str = "random",
    budget: int = 4,
    speedup_threshold: float = DEFAULT_SPEEDUP_THRESHOLD,
    cache_path: str | Path = "ackt_kernel_cache.db",
    seed: int = 42,
) -> OptimizedModelHandle:
    """
    Opt-in inference optimization API.
    Extracts supported layers via forward hooks, checks versioned cache, tunes misses,
    selectively patches beneficial inference modules, and returns a reversible handle.
    """
    if model.training:
        raise RuntimeError("optimize() only supports inference mode; call model.eval() first.")

    hw = profile_hardware(0)
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    dtype_str = "float16" if dtype == torch.float16 else "float32"
    cache = VersionedKernelCache(cache_path)

    observed: List[ExtractedOperatorRecord] = []
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            def make_lin(n):
                def fn(m, inp, out):
                    x = inp[0]
                    K = int(x.shape[-1])
                    M = int(x.numel() // K)
                    observed.append(ExtractedOperatorRecord(
                        workload_id=f"api_{n}_{M}x{m.out_features}x{K}",
                        model_name="custom_module",
                        model_version="v1",
                        layer_name=n,
                        operator_type="GEMM",
                        input_shapes=[list(x.shape)],
                        output_shapes=[list(out.shape)],
                        M=M, N=int(m.out_features), K=K,
                        dtype=dtype_str,
                        batch_size=int(x.shape[0]) if x.ndim >= 1 else 1,
                        gpu_name=hw.gpu_name,
                        compute_capability=hw.compute_capability,
                        simulation=not use_cuda,
                    ))
                return fn
            hooks.append(mod.register_forward_hook(make_lin(name)))
        elif isinstance(mod, nn.LayerNorm) and mod.weight is not None and mod.bias is not None:
            def make_ln(n):
                def fn(m, inp, out):
                    x = inp[0]
                    N = int(x.shape[-1])
                    M = int(x.numel() // N)
                    observed.append(ExtractedOperatorRecord(
                        workload_id=f"api_{n}_{M}x{N}x1",
                        model_name="custom_module",
                        model_version="v1",
                        layer_name=n,
                        operator_type="LayerNorm",
                        input_shapes=[list(x.shape)],
                        output_shapes=[list(out.shape)],
                        M=M, N=N, K=1,
                        dtype=dtype_str,
                        batch_size=int(x.shape[0]) if x.ndim >= 1 else 1,
                        gpu_name=hw.gpu_name,
                        compute_capability=hw.compute_capability,
                        simulation=not use_cuda,
                    ))
                return fn
            hooks.append(mod.register_forward_hook(make_ln(name)))

    try:
        with torch.no_grad():
            _ = model(**example_inputs) if isinstance(example_inputs, dict) else model(example_inputs)
    finally:
        for h in hooks:
            h.remove()

    decisions: List[FallbackDecisionRecord] = []
    cache_hits = 0
    cache_misses = 0
    seen_keys = set()

    for rec in observed:
        if rec.operator_type not in OPERATOR_REGISTRY:
            continue
        ck = build_cache_key(
            hw.gpu_name, hw.compute_capability, rec.operator_type,
            rec.M, rec.N, rec.K, rec.dtype,
        )
        if ck in seen_keys:
            continue
        seen_keys.add(ck)
        cached = cache.get(ck)
        if cached is not None:
            cache_hits += 1
            decisions.append(FallbackDecisionRecord(**cached["decision"]))
        else:
            cache_misses += 1
            _, _, dec = tune_workload_operator(
                rec, strategy=strategy, budget=budget, seed=seed,
                speedup_threshold=speedup_threshold, warmup_iters=3, bench_iters=8,
            )
            cache.put(
                ck, hw.gpu_name, hw.compute_capability, rec.operator_type,
                rec.M, rec.N, rec.K, rec.dtype, "builtin_v1",
                dec.model_dump(), dec.selected_config,
                dec.custom_kernel_confirmed_latency_ms, dec.baseline_latency_ms,
            )
            decisions.append(dec)

    patcher = ReversiblePatcher()
    patched, fallbacks = apply_selective_patching(model, example_inputs, decisions, dtype=dtype, patcher=patcher)
    return OptimizedModelHandle(model, patcher, decisions, cache_hits, cache_misses, patched, fallbacks)

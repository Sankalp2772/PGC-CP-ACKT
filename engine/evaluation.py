"""End-to-end model evaluation, selective patching, statistical tests, and controlled training benchmark."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from db.knowledge_base import KnowledgeBase
from engine.model_patcher import ReversiblePatcher, TunedLayerNorm, TunedLinear
from profiler.baseline_profiler import benchmark_callable, collect_gpu_hardware_info
from profiler.model_workload_extractor import load_supported_model
from schemas.experiment_schema import (
    EndToEndBenchmarkRecord,
    ExtractedOperatorRecord,
    FallbackDecisionRecord,
)


def bootstrap_ci(values: List[float], n_boot: int = 1000, ci: float = 95.0, seed: int = 42) -> Dict[str, Any]:
    """Compute bootstrap confidence interval only when sample count >= 3."""
    arr = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    n = len(arr)
    if n < 3:
        return {"n": n, "mean": float(arr.mean()) if n > 0 else None, "ci_low": None, "ci_high": None}
    rng = np.random.default_rng(seed)
    means = [rng.choice(arr, size=n, replace=True).mean() for _ in range(n_boot)]
    lo = float(np.percentile(means, (100.0 - ci) / 2.0))
    hi = float(np.percentile(means, 100.0 - (100.0 - ci) / 2.0))
    return {"n": n, "mean": float(arr.mean()), "ci_low": lo, "ci_high": hi}


def run_statistical_comparison(baseline_samples: List[float], tuned_samples: List[float]) -> Dict[str, Any]:
    """Run Wilcoxon signed-rank test only when sample count >= 8."""
    n = min(len(baseline_samples), len(tuned_samples))
    if n < 8:
        return {
            "test_name": "wilcoxon_signed_rank",
            "sample_count": n,
            "p_value": None,
            "effect_size": None,
            "note": "Insufficient samples (n < 8) for Wilcoxon test.",
        }
    from scipy.stats import wilcoxon

    b = np.asarray(baseline_samples[:n], dtype=np.float64)
    t = np.asarray(tuned_samples[:n], dtype=np.float64)
    diff = b - t
    if np.allclose(diff, 0.0):
        return {
            "test_name": "wilcoxon_signed_rank",
            "sample_count": n,
            "p_value": 1.0,
            "effect_size": 0.0,
            "note": "Zero difference between baseline and tuned samples.",
        }
    stat, p_val = wilcoxon(b, t)
    pooled_std = float(np.sqrt((np.var(b) + np.var(t)) / 2.0))
    cohens_d = float((np.mean(b) - np.mean(t)) / pooled_std) if pooled_std > 1e-12 else 0.0
    return {
        "test_name": "wilcoxon_signed_rank",
        "sample_count": n,
        "statistic": float(stat),
        "p_value": float(p_val),
        "effect_size": cohens_d,
    }


def apply_selective_patching(
    model: nn.Module,
    sample_inputs: Any,
    decisions: List[FallbackDecisionRecord],
    dtype: torch.dtype = torch.float16,
    patcher: Optional[ReversiblePatcher] = None,
) -> Tuple[int, int]:
    """
    Patch only modules whose (operator_type, M, N, K) has selected_custom_kernel=True.
    Refuses to patch if model is in training mode.
    Returns: (patched_count, fallback_count)
    """
    if not torch.cuda.is_available() or model.training:
        return 0, len(decisions)

    decision_map: Dict[Tuple[str, int, int, int], FallbackDecisionRecord] = {}
    for d in decisions:
        key = (d.operator_type, d.M, d.N, d.K)
        if key not in decision_map or d.selected_custom_kernel:
            decision_map[key] = d

    layer_shapes: Dict[str, Tuple[str, int, int, int]] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            def make_lin(n):
                def fn(m, inp, out):
                    x = inp[0]
                    K = int(x.shape[-1])
                    M = int(x.numel() // K)
                    layer_shapes[n] = ("GEMM", M, int(m.out_features), K)
                return fn
            hooks.append(mod.register_forward_hook(make_lin(name)))
        elif isinstance(mod, nn.LayerNorm) and mod.weight is not None and mod.bias is not None:
            def make_ln(n):
                def fn(m, inp, out):
                    x = inp[0]
                    N = int(x.shape[-1])
                    M = int(x.numel() // N)
                    layer_shapes[n] = ("LayerNorm", M, N, 1)
                return fn
            hooks.append(mod.register_forward_hook(make_ln(name)))

    try:
        with torch.no_grad():
            _ = model(**sample_inputs) if isinstance(sample_inputs, dict) else model(sample_inputs)
    finally:
        for h in hooks:
            h.remove()

    patched = 0
    fallbacks = 0
    active_patcher = patcher or ReversiblePatcher()
    for full_name, key in layer_shapes.items():
        dec = decision_map.get(key)
        if dec is None or not dec.selected_custom_kernel or not dec.selected_config:
            fallbacks += 1
            continue

        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        attr = parts[-1]
        orig_mod = getattr(parent, attr)

        if isinstance(orig_mod, nn.Linear) and key[0] == "GEMM":
            active_patcher.patch_module(model, full_name, TunedLinear(orig_mod, dec.selected_config).to("cuda", dtype=dtype))
            patched += 1
        elif isinstance(orig_mod, nn.LayerNorm) and key[0] == "LayerNorm":
            active_patcher.patch_module(model, full_name, TunedLayerNorm(orig_mod, dec.selected_config).to("cuda", dtype=dtype))
            patched += 1
        else:
            fallbacks += 1

    return patched, fallbacks


def select_and_verify_model_replacements(
    model: nn.Module,
    selection_inputs: Any,
    final_eval_inputs: Any,
    decisions: List[FallbackDecisionRecord],
    extracted_count: int = 0,
    unsupported_count: int = 0,
    dtype: torch.dtype = torch.float16,
    model_margin: float = 1.005,
    bench_iters: int = 12,
    tuning_cost_s: float = 0.0,
) -> Dict[str, Any]:
    """
    Model-aware per-module replacement selection with automatic rollback and fresh final evaluation.
    Tests each proposed replacement in model context, keeps only if complete model improves by
    `model_margin` and passes numerical checks, otherwise restores original module.
    """
    from engine.research_economics import compute_break_even_requests

    if model.training:
        raise RuntimeError("select_and_verify_model_replacements only supports inference mode (model.eval()).")

    device = "cuda" if (torch.cuda.is_available() and next(model.parameters(), torch.tensor(0)).is_cuda) else "cpu"
    patcher = ReversiblePatcher()

    def _run_sel():
        with torch.no_grad():
            return model(**selection_inputs) if isinstance(selection_inputs, dict) else model(selection_inputs)

    def _run_final():
        with torch.no_grad():
            return model(**final_eval_inputs) if isinstance(final_eval_inputs, dict) else model(final_eval_inputs)

    ref_sel = _extract_primary_tensor(_run_sel()).detach().clone()
    base_sel_stats = benchmark_callable(_run_sel, device=device, warmup_iters=4, bench_iters=bench_iters)
    current_best_ms = base_sel_stats["median_ms"]

    decision_map: Dict[Tuple[str, int, int, int], FallbackDecisionRecord] = {}
    for d in decisions:
        key = (d.operator_type, d.M, d.N, d.K)
        if key not in decision_map or d.selected_custom_kernel:
            decision_map[key] = d

    # Discover candidate modules via hooks
    layer_shapes: Dict[str, Tuple[str, int, int, int]] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            def make_lin(n):
                def fn(m, inp, out):
                    x = inp[0]
                    K = int(x.shape[-1])
                    M = int(x.numel() // K)
                    layer_shapes[n] = ("GEMM", M, int(m.out_features), K)
                return fn
            hooks.append(mod.register_forward_hook(make_lin(name)))
        elif isinstance(mod, nn.LayerNorm) and mod.weight is not None and mod.bias is not None:
            def make_ln(n):
                def fn(m, inp, out):
                    x = inp[0]
                    N = int(x.shape[-1])
                    M = int(x.numel() // N)
                    layer_shapes[n] = ("LayerNorm", M, N, 1)
                return fn
            hooks.append(mod.register_forward_hook(make_ln(name)))

    try:
        _run_sel()
    finally:
        for h in hooks:
            h.remove()

    proposed = 0
    kept = 0
    rolled_back = 0
    left_on_pytorch = 0
    trace: List[Dict[str, Any]] = []

    for full_name, key in layer_shapes.items():
        dec = decision_map.get(key)
        if dec is None or not dec.selected_custom_kernel or not dec.selected_config:
            left_on_pytorch += 1
            trace.append({
                "module": full_name,
                "operator_type": key[0],
                "shape": list(key[1:]),
                "original_impl": "PyTorch",
                "proposed_kernel": None,
                "decision": "retained_pytorch",
                "reason": dec.decision_reason if dec else "not_selected",
            })
            continue

        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        orig_mod = getattr(parent, parts[-1])

        try:
            if isinstance(orig_mod, nn.Linear) and key[0] == "GEMM":
                rep = TunedLinear(orig_mod, dec.selected_config).to(device=device, dtype=dtype)
            elif isinstance(orig_mod, nn.LayerNorm) and key[0] == "LayerNorm":
                rep = TunedLayerNorm(orig_mod, dec.selected_config).to(device=device, dtype=dtype)
            else:
                left_on_pytorch += 1
                continue
        except Exception as exc:
            left_on_pytorch += 1
            trace.append({
                "module": full_name, "operator_type": key[0], "shape": list(key[1:]),
                "decision": "retained_pytorch", "reason": f"wrap_error:{exc}",
            })
            continue

        proposed += 1
        try:
            patcher.patch_module(model, full_name, rep)
            cand_out = _extract_primary_tensor(_run_sel()).detach().clone()
            err = float((ref_sel.float() - cand_out.float()).abs().max().item())
            if not math.isfinite(err) or err > 0.1:
                raise ValueError(f"model_output_mismatch:{err}")
            cand_stats = benchmark_callable(_run_sel, device=device, warmup_iters=4, bench_iters=bench_iters)
            cand_ms = cand_stats["median_ms"]
            if (current_best_ms / max(cand_ms, 1e-9)) >= model_margin:
                current_best_ms = cand_ms
                kept += 1
                trace.append({
                    "module": full_name,
                    "operator_type": key[0],
                    "shape": list(key[1:]),
                    "original_impl": type(orig_mod).__name__,
                    "proposed_kernel": f"Triton_{key[0]}",
                    "numerical_error": err,
                    "isolated_speedup": dec.custom_kernel_speedup,
                    "model_latency_before_ms": base_sel_stats["median_ms"],
                    "model_latency_after_ms": cand_ms,
                    "decision": "kept",
                    "reason": "model_improvement_confirmed",
                })
            else:
                # Rollback single module
                setattr(parent, parts[-1], orig_mod)
                patcher.originals.pop(full_name, None)
                rolled_back += 1
                trace.append({
                    "module": full_name,
                    "operator_type": key[0],
                    "shape": list(key[1:]),
                    "original_impl": type(orig_mod).__name__,
                    "proposed_kernel": f"Triton_{key[0]}",
                    "numerical_error": err,
                    "isolated_speedup": dec.custom_kernel_speedup,
                    "model_latency_before_ms": current_best_ms,
                    "model_latency_after_ms": cand_ms,
                    "decision": "rolled_back",
                    "reason": "model_level_regression_or_below_margin",
                })
        except Exception as exc:
            setattr(parent, parts[-1], orig_mod)
            patcher.originals.pop(full_name, None)
            rolled_back += 1
            trace.append({
                "module": full_name, "operator_type": key[0], "shape": list(key[1:]),
                "decision": "rolled_back", "reason": f"exception:{exc}",
            })

    # Fresh untouched final model evaluation
    final_stats = benchmark_callable(_run_final, device=device, warmup_iters=4, bench_iters=bench_iters)
    patcher.restore(model)
    base_final_stats = benchmark_callable(_run_final, device=device, warmup_iters=4, bench_iters=bench_iters)

    # Re-apply kept modules? Wait: we measured final_stats BEFORE restore, so final_stats is the deployed model!
    be = compute_break_even_requests(tuning_cost_s, base_final_stats["median_ms"], final_stats["median_ms"])
    return {
        "counts": {
            "operators_found": extracted_count,
            "operators_considered_for_tuning": len(decisions),
            "operators_successfully_tuned": sum(1 for d in decisions if d.custom_kernel_is_correct),
            "proposed_replacements": proposed,
            "replacements_kept": kept,
            "replacements_rolled_back": rolled_back,
            "operators_left_on_pytorch": left_on_pytorch,
            "unsupported_operators": unsupported_count,
        },
        "baseline_final_ms": base_final_stats["median_ms"],
        "deployed_final_ms": final_stats["median_ms"],
        "final_speedup": base_final_stats["median_ms"] / max(final_stats["median_ms"], 1e-9),
        "tuning_cost_s": tuning_cost_s,
        "break_even_requests": be,
        "trace": trace,
    }


def _extract_primary_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    if isinstance(out, (tuple, list)):
        return out[0]
    raise TypeError(f"Unsupported model output type: {type(out)}")


def _benchmark_small_training_step(
    model_key: str,
    device: str,
    dtype: torch.dtype,
) -> Optional[float]:
    """Small controlled training step benchmark (forward + backward + optimizer step)."""
    if model_key not in ("llama_mlp", "resnet18", "mobilenet_v2"):
        return None
    bs = 2
    model, x, _ = load_supported_model(model_key, device=device, dtype=dtype, batch_size=bs, seq_len=64)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)

    def step():
        opt.zero_grad(set_to_none=True)
        out = _extract_primary_tensor(model(**x) if isinstance(x, dict) else model(x))
        loss = out.float().pow(2).mean()
        loss.backward()
        opt.step()
        return loss

    stats = benchmark_callable(step, device=device, warmup_iters=2, bench_iters=6, flush_l2=False)
    return float(stats["median_ms"])


def evaluate_end_to_end_model(
    model_key: str,
    extracted_workloads: List[ExtractedOperatorRecord],
    decisions: List[FallbackDecisionRecord],
    tuning_overhead_s: float = 0.0,
    dtype: torch.dtype = torch.float16,
    batch_size: Optional[int] = None,
    seq_len: int = 128,
    bench_iters: int = 20,
    kb: Optional[KnowledgeBase] = None,
    output_dir: Optional[Path] = None,
) -> EndToEndBenchmarkRecord:
    """Compare baseline PyTorch model vs selectively patched model end-to-end."""
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    hw = collect_gpu_hardware_info(0)

    model, sample_inputs, meta = load_supported_model(
        model_key, device=device, dtype=dtype, batch_size=batch_size, seq_len=seq_len
    )

    def run_forward():
        with torch.no_grad():
            return model(**sample_inputs) if isinstance(sample_inputs, dict) else model(sample_inputs)

    ref_tensor = _extract_primary_tensor(run_forward()).detach().clone()
    base_stats = benchmark_callable(run_forward, device=device, warmup_iters=6, bench_iters=bench_iters)

    patcher = ReversiblePatcher()
    patched_count, fallback_count = apply_selective_patching(model, sample_inputs, decisions, dtype=dtype, patcher=patcher)

    tuned_tensor = _extract_primary_tensor(run_forward()).detach().clone()
    num_err = float((ref_tensor.float() - tuned_tensor.float()).abs().max().item())
    tuned_stats = benchmark_callable(run_forward, device=device, warmup_iters=6, bench_iters=bench_iters)

    # Model-level regression gate: revert to baseline if patched model is slower than baseline
    model_gate_margin = 1.005
    observed_speedup = base_stats["median_ms"] / max(tuned_stats["median_ms"], 1e-9)
    reverted = False
    if patched_count > 0 and (observed_speedup < model_gate_margin or not math.isfinite(num_err)):
        patcher.restore(model)
        reverted = True
        reverted_stats = benchmark_callable(run_forward, device=device, warmup_iters=6, bench_iters=bench_iters)
        tuned_stats = reverted_stats
        tuned_tensor = _extract_primary_tensor(run_forward()).detach().clone()
        num_err = float((ref_tensor.float() - tuned_tensor.float()).abs().max().item())
        fallback_count += patched_count
        patched_count = 0

    # Task/output consistency metric (top-1 agreement for classification or cosine similarity for embeddings)
    if ref_tensor.ndim == 2 and ref_tensor.shape[-1] >= 10:
        acc_name = "top1_prediction_agreement"
        acc_base = 1.0
        acc_tuned = float((ref_tensor.argmax(dim=-1) == tuned_tensor.argmax(dim=-1)).float().mean().item())
    else:
        acc_name = "cosine_similarity"
        acc_base = 1.0
        acc_tuned = float(
            torch.nn.functional.cosine_similarity(
                ref_tensor.float().reshape(1, -1), tuned_tensor.float().reshape(1, -1)
            ).item()
        )

    base_ms = base_stats["median_ms"]
    tuned_ms = tuned_stats["median_ms"]
    speedup = base_ms / max(tuned_ms, 1e-9)
    bs = meta["batch_size"]
    base_tput = bs / max(base_ms * 1e-3, 1e-9)
    tuned_tput = bs / max(tuned_ms * 1e-3, 1e-9)

    saved_ms = base_ms - tuned_ms
    break_even: Optional[int] = None
    if saved_ms > 1e-6 and tuning_overhead_s > 0:
        break_even = int(math.ceil((tuning_overhead_s * 1000.0) / saved_ms))

    train_base_ms = _benchmark_small_training_step(model_key, device=device, dtype=dtype)

    rec = EndToEndBenchmarkRecord(
        model_name=meta["model_name"],
        model_version=meta["model_version"],
        weight_provenance=meta["weight_provenance"],
        gpu_name=hw.gpu_name,
        compute_capability=hw.compute_capability,
        batch_size=bs,
        sequence_length=meta["sequence_length"],
        dtype=meta["dtype"],
        baseline_total_latency_ms=base_ms,
        baseline_p50_ms=base_stats["p50_ms"],
        baseline_p90_ms=base_stats["p90_ms"],
        baseline_p99_ms=base_stats["p99_ms"],
        baseline_throughput=base_tput,
        tuned_total_latency_ms=tuned_ms,
        tuned_p50_ms=tuned_stats["p50_ms"],
        tuned_p90_ms=tuned_stats["p90_ms"],
        tuned_p99_ms=tuned_stats["p99_ms"],
        tuned_throughput=tuned_tput,
        speedup=speedup,
        training_step_baseline_ms=train_base_ms,
        training_step_tuned_ms=None,
        peak_gpu_memory_baseline_mb=base_stats["peak_memory_mb"],
        peak_gpu_memory_tuned_mb=tuned_stats["peak_memory_mb"],
        operators_extracted=len(extracted_workloads),
        operators_tuned=len(decisions),
        operators_patched=patched_count,
        baseline_fallbacks=fallback_count,
        numerical_output_error=num_err,
        accuracy_metric_name=acc_name,
        accuracy_baseline=acc_base,
        accuracy_tuned=acc_tuned,
        tuning_overhead_s=tuning_overhead_s,
        break_even_inferences=break_even,
        simulation=not use_cuda,
    )

    if kb is not None:
        kb.insert_end_to_end_benchmark(rec)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{meta['model_name']}_e2e.json"
        stat_test = run_statistical_comparison(base_stats["samples_ms"], tuned_stats["samples_ms"])
        out_path.write_text(json.dumps({
            "end_to_end": rec.model_dump(),
            "statistical_test": stat_test,
            "baseline_ci": bootstrap_ci(base_stats["samples_ms"]),
            "tuned_ci": bootstrap_ci(tuned_stats["samples_ms"]),
        }, indent=2), encoding="utf-8")

    return rec

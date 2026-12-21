"""Real AI model workload extractor using forward hooks with local-first loading and full schema records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from db.knowledge_base import KnowledgeBase
from profiler.baseline_profiler import collect_gpu_hardware_info, measure_operator_baseline
from schemas.experiment_schema import ConvDetails, ExtractedOperatorRecord, utc_now_iso


class LLaMAStyleMLP(nn.Module):
    """Lightweight LLaMA-style SwiGLU MLP block + RMSNorm-like LayerNorm for local workload extraction."""

    def __init__(
        self,
        hidden_size: int = 1024,
        intermediate_size: int = 2816,
        num_layers: int = 2,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        kw = {}
        if device is not None:
            kw["device"] = device
        if dtype is not None:
            kw["dtype"] = dtype
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm": nn.LayerNorm(hidden_size, **kw),
                "gate_proj": nn.Linear(hidden_size, intermediate_size, bias=False, **kw),
                "up_proj": nn.Linear(hidden_size, intermediate_size, bias=False, **kw),
                "act": nn.SiLU(),
                "down_proj": nn.Linear(intermediate_size, hidden_size, bias=False, **kw),
            })
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.layers:
            h = blk["norm"](x)
            h = blk["act"](blk["gate_proj"](h)) * blk["up_proj"](h)
            x = x + blk["down_proj"](h)
        return x


def load_supported_model(
    model_key: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    batch_size: Optional[int] = None,
    seq_len: int = 128,
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """
    Load one of the 4 supported models without requiring internet downloads.
    Returns: (model, sample_inputs, metadata_dict)
    """
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    run_device = device if use_cuda else "cpu"
    run_dtype = dtype if use_cuda else torch.float32
    key = model_key.lower()

    if key in ("bert", "bert-base", "bert_base"):
        bs = batch_size or 4
        try:
            from transformers import BertConfig, BertModel

            cfg = BertConfig(
                hidden_size=768, num_hidden_layers=4, num_attention_heads=12, intermediate_size=3072
            )
            model = BertModel(cfg)
            provenance = "randomly_initialized"
        except Exception:
            # Minimal synthetic transformer-like fallback when transformers is unavailable
            model = nn.Sequential(
                nn.Linear(768, 3072),
                nn.GELU(),
                nn.Linear(3072, 768),
                nn.LayerNorm(768),
            )
            provenance = "synthetic_fallback"
        model = model.to(device=run_device, dtype=run_dtype).eval()
        if provenance == "randomly_initialized":
            inputs = {"input_ids": torch.randint(0, 30522, (bs, seq_len), device=run_device)}
        else:
            inputs = torch.randn((bs, seq_len, 768), device=run_device, dtype=run_dtype)
        meta = {
            "model_name": "bert-base",
            "model_version": "bert-4L-768H",
            "weight_provenance": provenance,
            "batch_size": bs,
            "sequence_length": seq_len,
            "dtype": "float16" if run_dtype == torch.float16 else "float32",
        }
        return model, inputs, meta

    if key in ("resnet18", "resnet-18"):
        bs = batch_size or 8
        try:
            import torchvision.models as tv_models
            model = tv_models.resnet18(weights=None)
            provenance = "randomly_initialized"
        except Exception:
            model = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(64, 1000),
            )
            provenance = "synthetic_fallback"
        model = model.to(device=run_device, dtype=run_dtype).eval()
        inputs = torch.randn((bs, 3, 224, 224), device=run_device, dtype=run_dtype)
        meta = {
            "model_name": "resnet18",
            "model_version": "torchvision-resnet18",
            "weight_provenance": provenance,
            "batch_size": bs,
            "sequence_length": None,
            "dtype": "float16" if run_dtype == torch.float16 else "float32",
        }
        return model, inputs, meta

    if key in ("mobilenet_v2", "mobilenetv2", "mobilenet"):
        bs = batch_size or 8
        try:
            import torchvision.models as tv_models
            model = tv_models.mobilenet_v2(weights=None)
            provenance = "randomly_initialized"
        except Exception:
            model = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
                nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0, bias=False),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(16, 1000),
            )
            provenance = "synthetic_fallback"
        model = model.to(device=run_device, dtype=run_dtype).eval()
        inputs = torch.randn((bs, 3, 224, 224), device=run_device, dtype=run_dtype)
        meta = {
            "model_name": "mobilenet_v2",
            "model_version": "torchvision-mobilenet_v2",
            "weight_provenance": provenance,
            "batch_size": bs,
            "sequence_length": None,
            "dtype": "float16" if run_dtype == torch.float16 else "float32",
        }
        return model, inputs, meta

    if key in ("llama_mlp", "llama-mlp", "llama"):
        bs = batch_size or 4
        model = LLaMAStyleMLP(
            hidden_size=1024, intermediate_size=2816, num_layers=2, device=run_device, dtype=run_dtype
        ).eval()
        inputs = torch.randn((bs, seq_len, 1024), device=run_device, dtype=run_dtype)
        meta = {
            "model_name": "llama_mlp",
            "model_version": "llama-swiglu-2L-1024H",
            "weight_provenance": "randomly_initialized",
            "batch_size": bs,
            "sequence_length": seq_len,
            "dtype": "float16" if run_dtype == torch.float16 else "float32",
        }
        return model, inputs, meta

    raise ValueError(f"Unsupported model key: {model_key}. Choose from: bert, resnet18, mobilenet_v2, llama_mlp.")


def _make_workload_id(model_name: str, op_type: str, M: int, N: int, K: int, dtype: str, layer_name: str) -> str:
    raw = f"{model_name}:{op_type}:{M}x{N}x{K}:{dtype}:{layer_name}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"{model_name}_{op_type}_{M}x{N}x{K}_{digest}"


def extract_model_workloads(
    model_key: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    batch_size: Optional[int] = None,
    seq_len: int = 128,
    profile_baselines: bool = True,
    kb: Optional[KnowledgeBase] = None,
    output_dir: Optional[Path] = None,
) -> Tuple[List[ExtractedOperatorRecord], Dict[str, Any]]:
    """
    Run forward hooks on a supported model, extract operators with full metadata,
    optionally measure baseline latencies, and persist to JSON + SQLite.
    """
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    run_device = device if use_cuda else "cpu"
    hw = collect_gpu_hardware_info(0)
    model, sample_inputs, meta = load_supported_model(
        model_key, device=run_device, dtype=dtype, batch_size=batch_size, seq_len=seq_len
    )

    observed: List[Dict[str, Any]] = []
    hooks = []

    def _shape_list(tensor_or_tuple: Any) -> List[List[int]]:
        if isinstance(tensor_or_tuple, torch.Tensor):
            return [list(tensor_or_tuple.shape)]
        if isinstance(tensor_or_tuple, (tuple, list)):
            return [list(t.shape) for t in tensor_or_tuple if isinstance(t, torch.Tensor)]
        return []

    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            def make_lin(name):
                def hook(m, inp, out):
                    x = inp[0]
                    K = int(x.shape[-1])
                    M = int(x.numel() // K)
                    N = int(m.out_features)
                    observed.append({
                        "layer_name": name,
                        "operator_type": "GEMM",
                        "input_shapes": _shape_list(inp),
                        "output_shapes": _shape_list(out),
                        "M": M, "N": N, "K": K,
                        "conv_details": None,
                    })
                return hook
            hooks.append(mod.register_forward_hook(make_lin(mod_name)))

        elif isinstance(mod, nn.Conv2d):
            def make_conv(name):
                def hook(m, inp, out):
                    x = inp[0]
                    b_sz, c_in, h_in, w_in = map(int, x.shape)
                    _, c_out, h_out, w_out = map(int, out.shape)
                    kh, kw = map(int, m.kernel_size)
                    eq_m = b_sz * h_out * w_out if m.groups == 1 else b_sz * h_out * w_out
                    eq_n = c_out
                    eq_k = (c_in // m.groups) * kh * kw
                    cd = ConvDetails(
                        batch_size=b_sz,
                        in_channels=c_in,
                        out_channels=c_out,
                        height=h_in,
                        width=w_in,
                        kernel_size=[kh, kw],
                        stride=list(map(int, m.stride)),
                        padding=list(map(int, m.padding)),
                        groups=int(m.groups),
                        equivalent_gemm_M=eq_m,
                        equivalent_gemm_N=eq_n,
                        equivalent_gemm_K=eq_k,
                    )
                    observed.append({
                        "layer_name": name,
                        "operator_type": "Convolution",
                        "input_shapes": _shape_list(inp),
                        "output_shapes": _shape_list(out),
                        "M": eq_m, "N": eq_n, "K": eq_k,
                        "conv_details": cd,
                    })
                return hook
            hooks.append(mod.register_forward_hook(make_conv(mod_name)))

        elif isinstance(mod, nn.LayerNorm):
            def make_ln(name):
                def hook(m, inp, out):
                    x = inp[0]
                    N = int(x.shape[-1])
                    M = int(x.numel() // N)
                    observed.append({
                        "layer_name": name,
                        "operator_type": "LayerNorm",
                        "input_shapes": _shape_list(inp),
                        "output_shapes": _shape_list(out),
                        "M": M, "N": N, "K": 1,
                        "conv_details": None,
                    })
                return hook
            hooks.append(mod.register_forward_hook(make_ln(mod_name)))

        elif isinstance(mod, nn.Softmax):
            def make_sm(name):
                def hook(m, inp, out):
                    x = inp[0]
                    N = int(x.shape[-1])
                    M = int(x.numel() // N)
                    observed.append({
                        "layer_name": name,
                        "operator_type": "Softmax",
                        "input_shapes": _shape_list(inp),
                        "output_shapes": _shape_list(out),
                        "M": M, "N": N, "K": 1,
                        "conv_details": None,
                    })
                return hook
            hooks.append(mod.register_forward_hook(make_sm(mod_name)))

        elif isinstance(mod, (nn.GELU, nn.SiLU, nn.ReLU)):
            def make_act(name, act_name):
                def hook(m, inp, out):
                    x = inp[0]
                    N = int(x.shape[-1])
                    M = int(x.numel() // max(N, 1))
                    observed.append({
                        "layer_name": name,
                        "operator_type": f"Activation_{act_name}",
                        "input_shapes": _shape_list(inp),
                        "output_shapes": _shape_list(out),
                        "M": M, "N": N, "K": 1,
                        "conv_details": None,
                    })
                return hook
            hooks.append(mod.register_forward_hook(make_act(mod_name, type(mod).__name__)))

    with torch.no_grad():
        if isinstance(sample_inputs, dict):
            _ = model(**sample_inputs)
        else:
            _ = model(sample_inputs)

    for h in hooks:
        h.remove()

    # For BERT, explicitly add Multi-Head Attention & Attention Softmax records if present in config
    if meta["model_name"] == "bert-base" and hasattr(model, "config"):
        bs = meta["batch_size"]
        sl = meta["sequence_length"] or 128
        n_heads = getattr(model.config, "num_attention_heads", 12)
        head_dim = getattr(model.config, "hidden_size", 768) // n_heads
        n_layers = getattr(model.config, "num_hidden_layers", 4)
        for layer_idx in range(n_layers):
            observed.append({
                "layer_name": f"encoder.layer.{layer_idx}.attention.self",
                "operator_type": "Attention",
                "input_shapes": [[bs, n_heads, sl, head_dim]],
                "output_shapes": [[bs, n_heads, sl, head_dim]],
                "M": bs * n_heads * sl,
                "N": sl,
                "K": head_dim,
                "conv_details": None,
            })
            observed.append({
                "layer_name": f"encoder.layer.{layer_idx}.attention.self.softmax",
                "operator_type": "Softmax",
                "input_shapes": [[bs * n_heads * sl, sl]],
                "output_shapes": [[bs * n_heads * sl, sl]],
                "M": bs * n_heads * sl,
                "N": sl,
                "K": 1,
                "conv_details": None,
            })

    # Group by (operator_type, M, N, K) to compute frequency while keeping representative layer_name
    grouped: Dict[Tuple[str, int, int, int], Dict[str, Any]] = {}
    for item in observed:
        key = (item["operator_type"], item["M"], item["N"], item["K"])
        if key not in grouped:
            grouped[key] = {**item, "frequency": 1}
        else:
            grouped[key]["frequency"] += 1

    records: List[ExtractedOperatorRecord] = []
    baseline_cache: Dict[Tuple[str, int, int, int], Dict[str, Any]] = {}
    now_iso = utc_now_iso()

    for (op_type, M, N, K), item in grouped.items():
        wid = _make_workload_id(meta["model_name"], op_type, M, N, K, meta["dtype"], item["layer_name"])
        base_ms = 0.0
        peak_mem = 0.0
        sim_flag = not use_cuda

        if profile_baselines and op_type in ("GEMM", "Softmax", "LayerNorm", "Attention", "Convolution", "FusedGEMM_GELU"):
            cd_dict = item["conv_details"].model_dump() if item["conv_details"] else None
            b_stats = measure_operator_baseline(
                op_type, M, N, K, dtype=dtype, device=run_device, warmup_iters=5, bench_iters=15, conv_details=cd_dict
            )
            base_ms = b_stats["median_ms"]
            peak_mem = b_stats["peak_memory_mb"]
            sim_flag = bool(b_stats["simulation"])
            baseline_cache[(op_type, M, N, K)] = b_stats

            if kb is not None:
                kb.insert_baseline_measurement(
                    workload_id=wid,
                    operator_type=op_type,
                    M=M, N=N, K=K, dtype=meta["dtype"],
                    gpu_name=hw.gpu_name, compute_capability=hw.compute_capability,
                    median_ms=b_stats["median_ms"],
                    p50_ms=b_stats["p50_ms"],
                    p90_ms=b_stats["p90_ms"],
                    p99_ms=b_stats["p99_ms"],
                    cold_ms=b_stats["cold_start_ms"],
                    throughput=b_stats["throughput"],
                    peak_memory_mb=peak_mem,
                    timestamp=now_iso,
                    simulation=sim_flag,
                )

        rec = ExtractedOperatorRecord(
            workload_id=wid,
            model_name=meta["model_name"],
            model_version=meta["model_version"],
            layer_name=item["layer_name"],
            operator_type=op_type,
            input_shapes=item["input_shapes"],
            output_shapes=item["output_shapes"],
            M=M,
            N=N,
            K=K,
            dtype=meta["dtype"],
            batch_size=meta["batch_size"],
            sequence_length=meta["sequence_length"],
            frequency=item["frequency"],
            baseline_latency_ms=base_ms,
            peak_memory_mb=peak_mem,
            gpu_name=hw.gpu_name,
            compute_capability=hw.compute_capability,
            timestamp=now_iso,
            extraction_method="forward_hooks",
            weight_provenance=meta["weight_provenance"],
            conv_details=item["conv_details"],
            simulation=sim_flag,
        )
        records.append(rec)
        if kb is not None:
            kb.upsert_extracted_workload(rec)

    if kb is not None:
        kb.upsert_model_record(
            model_name=meta["model_name"],
            model_version=meta["model_version"],
            weight_provenance=meta["weight_provenance"],
            batch_size=meta["batch_size"],
            sequence_length=meta["sequence_length"],
            dtype=meta["dtype"],
            timestamp=now_iso,
        )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{meta['model_name']}_workloads.json"
        payload = {
            "model_metadata": meta,
            "gpu_hardware": hw.model_dump(),
            "operator_count": len(records),
            "records": [r.model_dump() for r in records],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return records, meta

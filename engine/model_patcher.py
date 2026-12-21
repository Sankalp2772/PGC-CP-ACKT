import sqlite3
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional
from db.knowledge_base import KnowledgeBase
from gpu_kernels.triton_gemm import launch_triton_gemm
from gpu_kernels.triton_mem_ops import launch_triton_layernorm

class TunedLinear(nn.Module):
    def __init__(self, orig_linear: nn.Linear, config: Dict[str, Any]):
        super().__init__()
        self.register_buffer("weight_t", orig_linear.weight.detach().t().contiguous())
        if orig_linear.bias is not None:
            self.register_buffer("bias", orig_linear.bias.detach().clone())
        else:
            self.bias = None
        self.config = config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        out_2d = launch_triton_gemm(x_2d, self.weight_t, self.config)
        if self.bias is not None:
            out_2d.add_(self.bias)
        return out_2d.reshape(*orig_shape[:-1], self.weight_t.shape[1])

class TunedLayerNorm(nn.Module):
    def __init__(self, orig_ln: nn.LayerNorm, config: Dict[str, Any]):
        super().__init__()
        self.register_buffer("weight", orig_ln.weight.detach().clone())
        self.register_buffer("bias", orig_ln.bias.detach().clone())
        self.eps = orig_ln.eps
        self.config = config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        out_2d = launch_triton_layernorm(x_2d, self.weight, self.bias, self.config, eps=self.eps)
        return out_2d.reshape(orig_shape)

def get_baseline_latency(db_path: str, operator: str, M: int, N: int, K: int) -> Optional[float]:
    conn = sqlite3.connect(db_path)
    row = conn.execute("""
        SELECT MIN(baseline_latency_ms) FROM model_workloads
        WHERE operator = ? AND M = ? AND N = ? AND K = ?
    """, (operator, M, N, K)).fetchone()
    conn.close()
    return float(row[0]) if row and row[0] is not None else None

def patch_model_with_tuned_kernels(
    model: nn.Module, sample_inputs: Any, kb: KnowledgeBase,
    dtype: torch.dtype = torch.float16, min_speedup: float = 1.12
) -> int:
    """
    Selectively replaces layers only when the tuned Triton kernel beats the PyTorch
    baseline by at least `min_speedup` (amortizing Python dispatch overhead).
    """
    model = model.to(device="cuda", dtype=dtype).eval()
    layer_shapes = {}
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            def make_lin_hook(n):
                def fn(m, inp, out):
                    x = inp[0]
                    K = x.shape[-1]
                    M = x.numel() // K
                    layer_shapes[n] = ("GEMM", int(M), int(m.out_features), int(K))
                return fn
            hooks.append(mod.register_forward_hook(make_lin_hook(name)))
        elif isinstance(mod, nn.LayerNorm):
            def make_ln_hook(n):
                def fn(m, inp, out):
                    x = inp[0]
                    N = x.shape[-1]
                    M = x.numel() // N
                    layer_shapes[n] = ("LayerNorm", int(M), int(N), 1)
                return fn
            hooks.append(mod.register_forward_hook(make_ln_hook(name)))

    with torch.no_grad():
        _ = model(**sample_inputs) if isinstance(sample_inputs, dict) else model(sample_inputs)
    for h in hooks:
        h.remove()

    patched_count = 0
    for full_name, (op, M, N, K) in layer_shapes.items():
        best = kb.get_best_config(op, M, N, K)
        base_ms = get_baseline_latency("pgc_autotuner.db", op, M, N, K)
        if not best or not base_ms:
            continue
        if (base_ms / best["latency_ms"]) < min_speedup:
            continue

        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        attr = parts[-1]
        orig_mod = getattr(parent, attr)

        if isinstance(orig_mod, nn.Linear) and op == "GEMM":
            setattr(parent, attr, TunedLinear(orig_mod, best["config"]).to("cuda", dtype=dtype))
            patched_count += 1
        elif isinstance(orig_mod, nn.LayerNorm) and op == "LayerNorm":
            setattr(parent, attr, TunedLayerNorm(orig_mod, best["config"]).to("cuda", dtype=dtype))
            patched_count += 1

    return patched_count


class ReversiblePatcher:
    """
    Inference-only reversible module patcher.
    Preserves original module references by exact module path, refuses training mode,
    and restores original modules cleanly on regression or error.
    """

    def __init__(self):
        self.originals: Dict[str, tuple[nn.Module, str, nn.Module]] = {}

    def patch_module(self, model: nn.Module, module_path: str, replacement: nn.Module) -> None:
        if model.training:
            raise RuntimeError("ReversiblePatcher only supports inference mode (model.eval()).")
        parts = module_path.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        attr = parts[-1]
        orig_mod = getattr(parent, attr)
        if module_path not in self.originals:
            self.originals[module_path] = (parent, attr, orig_mod)
        setattr(parent, attr, replacement)

    def restore(self, model: Optional[nn.Module] = None) -> int:
        restored = 0
        for module_path, (parent, attr, orig_mod) in list(self.originals.items()):
            setattr(parent, attr, orig_mod)
            restored += 1
        self.originals.clear()
        return restored


class CUDAGraphWrapper:
    """Captures a patched PyTorch model forward pass into a CUDA Graph to eliminate Python launch overhead."""

    def __init__(self, model: nn.Module, static_inputs: Any, warmup_iters: int = 3):
        self.model = model
        self.is_dict = isinstance(static_inputs, dict)
        self.static_inputs = (
            {k: v.clone() for k, v in static_inputs.items()}
            if self.is_dict
            else static_inputs.clone()
        )
        self.graph = torch.cuda.CUDAGraph()
        self.static_output = None
        self._capture(warmup_iters)

    def _run_model(self):
        with torch.no_grad():
            if self.is_dict:
                return self.model(**self.static_inputs)
            return self.model(self.static_inputs)

    def _capture(self, warmup_iters: int):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup_iters):
                _ = self._run_model()
        torch.cuda.current_stream().wait_stream(s)

        with torch.cuda.graph(self.graph):
            self.static_output = self._run_model()
        torch.cuda.synchronize()

    def __call__(self, inputs: Any = None):
        if inputs is not None:
            if self.is_dict:
                for k, v in inputs.items():
                    self.static_inputs[k].copy_(v)
            else:
                self.static_inputs.copy_(inputs)
        self.graph.replay()
        return self.static_output

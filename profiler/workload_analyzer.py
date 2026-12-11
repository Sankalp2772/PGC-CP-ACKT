import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Any

def measure_op_baseline(operator: str, M: int, N: int, K: int, dtype: torch.dtype = torch.float16, iters: int = 40) -> Tuple[float, float]:
    """Measures PyTorch native CUDA baseline latency (ms) and throughput (TFLOPS or GB/s)."""
    l2_flush = torch.empty(int(16e6), dtype=torch.int32, device="cuda")

    if operator == "GEMM":
        a = torch.randn((M, K), device="cuda", dtype=dtype)
        b = torch.randn((K, N), device="cuda", dtype=dtype)
        fn = lambda: torch.matmul(a, b)
    elif operator == "LayerNorm":
        x = torch.randn((M, N), device="cuda", dtype=dtype)
        ln = nn.LayerNorm(N, device="cuda", dtype=dtype)
        fn = lambda: ln(x)
    elif operator == "Softmax":
        x = torch.randn((M, N), device="cuda", dtype=dtype)
        fn = lambda: torch.softmax(x, dim=-1)
    else:
        raise ValueError(f"Unsupported operator: {operator}")

    for _ in range(10):
        _ = fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        l2_flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        _ = fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))

    median_ms = float(torch.tensor(times).median().item())
    elem_bytes = 2 if dtype == torch.float16 else 4

    if operator == "GEMM":
        # TFLOPS
        throughput = (2.0 * M * N * K) / (median_ms * 1e-3) / 1e12
    else:
        # Memory bandwidth in GB/s (read + write)
        bytes_rw = 2.0 * M * N * elem_bytes
        throughput = (bytes_rw / (median_ms * 1e-3)) / 1e9

    return median_ms, throughput

def profile_model_workloads(
    model_name: str,
    model: nn.Module,
    sample_inputs: Any,
    dtype: torch.dtype = torch.float16
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Captures end-to-end model latency and extracts deduplicated GEMM, LayerNorm,
    and Softmax operator shapes with their individual baseline latencies.
    """
    model = model.to(device="cuda", dtype=dtype).eval()
    raw_ops = []
    hooks = []

    def register_hooks(mod_name: str, mod: nn.Module):
        if isinstance(mod, nn.Linear):
            def linear_hook(m, inp, out):
                x = inp[0]
                K = x.shape[-1]
                M = x.numel() // K
                N = m.out_features
                raw_ops.append(("GEMM", int(M), int(N), int(K)))
            hooks.append(mod.register_forward_hook(linear_hook))

        elif isinstance(mod, nn.Conv2d) and mod.groups == 1:
            def conv_hook(m, inp, out):
                # Implicit GEMM dimensions: M = B*H_out*W_out, N = C_out, K = C_in*Kh*Kw
                B, C_out, H_out, W_out = out.shape
                M = B * H_out * W_out
                N = C_out
                K = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
                raw_ops.append(("GEMM", int(M), int(N), int(K)))
            hooks.append(mod.register_forward_hook(conv_hook))

        elif isinstance(mod, nn.LayerNorm):
            def ln_hook(m, inp, out):
                x = inp[0]
                N = x.shape[-1]
                M = x.numel() // N
                raw_ops.append(("LayerNorm", int(M), int(N), 1))
            hooks.append(mod.register_forward_hook(ln_hook))

        elif isinstance(mod, nn.Softmax):
            def sm_hook(m, inp, out):
                x = inp[0]
                N = x.shape[-1]
                M = x.numel() // N
                raw_ops.append(("Softmax", int(M), int(N), 1))
            hooks.append(mod.register_forward_hook(sm_hook))

    for name, module in model.named_modules():
        register_hooks(name, module)

    # Run forward pass to collect operator shapes
    with torch.no_grad():
        if isinstance(sample_inputs, dict):
            _ = model(**sample_inputs)
        else:
            _ = model(sample_inputs)

    for h in hooks:
        h.remove()

    # Measure end-to-end model latency
    with torch.no_grad():
        for _ in range(10):
            _ = model(**sample_inputs) if isinstance(sample_inputs, dict) else model(sample_inputs)
        torch.cuda.synchronize()

        e2e_times = []
        for _ in range(30):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = model(**sample_inputs) if isinstance(sample_inputs, dict) else model(sample_inputs)
            e.record()
            torch.cuda.synchronize()
            e2e_times.append(s.elapsed_time(e))

    e2e_median_ms = float(torch.tensor(e2e_times).median().item())

    # Deduplicate shapes and measure per-operator baseline
    counts: Dict[Tuple[str, int, int, int], int] = {}
    for op_tuple in raw_ops:
        counts[op_tuple] = counts.get(op_tuple, 0) + 1

    dtype_str = "float16" if dtype == torch.float16 else "float32"
    results = []
    for (op, M, N, K), count in counts.items():
        base_ms, base_tput = measure_op_baseline(op, M, N, K, dtype=dtype)
        results.append({
            "model_name": model_name,
            "operator": op,
            "M": M, "N": N, "K": K,
            "dtype": dtype_str,
            "count": count,
            "baseline_ms": base_ms,
            "baseline_tput": base_tput,
            "total_time_contribution_ms": base_ms * count
        })

    results.sort(key=lambda x: x["total_time_contribution_ms"], reverse=True)
    return e2e_median_ms, results

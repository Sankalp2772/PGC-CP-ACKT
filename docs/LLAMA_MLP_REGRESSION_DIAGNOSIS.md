# `llama_mlp` E2E Regression Diagnostic Report

## 1. Observed Baseline Incident
In the initial live RTX 2050 (`sm_86`, 4 GB VRAM) run of `scripts/run_workload_pipeline.py --model llama_mlp --strategy random --budget 3 --max-ops 2`:
- `LayerNorm (512×1024×1)`: custom Triton kernel selected (`1.818×` isolated speedup).
- `GEMM (512×2816×1024)`: custom Triton kernel rejected (`0.922×`, `baseline_fallback_slower`).
- End-to-end `llama_mlp`: `7.190 ms` (baseline) → `7.461 ms` (patched, `0.96×`, `patched=2`, `fallbacks=6`).

## 2. Diagnostic Protocol (`scripts/diagnose_llama_mlp.py`)
To isolate why an `1.82×` isolated `LayerNorm` speedup produced a `0.96×` E2E slowdown, `scripts/diagnose_llama_mlp.py` compares:
- **A.** Original eager model
- **B.** No-op `nn.Module` wrapper around `LayerNorm` (isolating Python module dispatch)
- **C/D.** `TunedLayerNorm` eager (including `reshape(-1, N)` + Triton launch)
- **E.** Baseline vs. `TunedLayerNorm` under `CUDAGraphWrapper`
- **F.** `torch.profiler` CPU/CUDA event counts (outside headline timings)

## 3. Observed Blocker on Host During Re-Execution
When re-executing `scripts/diagnose_llama_mlp.py` on this Windows 11 host:
- Host state: `FreePhysMB = 2359 MB`, `FreeVirtMB = 1936 MB` (Windows pagefile commit limit).
- PyTorch `2.15.0+cu132` cuBLAS initialization (`cublasGemmEx`) failed with `RuntimeError: bad allocation` / `CUDA_ERROR_ALREADY_MAPPED (Failed to allocate physical memory)`.
- **Unresolved Attribution:** Because the live `torch.profiler` and CUDA Graph comparison could not complete under the host's `1.9 GB` virtual commit ceiling, we do **not** claim a measured root-cause attribution yet. The regression-prevention mechanism (`select_and_verify_model_replacements` + `ReversiblePatcher` in `engine/evaluation.py`) is implemented and verified to automatically roll back any replacement that slows the complete model.

## 4. Recovery Command
Once host virtual commit memory is freed:
```powershell
$env:TRITON_CACHE_DIR="D:\DL-CP\PGC-CP-ACKT\.triton"
python -m scripts.diagnose_llama_mlp
```

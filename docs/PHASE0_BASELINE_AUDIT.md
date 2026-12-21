# Phase 0 — Baseline Manifest & Execution Path Audit

- **Date:** 2026-12-22
- **Branch:** `codex/ackt-research-v3`
- **Reference Commit:** `518b2272c95c16472ffa8675fb96fd7658557197`
- **Hardware:** NVIDIA GeForce RTX 2050 (`sm_86`, 4.00 GB VRAM, 16 SMs), single-GPU
- **Software:** Windows 11, Python `3.14.0`, PyTorch `2.15.0+cu132` (CUDA `13.2`), Triton `3.9.0`, Optuna `5.1.0`, XGBoost `3.4.1`, scikit-learn `1.8.0`, pandas `2.3.3`, streamlit `1.63.0`, `transformers` MISSING

## Protected Artifact SHA-256 Hashes
| Artifact | SHA-256 |
| --- | --- |
| `results/gemm_study_rtx2050.json` | `287B4726A5D40CABBD506AA0BA6BED1D9BC663C6501121BA55494EA759685327` |
| `results/figures/gemm_study_rtx2050.png` | `202A9242A059CAE5B0A17EBF95BDCAEFCF02916DC477178C187680C969AB1AEB` |
| `pgc_autotuner.db` | `9F6E65294E0FEB965CEAFF718E5963E38EEFED76B5F2F3BA99F9281E684CEDE8` |
| `FINAL_PGC_PROJECT_REPORT.md` | `D2C0748C13ACE337F3BE72E894EDEB423B3C86171A7F8C0FCADD6EE76E0D0522` |
| `docs/GEMM_STUDY.md` | `65F149ED4A260BCF661A8A66AE6C681D5BAF6260F062B82FA2D76FAA579927C1` |

## Baseline Command Results
- `python -m compileall -q engine gpu_kernels profiler scripts dashboard schemas db`: exit 0.
- `python -m scripts.verify_env`: exit 0 (`Triton Status: OK (v3.9.0)`, `transformers: MISSING`). Note: setting `CC=cl.exe` on Windows causes `triton-windows` to pass GCC flags (`-Wno-psabi`) to `cl.exe` on fresh cache compilation; using `vcvars64.bat` without `CC=cl.exe` succeeds.
- `python -m pytest -q`: 7 passed, 1 failed (`test_cuda_live_small_operators` hit `cudaErrorUnknown` on `Softmax` after `GEMM` when running without `CUDA_LAUNCH_BLOCKING=1`; `GEMM` passed with `CUDA_LAUNCH_BLOCKING=1`).

## Capability Matrix (Pre-Phase 1)
| Operator | Extracted | Tunable | Numerically Verified | Patchable | Deployed | E2E Verified | Conditions & Constraints |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `GEMM` (`nn.Linear`) | Yes | Yes | Yes | Yes (`TunableLinear`) | Yes | Yes | 2D reshape `(-1, K)`, `weight.t().contiguous()`, in-place bias `add_`, inference-only (`register_buffer`). |
| `LayerNorm` | Yes | Yes | Yes | Yes (`TunableLayerNorm`) | Yes | Yes | 2D reshape `(-1, N)`, requires affine `weight`/`bias`, inference-only. |
| `Softmax` | Yes | Yes | Yes | **No** | No | No | No `TunedSoftmax` patcher module; 2D row-wise softmax only. |
| `FusedGEMM_GELU` | **No** | Yes | Yes | **No** | No | No | Extractor emits separate `GEMM` + `Activation_GELU`; `tanh` approx only. |
| `Attention` | Partial | Yes | Yes | **No** | No | No | Synthesized from `BertModel.config` only; `HEAD_DIM` in `{32,64,128}`, no mask support. |
| `Convolution` | Yes | Yes | Yes | **No** | No | No | `im2col`→Triton GEMM for `groups=1`; `groups>1` falls back to `F.conv2d`. |

## Identified Dead Paths, Hardcoded Assumptions & Integrity Gaps
1. **Silent strategy fallback:** `tune_workload_operator` and `run_workload_pipeline.py` fall back to random sampling when `surrogate=None` or `<15` DB rows exist, while still labeling the run `xgboost` or `neural_ranker`.
2. **Data & hardware cohort leakage:** `KnowledgeBase.fetch_all_valid` pools RTX 5060 Ti, RTX 2050, all shapes, dtypes, and protocols without filtering.
3. **Hardcoded `sm_count=36`:** `engine/predictor.py` defaults `sm_count=36` (RTX 5060 Ti) even on RTX 2050 (`16` SMs).
4. **Coarse patching key:** `apply_selective_patching` matches by `(operator_type, M, N, K)` rather than module call site/signature, and `model_patcher.py` hardcodes `"pgc_autotuner.db"`.
5. **No reversible patching:** Patched modules replace `nn.Linear`/`nn.LayerNorm` in-place with detached buffers; no `restore()` exists.

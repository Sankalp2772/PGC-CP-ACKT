# PGC-CP-ACKT: Automatic CUDA Kernel Tuning for AI Workloads

> **Workload-Aware Triton & CUDA Optimization with ML/Neural Ranking Warm-Start**  
> Parallel and GPU Computing (PGC) Course Project — KLE Technological University

**Team:**
- `01FE24BCI095` — Sankalp Patil
- `01FE24BCI102` — Abdul Khadar
- `01FE24BCI100` — Pranav Naik
- `01FE24BCI014` — Saiprasad B. J.  
**Guide:** Srushti Gani

## Reproducible GEMM study and demo

The current experiment asks how many kernel configurations must be tried to find a fast, numerically valid FP16 GEMM for a previously unseen shape. It compares grid, seeded random, and leave-one-shape-out XGBoost on the same measured candidate panel. It also remeasures the selected candidates against a matched PyTorch baseline.

```powershell
python -m scripts.verify_env
python -m scripts.run_gemm_study --output results/my_gemm_study.json
python -m streamlit run dashboard/app.py
```

Run from the repository root with CUDA-enabled PyTorch and Triton. On Windows, use an **x64 Native Tools** shell if Triton needs to build its launcher. The dashboard opens with the bundled RTX 2050 study and can measure a new workload on the local GPU. The original SQLite records are available under **Archived results**.

- [Research protocol, architecture, and demo script](docs/GEMM_STUDY.md)
- [RTX 2050 measurement artifact](results/gemm_study_rtx2050.json)
- [Results figure for slides](results/figures/gemm_study_rtx2050.png)

---

## 1. Overview & Motivation
Deep learning workloads (**BERT-base, ResNet-18, MobileNetV2, LoRA adapters**) spend most of their GPU execution time in **GEMM, Softmax, LayerNorm, and Multi-Head Attention**. Achieving peak GPU utilization requires tuning tile dimensions (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`), L2 cache swizzling (`GROUP_M`), warp counts (`num_warps`), and software pipelining stages (`num_stages`) for each tensor shape `(M, N, K)` and GPU architecture.

**PGC-CP-ACKT** is a lightweight, **PyTorch-native** automatic CUDA/Triton kernel tuning framework that:
1. Extracts `(M, N, K)` shapes and PyTorch baseline latencies using forward hooks (`M1 & M2`).
2. Generates parameterized Triton/CUDA kernels and analytically prunes shared-memory-invalid configs before JIT compilation (`M3`).
3. Transfers knowledge across shapes using **XGBoost** and a custom **PyTorch `PairwiseRankNet`** (`nn.MarginRankingLoss`) to warm-start **Optuna TPE** in **15 trials** (`M4 & M5`).
4. Verifies numerical equivalence (`torch.allclose`) and measures **64 MB L2-flushed median CUDA Event latency** (`M6`).
5. Supports selective patching (`>= 1.12x`) and `CUDAGraphWrapper` for model experiments. The Streamlit dashboard displays measured GEMM results, runs local GEMM trials, and exposes archived experiments.

---

## 2. System Architecture

![System Architecture](results/figures/system_architecture.png)

| Module | File(s) | Responsibility | Status |
| :--- | :--- | :--- | :--- |
| **M1 & M2: Workload Analyzer** | `profiler/workload_analyzer.py` | Forward hooks capture `(M, N, K)` shapes & PyTorch baseline latencies | Validated |
| **M3: Kernel & Space Generator** | `gpu_kernels/triton_gemm.py`, `triton_mem_ops.py`, `cuda_cpp_gemm.py` | 1,458 GEMM configs, 60 Softmax/LayerNorm configs + CUDA C++ tiled GEMM | Validated |
| **M3+: Fused Kernels** | `gpu_kernels/triton_gemm_epilogue.py`, `triton_flash_attn.py` | Fused `GEMM+Bias+GELU` & SRAM-tiled FlashAttention | Epilogue live-tested (`1.28x`); FA coded |
| **M4: Autotuner Engine** | `engine/search_algorithms.py`, `engine/cost_aware_tuner.py` | Grid, Random, Optuna TPE, ML-Guided, Neural-Ranked + parallel CPU compile | Core validated; cost-aware coded |
| **M5: Surrogates & DB** | `engine/predictor.py`, `engine/neural_ranker.py`, `db/knowledge_base.py` | XGBoost + `PairwiseRankNet` + SQLite (`pgc_autotuner.db`) with SM/L2 metadata | LOSO validated |
| **M6: Benchmarker** | `engine/benchmarker.py`, `engine/baselines.py` | `torch.allclose` + 64 MB L2 flush + CUDA Events + `torch.compile` helper | Core validated |
| **M7: Patcher, Multi-GPU & UI** | `engine/model_patcher.py`, `engine/multi_gpu_tuner.py`, `dashboard/app.py` | Selective `>= 1.12x` patcher, `CUDAGraphWrapper`, `MultiGPUTuner`, 3-tab UI | Patcher/UI live; Multi-GPU coded |
| **Training Benchmark** | `scripts/run_lora_finetune_bench.py` | LoRA (`r=8, alpha=16`) training throughput & peak VRAM benchmark | Live-tested on RTX 2050 |

---

## 3. Historical Experimental Results

These experiments used the original timing and search protocols. The reproducible GEMM study above reports its own matched measurements and raw samples.

### 3.1 Surrogate Ranking Evaluation (Leave-One-Shape-Out, 7 GEMM Shapes, 95% Bootstrap CI)
Reframing cross-shape prediction from regression (`GroupKFold R² = 0.392`) to **ranking** (`scripts/run_rigorous_eval.py`):

| Surrogate Model | Spearman ρ (95% CI) | Kendall τ (95% CI) | Top-1 Regret | Top-3 Regret | Wilcoxon p |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost (`PerformancePredictor`)** | `0.687` `[0.517, 0.832]` | `0.556` `[0.414, 0.691]` | **`17.5%`** | **`5.84%`** | `1.56e-02` |
| **PairwiseRankNet (`NeuralRanker`)** | **`0.719`** `[0.565, 0.838]` | **`0.573`** `[0.437, 0.704]` | `29.3%` | `6.15%` | `6.25e-02` |

### 3.2 Search Strategy Comparison on Unseen `(1024, 3072, 768)` — RTX 5060 Ti (`sm_120`)
*(PyTorch cuBLAS baseline: `0.1331 ms`, `36.31 TFLOPS`)*

| Search Strategy | Trials | Best Latency | Peak Throughput | Speedup vs. cuBLAS |
| :--- | :--- | :--- | :--- | :--- |
| Random Search | 25 | `0.1259 ms` | `38.38 TFLOPS` | `1.06x` |
| Grid Search | 25 | `0.1137 ms` | `42.49 TFLOPS` | `1.17x` |
| Bayesian (Optuna TPE) | 24 | `0.1095 ms` | `44.12 TFLOPS` | `1.22x` |
| **ML-Guided Warm-Start** | **25** *(best found in **15 trials / 2.49 s**)* | **`0.1075 ms`** | **`44.94 TFLOPS`** | **`1.24x` (40% fewer trials)** |

### 3.3 Kernel-Level & End-to-End Highlights (RTX 5060 Ti `sm_120` & RTX 2050 `sm_86`)
- **RTX 5060 Ti (`sm_120`, 385 trials / 372 valid / 9 shapes):**
  - `GEMM (1024, 3072, 768)`: `0.1075 ms` (`44.94 TFLOPS`, **`1.05x`** vs. `0.1126 ms` PyTorch)
  - `GEMM (200704, 96, 16)` (MobileNetV2 tall-skinny): **`1.03x`** (`0.1212 ms` vs. `0.1249 ms`; up to **`1.98x`** in isolated comparison)
  - **Selective Patching (`>= 1.12x`):** Avoided Python dispatch regression on BERT-base (`5.706 ms → 5.715 ms`, `1.00x`, vs. `8.247 ms` when blindly patching all 97 layers).
- **RTX 2050 (`sm_86`, live verification):**
  - **Fused `GEMM + Bias + GELU` `(1024×3072×768)`:** `2.5487 ms` (unfused PyTorch) → **`1.9876 ms`** (fused Triton) = **`1.28x` speedup**
  - **Fused `LayerNorm` `(1024×768)`:** `0.1004 ms` (`31.35 GB/s`) → **`0.0492 ms`** (`64.00 GB/s`) = **`2.04x` speedup**
  - **LoRA Fine-Tuning (6-layer FFN, `B=8, L=128, r=8`):** `63.888 ms/step` (`125.2 samples/s`, `167.1 MB` peak VRAM) vs. `63.930 ms/step` (`0 patched`, safe fallback).

---

## 4. Quick Start

### 4.1 Environment Setup
```powershell
git clone https://github.com/Sankalp2772/PGC-CP-ACKT.git
cd PGC-CP-ACKT
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```
*(On Windows, if Triton needs MSVC `cl.exe`, run from **x64 Native Tools Command Prompt for VS**.)*

### 4.2 Run Verification, Ranking Evaluation & Live Dashboard
```powershell
$env:PYTHONPATH="."
python scripts/verify_env.py
python scripts/test_phase3_kernels.py
python scripts/run_rigorous_eval.py
python scripts/run_lora_finetune_bench.py
streamlit run dashboard/app.py
```

---

## 5. Documentation & Artifacts
- **Full Technical Report:** [FINAL_PGC_PROJECT_REPORT.md](FINAL_PGC_PROJECT_REPORT.md)
- **Theory & Roadmap:** [docs/PROJECT_REPORT_AND_PLAN.md](docs/PROJECT_REPORT_AND_PLAN.md)
- **Presentation Deck:** [PGC-CP-ACKT_KLE_Presentation.pptx](PGC-CP-ACKT_KLE_Presentation.pptx)
- **Figures (300 DPI):** `results/figures/` (`graph1_kernel_latency.png`, `graph2_5_convergence_reuse.png`, `graph3_strategy_throughput.png`, `graph4_e2e_inference.png`, `system_architecture.png`)

---

## 6. Workload-Level Pipeline (Phases 1–12)

```mermaid
flowchart LR
    M["Model (BERT / ResNet-18 / MobileNetV2 / LLaMA MLP)"] --> E["Forward-Hook Extractor"]
    E --> B["Baseline Profiler"]
    B --> O["TunableOperator Registry (6 ops)"]
    O --> S["Search (Grid / Random / Bayesian / XGBoost / NeuralRanker)"]
    S --> V["Numerical Validation + CUDA Event Timing"]
    V --> C["Confirmation Pass"]
    C --> F["Safe Fallback Policy (>= 1.02x)"]
    F --> P["Selective Model Patcher"]
    P --> E2E["End-to-End Evaluation & SQLite/JSON"]
```

### What Is Implemented, Measured, and Limited
- **Implemented:** Typed Pydantic schemas (`schemas/experiment_schema.py`), forward-hook extraction for `bert`, `resnet18`, `mobilenet_v2`, and `llama_mlp` (`profiler/model_workload_extractor.py`), unified `TunableOperator` registry (`engine/operator_registry.py`) for `GEMM`, `Softmax`, `LayerNorm`, `FusedGEMM_GELU`, `Attention`, and `Convolution` (`im2col`→GEMM for `groups=1`, PyTorch/cuDNN fallback for grouped conv), 5 search strategies (`grid`, `random`, `bayesian`, `xgboost`, `neural_ranker`), safe fallback policy (`engine/fallback_policy.py`, default `1.02x`), end-to-end evaluator (`engine/evaluation.py`), 7 new SQLite tables, 10-tab Streamlit dashboard, and `pytest` suite.
- **Measured:** Bundled RTX 2050 FP16 GEMM study (`results/gemm_study_rtx2050.json`), historical RTX 5060 Ti records (`pgc_autotuner.db`), and live CLI pipeline runs (`scripts/run_workload_pipeline.py`).
- **Limitations:** Model weights default to `randomly_initialized` when local pretrained weights are absent (no internet download required). On Windows, Triton JIT requires x64 MSVC `cl.exe`. End-to-end speedup can remain near `1.00x` when cuBLAS/cuDNN already saturates a shape or Python dispatch overhead outweighs small kernel gains, in which case the fallback policy intentionally retains PyTorch.

### Commands for Workload-Level Pipeline & Verification
```powershell
python -m scripts.run_workload_pipeline --extract-only
python -m scripts.run_workload_pipeline --model bert --strategy random --budget 6
python -m scripts.run_workload_pipeline --all-models
python -m compileall engine gpu_kernels profiler scripts dashboard
pytest -q
```

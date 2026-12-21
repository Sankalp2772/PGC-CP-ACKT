# Automatic CUDA Kernel Tuning for AI Workloads (PGC-CP-ACKT)

## 1. Problem Statement
Deep learning inference relies on compute- and memory-intensive primitives (GEMM, Convolution, Attention, Softmax, LayerNorm). GPU execution efficiency depends heavily on tile sizes (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`), L2 cache swizzling (`GROUP_M`), warp count (`num_warps`), and software pipelining stages (`num_stages`). Exhaustive autotuning incurs prohibitive compilation and benchmarking overhead whenever tensor dimensions change. This project designs and implements an adaptive, workload-aware automatic CUDA/Triton kernel tuning framework with cross-workload ML surrogate prediction.

## 2. Objectives
1. **AI Workload Analysis (M1/M2):** Extract operator types, tensor shapes `(M, N, K)`, data types, and execution hotspots from ResNet-18, MobileNetV2, and BERT-base.
2. **Kernel Configuration Generation (M3):** Generate pruned search spaces for parameterized Triton kernels (GEMM, Fused Softmax, Fused LayerNorm) and a reference CUDA C++ tiled GEMM kernel.
3. **Search Strategy Comparison (M4):** Evaluate Grid, Random, Bayesian Optimization (Optuna TPE), and Hybrid ML-Guided Warm-Start search under controlled trial budgets.
4. **Cross-Workload Performance Prediction (M5):** Train a hardware-aware XGBoost surrogate predicting normalized relative efficiency across unseen tensor shapes.
5. **Correctness & Benchmarking Harness (M6):** Validate numerical equivalence (`torch.allclose`) and measure L2-flushed median GPU latency and compilation overhead separately.
6. **End-to-End Model Integration & Visualization (M7):** Patch tuned kernels back into live PyTorch models and visualize all metrics in a Streamlit dashboard.

## 3. Literature Survey & Research Gap
- **TVM (Chen et al., OSDI 2018):** End-to-end deep learning compiler with learned cost models.
- **Kernel Tuner (van Werkhoven, FGCS 2019):** Search optimization strategies for GPU kernel parameter spaces.
- **Ansor (Zheng et al., OSDI 2020):** Hierarchical search and evolutionary optimization for tensor programs.
- **Bayesian Optimization for GPU Kernels (2021):** Sample-efficient search in discrete, constrained GPU spaces.
- **FlashAttention (Dao et al., NeurIPS 2022):** IO-aware tiling minimizing HBM-SRAM data movement.
- **MetaSchedule (Shao et al., NeurIPS 2022):** Probabilistic search space construction and learned cost models.
- **KernelBench (2025):** Correctness and speedup benchmarking across 250 PyTorch workloads.
- **Research Gap:** Investigating whether hardware-aware feature engineering (wave quantization, arithmetic intensity, tile padding efficiency) combined with normalized XGBoost warm-starting reduces tuning trials on unseen AI workload shapes compared to cold-start search.

## 4. Hardware & Software Setup (Verified Phase 1)
- **GPU:** NVIDIA GeForce RTX 5060 Ti (`sm_120`, Blackwell Architecture, 15.93 GB VRAM)
- **OS / Python:** Windows 10, Python 3.11.9
- **Stack:** PyTorch `2.11.0+cu128`, Triton `3.9.0`, Optuna `5.1.0`, XGBoost `3.2.0`, Scikit-learn `1.9.1`, Streamlit `1.68.0`, Transformers `5.27.0`

## 5. Experimental Results Collected So Far (Phases 2–4)
### 5.1 End-to-End Model Baselines (FP16)
- **ResNet-18 (Batch=16, 224x224):** `3.399 ms`
- **MobileNetV2 (Batch=16, 224x224):** `5.835 ms`
- **BERT-base (Batch=8, SeqLen=128):** `5.836 ms`

### 5.2 Kernel-Level Autotuning Speedups (RTX 5060 Ti, FP16)
| Operator | Shape `(M, N, K)` | PyTorch Baseline | Tuned Triton | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| GEMM (MobileNetV2 Conv) | `(200704, 96, 16)` | `0.2396 ms` (`2.57 TF`) | `0.1212 ms` (`5.09 TF`) | **1.98x** |
| GEMM (ResNet-18 Conv) | `(50176, 64, 576)` | `0.3359 ms` (`11.01 TF`) | `0.2034 ms` (`18.19 TF`) | **1.65x** |
| GEMM (ResNet-18 Conv) | `(3136, 256, 2304)` | `0.1418 ms` (`26.10 TF`) | `0.0922 ms` (`40.13 TF`) | **1.54x** |
| Softmax (BERT Attention) | `(12288, 128, 1)` | `0.0496 ms` (`126.8 GB/s`) | `0.0399 ms` (`157.8 GB/s`) | **1.24x** |
| GEMM (BERT FFN) | `(1024, 3072, 768)` | `0.1331 ms` (`36.31 TF`) | `0.1095 ms` (`44.12 TF`) | **1.22x** |
| GEMM (BERT FFN) | `(1024, 768, 3072)` | `0.1464 ms` (`33.00 TF`) | `0.1197 ms` (`40.35 TF`) | **1.22x** |
| LayerNorm (BERT Hidden) | `(1024, 768, 1)` | `0.0236 ms` (`133.2 GB/s`) | `0.0194 ms` (`162.2 GB/s`) | **1.22x** |
| GEMM (BERT QKV) | `(1024, 768, 768)` | `0.0368 ms` (`32.82 TF`) | `0.0356 ms` (`33.95 TF`) | **1.03x** |

---

## 6. Extended Workload-Level Architecture (Phases 1–12)

```mermaid
flowchart LR
    A["Model Loading"] --> B["Hook Extraction"]
    B --> C["Baseline Profiling"]
    C --> D["TunableOperator Candidates"]
    D --> E["5 Search Strategies"]
    E --> F["Validation & Confirmation"]
    F --> G["Fallback Policy (>= 1.02x)"]
    G --> H["Selective Patching & E2E Eval"]
```

- **Kernel vs. Operator vs. E2E Speedup:** Kernel-level speedups reflect isolated tile execution; operator-level speedups include launch/epilogue effects; end-to-end speedups reflect full-model latency after selective patching and fallback retention.
- **Reproducibility:** Run `python -m scripts.run_workload_pipeline --all-models` and `pytest -q`.

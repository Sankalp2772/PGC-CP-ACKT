# Budgeted CUDA autotuning for FP16 GEMM

## Problem statement

A linear layer turns activations of shape `M × K` and weights of shape `K × N` into an output of shape `M × N`. Different launch configurations compute the same output but distribute work differently across an NVIDIA GPU. A larger output tile can improve operand reuse while increasing register and shared-memory pressure. A small tile can expose more parallel blocks while repeating loads. Tuning also costs time because each configuration has to be compiled, checked, and measured.

**Research question** — At the same budget of attempted configurations, does a surrogate trained on other shapes find a lower-latency configuration than grid or random search?

For a fixed shape, GPU, precision, and timing protocol, select the valid configuration with the smallest median GPU execution time observed during search. Compare its performance using a second timing pass. The hypothesis is that XGBoost can prioritize useful tiles at small budgets. The measurements can also show that simple search suffices or that PyTorch is already faster.

## Architecture and workflow

```mermaid
flowchart LR
    A["Shape M, N, K and GPU properties"] --> B["Generate and prune Triton tiles"]
    B --> C["Sample a shared candidate panel"]
    C --> D["Compile and validate against FP64 GEMM"]
    D --> E["Search and confirmation CUDA event samples"]
    F["Matched PyTorch FP16 baseline"] --> E
    E --> G["Grid, random, XGBoost replay"]
    G --> H["Raw JSON, regret, speedup, dashboard"]
```

| Component | Implementation | Responsibility |
| --- | --- | --- |
| Workload input | [workload_analyzer.py](../profiler/workload_analyzer.py), [gemm_experiment.py](../engine/gemm_experiment.py) | The existing profiler can extract layer shapes. This controlled study uses six fixed shapes and synthetic seeded inputs so it can run without model downloads. |
| Kernel template | [triton_gemm.py](../gpu_kernels/triton_gemm.py) | Assigns each Triton program an output tile. It accumulates along K using `tl.dot` in FP32 and writes FP16. K loads and output stores handle partial tiles. |
| Candidate panel | [run_gemm_study.py](../scripts/run_gemm_study.py) | Samples from the existing pruned configuration space and includes a fixed 64 × 64 × 32 tile. |
| Measurement | [gemm_experiment.py](../engine/gemm_experiment.py) | Warms, validates, captures, and times each candidate and PyTorch on identical inputs. |
| Search and evaluation | [run_gemm_study.py](../scripts/run_gemm_study.py), [predictor.py](../engine/predictor.py) | Evaluates budgeted proposals against recorded search measurements. The holdout's timing labels are excluded from XGBoost training. |
| Output | [Streamlit dashboard](../dashboard/app.py), [raw RTX 2050 artifact](../results/gemm_study_rtx2050.json) | Shows per-shape winners, confirmed latency, policy performance, and downloadable samples. The live tab runs grid or random proposals on the host GPU. |

`BLOCK_M` and `BLOCK_N` determine the output tile. `BLOCK_K` determines the reduction chunk. `GROUP_M` groups neighboring M tiles to influence L2 reuse. `num_warps` controls the number of warps in a Triton program, and `num_stages` controls software pipelining. The estimated FP16 operand storage is `2 × BLOCK_K × (BLOCK_M + BLOCK_N) × num_stages` bytes. This is a prefilter, since the compiler determines actual resource use.

## Evaluation protocol

1. Use one common panel of 32 configurations on six shapes, including an unaligned `127 × 259 × 65` case that exercises partial tiles along all three dimensions. Randomize collection order per shape.
2. Validate each candidate against FP64 accumulation rounded to FP32 with elementwise tolerance `0.05 + 0.02 × abs(reference)`. Invalid trials keep their attempted budget slot. Embed their error in the raw artifact.
3. Preallocate tensors and capture 32 identical GEMM calls per CUDA Graph. Record 15 event-timed replays per candidate per pass, divide by 32, and use their median. Reuse the input addresses and allow warm caches. The PyTorch baseline uses the same graph protocol and `torch.mm(..., out=...)`.
4. Evaluate budgets of 1, 4, 8, and 16 attempts. Grid samples evenly from lexicographically ordered configurations. Random uses five fixed proposal seeds without replacement. XGBoost fits five shapes and scores the sixth with features for dimensions, tile geometry, SM waves, padding, and estimated shared memory. Repeat with each shape held out.
5. Select each policy's winner using the first pass alone. Use a newly shuffled confirmation pass to report it. **Speedup** is confirmed PyTorch latency divided by confirmed Triton latency. **Regret** is `100 × (confirmed winner latency / fastest confirmed panel latency − 1)`. Average random seeds within each shape and bootstrap shapes for descriptive 95% intervals. Report failed selections separately.

This is an offline comparison of proposal orderings over actual GPU measurements. It estimates trial efficiency on the sampled panel. The script records collection time, and the live demo measures search wall time for an individual run. Graph timing omits allocation, JIT, and Python dispatch from the reported GEMM latency. The reference is limited to six shapes on one GPU, warm inputs, and a finite panel. Results give no estimate of full-model inference speedup, cold-cache latency, or transfer to other GPUs.

## Measured results

The RTX 2050 run validated all 192 shape–configuration pairs. Collection and analysis took 496 seconds, including compilation and graph preparation. The table compares the search-pass winner for each 32-config panel using its confirmation latency.

| Workload | PyTorch (µs) | Fixed Triton (µs) | Search winner (µs) | Speedup vs. PyTorch |
| --- | ---: | ---: | ---: | ---: |
| BERT FFN expansion | 2,128.90 | 1,992.77 | 1,837.89 | 1.16× |
| BERT projection | 445.11 | 252.51 | 252.13 | 1.77× |
| BERT FFN contraction | 1,663.58 | 1,027.26 | 925.02 | 1.80× |
| MobileNet-style tall skinny | 611.23 | 572.90 | 465.34 | 1.31× |
| Convolution-style GEMM | 140.83 | 130.91 | 130.91 | 1.08× |
| Unaligned correctness case | 23.90 | 18.18 | 16.67 | 1.43× |

Search delivered its largest gain over the fixed Triton tile on the tall-skinny case, at 1.23×. On the convolution-style case the fixed tile already won. That distinction separates the benefit of tuning from the larger difference between some Triton configurations and PyTorch.

| Attempted trials | Grid mean regret | Random mean regret | XGBoost mean regret |
| ---: | ---: | ---: | ---: |
| 1 | 269.52% | 50.20% | **29.18%** |
| 4 | 23.95% | **17.31%** | 25.24% |
| 8 | 7.37% | 77.97% | **4.97%** |
| 16 | **2.26%** | 38.15% | 2.40% |

The grid and XGBoost 95% bootstrap intervals at 16 trials overlap. In the random replay, the unaligned case's trial 18 rose from 27.55 µs during search to 185.73 µs during confirmation. Two targeted repeats measured 28.99 and 28.77 µs in confirmation. A post-hoc sensitivity check substituting their mean for the original measurement changes random regret to 14.65% at eight trials and 6.49% at 16. The table and figure retain the original run, including the discrepancy. [Targeted repeat samples](../results/gemm_study_rtx2050_recheck.json)

![Measured search regret and GEMM speedup on RTX 2050](../results/figures/gemm_study_rtx2050.png)

## Reproduce and present

Use a Python environment with CUDA-enabled PyTorch, Triton, NumPy, and XGBoost. Install Streamlit, Pandas, and Matplotlib to open the dashboard. On Windows the successful run used the 64-bit MSVC toolchain with Triton for Windows. If a 32-bit GCC is on PATH, open the x64 Visual Studio developer shell and set `CC=cl.exe`.

```powershell
python -m scripts.verify_env
python -m scripts.run_gemm_study --output results/my_gemm_study.json
python -m scripts.plot_gemm_study results/my_gemm_study.json results/figures/my_gemm_study.png
python -m streamlit run dashboard/app.py
```

## Relation to workload-level pipeline

This controlled FP16 GEMM study is preserved as the reproducible kernel-level baseline. The full workload-level pipeline (`scripts/run_workload_pipeline.py`) extends this protocol to model extraction (`bert`, `resnet18`, `mobilenet_v2`, `llama_mlp`), six operators (`GEMM`, `Softmax`, `LayerNorm`, `FusedGEMM_GELU`, `Attention`, `Convolution`), the `1.02×` baseline fallback policy, and end-to-end model evaluation.

For a shorter collection run, use `--candidates 16 --samples 5` and a fresh output filename.
Set `$env:ACKT_STUDY_PATH = "results/my_gemm_study.json"` before starting Streamlit to show your new run in the study tab.

**Demo walkthrough**

1. Open **Measured study**. Explain the axes on the regret chart. Move from a budget of 1 to 16 and compare the three proposal orders at the same budget.
2. Inspect **BERT FFN expansion** and **MobileNet-style tall skinny**. Show the winning tile and the two separately confirmed latencies. A speedup below 1× means PyTorch was faster for that shape.
3. Open **Run on this GPU**. Select **Unaligned correctness case**, **Grid**, and eight attempts. Show the running best search latency, the FP64 check, and the independent winner remeasurement. Download the JSON to show the CUDA event samples and hardware metadata.
4. Open **Architecture** to connect the GEMM loop, tuner, validator, and report. Use **Archived results** if discussing the earlier end-to-end experiments and their separate timing protocol.

## References

- NVIDIA describes CUDA event timing and the importance of matching benchmark conditions. [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- OpenTuner treats performance tuning as a search over implementation choices. [Ansel et al., PACT 2014](https://commit.csail.mit.edu/papers/2014/ansel-pact14-opentuner.pdf)
- Ansor uses a learned cost model in a tensor program search space. This experiment studies the smaller problem of ordering a fixed panel of parameterized kernels. [Zheng et al., OSDI 2020](https://www.usenix.org/conference/osdi20/presentation/zheng)

# Automatic CUDA Kernel Tuning: presentation and viva guide

Prepared from the previous review deck and repository `PGC-CP-ACKT`, branch `codex/ackt-research-v3`, commit `faf0b8d`. This guide distinguishes saved GPU measurements from implemented features. It does not report a new benchmark run.

## How to use the deck

Slides 1–20 are the main presentation. Slides 21–32 are technical backup: jump to the relevant slide when asked. Do not deliver all 32 slides in a short review. Every slide has speaker notes with explanations and evidence locations.

For approximately 15 minutes, use these time budgets:

| Slides | Topic | Time |
|---|---|---:|
| 1–2 | Opening and problem | 1 minute |
| 3–6 | Basic concepts and contribution | 3 minutes |
| 7–11 | Worked example and method | 4 minutes |
| 12–13 | Search and measurement | 1.5 minutes |
| 14–16 | Results and interpretation | 2 minutes |
| 17 | Small demonstration or saved-record walkthrough | 2 minutes |
| 18–20 | Limits, next experiments and conclusion | 1.5 minutes |

For a 10-minute slot, omit slides 5, 11, 12 and 16 from the spoken sequence, keep them available for questions, and use a saved-record walkthrough instead of waiting for compilation. For a live run, start the short tuning job early and return to it after explaining the methodology.

## Opening: learn the meaning before memorizing the words

“Our project automatically tests GPU kernel settings for the numerical operations used by AI models. Different settings can produce the same answer but take different amounts of time. We check correctness, measure the candidates and confirm the best observed configuration. We keep the existing library implementation when our candidate does not help. Finally, we check whether these local changes help the complete model.”

Then state the problem:

“Different AI operations and GPU devices can need different kernel settings. Testing these settings manually takes time. We build a tool that searches the settings, checks the answer, measures speed and tests the effect on the complete model.”

If interrupted with “What is the problem in one sentence?”, answer:

“We want to automate the testing needed to decide which GPU kernel settings are useful for a particular AI workload.”

Do not open with a long list of XGBoost, Roofline, CUDA Graphs, neural rankers and database tables. Introduce each term when it answers a question.

## What every word in the title means

**Automatic:** after the user specifies a workload and budget, the program chooses candidates, runs checks, records measurements and makes a selection. Humans still design the kernel families, search space, correctness policy and experiment.

**CUDA:** NVIDIA's GPU computing platform. CUDA C++ is one way to write kernels. The project primarily uses Triton to generate kernels that run on NVIDIA GPUs; that still uses the CUDA execution environment.

**Kernel:** a program launched on the GPU. A framework operator can launch one or more kernels. One kernel can sometimes fuse several operations.

**Tuning:** selecting execution settings. We change how the calculation is organized, not the trained model's intended function.

**AI workload:** the numerical tensor computation performed by a model for specific inputs, shapes, data types and execution conditions. Text and images are application inputs; they become tensors before GPU calculation.

## The explanation that connects the whole project

Start with text. The application tokenizes it, converts tokens into IDs and produces embedding tensors. A model transforms these tensors using matrix products, normalization, attention and activations. These operations dispatch GPU kernels. Our system observes useful operation shapes, tries kernel configurations, checks their numerical results and measures their execution time. The output is a configuration or a baseline fallback, with evidence explaining the decision.

The project is not changing the sentence, choosing model weights or training the neural network. It is choosing execution settings for its calculations.

## PyTorch, cuBLAS, CUDA and Triton

| Name | Explain it this way |
|---|---|
| PyTorch | The framework in which we express models and tensor operations. |
| cuBLAS | NVIDIA's optimized linear algebra library, used for many GPU matrix calculations. |
| cuDNN | NVIDIA's library for many deep-learning operations, including convolution paths. |
| CUDA | NVIDIA's GPU programming and execution platform. |
| Triton | A language and compiler that let us express GPU calculations using tensor tiles. |

They are not four competing products at the same level. PyTorch can dispatch to vendor libraries and other kernels. A custom Triton kernel is another possible implementation of an operation. State “PyTorch baseline” unless you have verified the exact backend. Do not describe every Softmax, LayerNorm or attention baseline as cuBLAS.

Official references: [cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/index.html), [Triton GEMM tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html), [CUDA programming model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html).

## One numerical example to explain without looking at the screen

For `C = A × B`:

- `A` has shape `1024 × 768`.
- `B` has shape `768 × 3072`.
- `C` has shape `1024 × 3072`.
- `M = 1024`, `N = 3072`, `K = 768`.

Each output element is a dot product across 768 values. A tiled implementation computes a group of output elements together. For a candidate with `BM=128`, `BN=64`, `BK=32`, eight warps and two stages:

1. One program handles a `128 × 64` output tile.
2. The output has `ceil(1024/128) × ceil(3072/64) = 384` tiles.
3. Eight warps give `8 × 32 = 256` CUDA threads per block in this GEMM mapping.
4. The reduction has `768/32 = 24` steps.
5. The accumulator adds each partial product and then writes the result.

The 98,304 logical threads launched are not all resident simultaneously. Hardware schedules blocks onto SMs in waves. An SM is a GPU execution unit that runs resident warps. Its registers, shared memory and architectural limits constrain how much work can be resident.

Triton/compiler mapping distributes output work across threads. Do not claim one thread always computes one output element. Tile dimensions are not a thread count.

## Why the configuration affects performance

Larger output tiles can reuse data across more output elements. They can also require more registers and shared memory. That can reduce the number of resident blocks or leave too few blocks to occupy the GPU. Smaller tiles can offer more parallel blocks but repeat more data loads. More pipeline stages can overlap loading and computation, while consuming more storage. Tile traversal order can affect cache reuse.

These are mechanisms and trade-offs. To say which one caused a particular measured gain, use compiler resource information and a profiler. Timing alone proves that one measured case was faster; it does not isolate why.

## Explain the two algorithms separately

**Numerical algorithm:** tiled matrix multiplication. For each output tile, initialize an accumulator, load chunks from A and B, multiply and accumulate across K, then store valid results. Mask edges when shapes do not divide evenly.

**Tuning algorithm:** build the legal candidate set, choose candidates using a search strategy, compile and validate them, measure valid candidates, select the search winner, remeasure it independently, then apply the fallback policy. Model integration is a further validation stage.

Grid or random search chooses configurations directly. Bayesian search uses previous trial outcomes to guide further choices. A surrogate is a predictive model that estimates candidate performance; XGBoost and a neural ranker are two possible implementations. A ranker orders candidates rather than executing the GPU calculation itself. Missing training data can trigger an explicitly labeled random-search fallback.

Native Triton already offers autotuning. Our claim is not that we invented configuration search. See [Triton autotune](https://triton-lang.org/main/python-api/generated/triton.autotune.html).

## Calculation sheet

### Technical words you should be able to explain

| Word | Plain explanation |
|---|---|
| GEMM | General matrix multiplication. Here the basic example is C = A × B. |
| Softmax | Converts scores into positive normalized weights that sum to one along an axis. |
| LayerNorm | Normalizes values within a specified feature group, usually followed by learned scaling and shifting. |
| GELU | An activation function that transforms values after a linear operation. Its approximation mode is part of correctness. |
| Attention | Computes weights from query/key relationships and uses them to combine value vectors. |
| Convolution | Applies filters across spatial locations to build output features. |
| im2col | Reorganizes image patches so convolution can be expressed as a matrix multiplication; this has its own time and memory cost. |
| dtype | The numerical representation, such as FP16 or FP32. It affects storage, precision and supported instructions. |
| Register | Very fast storage used by a GPU thread; excessive demand can limit resident work or cause spills. |
| Shared memory | Fast storage shared by threads within a block, subject to a per-SM resource limit. |
| L2 cache | A GPU cache that can retain data reused by different blocks. |
| Occupancy | Resident active warps as a fraction of the hardware's maximum resident warps. It is not the same as useful arithmetic throughput. |
| Tensor Core | Specialized GPU hardware for supported matrix operations; using Triton alone does not prove a particular instruction path. |
| Fusion | Computing multiple operations in a combined kernel to potentially reduce launches and intermediate data traffic. |
| CUDA Graph | A recorded execution graph that can be replayed with reduced CPU launch overhead; it changes the timing regime. |
| Warm measurement | Timing after initialization/compilation and warmup under a declared protocol. |
| Cold measurement | Timing with specified first-use or cache conditions; define exactly what is cold. |
| Pruning | Removing candidates that violate constraints or a documented search rule before expensive evaluation. |
| Ablation | Removing one component at a time to measure how much it contributes. |
| Fallback | Using the original implementation when a custom path is unsupported, invalid or not beneficial. |

These are definitions, not proof that every mechanism improves a measured case.

| Quantity | Definition | Example |
|---|---|---|
| Latency | Time taken for one measured execution | 1.838 ms |
| Speedup | Baseline time / candidate time | 2.129 / 1.838 ≈ 1.16× |
| FLOP | One floating-point operation | Multiply and add conventionally count as two |
| GEMM work | Approximately `2MNK` FLOPs | 4,831,838,208 FLOPs |
| GFLOP | One billion FLOPs of work | 4.832 GFLOP |
| GFLOP/s | Billions of FLOPs per second | 4.831838208 / 0.001837888 ≈ 2,629 |
| Ideal FP16 traffic | `2(MK + KN + MN)` bytes | 12,582,912 bytes |
| Arithmetic intensity | FLOPs / bytes at a stated memory level | 384 FLOP/byte under the ideal traffic model |
| Regret | `100 × (selected latency / reference-best latency − 1)` | 5% means 5% slower than the reference best |

The ideal traffic estimate assumes reading A and B once and writing C once, with two-byte FP16 storage. It excludes temporary tensors and repeated transfers. Actual traffic requires measurement or a more detailed model. High arithmetic intensity does not, by itself, prove that a kernel is compute-bound.

`1.10×` means 9.1% less latency. `1.47×` means 32.0% less latency. `0.67×` means 49.3% more latency. Use `1 − 1/speedup` for latency reduction. A speedup below one is a slowdown.

**Amdahl example:** if a kernel is 10% of baseline time and becomes twice as fast, the ideal model speedup is `1/(0.90 + 0.10/2) = 1.053×`, before new overhead. Never add individual kernel speedups together.

**Break-even example:** 20 seconds of tuning and 0.1 ms saved per use require 200,000 uses to recover the tuning time. These are teaching values, not project measurements. Use deployed model savings for a model-level claim.

## How to present the results

Start each result with its scope: hardware, operation, dtype and timing conditions. Then give the baseline and candidate times. Finally explain the decision.

“In the saved RTX 2050 FP16 GEMM study, BERT contraction took about 1.664 ms with the PyTorch baseline and 0.925 ms with the selected kernel. That is approximately 1.80× speedup for this isolated operation under the study's warm CUDA Graph timing protocol.”

Then give the limitation:

“This does not mean BERT as a whole became 1.80 times faster. In a separate saved LLaMA-style MLP experiment, LayerNorm improved by 1.82 times, but total latency changed from 7.190 to 7.461 ms. The complete model was about 3.8% slower. This is why we added model-level verification and rollback.”

The new rollback implementation has CPU verification; the fresh live diagnosis remained blocked by host commit-memory limits. Do not claim a measured GPU fix from the existence of code. The cause of the regression has not been established.

Evidence is in `results/gemm_study_rtx2050.json`, `results/end_to_end/llama_mlp_e2e.json`, `docs/RESEARCH_PROGRESS.md` and `docs/LLAMA_MLP_REGRESSION_DIAGNOSIS.md` in the project repository. Historical RTX 5060 Ti results use a separate hardware cohort and protocol; do not combine them with RTX 2050 results into one average.

## Two-minute dashboard walkthrough

Before the review, verify the actual environment and rehearse one small complete run. A simulation or dry-run is not a CUDA benchmark. The known Windows setup needs its configured x64 compiler environment and sufficient host memory as well as GPU memory.

1. Open **Measured GEMM study**. Say: “This is a saved measured study on RTX 2050, not a fresh run.” Select the example shape and identify its baseline.
2. Open **Run on this GPU** if a rehearsal has succeeded. Confirm the actual device, choose a small budget and explain that the search is limited to those trials. Do not promise a specific winning configuration.
3. Point out the validation result. Say: “A fast but incorrect candidate cannot win.”
4. Explain the configuration fields using the tile example. Do not read unexplained parameter names aloud.
5. Read baseline latency and candidate latency with units. Calculate the speedup in one sentence.
6. Show the selection or fallback reason. A losing candidate is evidence that fallback is necessary, not a reason to hide the run.
7. Open **End-to-end model comparison** for the saved model result and explain why local and full-model measurements differ.

If the live environment fails: “The live run could not complete on this host. I will show the saved measured artifact and its protocol.” Continue calmly. Do not spend the entire review troubleshooting.

## Likely viva questions and direct answers

**1. What did you actually build?**

“A workload-driven pipeline that generates or ranks kernel configurations, validates their outputs, benchmarks them, confirms a selected candidate and records whether to use it or the baseline. It also supports model-level evaluation and reversible patching.”

**2. Why use this when cuBLAS exists?**

“cuBLAS is a strong optimized baseline. Some specific shapes or fused operations may benefit from a specialized kernel. Our tool measures that opportunity rather than assuming a gain, and keeps the baseline when specialization does not help.”

**3. Is this a project or just an experiment?**

“The software pipeline is the project artifact. Controlled experiments establish whether its search and selection decisions are useful. We need both implementation and evidence.”

**4. What is novel?**

“The current contribution is our integrated, auditable workload-tuning system and its evaluation. Autotuning and the search methods already exist. A stronger research claim needs evidence that our workload selection, budgets and model-aware decisions improve outcomes relative to existing methods.”

**5. Have you beaten PyTorch?**

“We measured improvements for selected isolated shapes under a stated protocol. We have not established that our pipeline universally outperforms PyTorch or compiled models.”

**6. Why did the MLP get slower?**

“An isolated kernel does not include every integration effect. Dispatch, launch behavior and surrounding execution are possible contributors, but the root cause is unresolved because the fresh live diagnosis could not complete. We added a model gate and still need successful live validation.”

**7. Is the best configuration globally optimal?**

“No. It is the best confirmed valid candidate among those tested under our search budget and measurement conditions.”

**8. Are 32, 64 and 128 AI workload sizes?**

“They can be tile parameters. The workload has its own dimensions, such as M=1024, N=3072 and K=768. Tiling partitions that work for execution.”

**9. Where is parallel computing?**

“Output tiles run as independent blocks, threads cooperate within each block, warps execute instructions, and the GPU schedules resident blocks across SMs. We tune the organization and resource demands of this parallel work.”

**10. Does a larger tile always help?**

“No. Better reuse can be offset by higher register or shared-memory use, lower occupancy, edge waste or insufficient parallel blocks.”

**11. What is correctness?**

“Numerical agreement with the reference within specified absolute and relative tolerances on tested inputs. That is separate from task accuracy and backward-gradient correctness.”

**12. Why not time with a normal CPU timer?**

“CUDA execution is asynchronous. An unsynchronized CPU timer may measure launch overhead rather than completion. We need GPU events or a correctly synchronized timing protocol.”

**13. What do p50, p90 and p99 mean?**

“They are latency percentiles: the median and upper-tail points of the measured sample distribution. They are not confidence intervals. Tail estimates need enough representative samples.”

**14. What is a confidence interval?**

“An interval produced by a statistical procedure to describe uncertainty in an estimate. We must define the estimator and sampling unit. Repeated launches inside one run may be correlated, so independent run blocks are important.”

**15. How would multiple GPUs help?**

“They can run independent tuning jobs concurrently. That reduces search wall time if overhead and imbalance are controlled. It does not automatically make one inference faster or split a model across devices. Our real multi-GPU scaling is not yet verified.”

**16. Is BERT actually pretrained here?**

“Check the record's provenance. The current environment can use a synthetic fallback when transformers is unavailable. We label it and do not treat it as pretrained-model accuracy evidence.”

**17. Why compare with torch.compile?**

“It can optimize model execution and fuse operations, changing the baseline and the opportunity for custom kernels. A strong evaluation should include it.” See the [PyTorch tutorial](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html).

**18. What if tuning costs more than it saves?**

“Then it is not worthwhile for that reuse horizon. We should report total tuning cost and the number of repeated uses needed to recover it, and retain the baseline when expected benefit is insufficient.”

**19. Why not use a neural ranker for every case?**

“It needs relevant training data and has training and inference overhead. Its rankings must generalize to unseen shapes and be validated by actual trials. A simpler strategy may be better at small scale.”

**20. What is the final conclusion?**

“Automatic configuration search is implemented and selected kernel gains are demonstrated. Model-level benefit is a separate requirement that remains incompletely validated. The system's useful output is a justified deployment or fallback decision, not a guaranteed speedup.”

## Rehearsal routine

First, explain the input-to-kernel path without slides. Next, draw the M×K, K×N and M×N matrices, then calculate the 384 blocks and 24 K steps. After that, explain the six-stage tuning loop and one result in under a minute. Finally, have a teammate interrupt with the questions above.

Use a three-part answer: direct answer, one technical explanation, one piece of evidence. If a cause has not been measured, say so and describe the experiment needed to determine it. Do not fill uncertainty with additional jargon.

All team members should understand slides 2, 4, 6, 10, 14 and 15. Divide speaking roles by familiarity, but keep these six shared. A presenter should hand over with a complete sentence such as: “We have explained what the tuner changes; the next section shows how we test those changes.”

## Claims to avoid

| Avoid | Use instead |
|---|---|
| “We replaced CUDA.” | “We implemented Triton kernels running on the NVIDIA GPU stack.” |
| “cuBLAS is unoptimized.” | “cuBLAS is a strong baseline; some specific cases offer specialization opportunities.” |
| “1.80× faster AI model.” | “Up to 1.80× on selected isolated GEMM shapes in the saved study.” |
| “Every feature is GPU-verified.” | “Verification levels differ; CPU tests and dry-runs are labeled separately.” |
| “98,304 threads run simultaneously.” | “98,304 logical threads are launched across blocks.” |
| “384 FLOP/byte proves compute-bound.” | “384 is an ideal-traffic estimate; bottleneck attribution needs hardware context and measurement.” |
| “0.67× means 33% more latency.” | “0.67× means about 49.3% more latency.” |
| “Allclose proves AI accuracy.” | “Allclose checks numerical agreement on tested inputs.” |
| “Two GPU records prove multi-GPU scaling.” | “They are separate device studies; concurrent scaling requires its own measurement.” |
| “Rollback guarantees no regression forever.” | “Rollback uses measured gates under tested conditions; the live path still needs validation.” |



# Experiment Protocol (PGC-CP-ACKT v3)

## 1. Hypotheses & Primary Outcomes
- **H1 (Sample Efficiency):** Hardware-aware learned ranking + adaptive TPE (`hybrid`) achieves lower conditional regret than `grid` and `random` at equal trial/wall-time budgets.
- **H2 (Regression Control):** A two-stage gate (`1.02×` confirmed operator speedup + model-level paired confirmation) prevents net E2E regressions by retaining PyTorch/cuBLAS when custom kernels or dispatch overhead are slower.
- **Primary Outcomes:** Total lifetime cost `J = C_one_time + R * L_deployed_model`, confirmed speedup (`L_baseline / L_candidate`), and fallback rate.

## 2. Profiles & Compute Limits
| Profile | Shapes | Seeds | Trial Budget | Purpose |
| --- | --- | --- | --- | --- |
| `smoke` | 2 representative shapes | 1 | 3 | Fast CI / sanity check |
| `pilot` | 6 shapes (GEMM/Softmax/LayerNorm) | 3 | 6 | Bounded RTX 2050 4 GB pilot |
| `full` | 32 diverse shapes | 5 | 16 | Full cross-shape & ablation study |

## 3. Split Rules, Exclusion Criteria & Statistics
- **Leave-One-Shape-Out (LOSO):** Held-out shape and current run are strictly excluded from surrogate training; device cohort and dtype are matched.
- **Exclusion Criteria:** Simulation runs (`simulation=True`) are excluded from measured statistics.
- **Aggregation:** Use **geometric mean** for multiplicative per-case speedups (with sample count) and **weighted aggregate latency ratio** for workload mixes.
- **Speedup vs Latency Semantics:** `speedup = L_baseline / L_candidate`. A `0.67×` speedup means `~49.3%` higher latency (not `33%` higher latency).
- **Experiments Covered:** E1 (tile geometry), E2 (warps/stages), E3 (pruning recall), E4 (equal-trial/time search), E5 (LOSO ranking), E6 (fusion), E7 (isolated vs E2E), E8 (lifetime cost `J` & break-even), E9 (cache hit/invalidation), E10 (multi-GPU scaling), E11 (cross-GPU transfer), E12 (ablations).

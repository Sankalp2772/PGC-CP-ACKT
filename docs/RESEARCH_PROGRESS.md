# PGC-CP-ACKT Research Progress Ledger

| Phase | Status | Summary | Verification |
| --- | --- | --- | --- |
| Phase 0 — Freeze baseline & audit | **DONE** | Branched `codex/ackt-research-v3` from `518b227`, hashed protected artifacts, audited execution paths, built capability matrix in `docs/PHASE0_BASELINE_AUDIT.md`. | `compileall` OK; `verify_env` OK (`RTX 2050 sm_86`, `transformers` missing); `pytest` 7 pass / 1 fail (`test_cuda_live_small_operators` `cudaErrorUnknown` without blocking). |
| Phase 1 — Repair integrity & diagnose regression | **IN_PROGRESS** | Fixing strategy identity/leakage, comparable measurement, `llama_mlp` regression diagnosis, reversible patching, and model-level gate. | Pending |
| Phase 2 — Deep CUDA & hardware optimization | PENDING | Shared hardware profiler, occupancy/residency, Roofline, CUDA C++ GEMM variants, kernel family tuning. | Pending |
| Phase 3 — Core research algorithm & economics | PENDING | Lifetime cost objective `J`, break-even `R`, budget/wall-time control, Amdahl prediction. | Pending |
| Phase 4 — Persistent reuse, real models & API | PENDING | Versioned cache, `optimize()`/`report()`/`restore()`/`export_plan()`, real model patterns. | Pending |
| Phase 5 — Multi-GPU tuning & transfer | PENDING | Process-per-GPU coordinator, heterogeneous vs homogeneous cohort handling. | Pending |
| Phase 6 — Research evaluation & ablations | PENDING | `docs/EXPERIMENT_PROTOCOL.md`, `scripts/run_research_study.py`, `scripts/analyze_research.py`, E1–E12. | Pending |
| Phase 7 — Dashboard, documentation & handoff | PENDING | 6 coherent views, lock/VRAM guards, citations, final report & viva guide. | Pending |

## Next Action
Execute **Phase 1**:
1. Fix `requested_strategy` / `executed_strategy` / `fallback_reason` / `training_row_count` / `device_cohort` / `split_id` and cohort/shape leakage filtering in `db/knowledge_base.py`, `engine/predictor.py`, `engine/neural_ranker.py`, and `engine/tuning_pipeline.py`.
2. Implement reversible inference-only patching (`restore()`), module-site-keyed decisions, model-level gate, and seeded numerical edge-case checks.
3. Reproduce and diagnose the `llama_mlp` regression (`7.190 ms -> 7.461 ms`) with `torch.profiler` and matched eager vs CUDA Graph benchmarks.

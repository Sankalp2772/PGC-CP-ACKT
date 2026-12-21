# PGC-CP-ACKT Research Progress Ledger

| Phase | Status | Summary | Verification |
| --- | --- | --- | --- |
| Phase 0 — Freeze baseline & audit | **DONE** | Branched `codex/ackt-research-v3` from `518b227`, hashed protected artifacts, audited execution paths, built capability matrix in `docs/PHASE0_BASELINE_AUDIT.md`. | `compileall` OK; `verify_env` OK (`RTX 2050 sm_86`, `transformers` missing); `pytest` 7 pass / 1 fail (`test_cuda_live_small_operators` `cudaErrorUnknown` without blocking). |
| Phase 1 — Repair integrity & diagnose regression | **DONE (CPU verified; live diag blocked by host commit memory)** | Fixed `requested_strategy`/`executed_strategy`/`strategy_fallback_reason` & cohort/shape leakage in `db/knowledge_base.py`, `engine/predictor.py`, `engine/tuning_pipeline.py`; added runtime SM detection; added `ReversiblePatcher` + model regression gate in `engine/model_patcher.py` & `engine/evaluation.py`; added `scripts/diagnose_llama_mlp.py` and `tests/test_phase1_integrity.py`. | `pytest -q tests/test_phase1_integrity.py` **3 passed**. Live `scripts/diagnose_llama_mlp.py` blocked by host Windows commit limit (`FreeVirtMB=1936 MB`, `CUDA_ERROR_ALREADY_MAPPED` / `Failed to allocate physical memory`). Recovery: free host RAM/pagefile and run `python -m scripts.diagnose_llama_mlp`. |
| Phase 2 — Deep CUDA & hardware optimization | **DONE** | Added `engine/hardware_profiler.py` (runtime GPU detection, GEMM geometry/waves/SMEM estimator, illegal vs heuristic pruning audit, Roofline metrics, Nsight CSV import), `gpu_kernels/cuda_gemm_variants.py` (5 CUDA GEMM variants + safe fallback), and `tests/test_phase2_hardware.py` (incl. `1024x3072x768` hand-check gate). | `pytest -q tests/test_phase2_hardware.py` **3 passed**. |
| Phase 3 — Core research algorithm & economics | **IN_PROGRESS** | Implementing lifetime cost objective `J`, break-even `R`, budget/wall-time control, Amdahl prediction, and hybrid adaptive policy. | Pending |
| Phase 4 — Persistent reuse, real models & API | PENDING | Versioned cache, `optimize()`/`report()`/`restore()`/`export_plan()`, real model patterns. | Pending |
| Phase 5 — Multi-GPU tuning & transfer | PENDING | Process-per-GPU coordinator, heterogeneous vs homogeneous cohort handling. | Pending |
| Phase 6 — Research evaluation & ablations | PENDING | `docs/EXPERIMENT_PROTOCOL.md`, `scripts/run_research_study.py`, `scripts/analyze_research.py`, E1–E12. | Pending |
| Phase 7 — Dashboard, documentation & handoff | PENDING | 6 coherent views, lock/VRAM guards, citations, final report & viva guide. | Pending |

## Next Action
Execute **Phase 1**:
1. Fix `requested_strategy` / `executed_strategy` / `fallback_reason` / `training_row_count` / `device_cohort` / `split_id` and cohort/shape leakage filtering in `db/knowledge_base.py`, `engine/predictor.py`, `engine/neural_ranker.py`, and `engine/tuning_pipeline.py`.
2. Implement reversible inference-only patching (`restore()`), module-site-keyed decisions, model-level gate, and seeded numerical edge-case checks.
3. Reproduce and diagnose the `llama_mlp` regression (`7.190 ms -> 7.461 ms`) with `torch.profiler` and matched eager vs CUDA Graph benchmarks.

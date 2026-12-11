import os
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

import numpy as np
from sklearn.model_selection import cross_val_score
from db.knowledge_base import KnowledgeBase
from gpu_kernels.triton_gemm import generate_gemm_search_space
from gpu_kernels.triton_mem_ops import generate_mem_op_search_space
from engine.benchmarker import KernelBenchmarker
from engine.search_algorithms import AutotuningEngine
from engine.predictor import PerformancePredictor, featurize_candidate
from profiler.workload_analyzer import measure_op_baseline

def main():
    kb = KnowledgeBase("pgc_autotuner.db")
    bench = KernelBenchmarker(warmup_iters=10, bench_iters=35)
    engine = AutotuningEngine(kb, bench)
    gemm_space = generate_gemm_search_space()

    print("=" * 78)
    print("PGC CUDA Autotuner — Phase 4 Search Comparison & Knowledge Reuse")
    print("=" * 78)

    # Part A: Tune Training Shapes (BERT + ResNet-18 + MobileNetV2 GEMMs)
    train_gemm_shapes = [
        (1024, 768, 768),     # BERT Q/K/V/Out projection
        (1024, 768, 3072),    # BERT FFN down-projection
        (50176, 64, 576),     # ResNet-18 Conv2d 3x3
        (3136, 256, 2304),    # ResNet-18 deep Conv2d
        (200704, 96, 16),     # MobileNetV2 tall-skinny Conv2d
    ]

    print("\n[Part A] Collecting Tuning Knowledge Across Training Workloads (Bayesian, 25 trials/shape)")
    for (M, N, K) in train_gemm_shapes:
        base_ms, base_tf = measure_op_baseline("GEMM", M, N, K)
        res = engine.run_bayesian_search("GEMM", M, N, K, gemm_space, budget=25)
        speedup = base_ms / res["best_latency_ms"]
        print(f"  GEMM ({M:>6}x{N:>4}x{K:>4}) | PyTorch: {base_ms:.4f} ms ({base_tf:>5.2f} TF) | "
              f"Tuned: {res['best_latency_ms']:.4f} ms ({res['best_throughput']:>5.2f} TF) | "
              f"Speedup: {speedup:.2f}x | Time: {res['tuning_time_s']:.1f}s")

    # Part B: Tune Memory-Bound Operators (BERT Softmax & LayerNorm)
    print("\n[Part B] Tuning Memory-Bound Kernels (BERT Softmax & LayerNorm)")
    for op_name, M, N in [("Softmax", 12288, 128), ("LayerNorm", 1024, 768)]:
        space = generate_mem_op_search_space(N)
        base_ms, base_bw = measure_op_baseline(op_name, M, N, 1)
        res_grid = engine.run_grid_search(op_name, M, N, 1, space, budget=15)
        res_bayes = engine.run_bayesian_search(op_name, M, N, 1, space, budget=15)
        best_ms = min(res_grid["best_latency_ms"], res_bayes["best_latency_ms"])
        best_bw = max(res_grid["best_throughput"], res_bayes["best_throughput"])
        print(f"  {op_name:<10} ({M:>5}x{N:>4}) | PyTorch: {base_ms:.4f} ms ({base_bw:>6.1f} GB/s) | "
              f"Tuned: {best_ms:.4f} ms ({best_bw:>6.1f} GB/s) | Speedup: {base_ms / best_ms:.2f}x")

    # Part C: Train XGBoost Surrogate & Evaluate Cross-Workload Transfer on Unseen Shapes
    print("\n[Part C] Training XGBoost Performance Predictor & Testing Knowledge Reuse")
    history = kb.fetch_all_valid("GEMM")
    predictor = PerformancePredictor("GEMM")
    predictor.fit(history)

    X_all = np.array([featurize_candidate("GEMM", r["M"], r["N"], r["K"], r["config"]) for r in history], dtype=np.float32)
    y_all = np.array([r["throughput"] for r in history], dtype=np.float32)
    cv_r2 = cross_val_score(predictor.model, X_all, y_all, cv=5, scoring="r2").mean()
    print(f"  Trained XGBoost Surrogate on {len(history)} valid trials | 5-Fold CV R^2 = {cv_r2:.3f}")

    unseen_shapes = [
        (1024, 3072, 768),    # Unseen BERT FFN up-projection
        (12544, 128, 1152),   # Unseen ResNet-18 stage-2 Conv2d
    ]

    for (M, N, K) in unseen_shapes:
        base_ms, base_tf = measure_op_baseline("GEMM", M, N, K)
        grid_res = engine.run_grid_search("GEMM", M, N, K, gemm_space, budget=25)
        rand_res = engine.run_random_search("GEMM", M, N, K, gemm_space, budget=25)
        bayes_res = engine.run_bayesian_search("GEMM", M, N, K, gemm_space, budget=25)
        ml_res = engine.run_ml_guided_search("GEMM", M, N, K, gemm_space, predictor, budget=10)

        print(f"\n  >>> Unseen Workload GEMM ({M}x{N}x{K}) | PyTorch Baseline: {base_ms:.4f} ms ({base_tf:.2f} TFLOPS)")
        for r in [grid_res, rand_res, bayes_res, ml_res]:
            print(f"      {r['strategy']:<10} ({r['trials']:>2} trials) -> Best: {r['best_latency_ms']:.4f} ms "
                  f"({r['best_throughput']:>5.2f} TFLOPS) | Total Time: {r['tuning_time_s']:.2f}s "
                  f"(Compile: {r['compile_time_s']:.2f}s)")

    print("\n" + "=" * 78)
    print("Phase 4 complete! All convergence & comparison records saved to pgc_autotuner.db")

if __name__ == "__main__":
    main()

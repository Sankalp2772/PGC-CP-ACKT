import os
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

import sqlite3
import numpy as np
import torch
import torchvision.models as models
from sklearn.model_selection import GroupKFold, cross_val_score
from transformers import BertConfig, BertModel

from db.knowledge_base import KnowledgeBase
from gpu_kernels.triton_gemm import generate_gemm_search_space
from engine.benchmarker import KernelBenchmarker
from engine.search_algorithms import AutotuningEngine
from engine.predictor import PerformancePredictor
from engine.model_patcher import patch_model_with_tuned_kernels
from profiler.workload_analyzer import measure_op_baseline

def benchmark_full_model(model: torch.nn.Module, inputs, iters: int = 40) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(12):
            _ = model(**inputs) if isinstance(inputs, dict) else model(inputs)
        torch.cuda.synchronize()

        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = model(**inputs) if isinstance(inputs, dict) else model(inputs)
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
    return float(torch.tensor(times).median().item())

def main():
    kb = KnowledgeBase("pgc_autotuner.db")
    bench = KernelBenchmarker(warmup_iters=10, bench_iters=35)
    engine = AutotuningEngine(kb, bench)
    gemm_space = generate_gemm_search_space()

    print("=" * 78)
    print("PGC CUDA Autotuner — Phase 5 Normalized Surrogate & End-to-End Model Patching")
    print("=" * 78)

    history = kb.fetch_all_valid("GEMM")
    predictor = PerformancePredictor("GEMM")
    X, y, groups = predictor.prepare_normalized_dataset(history)
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    cv_r2 = cross_val_score(predictor.model, X, y, groups=groups, cv=gkf, scoring="r2").mean()
    predictor.fit(history)
    print(f"[Surrogate Model] Normalized Relative-Efficiency XGBoost | GroupKFold R^2 = {cv_r2:.3f}")

    for (M, N, K) in [(1024, 3072, 768), (12544, 128, 1152)]:
        base_ms, base_tf = measure_op_baseline("GEMM", M, N, K)
        ml_res = engine.run_ml_guided_search("GEMM", M, N, K, gemm_space, predictor, budget=15)
        print(f"  Hybrid ML-Guided ({M}x{N}x{K}, 15 trials) -> Best: {ml_res['best_latency_ms']:.4f} ms "
              f"({ml_res['best_throughput']:.2f} TFLOPS vs PyTorch {base_tf:.2f} TFLOPS) | Time: {ml_res['tuning_time_s']:.2f}s")

    print("\n[End-to-End Model Inference Evaluation]")
    e2e_rows = []

    bert_cfg = BertConfig(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072)
    bert_base = BertModel(bert_cfg).to(device="cuda", dtype=torch.float16).eval()
    input_ids = torch.randint(0, 30522, (8, 128), device="cuda")
    with torch.no_grad():
        ref_out = bert_base(input_ids=input_ids).last_hidden_state.clone()

    base_bert_ms = benchmark_full_model(bert_base, {"input_ids": input_ids})
    patched_bert_layers = patch_model_with_tuned_kernels(bert_base, {"input_ids": input_ids}, kb, dtype=torch.float16)
    with torch.no_grad():
        tuned_out = bert_base(input_ids=input_ids).last_hidden_state
    max_diff_bert = float((ref_out - tuned_out).abs().max().item())
    tuned_bert_ms = benchmark_full_model(bert_base, {"input_ids": input_ids})
    bert_speedup = base_bert_ms / tuned_bert_ms
    print(f"  BERT-base (patched {patched_bert_layers} layers) | Baseline: {base_bert_ms:.3f} ms -> "
          f"Tuned: {tuned_bert_ms:.3f} ms | Speedup: {bert_speedup:.2f}x | MaxDiff: {max_diff_bert:.4f}")
    e2e_rows.append(("BERT-base (B=8, L=128)", patched_bert_layers, base_bert_ms, tuned_bert_ms, bert_speedup))

    mobilenet = models.mobilenet_v2(weights=None).to(device="cuda", dtype=torch.float16).eval()
    x_img = torch.randn((16, 3, 224, 224), device="cuda", dtype=torch.float16)
    with torch.no_grad():
        ref_mob = mobilenet(x_img).clone()

    base_mob_ms = benchmark_full_model(mobilenet, x_img)
    patched_mob_layers = patch_model_with_tuned_kernels(mobilenet, x_img, kb, dtype=torch.float16)
    with torch.no_grad():
        tuned_mob = mobilenet(x_img)
    max_diff_mob = float((ref_mob - tuned_mob).abs().max().item())
    tuned_mob_ms = benchmark_full_model(mobilenet, x_img)
    mob_speedup = base_mob_ms / tuned_mob_ms
    print(f"  MobileNetV2 (patched {patched_mob_layers} layers) | Baseline: {base_mob_ms:.3f} ms -> "
          f"Tuned: {tuned_mob_ms:.3f} ms | Speedup: {mob_speedup:.2f}x | MaxDiff: {max_diff_mob:.4f}")
    e2e_rows.append(("MobileNetV2 (B=16)", patched_mob_layers, base_mob_ms, tuned_mob_ms, mob_speedup))

    conn = sqlite3.connect("pgc_autotuner.db")
    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS e2e_benchmarks (
                model_name TEXT PRIMARY KEY,
                patched_layers INTEGER,
                baseline_e2e_ms REAL,
                tuned_e2e_ms REAL,
                speedup REAL
            )
        """)
        for row in e2e_rows:
            conn.execute("INSERT OR REPLACE INTO e2e_benchmarks VALUES (?, ?, ?, ?, ?)", row)

    print("\n" + "=" * 78)
    print("Phase 5 complete! Launch dashboard anytime with: streamlit run dashboard\\app.py")

if __name__ == "__main__":
    main()

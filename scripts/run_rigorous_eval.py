import json
import sqlite3
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau, wilcoxon
from engine.predictor import PerformancePredictor
from engine.neural_ranker import NeuralRanker

# 32 diverse shapes across BERT, ResNet, MobileNet, LLM, and tall-skinny regimes
BENCHMARK_SHAPES_32 = [
    # BERT-base / Transformer
    (1024, 768, 768), (1024, 3072, 768), (1024, 768, 3072), (512, 768, 768),
    (512, 3072, 768), (2048, 768, 768), (2048, 3072, 768), (4096, 768, 768),
    # LLM-style (LLaMA / Qwen MLP & Attention)
    (1024, 4096, 4096), (1024, 11008, 4096), (1024, 4096, 11008), (2048, 4096, 4096),
    (4096, 4096, 11008), (512, 4096, 14336), (128, 4096, 4096), (1, 4096, 4096),
    # ResNet / Conv-GEMM
    (3136, 64, 576), (3136, 256, 2304), (784, 512, 4608), (196, 512, 4608),
    (12544, 128, 1152), (50176, 64, 576), (100352, 64, 147), (25088, 128, 576),
    # MobileNetV2 / Tall-Skinny
    (200704, 96, 16), (200704, 32, 27), (50176, 144, 24), (12544, 192, 32),
    (3136, 384, 64), (784, 576, 96), (196, 960, 160), (49, 1280, 320),
]


def bootstrap_ci(values, n_boot=1000, ci=95, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    means = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    lo = np.percentile(means, (100 - ci) / 2)
    hi = np.percentile(means, 100 - (100 - ci) / 2)
    return float(arr.mean()), float(lo), float(hi)


def evaluate_ranking_on_db(db_path: str = "pgc_autotuner.db"):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT M, N, K, config_json, latency_ms, throughput_metric FROM tuning_records WHERE operator='GEMM' AND valid=1",
        conn,
    )
    records = [
        {
            "M": int(r.M), "N": int(r.N), "K": int(r.K),
            "config": json.loads(r.config_json),
            "latency_ms": float(r.latency_ms),
            "throughput": float(r.throughput_metric),
        }
        for r in df.itertuples()
    ]

    shapes = sorted({(r["M"], r["N"], r["K"]) for r in records})

    for model_name, make_model in [
        ("XGBoost (PerformancePredictor)", lambda: PerformancePredictor("GEMM")),
        ("PairwiseRankNet (NeuralRanker)", lambda: NeuralRanker("GEMM", epochs=60)),
    ]:
        spearman_scores, kendall_scores, top1_regrets, top3_regrets = [], [], [], []
        for held_out in shapes:
            train_recs = [r for r in records if (r["M"], r["N"], r["K"]) != held_out]
            test_recs = [r for r in records if (r["M"], r["N"], r["K"]) == held_out]
            if len(test_recs) < 5 or len(train_recs) < 15:
                continue

            pred = make_model()
            pred.fit(train_recs)
            cands = [r["config"] for r in test_recs]
            y_true = np.array([r["throughput"] for r in test_recs])
            y_pred = pred.predict_scores(held_out[0], held_out[1], held_out[2], cands)

            rho, _ = spearmanr(y_true, y_pred)
            tau, _ = kendalltau(y_true, y_pred)
            if not np.isnan(rho):
                spearman_scores.append(rho)
            if not np.isnan(tau):
                kendall_scores.append(tau)

            true_best_lat = min(r["latency_ms"] for r in test_recs)
            order = np.argsort(-y_pred)
            top1_lat = test_recs[order[0]]["latency_ms"]
            top3_lat = min(test_recs[i]["latency_ms"] for i in order[:3])
            top1_regrets.append((top1_lat - true_best_lat) / true_best_lat)
            top3_regrets.append((top3_lat - true_best_lat) / true_best_lat)

        print(f"\n=== {model_name} ({len(shapes)} shapes, Leave-One-Shape-Out) ===")
        print(f"  Spearman rho : {bootstrap_ci(spearman_scores)}")
        print(f"  Kendall tau  : {bootstrap_ci(kendall_scores)}")
        print(f"  Top-1 Regret : {bootstrap_ci(top1_regrets)}")
        print(f"  Top-3 Regret : {bootstrap_ci(top3_regrets)}")
        if len(top1_regrets) >= 5:
            _, p_val = wilcoxon(top1_regrets)
            print(f"  Wilcoxon p   : {p_val:.4e}")


if __name__ == "__main__":
    evaluate_ranking_on_db()

import numpy as np
from xgboost import XGBRegressor
from typing import List, Dict, Any

def featurize_candidate(operator: str, M: int, N: int, K: int, cfg: Dict[str, Any]) -> List[float]:
    """
    Converts (workload shape + kernel configuration) into hardware-aware features
    so the surrogate model generalizes across different matrix/tensor sizes.
    """
    warps = cfg["num_warps"]
    stages = cfg["num_stages"]

    if operator == "GEMM":
        bm, bn, bk, gm = cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"], cfg["GROUP_M"]
        flops = 2.0 * M * N * K
        bytes_moved = 2.0 * (M * K + K * N + M * N)  # FP16 = 2 bytes
        arith_intensity = flops / max(bytes_moved, 1.0)

        tiles_m = np.ceil(M / bm)
        tiles_n = np.ceil(N / bn)
        total_blocks = tiles_m * tiles_n
        pad_efficiency = (M * N) / (tiles_m * bm * tiles_n * bn)
        smem_bytes = (bm * bk + bk * bn) * 2 * stages
        tile_area = bm * bn

        return [
            np.log2(max(M, 1)), np.log2(max(N, 1)), np.log2(max(K, 1)),
            arith_intensity,
            bm, bn, bk, gm, warps, stages,
            total_blocks, pad_efficiency, smem_bytes, tile_area
        ]
    else:
        # Softmax / LayerNorm features
        min_block = cfg["MIN_BLOCK"]
        total_elems = M * N
        pad_efficiency = N / max(min_block, N)
        return [
            np.log2(max(M, 1)), np.log2(max(N, 1)),
            total_elems,
            min_block, warps, stages,
            pad_efficiency
        ]

class PerformancePredictor:
    def __init__(self, operator: str = "GEMM"):
        self.operator = operator
        self.model = XGBRegressor(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42
        )
        self.is_trained = False

    def fit(self, records: List[Dict[str, Any]]) -> bool:
        if len(records) < 15:
            return False
        X, y = [], []
        for r in records:
            X.append(featurize_candidate(self.operator, r["M"], r["N"], r["K"], r["config"]))
            y.append(r["throughput"])
        self.model.fit(np.array(X, dtype=np.float32), np.array(y, dtype=np.float32))
        self.is_trained = True
        return True

    def predict_scores(self, M: int, N: int, K: int, candidates: List[Dict[str, Any]]) -> np.ndarray:
        if not self.is_trained:
            return np.zeros(len(candidates))
        X = np.array([featurize_candidate(self.operator, M, N, K, c) for c in candidates], dtype=np.float32)
        return self.model.predict(X)

    def rank_candidates(self, M: int, N: int, K: int, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.is_trained:
            return candidates
        preds = self.predict_scores(M, N, K, candidates)
        scored = sorted(zip(preds, candidates), key=lambda pair: pair[0], reverse=True)
        return [cfg for _, cfg in scored]

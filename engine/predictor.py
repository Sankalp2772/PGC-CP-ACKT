import numpy as np
import torch
from collections import defaultdict
from xgboost import XGBRegressor
from typing import List, Dict, Any, Optional


def detect_sm_count(default: int = 16) -> int:
    """Detect actual SM count on CUDA device 0 at runtime instead of hardcoding."""
    if torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(0).multi_processor_count)
    return default


def featurize_candidate(operator: str, M: int, N: int, K: int, cfg: Dict[str, Any], sm_count: Optional[int] = None) -> List[float]:
    if sm_count is None:
        sm_count = detect_sm_count()
    warps = cfg["num_warps"]
    stages = cfg["num_stages"]

    if operator in ("GEMM", "FusedGEMM_GELU", "Convolution"):
        bm, bn, bk = cfg.get("BLOCK_M", 64), cfg.get("BLOCK_N", 64), cfg.get("BLOCK_K", 32)
        gm = cfg.get("GROUP_M", 4)
        flops = 2.0 * M * N * K
        bytes_moved = 2.0 * (M * K + K * N + M * N)
        arith_intensity = flops / max(bytes_moved, 1.0)

        tiles_m = np.ceil(M / bm)
        tiles_n = np.ceil(N / bn)
        total_blocks = tiles_m * tiles_n
        sm_waves = total_blocks / float(max(sm_count, 1))
        wave_efficiency = sm_waves / np.ceil(sm_waves)

        pad_efficiency = (M * N) / (tiles_m * bm * tiles_n * bn)
        k_iters = np.ceil(K / bk)
        k_pad_eff = K / (k_iters * bk)
        smem_bytes = (bm * bk + bk * bn) * 2 * stages
        tile_area = bm * bn
        aspect_mismatch = abs(np.log2(max(M, 1) / max(N, 1)) - np.log2(bm / bn))

        return [
            np.log2(max(M, 1)), np.log2(max(N, 1)), np.log2(max(K, 1)),
            arith_intensity,
            bm, bn, bk, gm, warps, stages,
            total_blocks, wave_efficiency, pad_efficiency, k_pad_eff,
            smem_bytes, tile_area, aspect_mismatch
        ]
    else:
        min_block = cfg.get("MIN_BLOCK", cfg.get("BLOCK_M", 64))
        total_elems = M * N
        pad_efficiency = N / max(min_block, N)
        return [
            np.log2(max(M, 1)), np.log2(max(N, 1)),
            total_elems, min_block, warps, stages, pad_efficiency
        ]

class PerformancePredictor:
    def __init__(self, operator: str = "GEMM", sm_count: Optional[int] = None):
        self.operator = operator
        self.sm_count = sm_count if sm_count is not None else detect_sm_count()
        self.model = XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=42
        )
        self.is_trained = False

    def prepare_normalized_dataset(self, records: List[Dict[str, Any]]):
        shape_peaks = defaultdict(float)
        for r in records:
            key = (r["M"], r["N"], r["K"])
            if r["throughput"] > shape_peaks[key]:
                shape_peaks[key] = r["throughput"]

        X, y, groups = [], [], []
        shape_to_id = {}
        for r in records:
            key = (r["M"], r["N"], r["K"])
            if key not in shape_to_id:
                shape_to_id[key] = len(shape_to_id)
            peak = max(shape_peaks[key], 1e-6)
            X.append(featurize_candidate(self.operator, r["M"], r["N"], r["K"], r["config"], self.sm_count))
            y.append(r["throughput"] / peak)
            groups.append(shape_to_id[key])

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(groups)

    def fit(self, records: List[Dict[str, Any]]) -> bool:
        if len(records) < 15:
            return False
        X, y, _ = self.prepare_normalized_dataset(records)
        self.model.fit(X, y)
        self.is_trained = True
        return True

    def predict_scores(self, M: int, N: int, K: int, candidates: List[Dict[str, Any]]) -> np.ndarray:
        if not self.is_trained:
            return np.zeros(len(candidates))
        X = np.array([featurize_candidate(self.operator, M, N, K, c, self.sm_count) for c in candidates],
                     dtype=np.float32)
        return self.model.predict(X)

    def rank_candidates(self, M: int, N: int, K: int, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.is_trained:
            return candidates
        preds = self.predict_scores(M, N, K, candidates)
        scored = sorted(zip(preds, candidates), key=lambda pair: pair[0], reverse=True)
        return [cfg for _, cfg in scored]


def prune_by_hardware_limits(
    space: List[Dict[str, Any]], max_smem_bytes: int = 101376, dtype_bytes: int = 2
) -> List[Dict[str, Any]]:
    """Analytically discard GEMM configs whose shared-memory footprint exceeds hardware limits before JIT."""
    pruned = []
    for cfg in space:
        bm, bn, bk = cfg.get("BLOCK_M", 64), cfg.get("BLOCK_N", 64), cfg.get("BLOCK_K", 32)
        stages = cfg.get("num_stages", 2)
        smem = (bm * bk + bk * bn) * dtype_bytes * stages
        if smem <= max_smem_bytes:
            pruned.append(cfg)
    return pruned

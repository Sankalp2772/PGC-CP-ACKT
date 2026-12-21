import numpy as np
import torch
import torch.nn as nn
from collections import defaultdict
from typing import List, Dict, Any
from engine.predictor import featurize_candidate


class PairwiseRankNet(nn.Module):
    """MLP scoring network trained with pairwise margin ranking loss."""

    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class NeuralRanker:
    """Pairwise ranking neural surrogate for cross-workload kernel config ranking."""

    def __init__(self, operator: str = "GEMM", epochs: int = 60, lr: float = 1e-3, seed: int = 42):
        self.operator = operator
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.model = None
        self.feat_mean = None
        self.feat_std = None
        self.is_trained = False
        self.training_loss_history: List[float] = []
        self.validation_loss_history: List[float] = []
        self.last_fit_metrics: Dict[str, Any] = {}

    def _build_pairs(self, records: List[Dict[str, Any]], max_pairs_per_shape: int = 200):
        rng = np.random.default_rng(self.seed)
        by_shape = defaultdict(list)
        for r in records:
            feat = featurize_candidate(self.operator, r["M"], r["N"], r["K"], r["config"])
            by_shape[(r["M"], r["N"], r["K"])].append((feat, float(r["throughput"])))

        all_feats = [f for items in by_shape.values() for f, _ in items]
        X_all = np.array(all_feats, dtype=np.float32)
        self.feat_mean = X_all.mean(axis=0)
        self.feat_std = np.where(X_all.std(axis=0) < 1e-6, 1.0, X_all.std(axis=0))

        x1_list, x2_list = [], []
        for items in by_shape.values():
            if len(items) < 2:
                continue
            pairs = []
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    f_i, t_i = items[i]
                    f_j, t_j = items[j]
                    if abs(t_i - t_j) < 1e-6:
                        continue
                    if t_i > t_j:
                        pairs.append((f_i, f_j))
                    else:
                        pairs.append((f_j, f_i))
            if len(pairs) > max_pairs_per_shape:
                idx = rng.choice(len(pairs), size=max_pairs_per_shape, replace=False)
                pairs = [pairs[k] for k in idx]
            for f_hi, f_lo in pairs:
                x1_list.append((np.array(f_hi, dtype=np.float32) - self.feat_mean) / self.feat_std)
                x2_list.append((np.array(f_lo, dtype=np.float32) - self.feat_mean) / self.feat_std)

        return np.array(x1_list, dtype=np.float32), np.array(x2_list, dtype=np.float32)

    def fit(self, records: List[Dict[str, Any]], val_fraction: float = 0.2) -> bool:
        if len(records) < 15:
            return False
        x1, x2 = self._build_pairs(records)
        if len(x1) == 0:
            return False

        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(x1))
        val_n = max(1, int(len(x1) * val_fraction)) if len(x1) >= 5 else 0
        val_idx = perm[:val_n]
        tr_idx = perm[val_n:] if val_n < len(x1) else perm

        torch.manual_seed(self.seed)
        self.model = PairwiseRankNet(in_dim=x1.shape[1])
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.MarginRankingLoss(margin=0.2)

        t_x1 = torch.from_numpy(x1[tr_idx])
        t_x2 = torch.from_numpy(x2[tr_idx])
        target = torch.ones(len(tr_idx), dtype=torch.float32)

        v_x1 = torch.from_numpy(x1[val_idx]) if val_n > 0 else None
        v_x2 = torch.from_numpy(x2[val_idx]) if val_n > 0 else None
        v_target = torch.ones(val_n, dtype=torch.float32) if val_n > 0 else None

        self.training_loss_history = []
        self.validation_loss_history = []

        for _ in range(self.epochs):
            self.model.train()
            optimizer.zero_grad()
            s1 = self.model(t_x1)
            s2 = self.model(t_x2)
            loss = criterion(s1, s2, target)
            loss.backward()
            optimizer.step()
            self.training_loss_history.append(float(loss.item()))

            if v_x1 is not None:
                self.model.eval()
                with torch.no_grad():
                    v_loss = criterion(self.model(v_x1), self.model(v_x2), v_target)
                self.validation_loss_history.append(float(v_loss.item()))

        self.model.eval()
        self.is_trained = True
        self.last_fit_metrics = {
            "num_records": len(records),
            "num_pairs": len(x1),
            "final_train_loss": self.training_loss_history[-1] if self.training_loss_history else None,
            "final_val_loss": self.validation_loss_history[-1] if self.validation_loss_history else None,
        }
        return True

    def predict_scores(self, M: int, N: int, K: int, candidates: List[Dict[str, Any]]) -> np.ndarray:
        if not self.is_trained or self.model is None:
            return np.zeros(len(candidates), dtype=np.float32)
        X = np.array([featurize_candidate(self.operator, M, N, K, c) for c in candidates], dtype=np.float32)
        X_norm = (X - self.feat_mean) / self.feat_std
        with torch.no_grad():
            scores = self.model(torch.from_numpy(X_norm)).numpy()
        return scores

    def rank_candidates(self, M: int, N: int, K: int, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.is_trained:
            return candidates
        preds = self.predict_scores(M, N, K, candidates)
        scored = sorted(zip(preds, candidates), key=lambda pair: pair[0], reverse=True)
        return [cfg for _, cfg in scored]

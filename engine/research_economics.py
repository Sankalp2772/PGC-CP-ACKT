"""Lifetime tuning economics, break-even analysis, wall-time budget control, Amdahl prediction, and hybrid policy."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


def compute_lifetime_cost(
    c_profiling_s: float,
    c_search_s: float,
    c_integration_s: float,
    c_confirmation_s: float,
    expected_requests_R: int,
    deployed_model_latency_ms: float,
) -> Dict[str, Any]:
    """
    Compute total lifetime cost in seconds:
        J = C_profiling + C_search + C_integration + C_confirmation + R * L_deployed_model
    """
    if expected_requests_R < 0:
        raise ValueError("expected_requests_R must be non-negative.")
    one_time_s = max(0.0, c_profiling_s) + max(0.0, c_search_s) + max(0.0, c_integration_s) + max(0.0, c_confirmation_s)
    l_s = max(0.0, deployed_model_latency_ms) * 1e-3
    inference_s = float(expected_requests_R) * l_s
    return {
        "one_time_cost_s": one_time_s,
        "inference_cost_s": inference_s,
        "total_lifetime_cost_s": one_time_s + inference_s,
        "expected_requests_R": expected_requests_R,
        "deployed_model_latency_ms": deployed_model_latency_ms,
    }


def compute_break_even_requests(
    incremental_one_time_cost_s: float,
    baseline_latency_ms: float,
    deployed_latency_ms: float,
) -> Optional[int]:
    """
    Compute ceil(incremental_one_time_cost_s / confirmed_per_request_saving_s).
    Returns None if savings are non-positive (no finite break-even).
    """
    saving_s = (baseline_latency_ms - deployed_latency_ms) * 1e-3
    if saving_s <= 0.0:
        return None
    if incremental_one_time_cost_s <= 0.0:
        return 0
    return int(math.ceil(incremental_one_time_cost_s / saving_s))


def expected_operator_net_gain(
    expected_requests_R: int,
    frequency_f: int,
    expected_positive_per_call_saving_ms: float,
    estimated_remaining_cost_s: float,
) -> Dict[str, float]:
    """Prioritization score: projected_saving_i - estimated_remaining_cost_i."""
    pos_saving_s = max(0.0, expected_positive_per_call_saving_ms) * 1e-3
    projected_saving_s = float(max(0, expected_requests_R)) * float(max(0, frequency_f)) * pos_saving_s
    net_gain_s = projected_saving_s - max(0.0, estimated_remaining_cost_s)
    return {
        "projected_saving_s": projected_saving_s,
        "estimated_remaining_cost_s": max(0.0, estimated_remaining_cost_s),
        "expected_net_gain_s": net_gain_s,
    }


def reuse_horizon_sensitivity(
    incremental_one_time_cost_s: float,
    baseline_latency_ms: float,
    deployed_latency_ms: float,
    horizons: Sequence[int] = (100, 1000, 10000, 100000, 1000000),
) -> List[Dict[str, Any]]:
    """Evaluate net lifetime savings across multiple reuse horizons R."""
    be = compute_break_even_requests(incremental_one_time_cost_s, baseline_latency_ms, deployed_latency_ms)
    per_req_saving_s = (baseline_latency_ms - deployed_latency_ms) * 1e-3
    rows = []
    for R in horizons:
        net_s = float(R) * per_req_saving_s - incremental_one_time_cost_s
        rows.append({
            "expected_requests_R": int(R),
            "net_saving_s": net_s,
            "profitable": net_s > 0.0,
            "break_even_requests": be,
        })
    return rows


def predict_amdahl_speedup(
    exclusive_runtime_shares: Sequence[float],
    local_speedups: Sequence[float],
) -> Dict[str, float]:
    """
    Compute Amdahl's Law predicted model speedup from exclusive baseline runtime shares
    and local operator speedups without double-counting nested operators.
    """
    if len(exclusive_runtime_shares) != len(local_speedups):
        raise ValueError("Shares and speedups must have equal length.")
    total_share = sum(exclusive_runtime_shares)
    if total_share > 1.0001:
        raise ValueError(f"Exclusive runtime shares cannot exceed 1.0 (got {total_share:.4f}).")
    unpatched_share = max(0.0, 1.0 - total_share)
    new_time_frac = unpatched_share + sum(
        s / max(k, 1e-9) for s, k in zip(exclusive_runtime_shares, local_speedups)
    )
    return {
        "covered_runtime_share": total_share,
        "predicted_e2e_speedup": 1.0 / max(new_time_frac, 1e-9),
        "predicted_relative_latency": new_time_frac,
    }


@dataclass
class BudgetController:
    """Enforces trial and wall-time budgets with confirmation time reservation and early stopping."""

    max_trials: Optional[int] = None
    max_wall_time_s: Optional[float] = None
    confirmation_reserve_s: float = 0.5
    patience_no_improve: int = 5
    start_time: float = field(default_factory=time.perf_counter)
    trials_used: int = 0
    best_latency_ms: float = float("inf")
    no_improve_streak: int = 0
    stop_reason: Optional[str] = None

    def __post_init__(self):
        if self.max_trials is not None and self.max_trials < 0:
            raise ValueError("max_trials must be non-negative.")
        if self.max_wall_time_s is not None and self.max_wall_time_s < 0:
            raise ValueError("max_wall_time_s must be non-negative.")

    def can_continue(self) -> bool:
        if self.max_trials == 0 or self.max_wall_time_s == 0:
            self.stop_reason = "zero_budget"
            return False
        if self.max_trials is not None and self.trials_used >= self.max_trials:
            self.stop_reason = "trial_budget_exhausted"
            return False
        if self.max_wall_time_s is not None:
            elapsed = time.perf_counter() - self.start_time
            if elapsed + self.confirmation_reserve_s >= self.max_wall_time_s:
                self.stop_reason = "wall_time_budget_exhausted"
                return False
        if self.no_improve_streak >= self.patience_no_improve:
            self.stop_reason = "early_stop_diminishing_returns"
            return False
        return True

    def record_observation(self, valid: bool, latency_ms: Optional[float]) -> None:
        self.trials_used += 1
        if valid and latency_ms is not None and latency_ms < self.best_latency_ms * 0.995:
            self.best_latency_ms = latency_ms
            self.no_improve_streak = 0
        else:
            self.no_improve_streak += 1

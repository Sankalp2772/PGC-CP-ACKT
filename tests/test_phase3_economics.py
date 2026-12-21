"""Phase 3 tests: lifetime economics J, break-even R, budget controller, Amdahl prediction, and edge cases."""

from __future__ import annotations

import pytest

from engine.research_economics import (
    BudgetController,
    compute_break_even_requests,
    compute_lifetime_cost,
    expected_operator_net_gain,
    predict_amdahl_speedup,
    reuse_horizon_sensitivity,
)


def test_lifetime_cost_and_break_even_edge_cases():
    j = compute_lifetime_cost(0.5, 2.0, 0.1, 0.4, expected_requests_R=10000, deployed_model_latency_ms=5.0)
    assert abs(j["one_time_cost_s"] - 3.0) < 1e-9
    assert abs(j["inference_cost_s"] - 50.0) < 1e-9
    assert abs(j["total_lifetime_cost_s"] - 53.0) < 1e-9

    # Positive saving: 10s tuning, 1ms saved per request -> 10,000 requests
    assert compute_break_even_requests(10.0, 6.0, 5.0) == 10000
    # Zero or negative saving -> no finite break-even
    assert compute_break_even_requests(10.0, 5.0, 5.0) is None
    assert compute_break_even_requests(10.0, 5.0, 5.5) is None


def test_short_vs_long_reuse_horizon_sensitivity():
    sens = reuse_horizon_sensitivity(
        incremental_one_time_cost_s=5.0,
        baseline_latency_ms=10.0,
        deployed_latency_ms=9.0,
        horizons=(100, 10000),
    )
    assert sens[0]["profitable"] is False
    assert sens[1]["profitable"] is True

    gain = expected_operator_net_gain(expected_requests_R=10000, frequency_f=2, expected_positive_per_call_saving_ms=0.5, estimated_remaining_cost_s=2.0)
    assert abs(gain["expected_net_gain_s"] - 8.0) < 1e-9


def test_budget_controller_zero_and_early_stop():
    bc_zero = BudgetController(max_trials=0)
    assert bc_zero.can_continue() is False
    assert bc_zero.stop_reason == "zero_budget"

    with pytest.raises(ValueError):
        BudgetController(max_trials=-1)

    bc = BudgetController(max_trials=10, patience_no_improve=2)
    assert bc.can_continue() is True
    bc.record_observation(True, 1.0)
    bc.record_observation(True, 1.0)
    bc.record_observation(True, 1.0)
    assert bc.can_continue() is False
    assert bc.stop_reason == "early_stop_diminishing_returns"


def test_amdahl_prediction_and_double_counting_guard():
    res = predict_amdahl_speedup([0.5, 0.2], [2.0, 1.0])
    # 0.3 unpatched + 0.5/2 + 0.2/1 = 0.75 -> 1.333x
    assert abs(res["predicted_e2e_speedup"] - (1.0 / 0.75)) < 1e-6

    with pytest.raises(ValueError):
        predict_amdahl_speedup([0.6, 0.5], [2.0, 2.0])

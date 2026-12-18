"""Unit tests for LP, extended MILP, Pareto frontier, and spatial fairness."""

import numpy as np

import circuitloop
from src.optimization.lp_milp import plan_lp, run_milp_study, solve_milp


def test_milp_mass_conservation_and_binary_linking() -> None:
    data = circuitloop.simulate(seed=42)
    supply, _, _ = circuitloop.forecast(data)

    sol = solve_milp(supply, radius=60, scale=100, fixed_route_cost=6.0)
    assert sol["feasible"] is True
    flows = np.array(sol["flows"])
    np.testing.assert_allclose(flows.sum(axis=1), supply, atol=0.05)

    # Every positive flow must have its binary route variable active
    y_mat = np.array(sol["route_matrix"])
    hub_flows = flows[:, :3]
    assert np.all((hub_flows <= 1e-6) | (y_mat == 1))
    assert sol["active_routes"] == int(y_mat.sum())

    # LP cost must be <= MILP cost when fixed_route_cost > 0
    lp = plan_lp(supply, radius=60, scale=100)
    assert lp["cost"] <= sol["total_cost_cad"] + 1e-6


def test_pareto_frontier_and_fairness_floor() -> None:
    data = circuitloop.simulate(seed=42)
    supply, _, _ = circuitloop.forecast(data)
    study = run_milp_study(supply)

    pts = study["pareto_frontier_60km_100pct_fc20"]
    assert len(pts) >= 3
    # Sorted by CO2e ascending -> cost must be strictly decreasing along Pareto frontier
    for a, b in zip(pts, pts[1:], strict=False):
        assert a["transport_co2e_kg"] < b["transport_co2e_kg"]
        assert a["total_cost_cad"] > b["total_cost_cad"]

    fa = study["fairness_analysis"]
    assert fa["equity_floor_60pct"]["feasible"] is True
    assert (
        fa["equity_floor_60pct"]["fairness"]["diversion_gini"]
        < fa["cost_only"]["fairness"]["diversion_gini"]
    )
    assert fa["equity_floor_60pct"]["cost_of_fairness_cad"] >= 0.0

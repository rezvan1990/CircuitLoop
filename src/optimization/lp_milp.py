"""Operations research models: LP baseline and extended Multi-Objective MILP.

Preserves the original CircuitLoop linear program (LP) and extends it with a
Mixed-Integer Linear Program (MILP) solved via SciPy HiGHS (scipy.optimize.milp):
  - Binary route-activation variables y_ij in {0, 1}
  - Fixed weekly transportation/dispatch costs F_ij per active factory-hub route
  - Variable transportation + regional hub processing costs
  - Distance eligibility and hub processing capacity constraints
  - Multi-objective cost vs transport CO2e Pareto frontier
  - Regional accessibility and spatial fairness indicators (Gini, max-min disparity)
  - Optional minimum-diversion fairness constraint to quantify the cost of equity
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

SITES = np.array(
    [[0, 12], [27, 7], [54, 25], [75, 0], [96, 34], [130, 12]],
    dtype=float,
)
HUBS = np.array([[10, 8], [66, 13], [112, 27]], dtype=float)
SITE_LABELS = [f"F0{i + 1}" for i in range(len(SITES))]
HUB_LABELS = ["Hub A", "Hub B", "Hub C"]

CAPACITY = np.array([54.0, 76.0, 47.0], dtype=float)
KM = np.linalg.norm(SITES[:, None] - HUBS, axis=2) * 1.25

EXTERNAL = 2.40
HUB_BASE_FEES = np.array([1.22, 0.91, 1.07], dtype=float)
TRANSPORT_FEE_PER_KM = 0.014
RATE = HUB_BASE_FEES + KM * TRANSPORT_FEE_PER_KM

# MILP extensions (all clearly labeled as parametric research assumptions):
# Fixed weekly dispatch cost (CAD/week) whenever a factory-hub route is activated.
FIXED_DISPATCH_COST_CAD = 6.0
# Assumed road distance (km) to external contracted disposal/export processor.
EXTERNAL_DISTANCE_KM = 180.0
# Verified UK DESNZ 2025 All-HGV average-laden default factor: 0.10163 kg CO2e / tonne-km
# = 0.00010163 kg CO2e / (kg * km).
DEFAULT_EF_KG_CO2E_PER_TKM = 0.10163


def _gini(values: np.ndarray) -> float:
    """Compute the Gini coefficient of a non-negative 1D array."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or np.allclose(arr.sum(), 0.0):
        return 0.0
    sorted_arr = np.sort(arr)
    n = sorted_arr.size
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * sorted_arr) / (n * np.sum(sorted_arr))) - (n + 1.0) / n)


def compute_fairness_metrics(
    supply: np.ndarray,
    hub_flows: np.ndarray,
    ext_flows: np.ndarray,
) -> dict[str, Any]:
    """Compute regional accessibility and spatial fairness metrics across factories."""
    supply_arr = np.asarray(supply, dtype=float)
    local_per_site = hub_flows.sum(axis=1)
    diversion_rates = np.where(supply_arr > 1e-9, local_per_site / supply_arr, 0.0)

    # Mass-weighted average transport distance per site (km)
    site_avg_dist = []
    for i in range(len(supply_arr)):
        dist_mass = float(np.sum(hub_flows[i] * KM[i]) + ext_flows[i] * EXTERNAL_DISTANCE_KM)
        site_avg_dist.append(dist_mass / max(float(supply_arr[i]), 1e-9))
    site_avg_dist_arr = np.array(site_avg_dist, dtype=float)

    return {
        "site_diversion_pct": {
            SITE_LABELS[i]: round(float(diversion_rates[i] * 100.0), 2)
            for i in range(len(SITE_LABELS))
        },
        "min_diversion_pct": round(float(np.min(diversion_rates) * 100.0), 2),
        "max_diversion_pct": round(float(np.max(diversion_rates) * 100.0), 2),
        "max_min_diversion_gap_pct": round(
            float((np.max(diversion_rates) - np.min(diversion_rates)) * 100.0), 2
        ),
        "diversion_gini": round(_gini(diversion_rates), 4),
        "distance_gini": round(_gini(site_avg_dist_arr), 4),
        "underserved_sites_lt50pct": int(np.sum(diversion_rates < 0.5)),
        "mean_weighted_distance_km": round(float(np.mean(site_avg_dist_arr)), 2),
    }


def solve_milp(
    supply: np.ndarray,
    radius: float,
    scale: float,
    fixed_route_cost: float = FIXED_DISPATCH_COST_CAD,
    carbon_price_cad_per_kg: float = 0.0,
    ef_kg_co2e_per_tkm: float = DEFAULT_EF_KG_CO2E_PER_TKM,
    co2e_cap_kg: float | None = None,
    min_site_diversion: float | None = None,
) -> dict[str, Any]:
    """Solve the extended MILP for regional PCB scrap routing with fixed costs & CO2e.

    Variable layout (length 42 for 6 sites x 3 hubs):
      - x_ij (18 continuous vars): kg sent from factory i to hub j
      - e_i  (6 continuous vars):  kg sent from factory i to external handler
      - y_ij (18 binary vars):     1 if route (i, j) is activated, else 0
    """
    supply_arr = np.asarray(supply, dtype=float)
    n_sites, n_hubs = KM.shape
    n_x = n_sites * n_hubs
    n_e = n_sites
    n_y = n_sites * n_hubs
    n_total = n_x + n_e + n_y

    if supply_arr.shape != (n_sites,):
        raise ValueError(f"supply must have shape ({n_sites},), got {supply_arr.shape}")
    if np.any(supply_arr < 0) or radius < 0 or scale < 0:
        raise ValueError("supply, radius, and scale must be non-negative")

    ef_per_kg_km = ef_kg_co2e_per_tkm / 1000.0
    # Transport emissions per kg of flow (round-trip factor = 1.0 one-way loaded tonne-km)
    x_co2e = (KM * ef_per_kg_km).ravel()
    e_co2e = np.full(n_e, EXTERNAL_DISTANCE_KM * ef_per_kg_km, dtype=float)

    # Cost vector: variable cost + carbon price * emissions + fixed dispatch cost
    c_x = RATE.ravel() + carbon_price_cad_per_kg * x_co2e
    c_e = np.full(n_e, EXTERNAL, dtype=float) + carbon_price_cad_per_kg * e_co2e
    c_y = np.full(n_y, fixed_route_cost, dtype=float)
    c = np.concatenate([c_x, c_e, c_y])

    integrality = np.zeros(n_total, dtype=int)
    integrality[n_x + n_e :] = 1

    # Variable bounds: forbid routes beyond radius
    lb = np.zeros(n_total, dtype=float)
    ub = np.full(n_total, np.inf, dtype=float)
    eligible = KM <= radius
    for i in range(n_sites):
        for j in range(n_hubs):
            idx_x = i * n_hubs + j
            idx_y = n_x + n_e + idx_x
            if eligible[i, j]:
                ub[idx_x] = float(supply_arr[i])
                ub[idx_y] = 1.0
            else:
                ub[idx_x] = 0.0
                ub[idx_y] = 0.0
        ub[n_x + i] = float(supply_arr[i])

    # Build linear constraints
    a_rows: list[np.ndarray] = []
    b_lo: list[float] = []
    b_hi: list[float] = []

    # 1. Mass conservation: sum_j x_ij + e_i == s_i
    for i in range(n_sites):
        row = np.zeros(n_total, dtype=float)
        row[i * n_hubs : (i + 1) * n_hubs] = 1.0
        row[n_x + i] = 1.0
        a_rows.append(row)
        b_lo.append(float(supply_arr[i]))
        b_hi.append(float(supply_arr[i]))

    # 2. Hub capacity: sum_i x_ij <= (scale/100) * C_j
    caps = CAPACITY * (scale / 100.0)
    for j in range(n_hubs):
        row = np.zeros(n_total, dtype=float)
        row[j:n_x:n_hubs] = 1.0
        a_rows.append(row)
        b_lo.append(-np.inf)
        b_hi.append(float(caps[j]))

    # 3. Big-M route activation linking: x_ij - s_i * y_ij <= 0
    for i in range(n_sites):
        for j in range(n_hubs):
            idx_x = i * n_hubs + j
            idx_y = n_x + n_e + idx_x
            row = np.zeros(n_total, dtype=float)
            row[idx_x] = 1.0
            row[idx_y] = -float(supply_arr[i])
            a_rows.append(row)
            b_lo.append(-np.inf)
            b_hi.append(0.0)

    # 4. Optional epsilon-constraint on total transport CO2e
    if co2e_cap_kg is not None:
        row = np.zeros(n_total, dtype=float)
        row[:n_x] = x_co2e
        row[n_x : n_x + n_e] = e_co2e
        a_rows.append(row)
        b_lo.append(-np.inf)
        b_hi.append(float(co2e_cap_kg))

    # 5. Optional minimum site diversion fairness constraint (applied to sites with >=1 eligible hub)
    if min_site_diversion is not None and min_site_diversion > 0.0:
        for i in range(n_sites):
            if np.any(eligible[i]):
                row = np.zeros(n_total, dtype=float)
                row[i * n_hubs : (i + 1) * n_hubs] = 1.0
                a_rows.append(row)
                b_lo.append(float(min_site_diversion * supply_arr[i]))
                b_hi.append(np.inf)

    constraints = LinearConstraint(np.vstack(a_rows), b_lo, b_hi)
    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub), constraints=constraints)
    if not res.success:
        return {"feasible": False, "status": int(res.status), "message": res.message}

    sol = np.where(np.abs(res.x) < 1e-9, 0.0, res.x)
    x_mat = sol[:n_x].reshape(n_sites, n_hubs)
    e_vec = sol[n_x : n_x + n_e]
    y_mat = np.rint(sol[n_x + n_e :]).reshape(n_sites, n_hubs).astype(int)

    variable_cost = float(np.sum(x_mat * RATE) + np.sum(e_vec * EXTERNAL))
    fixed_cost = float(np.sum(y_mat) * fixed_route_cost)
    total_cost = variable_cost + fixed_cost
    external_only_cost = float(np.sum(supply_arr) * EXTERNAL)
    savings = external_only_cost - total_cost

    local_kg = float(np.sum(x_mat))
    total_kg = float(np.sum(supply_arr))
    local_share = (local_kg / total_kg) if total_kg > 0 else 0.0

    local_tkm = float(np.sum(x_mat * KM) / 1000.0)
    ext_tkm = float(np.sum(e_vec * EXTERNAL_DISTANCE_KM) / 1000.0)
    total_tkm = local_tkm + ext_tkm
    transport_co2e_kg = total_tkm * ef_kg_co2e_per_tkm
    baseline_ext_co2e_kg = (total_kg * EXTERNAL_DISTANCE_KM / 1000.0) * ef_kg_co2e_per_tkm

    return {
        "feasible": True,
        "radius_km": radius,
        "scale_pct": scale,
        "fixed_route_cost_cad": fixed_route_cost,
        "carbon_price_cad_per_kg": carbon_price_cad_per_kg,
        "active_routes": int(np.sum(y_mat)),
        "variable_cost_cad": round(variable_cost, 2),
        "fixed_cost_cad": round(fixed_cost, 2),
        "total_cost_cad": round(total_cost, 2),
        "savings_vs_external_cad": round(savings, 2),
        "local_kg": round(local_kg, 2),
        "external_kg": round(float(np.sum(e_vec)), 2),
        "local_share_pct": round(local_share * 100.0, 2),
        "local_tonne_km": round(local_tkm, 4),
        "external_tonne_km": round(ext_tkm, 4),
        "total_tonne_km": round(total_tkm, 4),
        "transport_co2e_kg": round(transport_co2e_kg, 4),
        "baseline_external_co2e_kg": round(baseline_ext_co2e_kg, 4),
        "transport_co2e_delta_vs_external_kg": round(transport_co2e_kg - baseline_ext_co2e_kg, 4),
        "flows": np.round(np.column_stack([x_mat, e_vec]), 2).tolist(),
        "route_matrix": y_mat.tolist(),
        "hub_utilization_pct": [
            round(float(x_mat[:, j].sum() / caps[j] * 100.0), 2) if caps[j] > 0 else 0.0
            for j in range(n_hubs)
        ],
        "fairness": compute_fairness_metrics(supply_arr, x_mat, e_vec),
    }


def plan_lp(supply: np.ndarray, radius: float, scale: float) -> dict[str, Any]:
    """Solve the baseline LP (zero fixed cost) for backward compatibility."""
    supply_arr = np.asarray(supply, dtype=float)
    n_sites, n_hubs = KM.shape
    c = np.r_[RATE.ravel(), np.full(n_sites, EXTERNAL)]
    a_eq = np.zeros((n_sites, n_sites * n_hubs + n_sites))
    for i in range(n_sites):
        a_eq[i, i * n_hubs : (i + 1) * n_hubs] = 1.0
        a_eq[i, n_sites * n_hubs + i] = 1.0
    a_ub = np.zeros((n_hubs, n_sites * n_hubs + n_sites))
    for j in range(n_hubs):
        a_ub[j, j : n_sites * n_hubs : n_hubs] = 1.0
    bounds = [
        (0.0, None if KM[i, j] <= radius else 0.0)
        for i in range(n_sites)
        for j in range(n_hubs)
    ] + [(0.0, None)] * n_sites
    res = linprog(c, a_ub, CAPACITY * (scale / 100.0), a_eq, supply_arr, bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP solver failed: {res.message}")
    sol = np.where(np.abs(res.x) < 1e-9, 0.0, res.x)
    hub_flows = sol[: n_sites * n_hubs].reshape(n_sites, n_hubs)
    ext_flows = sol[n_sites * n_hubs :]
    return {
        "cost": round(float(res.fun), 2),
        "save": round(float(supply_arr.sum() * EXTERNAL - res.fun), 2),
        "local": round(float(hub_flows.sum()), 2),
        "share": round(float(hub_flows.sum() / supply_arr.sum()), 4),
        "km": round(float((hub_flows * KM).sum() / max(hub_flows.sum(), 1e-9)), 2),
        "flows": np.round(np.c_[hub_flows, ext_flows], 2).tolist(),
        "fairness": compute_fairness_metrics(supply_arr, hub_flows, ext_flows),
    }


def run_milp_study(supply: np.ndarray) -> dict[str, Any]:
    """Run full MILP analysis: LP vs MILP comparison, Pareto frontier, sensitivity, and fairness."""
    supply_arr = np.asarray(supply, dtype=float)

    # 1. Compare LP vs MILP across key radii at 100% capacity
    lp_vs_milp = []
    for radius in [20, 40, 60, 90, 180]:
        lp_res = plan_lp(supply_arr, radius, 100)
        milp_res = solve_milp(supply_arr, radius, 100)
        lp_vs_milp.append(
            {
                "radius_km": radius,
                "lp_cost_cad": lp_res["cost"],
                "lp_savings_cad": lp_res["save"],
                "lp_local_share_pct": round(lp_res["share"] * 100.0, 2),
                "milp_cost_cad": milp_res["total_cost_cad"],
                "milp_fixed_cost_cad": milp_res["fixed_cost_cad"],
                "milp_savings_cad": milp_res["savings_vs_external_cad"],
                "milp_local_share_pct": milp_res["local_share_pct"],
                "milp_active_routes": milp_res["active_routes"],
                "milp_transport_co2e_kg": milp_res["transport_co2e_kg"],
                "milp_diversion_gini": milp_res["fairness"]["diversion_gini"],
            }
        )

    # 2. Multi-objective Cost vs Transport CO2e Pareto frontier
    # Evaluated at radius=60km, scale=100%, fixed_route_cost=20.0 CAD/route where
    # fixed dispatch consolidation competes directly with shorter low-carbon regional routes.
    pareto_fc = 20.0
    cost_opt = solve_milp(
        supply_arr, 60, 100, fixed_route_cost=pareto_fc, carbon_price_cad_per_kg=0.0
    )
    co2_opt = solve_milp(
        supply_arr, 60, 100, fixed_route_cost=pareto_fc, carbon_price_cad_per_kg=5000.0
    )
    e_min = co2_opt["transport_co2e_kg"]
    e_max = cost_opt["transport_co2e_kg"]

    pareto_raw: list[dict[str, Any]] = [
        {
            "co2e_cap_kg": round(float(e_max), 4),
            "total_cost_cad": cost_opt["total_cost_cad"],
            "transport_co2e_kg": cost_opt["transport_co2e_kg"],
            "local_share_pct": cost_opt["local_share_pct"],
            "active_routes": cost_opt["active_routes"],
            "savings_vs_external_cad": cost_opt["savings_vs_external_cad"],
            "diversion_gini": cost_opt["fairness"]["diversion_gini"],
        }
    ]
    caps = np.linspace(e_max, e_min, 20) if e_max > e_min + 1e-6 else [e_min]
    for cap in caps:
        sol = solve_milp(
            supply_arr, 60, 100, fixed_route_cost=pareto_fc, co2e_cap_kg=float(cap) + 1e-6
        )
        if sol["feasible"]:
            pareto_raw.append(
                {
                    "co2e_cap_kg": round(float(cap), 4),
                    "total_cost_cad": sol["total_cost_cad"],
                    "transport_co2e_kg": sol["transport_co2e_kg"],
                    "local_share_pct": sol["local_share_pct"],
                    "active_routes": sol["active_routes"],
                    "savings_vs_external_cad": sol["savings_vs_external_cad"],
                    "diversion_gini": sol["fairness"]["diversion_gini"],
                }
            )
    # Deduplicate Pareto frontier (non-dominated points sorted by CO2e ascending)
    seen: set[tuple[float, float]] = set()
    pareto_points: list[dict[str, Any]] = []
    for pt in sorted(pareto_raw, key=lambda p: (p["transport_co2e_kg"], p["total_cost_cad"])):
        key = (pt["transport_co2e_kg"], pt["total_cost_cad"])
        if key in seen:
            continue
        if pareto_points and pt["total_cost_cad"] >= pareto_points[-1]["total_cost_cad"] - 1e-6:
            continue
        seen.add(key)
        pareto_points.append(pt)

    # 3. Sensitivity to fixed dispatch cost (radius=60km, scale=100%)
    fixed_cost_sensitivity = []
    for f_cost in [0.0, 3.0, 6.0, 12.0, 20.0, 35.0]:
        sol = solve_milp(supply_arr, 60, 100, fixed_route_cost=f_cost)
        fixed_cost_sensitivity.append(
            {
                "fixed_route_cost_cad": f_cost,
                "total_cost_cad": sol["total_cost_cad"],
                "savings_vs_external_cad": sol["savings_vs_external_cad"],
                "active_routes": sol["active_routes"],
                "local_share_pct": sol["local_share_pct"],
                "transport_co2e_kg": sol["transport_co2e_kg"],
            }
        )

    # 4. Fairness analysis at constrained capacity (radius=60km, scale=75%)
    unconstrained_75 = solve_milp(supply_arr, 60, 75, min_site_diversion=None)
    fair_75 = solve_milp(supply_arr, 60, 75, min_site_diversion=0.60)
    fairness_comparison = {
        "scenario": "radius=60km, capacity_scale=75% (binding regional capacity)",
        "cost_only": {
            "total_cost_cad": unconstrained_75["total_cost_cad"],
            "local_share_pct": unconstrained_75["local_share_pct"],
            "transport_co2e_kg": unconstrained_75["transport_co2e_kg"],
            "fairness": unconstrained_75["fairness"],
        },
        "equity_floor_60pct": {
            "feasible": fair_75["feasible"],
            "total_cost_cad": fair_75.get("total_cost_cad"),
            "local_share_pct": fair_75.get("local_share_pct"),
            "transport_co2e_kg": fair_75.get("transport_co2e_kg"),
            "fairness": fair_75.get("fairness"),
            "cost_of_fairness_cad": (
                round(fair_75["total_cost_cad"] - unconstrained_75["total_cost_cad"], 2)
                if fair_75["feasible"]
                else None
            ),
        },
    }

    return {
        "data_origin": "synthetic_network_with_verified_emission_factor",
        "assumptions": {
            "fixed_dispatch_cost_cad_per_active_route": FIXED_DISPATCH_COST_CAD,
            "external_handler_distance_km": EXTERNAL_DISTANCE_KM,
            "transport_ef_kg_co2e_per_tkm": DEFAULT_EF_KG_CO2E_PER_TKM,
            "transport_ef_source": "UK DESNZ GHG Conversion Factors 2025 (All HGVs, average laden)",
        },
        "lp_vs_milp_by_radius": lp_vs_milp,
        "pareto_frontier_60km_100pct_fc20": pareto_points,
        "fixed_cost_sensitivity_60km_100pct": fixed_cost_sensitivity,
        "fairness_analysis": fairness_comparison,
        "baseline_60km_100pct": solve_milp(supply_arr, 60, 100),
    }

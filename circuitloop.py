"""CircuitLoop: Regional PCB scrap forecasting and circular-economy LP allocation.

This module implements an offline, deterministic, and auditable research experiment
combining machine learning (Random Forest forecasting) with operations research
(linear programming via SciPy HiGHS) for regional industrial waste valorization.

All factory locations, hub capacities, fee structures, and weekly production
records are synthetically generated for methodological research.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parent

# Synthetic regional coordinates (km) for 6 electronics factories and 3 regional hubs.
SITES = np.array(
    [[0, 12], [27, 7], [54, 25], [75, 0], [96, 34], [130, 12]],
    dtype=float,
)
HUBS = np.array([[10, 8], [66, 13], [112, 27]], dtype=float)
SITE_LABELS = [f"F0{i + 1}" for i in range(len(SITES))]
HUB_LABELS = ["Hub A", "Hub B", "Hub C"]

# Weekly baseline processing capacities (kg/week) at Hubs A, B, and C.
CAPACITY = np.array([54.0, 76.0, 47.0], dtype=float)

# Road-adjusted distance matrix (km): Euclidean distance * 1.25 circuity factor.
KM = np.linalg.norm(SITES[:, None] - HUBS, axis=2) * 1.25

# Hypothetical unit fees (CAD/kg): contracted external handler vs regional hubs.
EXTERNAL = 2.40
HUB_BASE_FEES = np.array([1.22, 0.91, 1.07], dtype=float)
TRANSPORT_FEE_PER_KM = 0.014
RATE = HUB_BASE_FEES + KM * TRANSPORT_FEE_PER_KM

# Policy scenario grid: maximum trip radius (km) and hub capacity scale (%).
RADII = [20, 40, 60, 90, 180]
SCALES = [50, 75, 100, 125, 150]

FEATURE_NAMES = [
    "site_id",
    "boards",
    "complex_share",
    "weeks_since_service",
]


def simulate(seed: int = 42) -> np.ndarray:
    """Generate 105 weeks x 6 factories (630 rows) of synthetic PCB scrap data.

    Weeks 1-104 contain observed scrap mass (kg). Week 105 reserves the target
    as NaN to represent the upcoming planning horizon.

    Returns
    -------
    np.ndarray
        Array of shape (630, 6) with columns:
        [week, site, boards, complex_share, weeks_since_service, scrap_kg].
    """
    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    for t in range(105):
        for i in range(len(SITES)):
            boards = int(rng.integers(8000, 16001))
            complex_share = round(float(rng.uniform(0.1, 0.9)), 3)
            age = (t + i * 3) % 14
            risk = (
                0.008
                + 0.009 * complex_share
                + 0.007 * (age >= 10)
                + i * 0.001
                + float(rng.normal(0.0, 0.0012))
            )
            prob = float(np.clip(risk, 0.001, 0.999))
            kg = round(int(rng.binomial(boards, prob)) * 0.14, 2)
            rows.append([t + 1, i, boards, complex_share, age, kg if t < 104 else np.nan])
    return np.array(rows, dtype=float)


def forecast(data: np.ndarray) -> tuple[np.ndarray, list[float], list[list[float]]]:
    """Forecast weekly PCB scrap mass using a Random Forest with temporal split.

    Trains on weeks 1-84 (504 rows), evaluates on weeks 85-104 (120 rows),
    and refits on weeks 1-104 (624 rows) to forecast week 105 (6 factories).

    Returns
    -------
    supply : np.ndarray
        Predicted week-105 scrap mass (kg) for each of the 6 factories.
    scores : list[float]
        Held-out MAE (kg per factory-week) for [RandomForest, SiteHistoricalMean].
    series : list[list[float]]
        Aggregated weekly regional totals (weeks 85-104) for [observed, rf, baseline].
    """
    n_sites = len(SITES)
    train, test, future = data[: 84 * n_sites], data[84 * n_sites : -n_sites], data[-n_sites:]
    model = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42)

    def predict(history: np.ndarray, target: np.ndarray) -> np.ndarray:
        model.fit(history[:, 1:5], history[:, 5])
        return model.predict(target[:, 1:5])

    pred = predict(train, test)
    naive = np.tile(train[:, 5].reshape(-1, n_sites).mean(axis=0), 20)
    actual = test[:, 5]

    scores = [float(np.mean(np.abs(actual - p))) for p in (pred, naive)]
    series = [p.reshape(-1, n_sites).sum(axis=1).round(2).tolist() for p in (actual, pred, naive)]
    supply = predict(data[:-n_sites], future).round(2)
    return supply, scores, series


def evaluate_models(data: np.ndarray) -> dict[str, Any]:
    """Compute extended held-out metrics (weeks 85-104) across three forecasters.

    Compares Random Forest, Ridge Regression, and Site Historical Mean on MAE,
    RMSE, R^2, and MAPE, plus per-factory MAE and Random Forest feature importances.
    """
    n_sites = len(SITES)
    train, test = data[: 84 * n_sites], data[84 * n_sites : -n_sites]
    x_train, y_train = train[:, 1:5], train[:, 5]
    x_test, y_test = test[:, 1:5], test[:, 5]

    rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42)
    rf.fit(x_train, y_train)
    rf_pred = rf.predict(x_test)

    ridge = Ridge(alpha=1.0)
    ridge.fit(x_train, y_train)
    ridge_pred = ridge.predict(x_test)

    naive_pred = np.tile(y_train.reshape(-1, n_sites).mean(axis=0), 20)

    def _metrics(y_true: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
        mape = float(np.mean(np.abs((y_true - y_hat) / y_true)) * 100.0)
        return {
            "mae": round(float(mean_absolute_error(y_true, y_hat)), 4),
            "rmse": round(float(root_mean_squared_error(y_true, y_hat)), 4),
            "r2": round(float(r2_score(y_true, y_hat)), 4),
            "mape_pct": round(mape, 2),
        }

    per_site = []
    for i in range(n_sites):
        mask = test[:, 1] == i
        per_site.append(
            {
                "site": SITE_LABELS[i],
                "rf_mae": round(float(mean_absolute_error(y_test[mask], rf_pred[mask])), 3),
                "ridge_mae": round(float(mean_absolute_error(y_test[mask], ridge_pred[mask])), 3),
                "baseline_mae": round(
                    float(mean_absolute_error(y_test[mask], naive_pred[mask])), 3
                ),
                "mean_observed_kg": round(float(np.mean(y_test[mask])), 2),
            }
        )

    importances = {
        name: round(float(val), 4)
        for name, val in zip(FEATURE_NAMES, rf.feature_importances_, strict=True)
    }

    return {
        "random_forest": _metrics(y_test, rf_pred),
        "ridge": _metrics(y_test, ridge_pred),
        "historical_mean": _metrics(y_test, naive_pred),
        "per_site": per_site,
        "feature_importances": importances,
        "test_predictions": {
            "actual": y_test.round(3).tolist(),
            "rf": rf_pred.round(3).tolist(),
            "ridge": ridge_pred.round(3).tolist(),
            "baseline": naive_pred.round(3).tolist(),
        },
    }


def plan(supply: np.ndarray | list[float], radius: float, scale: float) -> dict[str, Any]:
    """Solve the weekly circular-economy allocation LP via SciPy HiGHS.

    Minimizes total treatment and transport cost relative to external disposal:
        min  sum_{i,j} (RATE[i,j] - EXTERNAL) * x[i,j]
        s.t. sum_j x[i,j] <= supply[i]              for all factories i
             sum_i x[i,j] <= CAPACITY[j]*scale/100  for all hubs j
             x[i,j] = 0                             if KM[i,j] > radius
             x[i,j] >= 0

    Parameters
    ----------
    supply : array-like of shape (6,)
        Nonnegative finite predicted scrap mass (kg) per factory.
    radius : float
        Nonnegative finite maximum road trip distance (km).
    scale : float
        Nonnegative finite hub capacity scaling percentage (e.g., 100 for baseline).

    Returns
    -------
    dict
        {"flow": 6x3 nested list of kg flows, "savings": weekly CAD savings}.
    """
    supply_arr = np.asarray(supply, dtype=float)
    if (
        supply_arr.shape != (len(SITES),)
        or not np.isfinite(supply_arr).all()
        or float(np.min(supply_arr)) < 0.0
    ):
        raise ValueError("Expected six finite nonnegative masses")
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("Radius must be a finite nonnegative number")
    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError("Capacity scale must be a finite nonnegative number")

    n_sites, n_hubs = KM.shape
    cap = CAPACITY * (float(scale) / 100.0)
    constraints = np.vstack(
        (
            np.kron(np.eye(n_sites), np.ones((1, n_hubs))),
            np.tile(np.eye(n_hubs), n_sites),
        )
    )
    result = linprog(
        (RATE - EXTERNAL).ravel(),
        A_ub=constraints,
        b_ub=np.r_[supply_arr, cap],
        bounds=[(0.0, None if d <= radius else 0.0) for d in KM.flat],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)

    flow = result.x.reshape(n_sites, n_hubs)
    flow = np.where(np.abs(flow) < 1e-12, 0.0, flow)
    savings = round(max(0.0, float(-result.fun)), 2)
    return {"flow": flow.round(5).tolist(), "savings": savings}


def build(output_root: Path | None = None) -> dict[str, Any]:
    """Run the full simulation, forecasting, LP optimization, and dashboard build."""
    out = output_root or ROOT
    data = simulate()
    supply, scores, series = forecast(data)
    eval_summary = evaluate_models(data)

    csv_path = out / "factory_weeks.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["week", "site", "boards", "complex_share", "weeks_since_service", "scrap_kg"]
        )
        for week, site, boards, mix, age, kg in data:
            writer.writerow(
                [int(week), int(site), int(boards), mix, int(age), "" if np.isnan(kg) else kg]
            )

    plans = {f"{r}-{s}": plan(supply, r, s) for r in RADII for s in SCALES}
    bundle: dict[str, Any] = {
        "supply": supply.tolist(),
        "scores": [round(s, 4) for s in scores],
        "series": series,
        "caps": CAPACITY.tolist(),
        "external": EXTERNAL,
        "hub_base_fees": HUB_BASE_FEES.tolist(),
        "transport_fee_per_km": TRANSPORT_FEE_PER_KM,
        "sites": SITES.tolist(),
        "hubs": HUBS.tolist(),
        "km": KM.round(3).tolist(),
        "rates": RATE.round(4).tolist(),
        "radii": RADII,
        "scales": SCALES,
        "metrics": {
            "random_forest": eval_summary["random_forest"],
            "ridge": eval_summary["ridge"],
            "historical_mean": eval_summary["historical_mean"],
            "feature_importances": eval_summary["feature_importances"],
        },
        "plans": plans,
    }

    payload = json.dumps(bundle, allow_nan=False, indent=2)
    (out / "results.json").write_text(payload + "\n", encoding="utf-8")

    template_path = out / "templates" / "dashboard.html.in"
    if template_path.exists():
        docs_dir = out / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / ".nojekyll").write_text("", encoding="utf-8")
        template = template_path.read_text(encoding="utf-8")
        (docs_dir / "index.html").write_text(
            template.replace("__DATA__", payload),
            encoding="utf-8",
        )

    print("MAE (forest, baseline):", [round(s, 4) for s in scores])
    print("Week-105 forecast (kg):", supply.tolist(), "Total:", round(float(supply.sum()), 2))
    print("Baseline scenario (40 km, 100%):", plans["40-100"])
    return bundle


if __name__ == "__main__":
    build()

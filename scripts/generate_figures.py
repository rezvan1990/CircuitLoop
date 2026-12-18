"""Generate publication-quality Matplotlib figures for CircuitLoop documentation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
ASSETS = ROOT / "docs" / "assets"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def _load(name: str) -> dict:
    return json.loads((PROCESSED / name).read_text(encoding="utf8"))


def fig1_ml_benchmark_and_shap(fc: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    order = fc["model_ranking_by_test_mae"]
    names = [fc["models"][k]["display_name"] for k in order]
    maes = [fc["models"][k]["test_metrics"]["mae_kg"] for k in order]
    r2s = [fc["models"][k]["test_metrics"]["r2"] for k in order]
    colors = ["#0f766e", "#14b8a6", "#2563eb", "#64748b", "#94a3b8"]

    y_pos = np.arange(len(names))
    bars = ax1.barh(y_pos, maes, color=colors, height=0.58)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlabel("Held-Out Test MAE (kg / factory-week, Weeks 85–104)")
    ax1.set_title("A. 5-Model Temporal Benchmark (Synthetic Data)")
    ax1.set_xlim(0, max(maes) * 1.28)
    for bar, mae, r2 in zip(bars, maes, r2s, strict=True):
        ax1.text(
            mae + 0.14,
            bar.get_y() + bar.get_height() / 2,
            f"{mae:.2f} kg  (R²={r2:.3f})",
            va="center",
            fontsize=8.8,
            color="#1e293b",
        )

    feats = list(fc["shap"]["mean_abs_shap_kg"].keys())
    feats_sorted = sorted(feats, key=lambda f: fc["shap"]["mean_abs_shap_kg"][f], reverse=True)
    perm_vals = [fc["feature_importance"]["best_model"][f]["mean_mae_increase_kg"] for f in feats_sorted]
    shap_vals = [fc["shap"]["mean_abs_shap_kg"][f] for f in feats_sorted]
    x = np.arange(len(feats_sorted))
    w = 0.36
    ax2.bar(x - w / 2, shap_vals, width=w, color="#0f766e", label="Mean |SHAP| (kg)")
    ax2.bar(x + w / 2, perm_vals, width=w, color="#f59e0b", label="Permutation MAE Increase (kg)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(feats_sorted, rotation=15, ha="right")
    ax2.set_ylabel("Attribution Magnitude (kg)")
    ax2.set_title(f"B. Explainability ({fc['shap']['display_name']}: SHAP & Permutation)")
    ax2.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(ASSETS / "fig1_ml_benchmark_and_shap.png")
    plt.close(fig)


def fig2_forecast_uncertainty_errors(fc: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ws = fc["weekly_series"]
    weeks = ws["weeks"]
    ax1.fill_between(
        weeks,
        ws["regional_lower_90_kg"],
        ws["regional_upper_90_kg"],
        color="#99f6e4",
        alpha=0.45,
        label="90% Conformal Band (regional sum)",
    )
    ax1.plot(weeks, ws["observed_kg"], "o-", color="#0f172a", lw=2.0, ms=4, label="Observed (synthetic)")
    ax1.plot(
        weeks,
        ws["best_model_kg"],
        "s--",
        color="#0f766e",
        lw=1.8,
        ms=4,
        label=f"{fc['models'][fc['best_model']]['display_name']} (best)",
    )
    ax1.plot(
        weeks,
        ws["historical_mean_kg"],
        ":",
        color="#94a3b8",
        lw=1.8,
        label="Historical Mean Baseline",
    )
    ax1.set_xlabel("Planning Week (Held-Out Window)")
    ax1.set_ylabel("Regional Weekly Scrap Total (kg)")
    cov = fc["uncertainty"]["empirical_test_coverage_pct"]
    ax1.set_title(f"A. Regional Forecast & 90% Intervals (Empirical Coverage: {cov:.1f}%)")
    ax1.legend(fontsize=8, frameon=True)

    per_site = fc["error_analysis"]["per_site"]
    sites = list(per_site.keys())
    maes = [per_site[s]["mae_kg"] for s in sites]
    biases = [per_site[s]["bias_kg"] for s in sites]
    x = np.arange(len(sites))
    ax2.bar(x - 0.18, maes, width=0.35, color="#2563eb", label="Site MAE (kg)")
    ax2.bar(x + 0.18, biases, width=0.35, color="#dc2626", alpha=0.8, label="Mean Bias (Pred − Obs, kg)")
    ax2.axhline(0, color="#334155", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sites)
    ax2.set_ylabel("Error (kg / week)")
    ax2.set_title("B. Per-Factory Residual & Bias Analysis (Weeks 85–104)")
    ax2.legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(ASSETS / "fig2_forecast_uncertainty_errors.png")
    plt.close(fig)


def fig3_milp_pareto_fairness(milp: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    pts = milp["pareto_frontier_60km_100pct_fc20"]
    co2s = [p["transport_co2e_kg"] for p in pts]
    costs = [p["total_cost_cad"] for p in pts]
    routes = [p["active_routes"] for p in pts]

    ax1.plot(co2s, costs, "o-", color="#0f766e", lw=2.2, ms=7)
    for c_val, cost_val, r_val in zip(co2s, costs, routes, strict=True):
        ax1.annotate(
            f"{r_val} routes\nCAD {cost_val:.1f}",
            (c_val, cost_val),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
            color="#1e293b",
        )
    ax1.set_xlabel("Weekly Transport Emissions (kg CO₂e, UK DESNZ 2025 HGV factor)")
    ax1.set_ylabel("Total Weekly Network Cost (CAD, incl. fixed dispatch)")
    ax1.set_title("A. MILP Cost vs. Transport CO₂e Pareto Frontier (r=60km, F=20 CAD)")

    fa = milp["fairness_analysis"]
    sites = list(fa["cost_only"]["fairness"]["site_diversion_pct"].keys())
    c_only = [fa["cost_only"]["fairness"]["site_diversion_pct"][s] for s in sites]
    eq_fl = [fa["equity_floor_60pct"]["fairness"]["site_diversion_pct"][s] for s in sites]
    x = np.arange(len(sites))
    w = 0.36
    ax2.bar(x - w / 2, c_only, width=w, color="#64748b", label="Cost-Only MILP (Gini=0.186)")
    ax2.bar(x + w / 2, eq_fl, width=w, color="#0f766e", label="Equity-Floor >=60% (+4.04 CAD, Gini=0.106)")
    ax2.axhline(60, color="#d97706", ls="--", lw=1.2, label="60% Fairness Floor")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sites)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Factory Regional Diversion (%)")
    ax2.set_title("B. Spatial Fairness Under Binding Capacity (r=60km, 75% Cap.)")
    ax2.legend(fontsize=8, frameon=True, loc="lower left")

    fig.tight_layout()
    fig.savefig(ASSETS / "fig3_milp_pareto_fairness.png")
    plt.close(fig)


def fig4_quebec_bsl_regional(qc: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    mrcs = qc["mrcs"]
    names = [m["mrc"] for m in mrcs]
    inside = [m["inside_t"] for m in mrcs]
    outside = [m["outside_t"] for m in mrcs]
    y = np.arange(len(names))

    ax1.barh(y, inside, color="#15803d", label="Disposed Inside MRC (t)")
    ax1.barh(y, outside, left=inside, color="#ea580c", label="Exported Outside MRC (t)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlabel("2023 ICI Disposed Tonnage (metric tonnes, Real MELCCFP Data)")
    ax1.set_title("A. Bas-Saint-Laurent 8-MRC ICI Disposal (29,816 t total)")
    ax1.legend(fontsize=8.5, frameon=True)

    comp = qc["audit_2000t_comparison"]
    exp_mrcs = list(comp["equity_policy_t"].keys())
    vol_vals = [comp["volume_policy_t"][m] for m in exp_mrcs]
    eq_vals = [comp["equity_policy_t"][m] for m in exp_mrcs]
    x = np.arange(len(exp_mrcs))
    w = 0.36
    ax2.bar(x - w / 2, vol_vals, width=w, color="#475569", label="Volume-First Policy")
    ax2.bar(x + w / 2, eq_vals, width=w, color="#0f766e", label="Proportional Equity Policy (21.3% each)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(exp_mrcs, rotation=15, ha="right")
    ax2.set_ylabel("Hypothetical Audit Coverage (tonnes / yr)")
    ax2.set_title("B. Shared Regional Audit Allocation (2,000 t/yr Hypothetical)")
    ax2.legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(ASSETS / "fig4_quebec_bsl_regional.png")
    plt.close(fig)


def fig5_environmental_scenarios(env: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ts = env["transport_ghg_sensitivity"]
    labels = [
        "UK DESNZ\nArticulated",
        "UK DESNZ\nAll HGVs",
        "US EPA\nMHD Truck",
        "UK DESNZ\nRigid HGV",
    ]
    keys = [
        "uk_desnz_2025_artic_avg",
        "uk_desnz_2025_all_hgv_avg",
        "us_epa_2025_mhd_truck",
        "uk_desnz_2025_rigid_avg",
    ]
    opt_vals = [ts[k]["optimized_one_way_kg_co2e"] for k in keys]
    ext_vals = [ts[k]["external_only_one_way_kg_co2e"] for k in keys]
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, ext_vals, width=w, color="#94a3b8", label="External-Only Baseline (180 km)")
    ax1.bar(x + w / 2, opt_vals, width=w, color="#0f766e", label="MILP Regional Routing (60 km)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Estimated Weekly Transport GHG (kg CO₂e)")
    ax1.set_title("A. Transport CO₂e Sensitivity (Verified 2025 Factors)")
    ax1.legend(fontsize=8.5, frameon=True)

    en = env["energy_consumption_scenarios_parametric"]
    s_labels = ["Low\n(0.35 kWh/kg)", "Baseline\n(0.65 kWh/kg)", "High\n(1.10 kWh/kg)"]
    s_keys = [
        "low_energy_manual_dismantling",
        "baseline_mechanical_separation",
        "high_energy_fine_milling",
    ]
    kwhs = [en[k]["weekly_electricity_kwh"] for k in s_keys]
    bars = ax2.bar(s_labels, kwhs, color=["#14b8a6", "#0f766e", "#0f172a"], width=0.52)
    ax2.set_ylabel("Estimated Weekly Hub Electricity (kWh)")
    ax2.set_title("B. Parametric Processing Energy Scenarios (Assumptions)")
    for b, val in zip(bars, kwhs, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, val + 3, f"{val:.1f} kWh", ha="center", fontsize=9)
    ax2.set_ylim(0, max(kwhs) * 1.18)

    fig.tight_layout()
    fig.savefig(ASSETS / "fig5_environmental_scenarios.png")
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig1_ml_benchmark_and_shap(_load("forecasting_results.json"))
    fig2_forecast_uncertainty_errors(_load("forecasting_results.json"))
    fig3_milp_pareto_fairness(_load("milp_results.json"))
    fig4_quebec_bsl_regional(_load("regional_quebec_results.json"))
    fig5_environmental_scenarios(_load("environmental_results.json"))
    print("Generated 5 publication figures in docs/assets/.")


if __name__ == "__main__":
    main()

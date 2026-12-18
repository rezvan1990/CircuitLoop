"""Generate publication-quality matplotlib figures from CircuitLoop experimental outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import circuitloop as c

ASSETS = Path(__file__).resolve().parent.parent / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    }
)

TEAL = "#0f3a33"
EMERALD = "#117a6b"
CORAL = "#e66c3c"
AMBER = "#d97706"
SLATE = "#64748b"
BLUE = "#2563eb"


def make_fig1(data: np.ndarray, eval_out: dict) -> None:
    """Figure 1: Held-out forecasting time series, model comparison, and feature importances."""
    weeks = np.arange(85, 105)
    preds = eval_out["test_predictions"]
    obs_wk = np.array(preds["actual"]).reshape(-1, 6).sum(axis=1)
    rf_wk = np.array(preds["rf"]).reshape(-1, 6).sum(axis=1)
    ridge_wk = np.array(preds["ridge"]).reshape(-1, 6).sum(axis=1)
    base_wk = np.array(preds["baseline"]).reshape(-1, 6).sum(axis=1)

    fig = plt.figure(figsize=(13.4, 4.6), dpi=300, constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.85, 1.0, 1.05])

    # Panel A: Regional weekly time series
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(weeks, obs_wk, color=TEAL, lw=2.3, marker="o", ms=3.8, label="Observed (synthetic)")
    ax0.plot(weeks, rf_wk, color=CORAL, lw=2.1, marker="s", ms=3.4, label="Random Forest")
    ax0.plot(weeks, ridge_wk, color=BLUE, lw=1.6, ls="-.", label="Ridge Regression")
    ax0.plot(weeks, base_wk, color=SLATE, lw=1.6, ls="--", label="Site Historical Mean")
    ax0.set_title("A. Regional Scrap (Weeks 85–104)")
    ax0.set_xlabel("Planning Week")
    ax0.set_ylabel("Total Regional Scrap (kg / week)")
    ax0.set_xticks([85, 89, 93, 97, 101, 104])
    ax0.grid(True, alpha=0.8)
    ax0.spines[["top", "right"]].set_visible(False)
    ax0.legend(
        frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=8.5, loc="upper right"
    )

    # Panel B: Per-factory-week MAE & RMSE
    ax1 = fig.add_subplot(gs[1])
    models = ["Random\nForest", "Ridge\nReg.", "Historical\nMean"]
    maes = [
        eval_out["random_forest"]["mae"],
        eval_out["ridge"]["mae"],
        eval_out["historical_mean"]["mae"],
    ]
    rmses = [
        eval_out["random_forest"]["rmse"],
        eval_out["ridge"]["rmse"],
        eval_out["historical_mean"]["rmse"],
    ]
    x = np.arange(len(models))
    w = 0.36
    b1 = ax1.bar(x - w / 2, maes, width=w, color=EMERALD, label="MAE (kg)")
    b2 = ax1.bar(x + w / 2, rmses, width=w, color="#94a3b8", label="RMSE (kg)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.18,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color=TEAL,
            )
    ax1.set_title("B. Held-Out Error (n = 120)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=8.5)
    ax1.set_ylabel("Error (kg / factory-week)")
    ax1.set_ylim(0, max(rmses) * 1.2)
    ax1.grid(True, axis="y", alpha=0.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel C: RF Feature Importances
    ax2 = fig.add_subplot(gs[2])
    fi = eval_out["feature_importances"]
    labels_map = {
        "boards": "Planned boards",
        "complex_share": "Complex share",
        "weeks_since_service": "Weeks since\nservice",
        "site_id": "Factory ID",
    }
    items = sorted(fi.items(), key=lambda kv: kv[1])
    y_pos = np.arange(len(items))
    vals = [v * 100 for _, v in items]
    lbls = [labels_map[k] for k, _ in items]
    bars = ax2.barh(y_pos, vals, color=TEAL, height=0.55)
    for bar, v in zip(bars, vals, strict=True):
        ax2.text(
            v + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=TEAL,
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(lbls, fontsize=8.5)
    ax2.set_xlabel("Gini Importance (%)")
    ax2.set_title("C. RF Feature Importance")
    ax2.set_xlim(0, max(vals) * 1.28)
    ax2.grid(True, axis="x", alpha=0.8)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.savefig(ASSETS / "fig1_forecast_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(supply: np.ndarray) -> None:
    """Figure 2: 25-scenario LP savings heatmap and radius-vs-capacity sensitivity curves."""
    sav_mat = np.zeros((len(c.RADII), len(c.SCALES)))
    pct_mat = np.zeros((len(c.RADII), len(c.SCALES)))
    total_supply = float(np.sum(supply))

    for ri, r in enumerate(c.RADII):
        for si, s in enumerate(c.SCALES):
            p = c.plan(supply, r, s)
            sav_mat[ri, si] = p["savings"]
            pct_mat[ri, si] = 100.0 * float(np.sum(p["flow"])) / total_supply

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(11.8, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    im = ax0.imshow(sav_mat, cmap="YlGn", aspect="auto", vmin=30, vmax=180)
    ax0.set_xticks(np.arange(len(c.SCALES)))
    ax0.set_xticklabels([f"{s}%" for s in c.SCALES])
    ax0.set_yticks(np.arange(len(c.RADII)))
    ax0.set_yticklabels([f"{r} km" for r in c.RADII])
    ax0.set_xlabel("Regional Hub Capacity Scale")
    ax0.set_ylabel("Maximum Trip Radius")
    ax0.set_title("A. Weekly Fee Savings (CAD) Across 25 LP Scenarios")

    for ri in range(len(c.RADII)):
        for si in range(len(c.SCALES)):
            v = sav_mat[ri, si]
            pct = pct_mat[ri, si]
            txt_color = "#ffffff" if v > 135 else TEAL
            ax0.text(
                si,
                ri,
                f"CAD {v:.1f}\n({pct:.0f}%)",
                ha="center",
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color=txt_color,
            )
    cbar = fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
    cbar.set_label("Weekly Savings (CAD)", fontsize=9)

    style_map = {
        75: (SLATE, "--", "o", "75% Hub Capacity"),
        100: (TEAL, "-", "s", "100% Hub Capacity (Baseline)"),
        125: (CORAL, "-.", "^", "125% Hub Capacity (+25% Expansion)"),
    }
    for s_val, (col, ls, mk, lbl) in style_map.items():
        si = c.SCALES.index(s_val)
        ax1.plot(c.RADII, sav_mat[:, si], color=col, ls=ls, marker=mk, lw=2.2, ms=6, label=lbl)

    s_40_100 = sav_mat[c.RADII.index(40), c.SCALES.index(100)]
    s_60_100 = sav_mat[c.RADII.index(60), c.SCALES.index(100)]
    s_40_125 = sav_mat[c.RADII.index(40), c.SCALES.index(125)]
    ax1.annotate(
        f"60 km / 100%: CAD {s_60_100:.2f}\n(100% regional intake)",
        xy=(60, s_60_100),
        xytext=(78, s_60_100 - 24),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.2},
        fontsize=8.3,
        fontweight="bold",
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f0fdf4", "ec": EMERALD, "lw": 0.9},
    )
    ax1.annotate(
        f"40 km / 125%: CAD {s_40_125:.2f}\n(only +CAD {s_40_125 - s_60_100:.2f}/wk vs 60 km)",
        xy=(40, s_40_125),
        xytext=(68, s_40_125 - 52),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2},
        fontsize=8.2,
        color="#9a3412",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fff7ed", "ec": CORAL, "lw": 0.9},
    )
    ax1.scatter([40], [s_40_100], color=AMBER, s=65, zorder=5)
    ax1.set_title("B. Reach Extension vs Capacity Expansion Trade-Off")
    ax1.set_xlabel("Maximum Trip Radius (km)")
    ax1.set_ylabel("Weekly Fee Savings vs External Handling (CAD)")
    ax1.set_xticks(c.RADII)
    ax1.set_ylim(35, 185)
    ax1.grid(True, alpha=0.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(
        frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=8.5, loc="lower right"
    )

    fig.tight_layout()
    fig.savefig(ASSETS / "fig2_optimization_surface.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(supply: np.ndarray) -> None:
    """Figure 3: Spatial factory-to-hub flow comparison (40 km vs 60 km at 100% capacity)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=300, sharex=True, sharey=True)
    scenarios = [
        (40, 100, "A. Baseline Reach: 40 km · 100% Capacity"),
        (60, 100, "B. Extended Reach: 60 km · 100% Capacity"),
    ]

    # Custom label offsets so zero labels overlap nodes or edges
    edge_offsets = {
        (0, 0): (-2.0, 4.5),
        (1, 0): (2.5, 4.2),
        (2, 1): (-7.5, 1.0),
        (3, 1): (8.5, -0.5),
        (4, 1): (-6.0, 2.0),
        (4, 2): (4.0, 3.8),
        (5, 2): (8.5, 1.5),
    }
    hub_label_offsets = {
        0: (0.0, -5.8, "center", "top"),
        1: (6.0, -0.5, "left", "center"),
        2: (3.0, 5.2, "left", "bottom"),
    }

    for ax, (radius, scale, title) in zip(axes, scenarios, strict=True):
        p = c.plan(supply, radius, scale)
        flow = np.array(p["flow"])
        local = float(flow.sum())
        ext_total = float(supply.sum()) - local

        for i, pt in enumerate(c.SITES):
            for j, hb in enumerate(c.HUBS):
                if c.KM[i, j] <= radius:
                    ax.plot(
                        [pt[0], hb[0]], [pt[1], hb[1]], color="#cbd5e1", ls="--", lw=1.0, zorder=1
                    )

        for i, pt in enumerate(c.SITES):
            for j, hb in enumerate(c.HUBS):
                kg = flow[i, j]
                if kg > 0.01:
                    lw = 1.6 + kg / 6.5
                    ax.plot(
                        [pt[0], hb[0]], [pt[1], hb[1]], color=EMERALD, lw=lw, alpha=0.88, zorder=2
                    )
                    dx, dy = edge_offsets.get((i, j), (0.0, 2.2))
                    mx, my = (pt[0] + hb[0]) / 2 + dx, (pt[1] + hb[1]) / 2 + dy
                    ax.text(
                        mx,
                        my,
                        f"{kg:.1f} kg",
                        ha="center",
                        va="center",
                        fontsize=7.6,
                        fontweight="bold",
                        color=TEAL,
                        bbox={
                            "boxstyle": "round,pad=0.2",
                            "fc": "#ffffff",
                            "ec": "#cbd5e1",
                            "lw": 0.6,
                        },
                        zorder=4,
                    )

        for j, hb in enumerate(c.HUBS):
            used = float(flow[:, j].sum())
            cap = float(c.CAPACITY[j] * scale / 100.0)
            is_full = used >= cap * 0.99
            col = AMBER if is_full else TEAL
            ax.scatter(
                [hb[0]],
                [hb[1]],
                marker="s",
                s=240,
                color=col,
                edgecolors="#ffffff",
                lw=1.5,
                zorder=5,
            )
            ax.text(
                hb[0],
                hb[1],
                "ABC"[j],
                ha="center",
                va="center",
                color="#d4f58c",
                fontweight="bold",
                fontsize=9.5,
                zorder=6,
            )
            dx, dy, ha, va = hub_label_offsets[j]
            ax.text(
                hb[0] + dx,
                hb[1] + dy,
                f"Hub {'ABC'[j]}: {used:.1f}/{cap:.0f} kg" + (" (FULL)" if is_full else ""),
                ha=ha,
                va=va,
                fontsize=7.6,
                fontweight="bold",
                color=col,
                bbox={"boxstyle": "round,pad=0.18", "fc": "#ffffff", "alpha": 0.85, "ec": "none"},
            )

        for i, pt in enumerate(c.SITES):
            ext_i = max(0.0, float(supply[i] - flow[i].sum()))
            edge = CORAL if ext_i > 0.05 else EMERALD
            ax.scatter(
                [pt[0]],
                [pt[1]],
                marker="o",
                s=195,
                color="#ffffff",
                edgecolors=edge,
                lw=2.3,
                zorder=5,
            )
            ax.text(
                pt[0],
                pt[1],
                f"F{i + 1}",
                ha="center",
                va="center",
                color=TEAL,
                fontweight="bold",
                fontsize=8.5,
                zorder=6,
            )
            if ext_i > 0.05:
                ax.text(
                    pt[0],
                    pt[1] - 5.2,
                    f"External: {ext_i:.2f} kg",
                    ha="center",
                    va="top",
                    fontsize=7.6,
                    fontweight="bold",
                    color=CORAL,
                )

        ax.set_title(
            f"{title}\nRegional: {local:.2f} kg ({100 * local / supply.sum():.1f}%) · "
            f"External: {ext_total:.2f} kg · Savings: CAD {p['savings']:.2f}/wk",
            fontsize=9.5,
        )
        ax.set_xlabel("Synthetic Regional Easting (km)")
        ax.set_xlim(-14, 152)
        ax.set_ylim(-10, 44)
        ax.grid(True, alpha=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Synthetic Regional Northing (km)")
    fig.tight_layout()
    fig.savefig(ASSETS / "fig3_network_allocation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = c.simulate()
    supply, _, _ = c.forecast(data)
    eval_out = c.evaluate_models(data)
    make_fig1(data, eval_out)
    make_fig2(supply)
    make_fig3(supply)
    print("Generated 3 publication-quality figures in", ASSETS)


if __name__ == "__main__":
    main()

# CircuitLoop

**Machine learning and operations research for industrial waste forecasting, circular economy optimization, and sustainable regional development.**

[![CI](https://github.com/rezvan1990/CircuitLoop/actions/workflows/ci.yml/badge.svg)](https://github.com/rezvan1990/CircuitLoop/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-117a6b?logo=github)](https://rezvan1990.github.io/CircuitLoop/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f3a33.svg)](LICENSE)
[![Dataset: Synthetic](https://img.shields.io/badge/Dataset-Synthetic%20(Disclosed)-d97706.svg)](#dataset-description)

**Documentation:** **English** · [Français](README.fr.md) | **Live Interactive Dashboard:** [rezvan1990.github.io/CircuitLoop](https://rezvan1990.github.io/CircuitLoop/) | **Artifacts:** [Synthetic CSV](factory_weeks.csv) · [25 Precomputed LP Plans](results.json)

---

## 1. Project Overview

**CircuitLoop** is a reproducible, end-to-end research prototype at the intersection of **industrial engineering**, **machine learning**, **operations research**, **circular economy**, and **sustainable regional development**.

It investigates a concrete territorial planning question:

> *Under what spatial reach and capacity conditions can six regional electronics manufacturing plants keep more printed circuit board (PCB) assembly scrap within a shared regional valorization network—without expanding existing processing hubs?*

Rather than treating waste prediction and logistics optimization as separate silos, CircuitLoop couples a **temporal machine-learning forecasting pipeline** with a **linear programming (LP) network allocation model** and exposes all 25 policy scenarios through an **offline-capable, bilingual (EN/FR) interactive decision-support dashboard**.

> **Synthetic Data Disclosure:** All factory coordinates, weekly production records, scrap volumes, processing hub capacities, and CAD/kg fee structures in this repository are **100% synthetic** and generated deterministically (`seed = 42`). No proprietary industrial records are used, and simulated fee savings do not claim real-world waste reduction or emissions abatement.

---

## 2. Research Objectives

1. **Predict short-horizon industrial scrap generation** using only planning-time operational variables (factory identity, planned board volume, product complexity share, and equipment maintenance age) under a strict temporal train/test split.
2. **Formulate and solve a regional circular-economy allocation model** that balances hub processing fees, distance-dependent transport costs, hub capacity bottlenecks, maximum trip radii, and external disposal fallback.
3. **Quantify the policy trade-off between territorial coordination and capital expansion**—comparing whether extending cooperative transport reach (e.g., 40 km → 60 km) achieves comparable regional retention and cost savings to expanding physical hub capacity (+25%).
4. **Deliver a transparent, auditable, bilingual decision-support interface** so researchers, regional planners, and industrial stakeholders can inspect every flow, bottleneck, and sensitivity scenario directly in a browser.

---

## 3. Methodology

CircuitLoop follows a two-stage **Predict-then-Optimize** research pipeline:

1. **Stage 1 — Temporal Waste Forecasting (`circuitloop.forecast`, `circuitloop.evaluate_models`):**
   - **Temporal split:** Weeks 1–84 (504 factory-weeks) for training; Weeks 85–104 (120 factory-weeks) held out strictly in time for evaluation; refit on Weeks 1–104 (624 rows) to generate the operational Week 105 forecast for all six factories.
   - **Primary model:** `RandomForestRegressor` (150 trees, `min_samples_leaf=3`, `random_state=42`) capturing nonlinear interactions between production volume, product complexity, and the maintenance threshold (`weeks_since_service >= 10`).
   - **Benchmarks:** `Ridge(alpha=1.0)` linear regression baseline and a per-factory historical mean baseline.
2. **Stage 2 — Linear Programming Allocation (`circuitloop.plan`):**
   - Takes the Week 105 predicted supply vector $s \in \mathbb{R}_{\ge 0}^6$ and solves a continuous transportation-with-fallback LP using **SciPy HiGHS** across a $5 \times 5$ policy grid of maximum trip radii $R \in \{20, 40, 60, 90, 180\}\text{ km}$ and hub capacity scales $\alpha \in \{50, 75, 100, 125, 150\}\%$.

---

## 4. Mathematical Optimization Model

### Sets and Indices
- $I = \{1, \dots, 6\}$: Regional electronics factories ($\text{F01}$–$\text{F06}$).
- $J = \{1, 2, 3\}$: Regional PCB processing hubs ($\text{Hub A, Hub B, Hub C}$).

### Parameters
- $s_i \ge 0$: Forecasted weekly PCB scrap mass (kg) at factory $i \in I$ (Week 105).
- $C_j > 0$: Baseline weekly processing capacity (kg/week) at hub $j \in J$, with $C = (54, 76, 47)\text{ kg}$.
- $\alpha \ge 0$: Capacity scaling factor (% of baseline, $\alpha / 100$).
- $d_{ij} = 1.25 \cdot \|p_i - q_j\|_2$: Road-adjusted distance (km) between factory $i$ and hub $j$.
- $R \ge 0$: Maximum permitted regional transport radius (km).
- $c_j^{\text{hub}} \in \{1.22, 0.91, 1.07\}$: Hub unit processing fee (CAD/kg).
- $c^{\text{km}} = 0.014$: Distance-dependent transport rate (CAD/kg/km).
- $c_{ij} = c_j^{\text{hub}} + c^{\text{km}} d_{ij}$: Combined regional unit cost (CAD/kg) from factory $i$ to hub $j$.
- $c^{\text{ext}} = 2.40$: External contracted handling fee (CAD/kg, uncapacitated fallback).

### Decision Variables
- $x_{ij} \ge 0$: Weekly scrap mass (kg) shipped from factory $i$ to regional hub $j$.
- $e_i \ge 0$: Residual weekly scrap mass (kg) at factory $i$ sent to external handling.

### Formulation
$$
\min_{x, e} \quad Z = \sum_{i \in I} \sum_{j \in J} c_{ij} x_{ij} + c^{\text{ext}} \sum_{i \in I} e_i
$$

Subject to:
$$
\begin{aligned}
\sum_{j \in J} x_{ij} + e_i &= s_i && \forall i \in I && \text{(mass conservation)} \\
\sum_{i \in I} x_{ij} &\le \frac{\alpha}{100} C_j && \forall j \in J && \text{(regional hub capacity)} \\
x_{ij} &= 0 && \forall (i,j) : d_{ij} > R && \text{(maximum trip radius)} \\
x_{ij},\, e_i &\ge 0 && \forall i \in I,\, j \in J && \text{(nonnegativity)}
\end{aligned}
$$

Substituting $e_i = s_i - \sum_{j \in J} x_{ij}$ eliminates $e_i$ and yields the equivalent cost-reduction form solved directly by `scipy.optimize.linprog(..., method="highs")`:

$$
\max_{x} \quad \text{Savings} = \sum_{i \in I} \sum_{j \in J} \left(c^{\text{ext}} - c_{ij}\right) x_{ij}
\qquad \text{s.t.} \quad \sum_{j \in J} x_{ij} \le s_i,\; \sum_{i \in I} x_{ij} \le \frac{\alpha}{100} C_j,\; 0 \le x_{ij} \le U_{ij}(R)
$$

where $U_{ij}(R) = \infty$ if $d_{ij} \le R$ and $0$ otherwise. Any link where $c_{ij} > c^{\text{ext}}$ naturally receives zero flow at optimality.

---

## 5. System Architecture

```mermaid
flowchart LR
    A[Synthetic Data Generator<br/>circuitloop.simulate<br/>seed=42 · 630 factory-weeks] --> B[factory_weeks.csv]
    A --> C[Temporal Split<br/>Train: W1–W84 · Test: W85–W104]
    C --> D[ML Forecasting & Benchmarks<br/>Random Forest · Ridge · Mean]
    D --> E[Week 105 Supply Vector<br/>160.99 kg across F01–F06]
    E --> F[LP Allocation Solver<br/>SciPy HiGHS · 5x5 Policy Grid]
    F --> G[results.json<br/>25 Optimal Plans + Metrics]
    G --> H[Matplotlib Figures<br/>scripts/generate_figures.py]
    G --> I[Static Bilingual Dashboard<br/>templates/dashboard.html.in -> docs/index.html]
    I --> J[GitHub Pages Live Demo<br/>EN / FR · SVG Network · CSV Export]
```

---

## 6. Dataset Description

> **Important:** The dataset (`factory_weeks.csv`) is **100% synthetic**, designed to provide a transparent, privacy-safe, and reproducible benchmark for coupled ML + OR regional waste planning.

- **Dimensions:** 630 rows (105 weeks × 6 factories) × 6 columns. Weeks 1–104 (624 rows) contain simulated observations; Week 105 (6 rows) reserves `scrap_kg` as empty/NaN for forward planning.
- **Columns:**
  - `week` (1–105): Planning week index.
  - `site` (0–5): Zero-based factory identifier (`0 = F01` through `5 = F06`).
  - `boards` (8,000–16,000): Planned weekly PCB assembly volume.
  - `complex_share` (0.100–0.900): Share of high-complexity multi-layer assemblies.
  - `weeks_since_service` (0–13): Periodic 14-week equipment maintenance cycle, staggered by factory.
  - `scrap_kg`: Simulated reject mass drawn from a binomial defect process ($0.14\text{ kg}$ per rejected board) whose defect probability depends on `complex_share`, a step increase when `weeks_since_service >= 10`, a small site effect, and Gaussian noise ($\sigma = 0.0012$).

---

## 7. Experimental Results

All results below are **measured directly** by running `python circuitloop.py` with `seed = 42`.

### 7.1 Forecasting Benchmark (Held-Out Weeks 85–104, $n = 120$ Factory-Weeks)

| Model | MAE (kg) | RMSE (kg) | $R^2$ | MAPE (%) |
|---|---:|---:|---:|---:|
| **Random Forest (150 trees)** | **2.86** (2.8594) | **3.66** (3.6623) | **0.8745** | **11.46%** |
| Ridge Regression ($\alpha = 1.0$) | 3.62 (3.6206) | 4.69 (4.6905) | 0.7942 | 13.92% |
| Site Historical Mean (Baseline) | 7.49 (7.4854) | 9.38 (9.3814) | 0.1766 | 30.99% |

- Random Forest reduces per-factory-week MAE by **61.8%** relative to the site historical mean and by **21.0%** relative to Ridge regression, primarily because tree splits capture the nonlinear maintenance threshold at `weeks_since_service >= 10`.
- **Random Forest Gini Feature Importances:** `boards` **44.1%**, `weeks_since_service` **32.3%**, `complex_share` **15.9%**, `site_id` **7.7%**.

### 7.2 Week 105 Forecasted Supply
Total regional forecasted scrap: **160.99 kg** across the six factories:
`F01: 21.52 kg · F02: 20.27 kg · F03: 38.16 kg · F04: 22.91 kg · F05: 31.72 kg · F06: 26.41 kg`.

### 7.3 Regional LP Optimization Scenarios (Week 105)

| Max Trip Radius | Hub Capacity | Regional Intake (kg) | Regional Share | External Handling (kg) | Weekly Savings (CAD) | Hub Utilization (A / B / C kg) |
|---:|---:|---:|---:|---:|---:|---|
| 20 km | 100% | 44.43 | 27.6% | 116.56 | 49.13 | 21.52 / 22.91 / 0.00 |
| 40 km | 50% | 88.50 | 55.0% | 72.49 | 96.04 | 27.00 / 38.00 / 23.50 |
| 40 km | 75% | 132.75 | 82.5% | 28.24 | 142.28 | 40.50 / 57.00 / 35.25 |
| **40 km** | **100% (Baseline)** | **149.86** | **93.1%** | **11.13** | **159.09** | **41.79 / 61.07 / 47.00 (C full)** |
| **60 km** | **100% (Extended)** | **160.99** | **100.0%** | **0.00** | **167.38** | **41.79 / 72.20 / 47.00 (C full)** |
| **40 km** | **125% (+25% Cap)** | **160.99** | **100.0%** | **0.00** | **169.33** | **41.79 / 61.07 / 58.13** |
| 180 km | 150% | 160.99 | 100.0% | 0.00 | 169.33 | 41.79 / 61.07 / 58.13 |

**Key Territorial Planning Finding:** At the 40 km baseline, **Hub C reaches 100% saturation (47.00 / 47.00 kg)** while Hubs A (77%) and B (80%) still have spare capacity, forcing peripheral plant F06 to send 11.13 kg externally. Extending the cooperative transport radius from **40 km to 60 km** allows F05 to reroute 11.13 kg to Hub B (45.77 km away), freeing space at Hub C for F06 and achieving **100% regional retention** (+CAD 8.29/week). By contrast, expanding all regional hub capacities by **+25%** at 40 km yields only **CAD 1.95/week** more than extending reach—meaning any amortized capital cost above CAD 1.95/week favors territorial logistics coordination over physical expansion under this scenario.

---

## 8. Data Visualizations

### Forecast Benchmark & Feature Importance
![Forecast Benchmark](docs/assets/fig1_forecast_benchmark.png)

### Policy Sensitivity Surface (25 LP Scenarios)
![Optimization Surface](docs/assets/fig2_optimization_surface.png)

### Spatial Factory-to-Hub Allocation (40 km vs 60 km)
![Spatial Network Allocation](docs/assets/fig3_network_allocation.png)

---

## 9. Interactive Dashboard (Live Demo)

Explore all 25 precomputed LP solutions live at **[https://rezvan1990.github.io/CircuitLoop/](https://rezvan1990.github.io/CircuitLoop/)** (standalone static HTML, works offline, bilingual **EN / FR** toggle, interactive SVG network map, clickable 5×5 sensitivity matrix, and CSV export).

### English View — Baseline Scenario (40 km · 100% Capacity)
![Interactive Dashboard EN Baseline](docs/assets/dashboard_en_overview.png)

### English View — Extended Cooperative Reach (60 km · 100% Capacity)
![Interactive Dashboard EN 60 km](docs/assets/dashboard_en_60km.png)

### French View — Bilingual Interface (`FR` Toggle)
![Interactive Dashboard FR](docs/assets/dashboard_fr_overview.png)

---

## 10. Installation & Reproduction

Requires **Python 3.11+** (tested on Python 3.12 and 3.13). Node 22+ and Playwright are optional for dashboard and headless browser verification.

```bash
git clone https://github.com/rezvan1990/CircuitLoop.git
cd CircuitLoop

python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt pytest ruff

# 1. Reproduce dataset, forecasts, 25 LP solutions, and docs/index.html
python circuitloop.py

# 2. Regenerate the 3 publication-quality figures in docs/assets/
python scripts/generate_figures.py

# 3. Run unit/integration tests and linter
ruff check circuitloop.py scripts/ tests/test_circuitloop.py tests/test_browser.py
pytest -v

# 4. Optional: Verify interactive dashboard via Node and Playwright Chromium
node tests/test_dashboard.cjs
pip install playwright && playwright install chromium
python tests/test_browser.py
```

---

## 11. Limitations & Future Research

- **Synthetic Data Assumptions:** The generator makes production volume, complexity, and maintenance age predictive by construction. Empirical validation requires anonymized multi-plant manufacturing records, audited hub eligibility, and real transport tariffs.
- **Environmental Accounting:** Regional intake measures mass diverted to regional processors, not actual metal/material recovery yields or lifecycle GHG emissions. Longer cooperative trips (40 km → 60 km) increase vehicle-kilometers; future work should incorporate a **multi-objective cost + transport-emissions LP/MILP**.
- **Operational Logistics:** Continuous fractional flows ignore minimum pickup batch sizes, vehicle capacities, and weekly routing schedules. Extending the LP to a **Mixed-Integer Linear Program (MILP)** with fixed pickup charges and multi-period inventory storage is a natural next step.
- **Territorial Governance:** Real-world industrial symbiosis depends on inter-firm trust, data confidentiality, and fair cost-allocation mechanisms (e.g., cooperative game theory / Shapley-value savings sharing) across central and peripheral SMEs.

---

## License

Released under the [MIT License](LICENSE).

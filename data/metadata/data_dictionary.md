# CircuitLoop Data Dictionary

Every dataset in this repository is explicitly tagged by provenance: **real**, **synthetic**, or **processed/estimated**.

## 1. `data/raw/quebec.csv` (Real Government Data)
Source: Gouvernement du Québec (MELCCFP), *Tonnages éliminés par MRC — 2023* (`tonnages-2023-MRC.pdf`), Bas-Saint-Laurent administrative region (8 MRCs).

| Column | Type | Unit | Description |
|---|---|---|---|
| `mrc` | string | — | Official name of the regional county municipality (MRC) in Bas-Saint-Laurent. |
| `population` | integer | inhabitants | Official 2023 municipal population reported by MELCCFP. |
| `inside_t` | integer | metric tonnes | 2023 ICI residual waste disposed inside the MRC of origin. |
| `outside_t` | integer | metric tonnes | 2023 ICI residual waste disposed outside the MRC of origin (may remain within Bas-Saint-Laurent). |
| `total_t` | integer | metric tonnes | Total 2023 ICI residual waste disposed (`inside_t + outside_t`). |

## 2. `data/synthetic/factory_weeks.csv` (Synthetic Simulation Data)
Generated deterministically by `circuitloop.simulate(seed=42)` for methodological research (105 weeks × 6 hypothetical electronics factories = 630 rows).

| Column | Type | Unit | Description |
|---|---|---|---|
| `week` | integer | week index (1–105) | Planning week. Weeks 1–84 = training; 85–104 = held-out test; 105 = forecast horizon (`scrap_kg` is `NaN`). |
| `site` | integer | 0–5 | Hypothetical factory identifier (`F01`–`F06`). |
| `boards` | integer | boards/week | Weekly PCB production volume (synthetic uniform 8,000–16,000). |
| `complex_share` | float | ratio (0.1–0.9) | Share of high-complexity multi-layer assemblies. |
| `weeks_since_service` | integer | weeks (0–13) | Weeks elapsed since preventive SMT line servicing (non-linear defect jump at `>= 10`). |
| `scrap_kg` | float | kg/week | Observed synthetic PCB scrap mass (`NaN` for week 105). |

## 3. `data/processed/scenarios.csv` (Hypothetical Audit Scenarios on Real MRC Volumes)
40 policy scenarios (20 budgets from 500 to 10,000 t/yr × 2 policies: `volume` and `equity`) targeting the 4 Bas-Saint-Laurent MRCs exporting ICI waste outside their MRC (9,399 t total).

| Column | Type | Unit | Description |
|---|---|---|---|
| `audit_budget_t` | integer | tonnes/year | Hypothetical annual regional audit capacity. |
| `policy` | enum | `volume` / `equity` | Allocation rule (largest stream first vs. proportional across all 4 exporting MRCs). |
| `mrc` | string | — | Exporting MRC name. |
| `covered_t` | float | tonnes/year | Tonnes covered under the scenario. |
| `coverage_pct` | float | % | Share of the MRC's out-of-MRC stream covered. |

## 4. `data/processed/*.json` (Reproducible Experimental Outputs)
- `forecasting_results.json`: 5-model rolling temporal CV & held-out test metrics, permutation importance, SHAP values, per-site error analysis, and 90% split-conformal prediction intervals.
- `milp_results.json`: LP vs. MILP comparisons, Cost vs. Transport CO₂e Pareto frontier, fixed-cost sensitivity, and spatial fairness analysis.
- `geospatial_results.json`: GeoPandas metric distance matrices, accessibility indices, and spatial inequality metrics (Gini, Theil T, CV).
- `environmental_results.json`: Verified US EPA 2025 & UK DESNZ 2025 transport GHG sensitivity, waste factors, parametric energy scenarios, and ISO 14040/14044 LCA boundary.
- `regional_quebec_results.json`: Summary of Bas-Saint-Laurent 8-MRC analysis.
- `regional_iran_case_study.json`: Verified published Gilan Province context and harmonized proposed comparative data schema (zero fabricated factory records).

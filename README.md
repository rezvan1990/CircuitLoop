# CircuitLoop: Machine Learning and Optimization for Sustainable Manufacturing and Regional Industrial Waste Management

[![CI](https://github.com/rezvan1990/CircuitLoop/actions/workflows/ci.yml/badge.svg)](https://github.com/rezvan1990/CircuitLoop/actions/workflows/ci.yml)
[![Pages](https://github.com/rezvan1990/CircuitLoop/actions/workflows/pages.yml/badge.svg)](https://rezvan1990.github.io/CircuitLoop/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-2563eb.svg)](pyproject.toml)

**Live Interactive Dashboard (EN / FR):** [https://rezvan1990.github.io/CircuitLoop/](https://rezvan1990.github.io/CircuitLoop/)  
**French Documentation:** [README.fr.md](README.fr.md) · **Quebec Regional Page:** [docs/region.html](https://rezvan1990.github.io/CircuitLoop/region.html)

> **Research Integrity & Data Provenance Disclosure:** This repository strictly separates **real government and geographic data** (2023 Quebec MELCCFP Bas-Saint-Laurent 8-MRC disposal tonnages; real municipal/city WGS84 coordinates), **verified published literature context** (Northern Iran / Gilan Province), **synthetic simulation data** (630-row weekly electronics/PCB scrap benchmark and hypothetical regional hubs), and **estimated scenario outputs** (GHG transport calculations using official US EPA 2025 and UK DESNZ 2025 default factors). No industrial deployment, confidential employer record, or fabricated Iranian factory dataset is claimed.

---

## 1. Research Background

Industrial manufacturing generates complex material waste streams whose management sits at the intersection of industrial engineering, artificial intelligence, circular economy systems, and regional development. In electronics assembly—particularly printed circuit board (PCB) production—scrap rates fluctuate with production volume, assembly complexity, and preventive maintenance cycles on surface-mount technology (SMT) lines.

This research framework is motivated by practical industrial experience in electronics manufacturing, industrial quality control, production planning, and AI-based industrial inspection in Iran. In small and medium-sized manufacturing regions outside major metropolitan cores, individual plants often lack the scrap volume to justify dedicated recycling infrastructure, forcing long-distance external disposal or open dumping.

CircuitLoop is designed as an **internationally applicable, reproducible comparative research framework** connecting machine learning forecasting, mixed-integer linear programming (MILP), GIS spatial analysis, and screening-level environmental assessment. Two contrasting regional contexts are examined:

1. **Eastern Quebec (Bas-Saint-Laurent, Canada):** An empirical regional case using official 2023 Quebec government industrial, commercial, and institutional (ICI) waste disposal records across eight regional county municipalities (MRCs).
2. **Northern Iran (Gilan Province — Rasht, Lahijan, Roudsar):** A **proposed comparative case study** grounded in verified published literature, accompanied by a harmonized 52-week empirical data-collection protocol because comparable public facility-level industrial waste time series are not available.

---

## 2. Research Questions

1. **RQ1 (Forecasting & Explainability):** How accurately can tree-based ensembles (XGBoost, Gradient Boosting, Random Forest) and regularized linear models forecast weekly plant-level PCB scrap under leak-free rolling temporal validation, and how do permutation importance, SHAP values, and split-conformal prediction intervals quantify feature drivers and uncertainty?
2. **RQ2 (Multi-Objective Routing & Fairness):** How do fixed weekly dispatch costs, carbon-emission caps, and minimum-diversion equity floors reshape optimal regional waste-allocation networks in a Mixed-Integer Linear Program (MILP)?
3. **RQ3 (Spatial Inequality & Comparative Transferability):** How are ICI waste disposal and hub accessibility distributed spatially across Eastern Quebec's eight MRCs, and what harmonized data-collection methodology is required to conduct a rigorous comparative study in Northern Iran's Gilan Province?

---

## 3. Literature Review

- **Machine Learning for Waste Generation Forecasting:** Data-driven forecasting models outperform static historical averages when capturing non-linear generation dynamics (Abbasi & El Hanandeh, 2016; Oguz-Ekim, 2021; Sunayana et al., 2021; Yang et al., 2021; Mudannayake et al., 2022). Ensemble methods—Random Forests (Breiman, 2001), Gradient Boosting (Friedman, 2001), and XGBoost (Chen & Guestrin, 2016)—are well suited to tabular operational covariates, provided temporal ordering is respected during validation (Bergmeir & Benítez, 2012) and model attributions use unbiased methods such as SHAP (Lundberg & Lee, 2017).
- **Circular Economy & Industrial Symbiosis:** Circular economy frameworks emphasize closed-loop material recovery and regional resource sharing (Geissdoerfer et al., 2017; Kirchherr et al., 2017), while industrial symbiosis reviews highlight coordination barriers, transport distances, and trust among regional SMEs (Neves et al., 2020).
- **Operations Research for Reverse Logistics:** Multi-period and stochastic MILP formulations are foundational for reverse logistics and waste electrical and electronic equipment (WEEE) network design (Alumur et al., 2012; Ayvaz et al., 2015), including triple-bottom-line and cost-versus-carbon trade-off models (Bouchery & Fransoo, 2015; Safdar et al., 2020).
- **Geospatial Analysis & Life Cycle Assessment:** GIS multi-criteria siting (Yesilnacar et al., 2012) and spatial heterogeneity modeling (Brunsdon et al., 1998) expose territorial disparities in waste infrastructure. For electronics and PCB scrap, LCA studies examine secondary copper and precious-metal recovery pathways while noting wide methodological variance and sensitivity to system boundaries (Rubin et al., 2014; Ghodrat et al., 2017; He et al., 2024).

---

## 4. Research Gap

Existing studies typically treat waste forecasting, MILP network optimization, GIS spatial equity, and regional empirical policy analysis in isolation. Moreover, many applied ML waste studies rely on random k-fold splits (introducing temporal leakage), omit uncertainty quantification, or mislabel regression variance-reduction scores as "Gini importance." Finally, few open-source frameworks explicitly bridge regions with open municipal reporting (such as Eastern Quebec) and emerging industrial regions lacking public facility-level registries (such as Northern Iran) without fabricating missing records. CircuitLoop addresses these gaps in a single auditable, bilingual repository.

---

## 5. Methodology & System Architecture

```mermaid
flowchart LR
    A[Synthetic PCB Scrap<br/>630 rows, seed=42] --> B[src/forecasting<br/>5 Models + Rolling CV<br/>Perm. Imp. + SHAP + Conformal PI]
    B --> C[src/optimization<br/>LP + Extended MILP<br/>Cost-CO2e Pareto & Fairness]
    C --> D[src/environmental<br/>EPA 2025 & UK DESNZ 2025<br/>Transport GHG & LCA Boundary]
    E[Real Quebec 2023 MELCCFP<br/>8 Bas-Saint-Laurent MRCs] --> F[src/regional_analysis<br/>Quebec Audit Scenarios &<br/>Gilan Proposed Protocol]
    G[Verified Gilan Literature<br/>No Fabricated Records] --> F
    E --> H[src/geospatial<br/>GeoPandas CRS Metrics<br/>& Folium Interactive Maps]
    G --> H
    C --> I[docs/index.html<br/>Bilingual EN/FR Dashboard<br/>& Publication Figures]
    D --> I
    F --> I
    H --> I
```

### Repository Structure

```text
data/
  raw/            # Original 2023 Quebec MELCCFP 8-MRC disposal CSV (real data)
  processed/      # 40 Quebec audit scenarios + verified ML/MILP/GIS/environmental JSON outputs
  synthetic/      # 630-row weekly PCB scrap simulation (clearly labeled synthetic)
  metadata/       # data_dictionary.md, data_provenance.md, gilan_data_collection_protocol.md
src/
  forecasting/    # 5-model rolling temporal CV, permutation importance, SHAP, error & uncertainty
  optimization/   # Baseline LP + extended MILP (HiGHS), Pareto frontier, spatial fairness
  geospatial/     # GeoPandas (EPSG:32185 & EPSG:32639) inequality metrics & Folium maps
  environmental/  # Verified EPA 2025 & UK DESNZ 2025 GHG sensitivity, energy scenarios, LCA
  regional_analysis/ # Quebec 8-MRC module + Northern Iran (Gilan) proposed comparative module
notebooks/        # 2 executed, reproducible Jupyter notebooks
docs/             # Live GitHub Pages dashboard, region.html, interactive Folium maps, figures
tests/            # 19 pytest unit/integration tests + Node DOM test + Playwright browser suite
reports/          # research_summary.md
references/       # references.bib (22 verified DOIs) & references.md
scripts/          # run_all.py, generate_figures.py, build_dashboard.py
```

---

## 6. Mathematical Formulation

Let $I = \{1, \dots, 6\}$ denote manufacturing sites with forecasted weekly scrap $s_i \ge 0$ (kg) and $J = \{1, 2, 3\}$ denote regional hubs with baseline capacities $C_j$ scaled by $\alpha = \text{scale}/100$. Let $d_{ij}$ be the road-adjusted distance (km) from site $i$ to hub $j$, $R$ be the maximum eligible trip radius (km), $c_{ij} = b_j + \tau d_{ij}$ be the variable unit processing and transport cost (CAD/kg), $c^{\text{ext}} = 2.40$ CAD/kg be the external handler fee, and $F_{ij}$ be the fixed weekly dispatch cost (CAD/route).

### Decision Variables
- $x_{ij} \ge 0$: scrap mass (kg/week) routed from site $i$ to regional hub $j$.
- $e_i \ge 0$: scrap mass (kg/week) routed from site $i$ to the external handler.
- $y_{ij} \in \{0, 1\}$: binary route-activation indicator ($y_{ij} = 1$ if route $(i, j)$ is used).

### Multi-Objective MILP (Cost and Transport CO₂e)

$$
\min_{x, e, y} \; \underbrace{\sum_{i \in I} \sum_{j \in J} \left( c_{ij} x_{ij} + F_{ij} y_{ij} \right) + \sum_{i \in I} c^{\text{ext}} e_i}_{\text{Total Weekly Cost } Z_{\text{cost}} \text{ (CAD)}} + \lambda \underbrace{\frac{\text{EF}}{1000} \left( \sum_{i \in I} \sum_{j \in J} d_{ij} x_{ij} + \sum_{i \in I} d^{\text{ext}} e_i \right)}_{\text{Weekly Transport Emissions } Z_{\text{CO}_2\text{e}} \text{ (kg CO}_2\text{e)}}
$$

subject to:

$$
\sum_{j \in J} x_{ij} + e_i = s_i \qquad \forall i \in I \quad \text{(mass conservation)}
$$

$$
\sum_{i \in I} x_{ij} \le \alpha C_j \qquad \forall j \in J \quad \text{(hub processing capacity)}
$$

$$
x_{ij} \le s_i y_{ij} \qquad \forall i \in I, \; j \in J \quad \text{(fixed-cost route linking)}
$$

$$
y_{ij} = 0 \quad \text{if } d_{ij} > R \qquad \forall i \in I, \; j \in J \quad \text{(distance eligibility)}
$$

To trace the exact **Cost vs. Carbon Pareto frontier**, an $\varepsilon$-constraint bounds emissions: $Z_{\text{CO}_2\text{e}} \le E_{\max}$. To evaluate **spatial fairness** under binding capacity, an optional equity floor requires $\sum_{j \in J} x_{ij} \ge \rho_{\min} s_i$ for every site $i$ with at least one hub within radius $R$. Setting $F_{ij} = 0$ and $\lambda = 0$ recovers the original linear program (LP).

---

## 7. Experimental Design

- **Forecasting Validation (Zero Leakage):** Weeks 1–84 (504 factory-week rows) form the training window; weeks 85–104 (120 rows) form the held-out temporal test window; week 105 (6 rows) is the operational forecast horizon. Hyperparameters for XGBoost, Gradient Boosting, Random Forest, and Ridge (with inside-fold `StandardScaler` and `OneHotEncoder`) are tuned strictly using 4 expanding temporal folds inside weeks 1–84 (validation windows: weeks 45–54, 55–64, 65–74, 75–84).
- **Terminology Correction:** Regression trees split using **variance reduction (MSE decrease)**, not Gini impurity (which applies exclusively to classification). CircuitLoop therefore reports **permutation feature importance** (held-out MAE increase across 30 repeats) and **SHAP TreeExplainer** attributions.
- **Uncertainty Quantification:** Split-conformal 90% prediction intervals are calibrated on out-of-fold rolling-CV absolute residuals (weeks 45–84) and verified by empirical coverage on held-out weeks 85–104.
- **Emission Factors:** Transport GHG scenarios use verified official defaults from **UK DESNZ GHG Conversion Factors 2025** (All HGVs average laden: `0.10163 kg CO2e/tonne-km`; range `0.07800` articulated to `0.19748` rigid) and **US EPA GHG Emission Factors Hub 2025, Table 8** (`0.18748 kg CO2e/short ton-mile` $\approx$ `0.12841 kg CO2e/tonne-km`, tank-to-wheel).

---

## 8. Results and Discussion

### 8.1 Five-Model Forecasting Benchmark & Explainability (Synthetic Data, `seed=42`)

| Model | Rolling CV MAE (kg) | Test MAE (kg) | Test RMSE (kg) | Test $R^2$ | Test MAPE (%) |
|---|---:|---:|---:|---:|---:|
| **XGBoost** (best) | **2.4614** | **2.5611** | **3.3581** | **0.8945** | **10.13%** |
| Gradient Boosting | 2.4679 | 2.6563 | 3.5447 | 0.8824 | 10.37% |
| Random Forest | 2.6591 | 2.8042 | 3.6033 | 0.8785 | 11.28% |
| Ridge Regression | 3.6847 | 3.5877 | 4.6990 | 0.7934 | 13.90% |
| Historical Mean Baseline | 7.1795 | 7.4854 | 9.3814 | 0.1766 | 30.99% |

- **Explainability:** Permutation importance and SHAP on XGBoost agree on the exact feature hierarchy: `boards` (mean |SHAP| **4.73 kg**; permutation **+4.25 kg**) > `weeks_since_service` (**4.32 kg**; **+3.31 kg**) > `complex_share` (**3.04 kg**; **+2.53 kg**) > `site_id` (**2.09 kg**; **+1.57 kg**).
- **Uncertainty:** Split-conformal 90% prediction intervals ($q_{0.90} = \pm 5.00$ kg) achieved **90.0% empirical coverage** on held-out weeks 85–104.

![ML Benchmark and SHAP Explainability](docs/assets/fig1_ml_benchmark_and_shap.png)

![Forecast Uncertainty and Per-Site Residuals](docs/assets/fig2_forecast_uncertainty_errors.png)

### 8.2 Extended MILP, Cost–Carbon Pareto Frontier & Spatial Fairness

- **LP vs. MILP ($F_{ij} = 6.00$ CAD/route, 60 km, 100% capacity):** Baseline LP total cost is **219.00 CAD/week** (parametric savings **167.38 CAD/week**, 100% regional diversion). Adding fixed dispatch costs increases MILP cost to **261.00 CAD/week** across **7 active routes** (fixed cost **42.00 CAD**, parametric savings **125.38 CAD/week**).
- **Cost vs. Transport CO₂e Pareto Frontier ($r = 60$ km, 100% capacity, $F_{ij} = 20.00$ CAD/route):**

| Active Routes | Total Weekly Cost (CAD) | Transport Emissions (kg CO₂e) | Regional Diversion (%) | Diversion Gini |
|---:|---:|---:|---:|---:|
| 4 (Cost-Min) | 339.22 | 1.0820 | 75.8% | 0.2500 |
| 5 | 341.35 | 0.7551 | 83.6% | 0.1667 |
| 6 | 347.29 | 0.5210 | 93.1% | 0.0630 |
| 7 (CO₂e-Min) | 359.00 | 0.3777 | 100.0% | 0.0000 |

- **Spatial Fairness under Binding Capacity ($r = 60$ km, 75% capacity):** Cost-only MILP leaves factory F06 at **0.0% regional diversion** (Gini **0.1858**). Enforcing a **60% minimum diversion floor** lowers Gini to **0.1060**, brings all 6 sites to $\ge 60\%$ diversion, and reduces transport CO₂e from **0.8416** to **0.7968 kg** at a **cost of fairness of +4.04 CAD/week**.

![MILP Pareto Frontier and Spatial Fairness](docs/assets/fig3_milp_pareto_fairness.png)

### 8.3 Comparative Regional Analysis: Eastern Quebec (Real Data) & Northern Iran (Proposed)

- **Eastern Quebec (Bas-Saint-Laurent, 2023 Real MELCCFP Data):** Across 8 MRCs (202,147 residents), **29,816 t** of ICI waste were disposed in 2023; **9,399 t (31.52%)** were exported outside their MRC of origin (4 MRCs: La Mitis 3,021 t, Kamouraska 2,212 t, Les Basques 2,095 t, La Matapédia 2,071 t). Under a hypothetical **2,000 t/yr** shared audit budget, a volume-first rule serves only La Mitis (2,000 t), whereas a proportional equity rule covers **21.28%** of each exporting MRC.
- **GeoPandas Spatial Inequality (EPSG:32185):** Total disposal Gini = **0.2983** (Theil T = **0.1722**), per-capita disposal Gini = **0.1316**, and estimated road distance to nearest hypothetical regional hub averages **47.34 km** for exporting MRCs versus **25.45 km** for MRCs with in-MRC disposal.
- **Northern Iran (Gilan Province — Proposed Comparative Case Study):** Verified published sources document ~1,976 industrial units in a 2009 survey with food processing generating 83,338 t/yr (>50% of surveyed industrial waste; Mohammadnejad, 2009), ~800 t/day MSW in Rasht with ~500 t/day sent to Saravan landfill (Bakhshipour et al., 2021), groundwater/river leachate exceedance at Lahijan's Tamoshal dumpsite (Javahershenas et al., 2020), a regional-hub LP model for Gilan MSW (Abedinzadeh & Feyzi, 2026), and 92 active licensed industrial units in Roudsar (Mehr News, April 2025). Because public facility-level weekly time series are unavailable, a harmonized empirical protocol is documented in [data/metadata/gilan_data_collection_protocol.md](data/metadata/gilan_data_collection_protocol.md).

![Quebec Bas-Saint-Laurent Regional Disposal and Audit Policies](docs/assets/fig4_quebec_bsl_regional.png)

### 8.4 Environmental Impact & Interactive Dashboard

- **Transport GHG Sensitivity (60 km / 100% MILP vs. 180 km External-Only):** Weekly transport emissions drop from **2.9451** to **0.3777 kg CO₂e** under UK DESNZ 2025 All-HGV (**-87.18%** in tonne-km) and from **3.7211** to **0.4772 kg CO₂e** under US EPA 2025 MHD Truck. Because EPA Table 9 and UK DESNZ 2025 waste factors exclude avoided virgin-production burdens, no unmeasured life-cycle recycling credit is claimed.

![Environmental Transport GHG Sensitivity and Energy Scenarios](docs/assets/fig5_environmental_scenarios.png)

#### Interactive Bilingual Dashboard Screenshots (Playwright Verified)

| English Overview (LP & MILP) | French Overview |
|---|---|
| ![English Dashboard Overview](docs/assets/dashboard_en_overview.png) | ![French Dashboard Overview](docs/assets/dashboard_fr_overview.png) |

| Quebec Interactive GIS Map Tab | Responsive Mobile View (390px) |
|---|---|
| ![Quebec GIS Map Tab](docs/assets/dashboard_en_maps.png) | ![Mobile Dashboard View](docs/assets/dashboard_mobile_en.png) |

---

## 9. Limitations

1. **Synthetic Factory Data:** The 630-row weekly PCB dataset and hypothetical hubs validate methodology only; real factory scrap distributions may exhibit regime shifts, missingness, and seasonal production shocks.
2. **Aggregated Quebec ICI Tonnages:** Official 2023 MELCCFP MRC records aggregate all ICI streams and do not isolate electronics or PCB scrap; out-of-MRC disposal may still remain within Bas-Saint-Laurent.
3. **Northern Iran Data Availability:** No public weekly facility-level industrial waste dataset exists for Gilan Province; empirical comparison requires field data collection under the proposed protocol.
4. **Screening-Level LCA Boundary:** Transport emissions are scenario estimates using default UK/US truck factors; full cradle-to-grave PCB smelting/hydrometallurgical LCI (e.g., Rubin et al., 2014; Ghodrat et al., 2017) is outside the current system boundary.

---

## 10. Reproducibility

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest ruff
python scripts/run_all.py
ruff check circuitloop.py region.py src/ scripts/ tests/
python -m pytest -v
node tests/test_dashboard.cjs
```

Executed notebooks are available in [notebooks/01_forecasting_and_shap.ipynb](notebooks/01_forecasting_and_shap.ipynb) and [notebooks/02_milp_geospatial_and_regional.ipynb](notebooks/02_milp_geospatial_and_regional.ipynb). Data provenance and column definitions are in [data/metadata/data_provenance.md](data/metadata/data_provenance.md) and [data/metadata/data_dictionary.md](data/metadata/data_dictionary.md).

---

## 11. Future Research

- Field data collection in Eastern Quebec SMEs and Gilan Province industrial estates (Rasht, Lahijan, Roudsar) using the harmonized 52-week schema.
- Stochastic two-stage MILP incorporating conformal forecast intervals directly into hub capacity and routing decisions.
- Road-network routing via OpenStreetMap / OSRM and full process-level LCA for regional PCB metal recovery.

---

## 12. AI-Assisted Development Disclosure

Code modularization, test scaffolding, figure generation scripts, and bilingual documentation editing were developed with AI coding assistance under human research direction. Every academic reference DOI was verified against live Crossref, OpenAlex, or DataCite APIs; emission factors were extracted directly from official US EPA (2025) and UK DESNZ (2025) workbooks; and all reported metrics are reproducible by running `python scripts/run_all.py`.

---

## 13. References

All 22 peer-reviewed references below (full BibTeX in [references/references.bib](references/references.bib)) were verified against live bibliographic APIs:

1. Abbasi, M., & El Hanandeh, A. (2016). Forecasting municipal solid waste generation using artificial intelligence modelling approaches. *Waste Management*, 56, 13–22. [https://doi.org/10.1016/j.wasman.2016.05.018](https://doi.org/10.1016/j.wasman.2016.05.018)
2. Alumur, S. A., Nickel, S., Saldanha-da-Gama, F., & Verter, V. (2012). Multi-period reverse logistics network design. *European Journal of Operational Research*, 220(1), 67–78. [https://doi.org/10.1016/j.ejor.2011.12.045](https://doi.org/10.1016/j.ejor.2011.12.045)
3. Ayvaz, B., Bolat, B., & Aydın, N. (2015). Stochastic reverse logistics network design for waste of electrical and electronic equipment. *Resources, Conservation and Recycling*, 104, 391–404. [https://doi.org/10.1016/j.resconrec.2015.07.006](https://doi.org/10.1016/j.resconrec.2015.07.006)
4. Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences*, 191, 192–213. [https://doi.org/10.1016/j.ins.2011.12.028](https://doi.org/10.1016/j.ins.2011.12.028)
5. Bouchery, Y., & Fransoo, J. (2015). Cost, carbon emissions and modal shift in intermodal network design decisions. *International Journal of Production Economics*, 164, 388–399. [https://doi.org/10.1016/j.ijpe.2014.11.017](https://doi.org/10.1016/j.ijpe.2014.11.017)
6. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. [https://doi.org/10.1023/a:1010933404324](https://doi.org/10.1023/a:1010933404324)
7. Brunsdon, C., Fotheringham, S., & Charlton, M. (1998). Geographically Weighted Regression. *Journal of the Royal Statistical Society: Series D (The Statistician)*, 47(3), 431–443. [https://doi.org/10.1111/1467-9884.00145](https://doi.org/10.1111/1467-9884.00145)
8. Chen, T., & Guestrin, C. (2016). XGBoost. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. [https://doi.org/10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
9. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232. [https://doi.org/10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
10. Geissdoerfer, M., Savaget, P., Bocken, N. M. P., & Hultink, E. J. (2017). The Circular Economy – A new sustainability paradigm? *Journal of Cleaner Production*, 143, 757–768. [https://doi.org/10.1016/j.jclepro.2016.12.048](https://doi.org/10.1016/j.jclepro.2016.12.048)
11. Ghodrat, M., Rhamdhani, M. A., Brooks, G., Rashidi, M., & Samali, B. (2017). A thermodynamic-based life cycle assessment of precious metal recycling out of waste printed circuit board through secondary copper smelting. *Environmental Development*, 24, 36–49. [https://doi.org/10.1016/j.envdev.2017.07.001](https://doi.org/10.1016/j.envdev.2017.07.001)
12. He, Y., Kiehbadroudinezhad, M., Hosseinzadeh-Bandbafha, H., Gupta, V. K., Peng, W., Lam, S. S., Tabatabaei, M., & Aghbashlo, M. (2024). Driving sustainable circular economy in electronics: A comprehensive review on environmental life cycle assessment of e-waste recycling. *Environmental Pollution*, 342, 123081. [https://doi.org/10.1016/j.envpol.2023.123081](https://doi.org/10.1016/j.envpol.2023.123081)
13. Kirchherr, J., Reike, D., & Hekkert, M. (2017). Conceptualizing the circular economy: An analysis of 114 definitions. *Resources, Conservation and Recycling*, 127, 221–232. [https://doi.org/10.1016/j.resconrec.2017.09.005](https://doi.org/10.1016/j.resconrec.2017.09.005)
14. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*. [https://doi.org/10.48550/arXiv.1705.07874](https://doi.org/10.48550/arXiv.1705.07874)
15. Mudannayake, O., Rathnayake, D., Herath, J. D., Fernando, D. K., & Fernando, M. (2022). Exploring Machine Learning and Deep Learning Approaches for Multi-Step Forecasting in Municipal Solid Waste Generation. *IEEE Access*, 10, 122570–122585. [https://doi.org/10.1109/access.2022.3221941](https://doi.org/10.1109/access.2022.3221941)
16. Neves, A., Godina, R., Azevedo, S. G., & Matias, J. C. O. (2020). A comprehensive review of industrial symbiosis. *Journal of Cleaner Production*, 247, 119113. [https://doi.org/10.1016/j.jclepro.2019.119113](https://doi.org/10.1016/j.jclepro.2019.119113)
17. Oguz-Ekim, P. (2021). Machine Learning Approaches for Municipal Solid Waste Generation Forecasting. *Environmental Engineering Science*, 38(6), 489–499. [https://doi.org/10.1089/ees.2020.0232](https://doi.org/10.1089/ees.2020.0232)
18. Rubin, R. S., Castro, M. A. S. de, Brandão, D., Schalch, V., & Ometto, A. R. (2014). Utilization of Life Cycle Assessment methodology to compare two strategies for recovery of copper from printed circuit board scrap. *Journal of Cleaner Production*, 64, 297–305. [https://doi.org/10.1016/j.jclepro.2013.07.051](https://doi.org/10.1016/j.jclepro.2013.07.051)
19. Safdar, N., Khalid, R., Ahmed, W., & Imran, M. (2020). Reverse logistics network design of e-waste management under the triple bottom line approach. *Journal of Cleaner Production*, 272, 122662. [https://doi.org/10.1016/j.jclepro.2020.122662](https://doi.org/10.1016/j.jclepro.2020.122662)
20. Sunayana, Kumar, S., & Kumar, R. (2021). Forecasting of municipal solid waste generation using non-linear autoregressive (NAR) neural models. *Waste Management*, 121, 206–214. [https://doi.org/10.1016/j.wasman.2020.12.011](https://doi.org/10.1016/j.wasman.2020.12.011)
21. Yang, L., Zhao, Y., Niu, X., Song, Z., Gao, Q., & Wu, J. (2021). Municipal Solid Waste Forecasting in China Based on Machine Learning Models. *Frontiers in Energy Research*, 9, 763977. [https://doi.org/10.3389/fenrg.2021.763977](https://doi.org/10.3389/fenrg.2021.763977)
22. Yesilnacar, M. I., Süzen, M. L., Kaya, B. Ş., & Doyuran, V. (2012). Municipal solid waste landfill site selection for the city of Şanliurfa-Turkey: an example using MCDA integrated with GIS. *International Journal of Digital Earth*, 5(2), 147–164. [https://doi.org/10.1080/17538947.2011.583993](https://doi.org/10.1080/17538947.2011.583993)

Additional regional & official data sources cited in text: MELCCFP (2023) *Tonnages éliminés par MRC*; US EPA (2025) *GHG Emission Factors Hub*; UK DESNZ (2025) *Greenhouse Gas Reporting: Conversion Factors*; Mohammadnejad (2009); Bakhshipour et al. (2021); Avarand et al. (2023, [doi:10.1002/ieam.4751](https://doi.org/10.1002/ieam.4751)); Javahershenas et al. (2020, [doi:10.1080/03067319.2020.1724984](https://doi.org/10.1080/03067319.2020.1724984)); Abedinzadeh & Feyzi (2026, [doi:10.66224/jert.51739.11.19.153](https://doi.org/10.66224/jert.51739.11.19.153)).

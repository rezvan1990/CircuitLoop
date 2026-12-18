# CircuitLoop Research Summary

**Title:** CircuitLoop: Machine Learning and Optimization for Sustainable Manufacturing and Regional Industrial Waste Management

## 1. Verified Experimental Results (Synthetic Weekly PCB Scrap Benchmark, `seed=42`)

### Forecasting (5 Models, Leak-Free 4-Fold Expanding Temporal CV on Weeks 1–84, Tested on Weeks 85–104)
- **XGBoost** achieved the lowest held-out error: **MAE 2.5611 kg**, **RMSE 3.3581 kg**, **$R^2 = 0.8945$**, **MAPE 10.13%** (rolling CV MAE: 2.4614 kg), reducing MAE by **65.8%** relative to the Historical Mean Baseline (MAE 7.4854 kg, $R^2 = 0.1766$).
- **Gradient Boosting** ranked second (MAE **2.6563 kg**, $R^2 = 0.8824$), followed by **Random Forest** (MAE **2.8042 kg**, $R^2 = 0.8785$) and **Ridge Regression** (MAE **3.5877 kg**, $R^2 = 0.7934$).
- **Explainability (Permutation Importance & SHAP):** Both methods rank feature contributions identically: `boards` (mean |SHAP| 4.73 kg; permutation +4.25 kg) > `weeks_since_service` (4.32 kg; +3.31 kg) > `complex_share` (3.04 kg; +2.53 kg) > `site_id` (2.09 kg; +1.57 kg). Regression trees split on variance reduction (MSE), not classification Gini impurity.
- **Uncertainty Quantification:** Split-conformal 90% prediction intervals calibrated on rolling-CV out-of-fold residuals ($q_{0.90} = 5.00$ kg) achieved **90.0% empirical coverage** on the held-out test window.

### Extended MILP Optimization, Pareto Trade-Offs & Spatial Fairness
- Introducing a binary route-activation variable $y_{ij} \in \{0, 1\}$ with a parametric fixed dispatch cost of **6.00 CAD/route/week** increases total weekly cost at 60 km / 100% capacity from **219.00 CAD** (LP) to **261.00 CAD** (MILP, 7 active routes), leaving **125.38 CAD/week** in parametric savings versus external-only disposal (386.38 CAD/week).
- **Cost vs. Transport CO₂e Pareto Frontier** (60 km, 100% capacity, fixed dispatch cost 20.00 CAD/route): pure cost minimization consolidates into **4 routes** (**339.22 CAD/week**, **1.0820 kg CO₂e**), while tightening the carbon cap progresses through **5 routes** (**341.35 CAD**, **0.7551 kg CO₂e**), **6 routes** (**347.29 CAD**, **0.5210 kg CO₂e**), and **7 routes** (**359.00 CAD**, **0.3777 kg CO₂e** — a **65.1% transport CO₂e reduction** for +19.78 CAD/week).
- **Spatial Fairness under Binding Capacity** (60 km, 75% capacity): cost-only MILP leaves factory F06 at **0.0% regional diversion** (diversion Gini **0.1858**). Enforcing a **60% minimum diversion floor** per eligible factory reduces Gini to **0.1060**, eliminates underserved sites (0 < 50%), and lowers transport emissions from **0.8416** to **0.7968 kg CO₂e** at a **cost of fairness of +4.04 CAD/week**.

## 2. Regional Comparative Analysis
- **Eastern Quebec (Bas-Saint-Laurent, Real 2023 MELCCFP Data):** Across 8 MRCs (202,147 inhabitants), **29,816 t** of ICI waste were disposed in 2023, of which **9,399 t (31.52%)** were exported outside their MRC of origin (4 MRCs: La Mitis, Kamouraska, Les Basques, La Matapédia). GeoPandas spatial inequality metrics (EPSG:32185): total disposal Gini **0.2983** (Theil T **0.1722**), per-capita Gini **0.1316**, and mean distance to nearest hypothetical regional hub **47.34 km** for exporting MRCs vs. **25.45 km** for in-MRC disposal MRCs.
- **Northern Iran (Gilan Province — Proposed Comparative Case Study):** Verified published literature documents ~1,976 industrial units in a 2009 survey (Mohammadnejad 2009), ~800 t/day municipal waste in Rasht with ~500 t/day to Saravan landfill (Bakhshipour et al. 2021), leachate exceedance at Lahijan's Tamoshal site (Javahershenas et al. 2020), and 92 active licensed industrial units in Roudsar (Mehr News 2025). Because no public weekly facility-level industrial waste dataset exists, a harmonized 52-week empirical data-collection protocol is provided in `data/metadata/gilan_data_collection_protocol.md`.

## 3. Environmental Impact & LCA Boundary (Scenario Estimates)
- At the 60 km / 100% MILP baseline, estimated one-way weekly transport emissions are **0.3777 kg CO₂e** under UK DESNZ 2025 All-HGV (**0.10163 kg CO₂e/t-km**) and **0.4772 kg CO₂e** under US EPA 2025 MHD Truck (**0.12841 kg CO₂e/t-km**), representing an estimated **87.18% reduction** in transport tonne-km relative to 180 km external-only hauling.
- No avoided virgin-production GHG credits are claimed because EPA Table 9 and UK DESNZ 2025 waste factors exclude avoided burdens.

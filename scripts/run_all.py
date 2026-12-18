"""Master reproducible pipeline for CircuitLoop.

Executes all modules in deterministic order (seed=42):
  1. Legacy/core synthetic simulation + LP grid (circuitloop.py)
  2. 5-model ML forecasting benchmark with rolling temporal CV, permutation importance, SHAP, uncertainty
  3. Extended MILP with fixed dispatch costs, CO2e Pareto frontier, sensitivity, and spatial fairness
  4. Quebec Bas-Saint-Laurent 8-MRC regional analysis & 40 audit scenarios
  5. Northern Iran (Gilan Province) proposed comparative case study (verified literature only)
  6. GeoPandas geospatial analysis & interactive Folium HTML maps (docs/maps/)
  7. Environmental impact assessment (verified EPA 2025 & UK DESNZ 2025 factors)
  8. Publication-quality matplotlib figures (scripts/generate_figures.py)
  9. Upgraded bilingual interactive dashboard (scripts/build_dashboard.py)
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import circuitloop  # noqa: E402
from src.environmental.impact import run_environmental_assessment  # noqa: E402
from src.forecasting.models import run_forecasting_benchmark  # noqa: E402
from src.geospatial.gis_analysis import run_geospatial_analysis  # noqa: E402
from src.optimization.lp_milp import run_milp_study  # noqa: E402
from src.regional_analysis.iran_case_study import build_iran_case_study  # noqa: E402
from src.regional_analysis.quebec import build_quebec_analysis  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
SYNTHETIC = ROOT / "data" / "synthetic"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    SYNTHETIC.mkdir(parents=True, exist_ok=True)

    # 1. Core simulation and legacy results.json (keeps full backward compatibility)
    data = circuitloop.simulate(seed=42)
    bundle = circuitloop.build()
    shutil.copy2(ROOT / "factory_weeks.csv", SYNTHETIC / "factory_weeks.csv")

    # 2. 5-Model Forecasting Benchmark + Rolling CV + Permutation Importance + SHAP + Uncertainty
    fc_results = run_forecasting_benchmark(data, seed=42)
    _write_json(PROCESSED / "forecasting_results.json", fc_results)

    # Use Week-105 supply from core forecast (consistent with LP grid) for MILP comparison
    supply = circuitloop.np.array(bundle["supply"], dtype=float)

    # 3. Extended MILP, Multi-Objective Cost vs CO2e Pareto, Sensitivity & Spatial Fairness
    milp_results = run_milp_study(supply)
    _write_json(PROCESSED / "milp_results.json", milp_results)

    # 4. Quebec Bas-Saint-Laurent 8-MRC Regional Analysis
    qc_results = build_quebec_analysis()
    _write_json(PROCESSED / "regional_quebec_results.json", qc_results)

    # 5. Northern Iran (Gilan Province) Proposed Comparative Case Study
    iran_results = build_iran_case_study()
    _write_json(PROCESSED / "regional_iran_case_study.json", iran_results)

    # 6. GeoPandas Geospatial Analysis + Folium Interactive Maps
    gis_results = run_geospatial_analysis()
    _write_json(PROCESSED / "geospatial_results.json", gis_results)

    # 7. Environmental Impact Assessment (EPA 2025 & UK DESNZ 2025)
    env_results = run_environmental_assessment(milp_results["baseline_60km_100pct"])
    _write_json(PROCESSED / "environmental_results.json", env_results)

    # 8. Generate Figures (if script exists)
    fig_script = ROOT / "scripts" / "generate_figures.py"
    if fig_script.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location("generate_figures", fig_script)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "main"):
                mod.main()

    # 9. Build Upgraded Dashboard (if script exists)
    dash_script = ROOT / "scripts" / "build_dashboard.py"
    if dash_script.exists():
        import importlib.util

        spec = importlib.util.spec_from_file_location("build_dashboard", dash_script)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "build"):
                mod.build()

    print("CircuitLoop full research pipeline completed successfully.")


if __name__ == "__main__":
    main()

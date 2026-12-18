"""Unit tests for GeoPandas spatial analysis, Folium maps, Iran protocol, and environmental factors."""

from pathlib import Path

import circuitloop
from src.environmental.impact import run_environmental_assessment
from src.geospatial.gis_analysis import run_geospatial_analysis
from src.optimization.lp_milp import solve_milp
from src.regional_analysis.iran_case_study import build_iran_case_study


def test_geospatial_and_folium_maps() -> None:
    gis = run_geospatial_analysis()
    qc_ineq = gis["quebec_bas_saint_laurent"]["spatial_inequality"]
    assert 0.0 < qc_ineq["total_disposal_gini"] < 1.0
    assert qc_ineq["total_disposal_theil_t"] > 0.0
    assert len(gis["quebec_bas_saint_laurent"]["nearest_hub_distance_km"]) == 8

    root = Path(__file__).resolve().parents[1]
    assert (root / gis["quebec_bas_saint_laurent"]["map_path"]).exists()
    assert (root / gis["iran_gilan_proposed"]["map_path"]).exists()
    assert gis["iran_gilan_proposed"]["corridor_span_rasht_to_roudsar_km"] > 50.0


def test_environmental_and_iran_integrity() -> None:
    data = circuitloop.simulate(seed=42)
    supply, _, _ = circuitloop.forecast(data)
    milp_base = solve_milp(supply, radius=60, scale=100)
    env = run_environmental_assessment(milp_base)

    ts = env["transport_ghg_sensitivity"]
    assert "uk_desnz_2025_all_hgv_avg" in ts
    assert "us_epa_2025_mhd_truck" in ts
    assert ts["uk_desnz_2025_all_hgv_avg"]["optimized_one_way_kg_co2e"] < (
        ts["uk_desnz_2025_all_hgv_avg"]["external_only_one_way_kg_co2e"]
    )
    assert "exclude avoided" in env["integrity_notice"].lower()

    iran = build_iran_case_study()
    assert iran["case_study_status"] == "proposed_comparative_case_study_no_public_facility_timeseries"
    assert len(iran["verified_literature_context"]) >= 5
    assert len(iran["data_gaps_explicitly_documented"]) >= 3

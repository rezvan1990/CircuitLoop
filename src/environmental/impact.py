"""Environmental impact assessment, circular economy metrics, and LCA framework.

Uses verified official emission factors:
  - UK DESNZ GHG Conversion Factors 2025 (All HGVs, average laden): 0.10163 kg CO2e / tonne-km
    (sensitivity range: 0.07800 articulated to 0.19748 rigid).
  - US EPA GHG Emission Factors Hub 2025 (Medium- & Heavy-Duty Truck, Table 8):
    0.18748 kg CO2e / short ton-mile (~0.12841 kg CO2e / tonne-km, tank-to-wheel).
  - Waste disposal factors from US EPA 2025 Table 9 & UK DESNZ 2025 explicitly EXCLUDE
    avoided virgin-production emissions; therefore this module NEVER claims unmeasured
    life-cycle avoided-emissions savings.

Energy consumption scenarios are clearly labeled as parametric assumptions.
"""

from __future__ import annotations

from typing import Any

# Verified transport emission factors (kg CO2e per metric tonne-km)
TRANSPORT_FACTORS: dict[str, dict[str, Any]] = {
    "uk_desnz_2025_all_hgv_avg": {
        "value_kg_co2e_per_tkm": 0.10163,
        "source": "UK DESNZ GHG Conversion Factors 2025 (All HGVs, average laden)",
        "boundary": "Scope 3 direct vehicle combustion",
    },
    "uk_desnz_2025_artic_avg": {
        "value_kg_co2e_per_tkm": 0.07800,
        "source": "UK DESNZ GHG Conversion Factors 2025 (All articulated HGVs, average laden)",
        "boundary": "Scope 3 direct vehicle combustion",
    },
    "uk_desnz_2025_rigid_avg": {
        "value_kg_co2e_per_tkm": 0.19748,
        "source": "UK DESNZ GHG Conversion Factors 2025 (All rigid HGVs, average laden)",
        "boundary": "Scope 3 direct vehicle combustion",
    },
    "us_epa_2025_mhd_truck": {
        "value_kg_co2e_per_tkm": 0.12841,
        "source": "US EPA GHG Emission Factors Hub 2025, Table 8 (0.18748 kg CO2e/short ton-mile converted)",
        "boundary": "Tank-to-wheel combustion only (AR5 GWPs)",
    },
}

# Verified waste-handling factors (excluding avoided virgin production credits!)
WASTE_FACTORS: dict[str, dict[str, Any]] = {
    "us_epa_2025_mixed_electronics_recycled": {
        "kg_co2e_per_tonne": 22.05,
        "raw_value": "0.02 MTCO2e / short ton",
        "source": "US EPA GHG Emission Factors Hub 2025, Table 9",
        "note": "Excludes avoided emissions; includes transport & MRF sorting.",
    },
    "us_epa_2025_mixed_electronics_landfilled": {
        "kg_co2e_per_tonne": 22.05,
        "raw_value": "0.02 MTCO2e / short ton",
        "source": "US EPA GHG Emission Factors Hub 2025, Table 9",
        "note": "Excludes avoided emissions; equal to recycled under Scope 3 cut-off.",
    },
    "uk_desnz_2025_weee_mixed_recycled": {
        "kg_co2e_per_tonne": 4.68568,
        "source": "UK DESNZ GHG Conversion Factors 2025, Waste disposal sheet",
        "note": "Transport/handling to MRF only; cannot be used alone to claim lifecycle merit.",
    },
    "uk_desnz_2025_weee_mixed_landfilled": {
        "kg_co2e_per_tonne": 8.98311,
        "source": "UK DESNZ GHG Conversion Factors 2025, Waste disposal sheet",
    },
}

# Parametric energy consumption scenarios (ASSUMPTIONS — clearly labeled!)
# Mechanical PCB shredding/separation electricity intensity assumptions (kWh per kg scrap).
ENERGY_SCENARIOS_KWH_PER_KG = {
    "low_energy_manual_dismantling": 0.35,
    "baseline_mechanical_separation": 0.65,
    "high_energy_fine_milling": 1.10,
}

# Material recovery yield assumptions for diverted PCB scrap (parametric, NOT measured)
MATERIAL_RECOVERY_ASSUMPTIONS = {
    "copper_recovery_rate": 0.16,  # 16% recoverable copper fraction by mass (parametric assumption)
    "ferrous_and_other_metals_rate": 0.10,  # 10% other metals (parametric assumption)
    "non_metallic_fraction_rate": 0.74,  # 74% fiberglass/epoxy resin fraction
}


def run_environmental_assessment(milp_baseline: dict[str, Any]) -> dict[str, Any]:
    """Compute transport GHG sensitivity, circularity indicators, and energy scenarios."""
    local_kg = float(milp_baseline["local_kg"])
    ext_kg = float(milp_baseline["external_kg"])
    total_kg = local_kg + ext_kg
    local_tkm = float(milp_baseline["local_tonne_km"])
    ext_tkm = float(milp_baseline["external_tonne_km"])
    total_tkm = float(milp_baseline["total_tonne_km"])
    ext_only_tkm = (total_kg * 180.0) / 1000.0

    # 1. Transport GHG sensitivity across verified EPA and UK DESNZ factors
    transport_sensitivity = {}
    for key, info in TRANSPORT_FACTORS.items():
        ef = info["value_kg_co2e_per_tkm"]
        opt_co2 = total_tkm * ef
        base_co2 = ext_only_tkm * ef
        # Round-trip sensitivity (x1.5 assuming 50% empty backhaul)
        opt_co2_backhaul = opt_co2 * 1.5
        base_co2_backhaul = base_co2 * 1.5
        transport_sensitivity[key] = {
            "source": info["source"],
            "ef_kg_co2e_per_tkm": ef,
            "optimized_one_way_kg_co2e": round(opt_co2, 4),
            "external_only_one_way_kg_co2e": round(base_co2, 4),
            "one_way_reduction_pct": round(100.0 * (1.0 - opt_co2 / max(base_co2, 1e-9)), 2),
            "optimized_with_50pct_backhaul_kg_co2e": round(opt_co2_backhaul, 4),
            "external_only_with_50pct_backhaul_kg_co2e": round(base_co2_backhaul, 4),
        }

    # 2. Material recovery & circular economy indicators (parametric estimates)
    diversion_rate_pct = round(100.0 * local_kg / max(total_kg, 1e-9), 2)
    copper_kg = round(local_kg * MATERIAL_RECOVERY_ASSUMPTIONS["copper_recovery_rate"], 2)
    other_metals_kg = round(
        local_kg * MATERIAL_RECOVERY_ASSUMPTIONS["ferrous_and_other_metals_rate"], 2
    )
    non_metallic_kg = round(
        local_kg * MATERIAL_RECOVERY_ASSUMPTIONS["non_metallic_fraction_rate"], 2
    )

    # Circularity Index (0 to 1): diversion share * effective metallic recovery fraction + partial NMF valorization
    # Clearly labeled as a parametric composite indicator.
    recoverable_metal_share = (
        MATERIAL_RECOVERY_ASSUMPTIONS["copper_recovery_rate"]
        + MATERIAL_RECOVERY_ASSUMPTIONS["ferrous_and_other_metals_rate"]
    )
    material_circularity_proxy = round(
        (local_kg / max(total_kg, 1e-9)) * recoverable_metal_share, 4
    )

    # 3. Energy consumption scenarios (clearly labeled as parametric assumptions)
    # Using Quebec low-carbon hydro grid assumption vs fossil-heavy grid assumption for comparative illustration
    grid_intensity_scenarios_kg_per_kwh = {
        "quebec_low_carbon_hydro_assumption": 0.002,  # Illustrative hydro-dominated grid
        "fossil_dominated_grid_assumption": 0.500,  # Illustrative natural-gas/fossil grid
    }
    energy_scenarios = {}
    for s_name, kwh_per_kg in ENERGY_SCENARIOS_KWH_PER_KG.items():
        weekly_kwh = round(local_kg * kwh_per_kg, 2)
        energy_scenarios[s_name] = {
            "assumption_kwh_per_kg": kwh_per_kg,
            "weekly_electricity_kwh": weekly_kwh,
            "est_electricity_co2e_low_carbon_grid_kg": round(
                weekly_kwh * grid_intensity_scenarios_kg_per_kwh["quebec_low_carbon_hydro_assumption"],
                4,
            ),
            "est_electricity_co2e_fossil_grid_kg": round(
                weekly_kwh * grid_intensity_scenarios_kg_per_kwh["fossil_dominated_grid_assumption"],
                4,
            ),
        }

    return {
        "data_origin": "estimated_scenarios_using_verified_default_factors",
        "integrity_notice": (
            "All environmental figures are scenario estimates, not measured industrial reductions. "
            "US EPA 2025 Table 9 and UK DESNZ 2025 waste factors exclude avoided virgin-production "
            "emissions and therefore do not claim net life-cycle GHG savings from recycling."
        ),
        "scenario_evaluated": {
            "name": "MILP Baseline (radius=60km, capacity=100%, fixed_dispatch=6 CAD/route)",
            "total_weekly_scrap_kg": round(total_kg, 2),
            "locally_diverted_kg": round(local_kg, 2),
            "external_handler_kg": round(ext_kg, 2),
            "local_tonne_km": round(local_tkm, 4),
            "external_tonne_km": round(ext_tkm, 4),
            "total_tonne_km": round(total_tkm, 4),
        },
        "circular_economy_indicators": {
            "waste_diversion_rate_pct": diversion_rate_pct,
            "parametric_copper_recovery_kg_per_week": copper_kg,
            "parametric_other_metals_recovery_kg_per_week": other_metals_kg,
            "parametric_non_metallic_fraction_kg_per_week": non_metallic_kg,
            "parametric_metallic_circularity_index": material_circularity_proxy,
            "assumptions": MATERIAL_RECOVERY_ASSUMPTIONS,
        },
        "transport_ghg_sensitivity": transport_sensitivity,
        "waste_treatment_factors_reference": WASTE_FACTORS,
        "energy_consumption_scenarios_parametric": energy_scenarios,
        "lca_framework": {
            "standard_alignment": "ISO 14040 / ISO 14044 methodological structure (screening-level)",
            "functional_unit": "Management of 1 metric tonne (1,000 kg) of regional industrial PCB/electronics scrap per planning period.",
            "system_boundary": "Gate-to-gate / gate-to-grave: factory collection, regional freight transport, mechanical separation/sorting at hub, or external transport.",
            "explicit_exclusions": [
                "Upstream virgin electronics manufacturing.",
                "Avoided-burden credits from secondary copper/precious-metal smelting (requires full process-level LCI such as Rubin et al. 2014 or Ghodrat et al. 2017).",
                "Downstream toxic leachate or pyrometallurgical air emissions.",
            ],
        },
    }

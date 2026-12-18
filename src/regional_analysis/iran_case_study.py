"""Northern Iran (Gilan Province) proposed comparative case study module.

Research integrity notice:
No facility-level weekly industrial waste time series or electronics/PCB scrap dataset
for Gilan Province (Rasht, Lahijan, Roudsar) is publicly available. This module strictly
records verified published literature and institutional context and defines a harmonized
data-collection schema for future empirical comparison with Eastern Quebec.
Zero synthetic or fabricated Iranian factory records are generated.
"""

from __future__ import annotations

from typing import Any


def build_iran_case_study() -> dict[str, Any]:
    """Return verified published Gilan context and the proposed comparative protocol."""
    return {
        "case_study_status": "proposed_comparative_case_study_no_public_facility_timeseries",
        "data_origin": "verified_published_literature_only_zero_fabricated_records",
        "region": "Gilan Province (Rasht, Lahijan, Roudsar, Bandar Anzali, Roudbar, Talesh), Northern Iran",
        "research_motivation": (
            "Grounded in practical industrial experience in electronics manufacturing, quality "
            "control, production planning, and AI-based industrial inspection in Iran, examining "
            "how regional circular-economy frameworks transfer between emerging industrial corridors "
            "(Northern Iran) and rural/peri-urban regions with public municipal reporting (Eastern Quebec)."
        ),
        "verified_literature_context": [
            {
                "citation": "Mohammadnejad, S. (2009). Asian Journal of Chemistry, 21(2), 1581-1588.",
                "url": "https://asianpubs.org/index.php/ajchem/article/download/18868/18817",
                "scope": "Questionnaire survey of 142 industrial establishments across Rasht, Bandar Anzali, Lahijan, Roudbar, and Talesh (approx. 1,976 industrial units province-wide at survey time).",
                "verified_findings": {
                    "food_industry_waste_t_per_yr": 83338,
                    "plastics_and_chemicals_t_per_yr": 24246,
                    "non_metallic_minerals_t_per_yr": 27455,
                    "paper_and_pulp_t_per_yr": 6542,
                    "metal_industry_t_per_yr": 4258,
                    "wood_industry_t_per_yr": 1644,
                    "car_industry_t_per_yr": 1243,
                    "textile_industry_t_per_yr": 330,
                    "food_putrescible_share_pct": 73.7,
                    "non_organic_packaging_share_pct": 71.4,
                },
                "limitation": "Historical cross-sectional survey (~2009), not official time-series reporting.",
            },
            {
                "citation": "Bakhshipour et al. (2021). Caspian Journal of Environmental Sciences.",
                "doi": "10.22124/cjes.2021.4506",
                "scope": "Municipal solid waste (MSW) in Rasht City, Gilan Province.",
                "verified_findings": {
                    "rasht_msw_t_per_day": 800,
                    "organic_share_pct_min": 75.0,
                    "saravan_landfill_t_per_day": 500,
                    "saravan_landfill_area_ha": 30,
                },
                "limitation": "Municipal solid waste (MSW), not industrial PCB/manufacturing waste.",
            },
            {
                "citation": "Avarand, Tavakoli, & Mahdiany Bora (2023). Integrated Environmental Assessment and Management, 19(5), 1385-1393.",
                "doi": "10.1002/ieam.4751",
                "scope": "LCA of urban waste management scenarios in Rasht (IWM-1, Eco-Indicator 99).",
                "verified_findings": {
                    "best_scenario_split": "40% compost, 25% recycling, 20% sanitary landfill, 15% incineration"
                },
            },
            {
                "citation": "Javahershenas et al. (2020). International Journal of Environmental Analytical Chemistry, 102(2), 558-574.",
                "doi": "10.1080/03067319.2020.1724984",
                "scope": "Lahijan dumping site (Tamoshal) leachate impact on surface and groundwater.",
                "verified_findings": {
                    "leachate_treatment_present": False,
                    "exceeded_parameters_seasonal_river": [
                        "turbidity", "BOD5", "COD", "EC", "TDS", "Mn", "Ni"
                    ],
                },
            },
            {
                "citation": "Abedinzadeh & Feyzi (2026). Journal of Environmental Research and Technology, 11(19), 153-173.",
                "doi": "10.66224/jert.51739.11.19.153",
                "scope": "Linear programming allocation of MSW across Gilan Province using regional hubs.",
            },
            {
                "citation": "Golhosseini & Ghazizade (2024). Environmental Protection Research, 16-29.",
                "doi": "10.37256/epr.4120243553",
                "scope": "National MSW status across all 31 Iranian provinces.",
                "verified_findings": {
                    "national_msw_kg_per_capita_day": 0.63,
                    "organic_share_pct": 70.0,
                    "open_dumping_share_pct_min": 90.0,
                },
            },
            {
                "citation": "Mehr News Agency (21 April 2025 / 1 Ordibehesht 1404), quoting Gilan Director General of Industry, Mine and Trade.",
                "url": "https://www.mehrnews.com/news/6442134",
                "scope": "Industrial licensing context in Roudsar County.",
                "verified_findings": {
                    "roudsar_active_licensed_industrial_units": 92,
                    "roudsar_direct_industrial_jobs": 2840,
                    "roudsar_new_projects_under_construction": 15,
                },
                "limitation": "Licensing/employment count only; no waste tonnage reported.",
            },
        ],
        "data_gaps_explicitly_documented": [
            "No publicly available weekly or monthly facility-level industrial waste time series in Rasht, Lahijan, or Roudsar.",
            "No public electronics manufacturing or PCB scrap generation dataset for Gilan Province.",
            "No public county-level (shahrestan) industrial waste inventory from the Department of Environment.",
            "No machine-readable transport distance/routing logs between Gilan industrial estates and licensed recyclers.",
        ],
        "harmonized_comparison_schema": [
            {"field": "region_id", "quebec_unit": "MRC (8 Bas-Saint-Laurent MRCs)", "iran_unit": "Shahrestan (Rasht, Lahijan, Roudsar, etc.)"},
            {"field": "facility_id", "quebec_unit": "Aggregated MRC / anonymized SME", "iran_unit": "Anonymized licensed unit (ISIPO / MIMT)"},
            {"field": "waste_stream", "quebec_unit": "ICI residual / electronics scrap", "iran_unit": "ISIC industrial group & stream (metals, plastics, organics, e-waste/PCB)"},
            {"field": "mass_kg_per_week", "quebec_unit": "Weighbridge / annual MELCCFP tonnage", "iran_unit": "On-site audit weighing + collector logs (52-week target)"},
            {"field": "location_status", "quebec_unit": "actual (MRC seats) vs hypothetical (hubs)", "iran_unit": "actual (city/estate coords) vs hypothetical (proposed hubs)"},
            {"field": "diversion_and_ghg", "quebec_unit": "Diversion %, tonne-km, kg CO2e", "iran_unit": "Harmonized diversion %, tonne-km, kg CO2e"},
        ],
    }

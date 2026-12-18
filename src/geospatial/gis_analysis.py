"""GIS-based geospatial analysis and interactive Folium maps using GeoPandas.

Implements:
  - Real WGS84 geographic coordinates for the 8 Bas-Saint-Laurent MRCs (Eastern Quebec)
    and key Gilan Province cities (Northern Iran: Rasht, Lahijan, Roudsar, Bandar Anzali,
    Roudbar, Talesh, Astara).
  - Clearly labeled HYPOTHETICAL regional processing hubs for accessibility & routing analysis.
  - Projected metric CRS distance matrices (EPSG:32185 NAD83 / MTM zone 5 for Eastern Quebec;
    EPSG:32639 WGS84 / UTM zone 39N for Gilan) with 1.25 road-circuity adjustment.
  - Regional accessibility index (inverse-distance weighted hub proximity).
  - Spatial inequality indicators: Gini coefficient, Theil T index, and Coefficient of Variation.
  - Interactive Folium HTML maps exported to docs/maps/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import numpy as np
from shapely.geometry import Point

from src.regional_analysis.quebec import load as load_quebec

ROOT = Path(__file__).resolve().parents[2]
MAPS_DIR = ROOT / "docs" / "maps"

# REAL geographic coordinates (WGS84 lat, lon) of the 8 Bas-Saint-Laurent MRC seat municipalities.
QUEBEC_MRC_COORDS: dict[str, tuple[float, float, str]] = {
    "La Matapédia": (48.4667, -67.4333, "Amqui (MRC seat, real)"),
    "La Matanie": (48.8500, -67.5333, "Matane (MRC seat, real)"),
    "La Mitis": (48.6000, -68.1833, "Mont-Joli (MRC seat, real)"),
    "Rimouski-Neigette": (48.4489, -68.5239, "Rimouski (MRC seat, real)"),
    "Les Basques": (48.1267, -69.1767, "Trois-Pistoles (MRC seat, real)"),
    "Rivière-du-Loup": (47.8364, -69.5356, "Rivière-du-Loup (MRC seat, real)"),
    "Témiscouata": (47.6833, -68.8833, "Témiscouata-sur-le-Lac (MRC seat, real)"),
    "Kamouraska": (47.5617, -69.8736, "Saint-Pascal (MRC seat, real)"),
}

# HYPOTHETICAL regional circular-economy hubs (clearly labeled as hypothetical for GIS modeling).
QUEBEC_HYPOTHETICAL_HUBS: list[dict[str, Any]] = [
    {
        "hub_id": "BSL-Hub-West",
        "name": "Rivière-du-Loup Corridor Hub (Hypothetical)",
        "lat": 47.8400,
        "lon": -69.5200,
        "location_status": "hypothetical",
    },
    {
        "hub_id": "BSL-Hub-Center",
        "name": "Rimouski Industrial Hub (Hypothetical)",
        "lat": 48.4550,
        "lon": -68.5000,
        "location_status": "hypothetical",
    },
    {
        "hub_id": "BSL-Hub-East",
        "name": "Matane–Mont-Joli Hub (Hypothetical)",
        "lat": 48.7200,
        "lon": -67.8500,
        "location_status": "hypothetical",
    },
]

# REAL geographic coordinates (WGS84 lat, lon) of key Gilan Province cities (proposed case study).
GILAN_CITIES: list[dict[str, Any]] = [
    {
        "city": "Rasht",
        "lat": 37.2808,
        "lon": 49.5832,
        "role": "Provincial capital & primary industrial corridor (proposed study site)",
        "verified_note": "~800 t/day MSW; Saravan landfill ~500 t/day (Bakhshipour et al., 2021). Industrial time series not publicly available.",
        "location_status": "actual_city_centroid",
    },
    {
        "city": "Lahijan",
        "lat": 37.2071,
        "lon": 50.0039,
        "role": "Eastern Gilan manufacturing & agro-industrial city (proposed study site)",
        "verified_note": "Tamoshal landfill leachate study documented groundwater/river exceedance (Javahershenas et al., 2020).",
        "location_status": "actual_city_centroid",
    },
    {
        "city": "Roudsar",
        "lat": 37.1376,
        "lon": 50.2880,
        "role": "Eastern coastal county (proposed study site)",
        "verified_note": "92 active licensed industrial units, 2,840 direct jobs (Mehr News, April 2025); no public waste tonnage.",
        "location_status": "actual_city_centroid",
    },
    {
        "city": "Bandar Anzali",
        "lat": 37.4727,
        "lon": 49.4622,
        "role": "Caspian port & Free Trade-Industrial Zone (contextual node)",
        "verified_note": "Included in Mohammadnejad (2009) Gilan industrial waste survey.",
        "location_status": "actual_city_centroid",
    },
    {
        "city": "Roudbar",
        "lat": 36.8180,
        "lon": 49.4167,
        "role": "Southern transit corridor to Qazvin/Tehran (contextual node)",
        "verified_note": "Included in Mohammadnejad (2009) Gilan industrial waste survey.",
        "location_status": "actual_city_centroid",
    },
    {
        "city": "Talesh",
        "lat": 37.8016,
        "lon": 48.9066,
        "role": "Western Gilan coastal county (contextual node)",
        "verified_note": "Included in Mohammadnejad (2009) Gilan industrial waste survey.",
        "location_status": "actual_city_centroid",
    },
]

ROAD_CIRCUITY_FACTOR = 1.25


def _gini(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or np.allclose(arr.sum(), 0.0):
        return 0.0
    s = np.sort(arr)
    n = s.size
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * s) / (n * np.sum(s))) - (n + 1.0) / n)


def _theil_t(values: np.ndarray) -> float:
    """Compute Theil T spatial inequality index (0 = perfect equality)."""
    arr = np.asarray(values, dtype=float)
    pos = arr[arr > 0]
    if pos.size == 0:
        return 0.0
    mean_v = float(np.mean(pos))
    ratios = pos / mean_v
    return float(np.mean(ratios * np.log(ratios)))


def _build_quebec_map(
    mrc_gdf: gpd.GeoDataFrame,
    hub_gdf: gpd.GeoDataFrame,
    nearest_hub_km: dict[str, float],
) -> Path:
    """Generate interactive Folium map of Bas-Saint-Laurent 8 MRCs and hypothetical hubs."""
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    m = folium.Map(location=[48.20, -68.65], zoom_start=8, tiles="OpenStreetMap")

    # Add MRC markers (real coordinates + real 2023 MELCCFP data)
    for _, row in mrc_gdf.iterrows():
        is_export = row["outside_t"] > 0
        color = "#d95f02" if is_export else "#1b7837"
        radius = 8 + min(18, float(row["total_t"]) / 650.0)
        popup_html = (
            f"<b>{row['mrc']}</b> (Real MRC seat)<br>"
            f"Population: {int(row['population']):,}<br>"
            f"Inside-MRC disposal: {int(row['inside_t']):,} t<br>"
            f"Outside-MRC disposal: {int(row['outside_t']):,} t<br>"
            f"Total ICI (2023): {int(row['total_t']):,} t ({row['per_capita_kg']:.1f} kg/cap)<br>"
            f"Est. road distance to nearest hypothetical hub: {nearest_hub_km[row['mrc']]:.1f} km"
        )
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=f"{row['mrc']}: {int(row['total_t']):,} t ({'Exports out-of-MRC' if is_export else 'Disposed in-MRC'})",
        ).add_to(m)

    # Add hypothetical regional hubs
    for _, h in hub_gdf.iterrows():
        folium.Marker(
            location=[h["lat"], h["lon"]],
            icon=folium.Icon(color="darkblue", icon="industry", prefix="fa"),
            popup=folium.Popup(
                f"<b>{h['name']}</b><br>Status: <i>Hypothetical modeling node</i>",
                max_width=260,
            ),
            tooltip=h["name"],
        ).add_to(m)

    legend_html = """
    <div style="position:fixed;bottom:20px;left:20px;z-index:9999;background:white;
                padding:10px 12px;border:1px solid #ccc;border-radius:8px;font-size:12px;
                box-shadow:0 2px 6px rgba(0,0,0,0.15);">
      <b>Bas-Saint-Laurent ICI Disposal (2023, Real Data)</b><br>
      <span style="color:#1b7837;">&#9679;</span> Disposed inside MRC (4 MRCs)<br>
      <span style="color:#d95f02;">&#9679;</span> Exported outside MRC (4 MRCs, 9,399 t)<br>
      <span style="color:#003366;">&#9632;</span> Hypothetical regional hub (modeling only)
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    out_path = MAPS_DIR / "quebec_bsl_map.html"
    m.save(str(out_path))
    return out_path


def _build_gilan_map(gilan_gdf: gpd.GeoDataFrame) -> Path:
    """Generate interactive Folium map of Northern Iran (Gilan) proposed comparative study cities."""
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    m = folium.Map(location=[37.25, 49.65], zoom_start=9, tiles="OpenStreetMap")

    for _, row in gilan_gdf.iterrows():
        is_primary = row["city"] in {"Rasht", "Lahijan", "Roudsar"}
        color = "#0b5394" if is_primary else "#6c757d"
        popup_html = (
            f"<b>{row['city']}, Gilan Province</b> (Actual city centroid)<br>"
            f"<i>{row['role']}</i><br>"
            f"Verified context: {row['verified_note']}<br>"
            f"<b>Note:</b> Proposed comparative study region; no fabricated facility records."
        )
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=11 if is_primary else 7,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=folium.Popup(popup_html, max_width=320),
            tooltip=f"{row['city']} ({'Primary proposed study city' if is_primary else 'Contextual city'})",
        ).add_to(m)

    # Connect Rasht -> Lahijan -> Roudsar eastern industrial corridor (real geographic corridor)
    corridor = [
        [37.2808, 49.5832],
        [37.2071, 50.0039],
        [37.1376, 50.2880],
    ]
    folium.PolyLine(
        corridor,
        color="#0b5394",
        weight=2.5,
        dash_array="6 6",
        tooltip="Proposed Eastern Gilan comparative corridor (Rasht - Lahijan - Roudsar)",
    ).add_to(m)

    legend_html = """
    <div style="position:fixed;bottom:20px;left:20px;z-index:9999;background:white;
                padding:10px 12px;border:1px solid #ccc;border-radius:8px;font-size:12px;
                box-shadow:0 2px 6px rgba(0,0,0,0.15);">
      <b>Gilan Province — Proposed Comparative Case Study</b><br>
      <span style="color:#0b5394;">&#9679;</span> Primary proposed cities (Rasht, Lahijan, Roudsar)<br>
      <span style="color:#6c757d;">&#9679;</span> Contextual Gilan cities (Anzali, Roudbar, Talesh)<br>
      <i>Actual city coordinates; no synthetic/fabricated factory data.</i>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    out_path = MAPS_DIR / "gilan_proposed_map.html"
    m.save(str(out_path))
    return out_path


def run_geospatial_analysis() -> dict[str, Any]:
    """Run GeoPandas spatial analysis for Eastern Quebec and Gilan, and build Folium maps."""
    qc_data = load_quebec()

    mrc_rows = []
    for mrc, d in qc_data.items():
        lat, lon, label = QUEBEC_MRC_COORDS[mrc]
        mrc_rows.append(
            {
                "mrc": mrc,
                "seat_label": label,
                "lat": lat,
                "lon": lon,
                "population": d["population"],
                "inside_t": d["inside_t"],
                "outside_t": d["outside_t"],
                "total_t": d["total_t"],
                "per_capita_kg": round(1000.0 * d["total_t"] / d["population"], 1),
                "location_status": "actual_mrc_seat",
                "geometry": Point(lon, lat),
            }
        )
    mrc_gdf = gpd.GeoDataFrame(mrc_rows, crs="EPSG:4326")
    hub_gdf = gpd.GeoDataFrame(
        [
            {**h, "geometry": Point(h["lon"], h["lat"])}
            for h in QUEBEC_HYPOTHETICAL_HUBS
        ],
        crs="EPSG:4326",
    )

    # Project to NAD83 / MTM zone 5 (EPSG:32185) for accurate metric distances in Eastern Quebec
    mrc_proj = mrc_gdf.to_crs("EPSG:32185")
    hub_proj = hub_gdf.to_crs("EPSG:32185")

    dist_matrix_km: dict[str, dict[str, float]] = {}
    nearest_hub_km: dict[str, float] = {}
    accessibility_index: dict[str, float] = {}
    for _, m_row in mrc_proj.iterrows():
        mrc_name = m_row["mrc"]
        dists = {}
        inv_sum = 0.0
        for _, h_row in hub_proj.iterrows():
            euclid_km = float(m_row.geometry.distance(h_row.geometry)) / 1000.0
            road_km = round(euclid_km * ROAD_CIRCUITY_FACTOR, 2)
            dists[h_row["hub_id"]] = road_km
            # Inverse-distance accessibility score (with 5 km floor to avoid singularity)
            inv_sum += 1.0 / max(road_km, 5.0)
        dist_matrix_km[mrc_name] = dists
        nearest_hub_km[mrc_name] = min(dists.values())
        accessibility_index[mrc_name] = round(inv_sum * 100.0, 2)

    totals_arr = mrc_gdf["total_t"].to_numpy(dtype=float)
    percap_arr = mrc_gdf["per_capita_kg"].to_numpy(dtype=float)
    near_arr = np.array([nearest_hub_km[m] for m in mrc_gdf["mrc"]], dtype=float)
    out_mask = mrc_gdf["outside_t"].to_numpy(dtype=float) > 0

    qc_map_path = _build_quebec_map(mrc_gdf, hub_gdf, nearest_hub_km)

    # Northern Iran (Gilan) GeoDataFrame projected to UTM Zone 39N (EPSG:32639)
    gilan_gdf = gpd.GeoDataFrame(
        [{**c, "geometry": Point(c["lon"], c["lat"])} for c in GILAN_CITIES],
        crs="EPSG:4326",
    )
    gilan_proj = gilan_gdf.to_crs("EPSG:32639")
    rasht_geom = gilan_proj.loc[gilan_proj["city"] == "Rasht", "geometry"].iloc[0]
    gilan_dist_from_rasht_km = {}
    for _, row in gilan_proj.iterrows():
        euclid_km = float(row.geometry.distance(rasht_geom)) / 1000.0
        gilan_dist_from_rasht_km[row["city"]] = round(euclid_km * ROAD_CIRCUITY_FACTOR, 2)

    gilan_map_path = _build_gilan_map(gilan_gdf)

    return {
        "crs_metadata": {
            "geographic_crs": "EPSG:4326 (WGS84)",
            "quebec_projected_crs": "EPSG:32185 (NAD83 / MTM zone 5)",
            "gilan_projected_crs": "EPSG:32639 (WGS84 / UTM zone 39N)",
            "road_circuity_factor": ROAD_CIRCUITY_FACTOR,
        },
        "quebec_bas_saint_laurent": {
            "location_provenance": {
                "mrc_seats": "actual geographic coordinates",
                "regional_hubs": "hypothetical modeling locations",
            },
            "distance_to_hypothetical_hubs_km": dist_matrix_km,
            "nearest_hub_distance_km": nearest_hub_km,
            "accessibility_index": accessibility_index,
            "spatial_inequality": {
                "total_disposal_gini": round(_gini(totals_arr), 4),
                "total_disposal_theil_t": round(_theil_t(totals_arr), 4),
                "per_capita_disposal_gini": round(_gini(percap_arr), 4),
                "per_capita_disposal_cv": round(
                    float(np.std(percap_arr) / np.mean(percap_arr)), 4
                ),
                "nearest_hub_distance_gini": round(_gini(near_arr), 4),
                "mean_nearest_hub_km_all": round(float(np.mean(near_arr)), 2),
                "mean_nearest_hub_km_exporting_mrcs": round(float(np.mean(near_arr[out_mask])), 2),
                "mean_nearest_hub_km_in_mrc_disposal": round(
                    float(np.mean(near_arr[~out_mask])), 2
                ),
            },
            "map_path": str(qc_map_path.relative_to(ROOT)),
        },
        "iran_gilan_proposed": {
            "location_provenance": {
                "cities": "actual WGS84 city centroids",
                "industrial_facilities": "none fabricated — proposed empirical collection",
            },
            "est_road_distance_from_rasht_km": gilan_dist_from_rasht_km,
            "corridor_span_rasht_to_roudsar_km": gilan_dist_from_rasht_km["Roudsar"],
            "map_path": str(gilan_map_path.relative_to(ROOT)),
        },
    }

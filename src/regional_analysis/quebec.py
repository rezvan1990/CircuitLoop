"""Quebec Bas-Saint-Laurent 8-MRC regional ICI waste disposal analysis.

Integrates the CircuitLoop-Quebec regional module using official 2023 Quebec government
(MELCCFP) MRC-level industrial, commercial, and institutional (ICI) disposal tonnage data
and evaluates hypothetical shared regional waste-audit allocation policies (volume vs equity).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = ROOT / "data" / "raw" / "quebec.csv"
SCENARIOS_CSV = ROOT / "data" / "processed" / "scenarios.csv"
DOCS_SCENARIOS_CSV = ROOT / "docs" / "scenarios.csv"
REGION_TEMPLATE = ROOT / "templates" / "region.html.in"
DOCS_REGION_HTML = ROOT / "docs" / "region.html"

SOURCE_URL = (
    "https://www.environnement.gouv.qc.ca/matieres/donnees-elimination/tonnages-2023-MRC.pdf"
)


def load(csv_path: Path | None = None) -> dict[str, dict[str, int]]:
    """Load and validate the 8 Bas-Saint-Laurent MRC ICI disposal records (2023)."""
    path = csv_path or DATA_CSV
    with path.open(encoding="utf8") as f:
        data: dict[str, dict[str, int]] = {}
        for r in csv.DictReader(f):
            name = r.pop("mrc")
            d = {k: int(v) for k, v in r.items()}
            if name in data or min(d.values()) < 0 or d["inside_t"] + d["outside_t"] != d["total_t"]:
                raise ValueError(f"Invalid MRC record: {name}")
            data[name] = d
        return data


def allocation(
    outside: dict[str, int | float], budget: float, policy: str
) -> dict[str, float]:
    """Allocate a hypothetical shared audit budget (tonnes/year) across out-of-MRC streams.

    Policies
    --------
    volume : greedy allocation prioritizing the largest out-of-MRC stream first.
    equity : proportional allocation covering an equal share of each affected MRC.
    """
    if budget < 0 or policy not in ("volume", "equity"):
        raise ValueError("Check budget or policy")
    total_out = sum(outside.values())
    remaining = min(float(budget), float(total_out))
    if policy == "equity":
        if total_out <= 0:
            return {k: 0.0 for k in outside}
        return {k: remaining * v / total_out for k, v in outside.items()}
    result: dict[str, float] = {}
    for k in sorted(outside, key=lambda key: outside[key], reverse=True):
        alloc = min(remaining, float(outside[k]))
        result[k] = alloc
        remaining -= alloc
    return result


def build_quebec_analysis() -> dict[str, Any]:
    """Run the Bas-Saint-Laurent analysis, write scenarios.csv and docs/region.html."""
    data = load()
    outside = {k: d["outside_t"] for k, d in data.items() if d["outside_t"] > 0}
    total_t = sum(d["total_t"] for d in data.values())
    inside_t = sum(d["inside_t"] for d in data.values())
    external_t = sum(outside.values())
    total_pop = sum(d["population"] for d in data.values())

    scenario_rows: list[list[Any]] = []
    for budget in range(500, 10001, 500):
        for policy in ("volume", "equity"):
            alloc = allocation(outside, budget, policy)
            for k, v in alloc.items():
                scenario_rows.append(
                    [budget, policy, k, round(v, 3), round(v / outside[k] * 100.0, 3)]
                )

    for out_path in (SCENARIOS_CSV, DOCS_SCENARIOS_CSV):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["audit_budget_t", "policy", "mrc", "covered_t", "coverage_pct"])
            writer.writerows(scenario_rows)

    mrc_records = []
    table_html_rows = []
    for k, d in data.items():
        per_capita_kg = round(1000.0 * d["total_t"] / d["population"], 1)
        out_share = round(100.0 * d["outside_t"] / d["total_t"], 1) if d["total_t"] else 0.0
        mrc_records.append(
            {
                "mrc": k,
                "population": d["population"],
                "inside_t": d["inside_t"],
                "outside_t": d["outside_t"],
                "total_t": d["total_t"],
                "per_capita_kg": per_capita_kg,
                "outside_share_pct": out_share,
            }
        )
        table_html_rows.append(
            f"<tr><td>{k}</td><td>{d['population']:,}</td><td>{d['inside_t']:,}</td>"
            f"<td>{d['outside_t']:,}</td><td>{d['total_t']:,}</td><td>{per_capita_kg:.1f}</td></tr>"
        )

    if REGION_TEMPLATE.exists():
        page = REGION_TEMPLATE.read_text(encoding="utf8")
        replacements = {
            "TABLE": "".join(table_html_rows),
            "TOTAL": f"{total_t:,}",
            "OUT": f"{external_t:,}",
            "SHARE": f"{external_t / total_t:.1%}",
            "URL": SOURCE_URL,
        }
        for key, val in replacements.items():
            page = page.replace(f"__{key}__", val)
        DOCS_REGION_HTML.write_text(page, encoding="utf8")

    # Key 2,000 t/yr audit comparison (volume vs equity)
    vol_2000 = {k: round(v, 2) for k, v in allocation(outside, 2000, "volume").items()}
    eq_2000 = {k: round(v, 2) for k, v in allocation(outside, 2000, "equity").items()}

    return {
        "data_origin": "real_government_data_with_hypothetical_audit_scenarios",
        "source_name": "Gouvernement du Québec (MELCCFP) — Tonnages éliminés par MRC, 2023",
        "source_url": SOURCE_URL,
        "region": "Bas-Saint-Laurent (Administrative Region 01), Eastern Quebec, Canada",
        "year": 2023,
        "mrc_count": len(data),
        "mrcs_exporting_outside": len(outside),
        "total_population": total_pop,
        "total_ici_disposed_t": total_t,
        "inside_mrc_t": inside_t,
        "outside_mrc_t": external_t,
        "outside_share_pct": round(100.0 * external_t / total_t, 2),
        "regional_per_capita_kg": round(1000.0 * total_t / total_pop, 1),
        "mrcs": mrc_records,
        "audit_2000t_comparison": {
            "budget_t": 2000,
            "volume_policy_t": vol_2000,
            "equity_policy_t": eq_2000,
            "equity_coverage_pct_each": round(100.0 * 2000.0 / external_t, 2),
        },
        "scenarios_count": 40,
        "methodological_limitations": [
            "Official 2023 MELCCFP data aggregate all ICI residual streams and do not isolate PCB or electronics scrap.",
            "Out-of-MRC disposal may still remain within the Bas-Saint-Laurent administrative region.",
            "Shared audit scenarios are hypothetical; audits alone do not guarantee recycling or emission reductions.",
        ],
    }

"""Build the upgraded bilingual interactive dashboard (docs/index.html)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TEMPLATE = ROOT / "templates" / "dashboard.html.in"
OUT_HTML = ROOT / "docs" / "index.html"


def build() -> None:
    base = json.loads((ROOT / "results.json").read_text(encoding="utf8"))
    enriched = {
        **base,
        "forecasting": json.loads((PROCESSED / "forecasting_results.json").read_text(encoding="utf8")),
        "milp": json.loads((PROCESSED / "milp_results.json").read_text(encoding="utf8")),
        "quebec": json.loads((PROCESSED / "regional_quebec_results.json").read_text(encoding="utf8")),
        "iran": json.loads((PROCESSED / "regional_iran_case_study.json").read_text(encoding="utf8")),
        "geospatial": json.loads((PROCESSED / "geospatial_results.json").read_text(encoding="utf8")),
        "environmental": json.loads((PROCESSED / "environmental_results.json").read_text(encoding="utf8")),
    }
    html = TEMPLATE.read_text(encoding="utf8").replace(
        "__DATA__", json.dumps(enriched, ensure_ascii=False)
    )
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf8")
    print(f"Built upgraded dashboard: {OUT_HTML} ({len(html):,} bytes)")


if __name__ == "__main__":
    build()

"""Backward-compatible entrypoint for the Quebec Bas-Saint-Laurent regional module."""

from src.regional_analysis.quebec import (
    SOURCE_URL as URL,
)
from src.regional_analysis.quebec import (
    allocation,
    build_quebec_analysis,
    load,
)


def build() -> None:
    """Regenerate scenarios.csv and docs/region.html."""
    res = build_quebec_analysis()
    print(res["total_ici_disposed_t"], res["outside_mrc_t"], res["outside_share_pct"])


__all__ = ["URL", "allocation", "build", "load"]

if __name__ == "__main__":
    build()

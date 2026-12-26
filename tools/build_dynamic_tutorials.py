"""Regenerate downloadable notebooks from the two sets of tested Markdown pages.

Run `python tools/build_dynamic_tutorials.py` at the project root. Only the
standard library is needed. Code, text and plots belong in the guides.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

DOCS = Path(__file__).resolve().parents[1] / "docs"
LESSONS = (
    "course_growth",
    "course_stochastic",
    "course_consumption",
    "dp_categorical",
    "course_rbc",
    "dsge_adaptive",
    "dp_ha",
    "olg_reform",
    "course_hank",
    "dp_estimation",
    "dp_sensitivity",
    "dsge_paths",
    "dp_economy",
    "dsge_local_global",
    "dp_portfolio",
    "methods_lab",
    "dp_robustness",
    "dp_household_types",
    "dynare_comparison",
    "incidence_comparison",
    "dp_labor",
    "dp_jacobians",
    "dp_two_asset_economy",
    "dynare_estimation_workflow",
    "household_liquidity",
    "monetary_events",
    "two_asset_transition",
    "lifecycle",
    "dynare_posterior",
    "household_panel",
    "pension_budget",
    "pension_ge",
    "structural_posterior",
    "pension_transition",
    "ha_estimation",
    "pension_refinement",
    "business_risk",
    "dsge_language",
    "dynare_migration",
    "dynare_examples",
    "dynare_reporting",
    "dynare_irf_studies",
    "dynare_pac",
    "dynare_commitment",
    "dynare_heterogeneity",
    "dynare_trends",
    "dynare_policy",
    "dynare_native",
    "dynare_port",
    "dsge_methods",
    "occbin_mod",
    "dp_unified",
    "method_comparison",
)
FENCE = re.compile(r"^```python[ \t]*\n(.*?)^```[ \t]*$", flags=re.M | re.S)


def notebook(guide: Path) -> dict:
    """Preserve execution order, link to adjacent pages and normalize math for Jupyter."""
    parts = FENCE.split(guide.read_text(encoding="utf-8"))
    if len(parts) < 3:
        raise ValueError(f"No Python examples in {guide.name}")
    cells = []
    for i, source in enumerate(parts):
        code = bool(i % 2)
        if not code:
            # The notebook can be downloaded separately. Its figure cell
            # draws the same graph as the static image in the web guide.
            source = re.sub(
                r"^(?:> 🇬🇧|!\[|\[(?:Download the notebook|Descargar el cuaderno)\]).*$",
                "",
                source,
                flags=re.M,
            )
            source = re.sub(r"\]\(([^(): ]+\.(?:md|html)(?:#[^)]*)?)\)", r"](../\1)", source)
            for start, end in [(r"\(", "$"), (r"\)", "$"), (r"\[", "$$"), (r"\]", "$$")]:
                source = source.replace(start, end)
        source = source.strip()
        if not source:
            continue
        identity = f"{guide.name}-{i}-{source}".encode("utf-8")
        cell: dict = {
            "cell_type": "code" if code else "markdown",
            "id": hashlib.sha256(identity).hexdigest()[:12],
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if code:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build() -> None:
    for directory in (DOCS, DOCS / "es"):
        target = directory / "tutorials"
        target.mkdir(exist_ok=True)
        for lesson in LESSONS:
            data = notebook(directory / f"{lesson}.md")
            (target / f"{lesson}.ipynb").write_text(
                json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    build()

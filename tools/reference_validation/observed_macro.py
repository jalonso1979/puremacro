"""Rebuild the US quarterly consumption and surprise data from two original workbooks.

Run python tools/reference_validation/observed_macro.py RAW_DIR OUTPUT_DIR
with pandas and openpyxl. Keep original downloads separately. The package
contains only quarterly inputs, source hashes and the sample definition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = {
    "RCONQvQd.xlsx": (
        "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
        "real-time-data/data-files/xlsx/RCONQvQd.xlsx"
    ),
    "monetary-policy-surprises-data.xlsx": (
        "https://www.frbsf.org/wp-content/uploads/monetary-policy-surprises-data.xlsx"
    ),
}


def build(raw: Path, out: Path) -> None:
    """Require every month and an additional quarter for lagged growth."""
    rcon, mps = [raw / filename for filename in SOURCES]
    monthly = pd.read_excel(mps, sheet_name="Monthly (update 2023)")
    dates = pd.PeriodIndex(pd.to_datetime(monthly[["Year", "Month"]].assign(day=1)), freq="M")
    monthly.index = dates
    monthly = monthly.loc["1988-04":"2019-12", ["MPS", "MPS_ORTH"]]
    if (not monthly.index.equals(pd.period_range("1988-04", "2019-12", freq="M"))
            or not np.isfinite(monthly.to_numpy()).all()):
        raise ValueError("expected 381 consecutive, finite monthly surprises")
    # The spreadsheet stores percentage points. Use the released monthly
    # residual, not a sum of residuals from the separate event regressions.
    q = monthly.groupby(monthly.index.asfreq("Q")).sum(min_count=3)
    q.columns = ["raw_pp", "orthogonalized_pp"]
    levels = pd.read_excel(rcon, sheet_name="RCON")
    levels.index = pd.PeriodIndex(levels.DATE.str.replace(":", "", regex=False), freq="Q")
    levels = levels.loc["1988Q1":"2019Q4", ["RCON20Q1", "RCON24Q1"]]
    if (not levels.index.equals(pd.period_range("1988Q1", "2019Q4", freq="Q"))
            or not np.isfinite(levels.to_numpy()).all() or (levels <= 0).any().any()):
        raise ValueError("incomplete consumption vintages")
    for column, suffix in zip(levels, ("2020Q1", "2024Q1")):
        q[f"growth_{suffix}"] = 100 * np.log(levels[column] / levels[column].shift())
    if q.shape != (127, 4) or q.isna().any().any():
        raise ValueError("quarterly alignment failed")
    out.mkdir(parents=True, exist_ok=True)
    target = out / "consumption.csv"
    q.to_csv(target, index_label="quarter", float_format="%.16g", lineterminator="\n")
    manifest = {
        "sources": [
            dict(url=url, filename=name, sha256=hashlib.sha256((raw / name).read_bytes()).hexdigest())
            for name, url in SOURCES.items()
        ],
        "sample": ["1988Q2", "2019Q4"],
        "surprises": "Monthly (update 2023), MPS and MPS_ORTH summed over three months in percentage points",
        "growth": "100 times the log ratio of consecutive quarterly real PCE levels, separately by RCON vintage",
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    (out / "consumption_sources.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    build(options.raw, options.out)

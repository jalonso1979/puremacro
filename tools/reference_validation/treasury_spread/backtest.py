"""Expanding-window US Treasury 10-year minus 3-month spread forecasts.

From the repository root run
    python -m tools.reference_validation.treasury_spread.backtest
Add --details for each dated forecast and --verify-source FILE to compare the
frozen panel with the original Treasury daily archive (see README.md).
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from puremacro.asset_pricing import fit_dns


MATURITIES = {"3 Mo": 3, "6 Mo": 6, "1 Yr": 12, "2 Yr": 24,
              "3 Yr": 36, "5 Yr": 60, "7 Yr": 84, "10 Yr": 120}
HORIZONS = (1, 3, 6)
INITIAL_MONTHS = 60
LEVEL = 0.90
PANEL = Path(__file__).with_name("month_end_par_yields.csv")
PANEL_SHA256 = "7e3e703d809496a738859482058163087764485595543fea6fdb5811302ea839"
SOURCE_SHA256 = "258a594eb64e9d21d9e8574b0b8580b0a5230dce56bb284ec6aa49a9a260897f"


def load_panel() -> pd.DataFrame:
    """Read the frozen observations, preserving their actual publication dates."""
    if sha256(PANEL.read_bytes()).hexdigest() != PANEL_SHA256:
        raise ValueError("Treasury monthly panel differs from the recorded snapshot")
    return pd.read_csv(PANEL, index_col="date", parse_dates=["date"])


def verify_source(path: Path, panel: pd.DataFrame) -> None:
    """Independently reconstruct the month-end selection from the pinned daily archive."""
    if sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Treasury daily archive differs from the pinned file")
    daily = pd.read_csv(path, usecols=["Date", *MATURITIES])
    daily.index = pd.to_datetime(daily.pop("Date"), format="%m/%d/%y")
    daily = daily.sort_index().loc["2015":"2024", list(MATURITIES)]
    if not daily.index.is_unique:
        raise ValueError("Duplicate Treasury publication date")
    selected = daily.loc[~daily.index.to_period("M").duplicated(keep="last")]
    pd.testing.assert_frame_equal(panel, selected.rename_axis("date"), check_exact=True)


def backtest(panel: pd.DataFrame) -> pd.DataFrame:
    """Return dated forecasts and outcomes, retaining every finite-horizon fit status."""
    periods = panel.index.to_period("M")
    if (list(panel.columns) != list(MATURITIES) or len(panel) <= INITIAL_MONTHS
            or not periods.equals(pd.period_range(periods[0], periods[-1], freq="M"))
            or not np.isfinite(panel.to_numpy()).all()):
        raise ValueError("Expected a complete monthly panel with the eight Treasury tenors in order")

    spread = panel["10 Yr"] - panel["3 Mo"]
    weights = {h: pd.DataFrame({"10 Yr": [1.0], "3 Mo": [-1.0]}, index=[h]) for h in HORIZONS}
    rows = []
    for i in range(INITIAL_MONTHS - 1, len(panel) - 1):
        train = panel.iloc[:i + 1]
        fit = fit_dns(train, list(MATURITIES.values()), method="two_step", lam=0.0609,
                      estimate_lambda=False, factor_dynamics="var1")
        last = float(spread.iloc[i])
        for h in HORIZONS:
            if i + h >= len(panel):
                continue
            dns = fit.forecast_contrast(weights[h], level=LEVEL, observed=True)
            # Empirical no-change interval uses only changes realized by this origin.
            changes = spread.iloc[:i + 1].diff(h).dropna()
            radius = float(changes.abs().quantile(LEVEL))
            outcomes = {"origin": train.index[-1], "training_months": len(train),
                        "target": panel.index[i + h], "horizon": h,
                        "actual": float(spread.iloc[i + h])}
            rows.append({**outcomes, "method": "DNS", "mean": dns.mean, "lower": dns.lower,
                         "upper": dns.upper, "status": fit.status})
            rows.append({**outcomes, "method": "Last spread", "mean": last, "lower": last - radius,
                         "upper": last + radius, "status": "observed"})
    return pd.DataFrame(rows)


def score(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Point errors and mean interval widths in basis points; coverage in percent."""
    error_bp = 100 * (forecasts["mean"] - forecasts["actual"])
    scores = forecasts.assign(
        abs_error=error_bp.abs(), sq_error=error_bp**2,
        covered=100 * forecasts["actual"].between(forecasts["lower"], forecasts["upper"]),
        width=100 * (forecasts["upper"] - forecasts["lower"]),
    ).groupby(["horizon", "method"]).agg(
        n=("actual", "size"), mae_bp=("abs_error", "mean"), rmse_bp=("sq_error", "mean"),
        coverage_pct=("covered", "mean"), width_bp=("width", "mean"),
    )
    scores["rmse_bp"] = np.sqrt(scores["rmse_bp"])
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="include every dated forecast in percentage points")
    parser.add_argument("--verify-source", type=Path, help="check the original Treasury CSV against the bundled panel")
    args = parser.parse_args()
    panel = load_panel()
    if args.verify_source:
        verify_source(args.verify_source, panel)
    forecasts = backtest(panel)
    if args.details:
        print(forecasts.to_csv(index=False), end="")
    print(score(forecasts).round(2).to_string())
    counts = forecasts.loc[forecasts.method == "DNS", ["origin", "status"]].drop_duplicates()
    print("\nDNS fit status by forecast origin")
    print(counts["status"].value_counts().to_string())


if __name__ == "__main__":
    main()

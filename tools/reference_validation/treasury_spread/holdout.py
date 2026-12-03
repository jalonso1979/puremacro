"""Continue the published Treasury forecast design on post-2024 forecast origins.

Run from the repository root with
    python -m tools.reference_validation.treasury_spread.holdout
Use --details to print each forecast and --verify-source-dir to check the
bundled month ends against Treasury's annual CSVs (see SOURCES.md).
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import pandas as pd

from .backtest import LEVEL, MATURITIES, backtest, load_panel, score

EXTENSION = Path(__file__).with_name("month_end_par_yields_2025_2026.csv")
EXTENSION_SHA256 = "0ee23ffbd26ebdacb9c31b96032ab7d1a8b92943faeb4c2e28ddeb9b93e35939"
FIRST_ORIGIN = pd.Timestamp("2025-01-01")
LAST_MONTH = pd.Period("2026-11", freq="M")


def load_extended_panel() -> pd.DataFrame:
    """Append complete months to the original, authenticated 2015–2024 panel."""
    if sha256(EXTENSION.read_bytes()).hexdigest() != EXTENSION_SHA256:
        raise ValueError("Treasury holdout panel differs from the recorded snapshot")
    extension = pd.read_csv(EXTENSION, index_col="date", parse_dates=["date"])
    return pd.concat([load_panel(), extension])


def verify_month_ends(directory: Path, panel: pd.DataFrame) -> None:
    """Verify the 2024 overlap and every extension row against the annual CSVs."""
    daily_frames = []
    for year in (2024, 2025, 2026):
        path = directory / f"par-yield-curve-rates-{year}.csv"
        daily = pd.read_csv(path, usecols=["Date", *MATURITIES])
        daily.index = pd.to_datetime(daily.pop("Date"), format="%m/%d/%Y")
        if not daily.index.is_unique or not (daily.index.year == year).all():
            raise ValueError(f"Unexpected Treasury dates in {path.name}")
        daily_frames.append(daily[list(MATURITIES)])
    daily = pd.concat(daily_frames).sort_index()
    complete = daily.loc[daily.index.to_period("M") <= LAST_MONTH]
    month_ends = complete.loc[~complete.index.to_period("M").duplicated(keep="last")]
    pd.testing.assert_frame_equal(panel.loc["2024":], month_ends.rename_axis("date"), check_exact=True)


def holdout_forecasts(panel: pd.DataFrame) -> pd.DataFrame:
    """Keep the original estimation history and score newly issued forecasts only."""
    forecasts = backtest(panel)
    return forecasts.loc[forecasts["origin"] >= FIRST_ORIGIN].reset_index(drop=True)


def holdout_scores(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Add exact coverage counts and the mean central interval score in basis points."""
    lower, upper, actual = forecasts["lower"], forecasts["upper"], forecasts["actual"]
    below, above = (lower - actual).clip(lower=0), (actual - upper).clip(lower=0)
    interval_score = 100 * (upper - lower + 2 * (below + above) / (1 - LEVEL))
    intervals = forecasts.assign(covered=actual.between(lower, upper), interval_score_bp=interval_score)
    extra = intervals.groupby(["horizon", "method"]).agg(
        covered=("covered", "sum"), interval_score_bp=("interval_score_bp", "mean")
    )
    return score(forecasts).join(extra)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="print dated forecasts in percentage points")
    parser.add_argument("--verify-source-dir", type=Path, help="directory containing the three annual Treasury CSVs")
    args = parser.parse_args()
    panel = load_extended_panel()
    if args.verify_source_dir is not None:
        verify_month_ends(args.verify_source_dir, panel)
    forecasts = holdout_forecasts(panel)
    if args.details:
        print(forecasts.to_csv(index=False), end="")
    print(holdout_scores(forecasts).round(2).to_string())


if __name__ == "__main__":
    main()

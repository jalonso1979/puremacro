"""Replay two real GDP growth benchmarks on frozen monthly OECD STES editions.

From the repository root run python -m tools.reference_validation.gdp_vintages
with --details to export every issued distribution and its realizations.
Add --revision-months 12 to score a common age or replace --details with
--rankings to compare loss differences on complete quarters.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from puremacro.forecast import VintageBacktestResult, backtest_vintages, forecast_rankings
from puremacro.vintages import revision_triangle

SOURCE = Path(__file__).resolve().parents[2] / "curso/data_curso/oecd_stes_vintages_gdp.csv.gz"
SHA256 = "a95f91ada347f7e71e051a1fd047ecd43576b342007dfa0630e37841ba2bb707"
COUNTRIES = ("MEX", "USA", "CAN")
LEVELS = (.05, .25, .50, .75, .95)
WINDOW = 40


def load_growth() -> dict[str, pd.DataFrame]:
    """Build year-over-year percent growth from levels in each edition."""
    if sha256(SOURCE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("OECD GDP archive differs from the recorded snapshot")
    raw = pd.read_csv(SOURCE, dtype={"edition": str})
    panels = {}
    for country in COUNTRIES:
        data = raw.loc[raw.code == country, ["date", "edition", "value"]].copy()
        data["date"] = pd.PeriodIndex(data["date"], freq="Q").to_timestamp()
        # Month-end is a cutoff convention for an edition identified by month.
        data["vintage"] = pd.to_datetime(data.pop("edition"), format="%Y%m") + pd.offsets.MonthEnd()
        if data.duplicated(["date", "vintage"]).any():
            raise ValueError("Duplicate GDP observation")
        dates = pd.DatetimeIndex(data.date.unique()).sort_values()
        if not dates.equals(pd.date_range(dates[0], dates[-1], freq="QS")):
            raise ValueError("A four-row lag would span a gap in the calendar")
        growth = revision_triangle(data, transform="yoy", periods_per_year=4)
        panels[country] = growth.reset_index().melt(
            id_vars="date", var_name="vintage", value_name="value"
        ).dropna()
    return panels


def historical(series: pd.Series, target: pd.Timestamp) -> pd.Series:
    """Empirical distribution of the last 40 year-over-year growth rates."""
    return series.iloc[-WINDOW:].quantile(LEVELS)


def changes(series: pd.Series, target: pd.Timestamp) -> pd.Series:
    """Shift the latest growth rate by 40 historical changes at the actual lag."""
    last = series.index[-1].to_period("Q")
    h = target.to_period("Q").ordinal - last.ordinal
    dates = pd.period_range(end=last, periods=WINDOW + h, freq="Q")
    if h < 1 or not series.index[-len(dates):].to_period("Q").equals(dates):
        raise ValueError("Insufficient consecutive quarters for both benchmarks")
    return series.iloc[-1] + series.diff(h).iloc[-WINDOW:].quantile(LEVELS)


def replay(panel: pd.DataFrame, *, revision_months: int | None = None) -> VintageBacktestResult:
    quarters = pd.period_range("2010Q1", "2025Q4", freq="Q")
    schedule = [(q.end_time.normalize(), q.start_time) for q in quarters]
    return backtest_vintages(panel, schedule, {"historical": historical, "changes": changes},
                             history="edition", revision_months=revision_months)


def pooled_wis(details: pd.DataFrame) -> pd.DataFrame:
    """Exclude 2020–21 targets only in the sensitivity column, after fitting."""
    years = details.index.get_level_values("target").year
    scores = details[["wis_first", "wis_latest"]]
    return pd.concat({
        "all": scores.groupby(level="model").mean(),
        "excluding_2020_2021": scores[~years.isin([2020, 2021])].groupby(level="model").mean(),
    }, axis=1)


def ranking_table(details: pd.DataFrame, *, studentization: str = "fixed") -> pd.DataFrame:
    """Paired score differences on the common panel, with one family per row.

    Never compress gaps in calendar time. A quarter enters only when all
    countries and both models can be scored on every requested vintage.
    """
    columns = ["wis_first", "wis_latest"]
    if "fixed_censored" in details:
        details = details.loc[~details.fixed_censored]
        columns.insert(1, "wis_fixed")
    panel = details[columns].reset_index()
    panel["quarter"] = panel.target.dt.to_period("Q")
    wide = panel.pivot(index=["quarter", "country"], columns="model", values=columns)
    models = ["changes", "historical"]
    if wide.empty or set(wide.columns.get_level_values("model")) != set(models):
        raise ValueError("No usable forecasts for both GDP benchmarks")
    if not np.isfinite(wide.to_numpy()).all():
        raise ValueError("Every eligible country-quarter needs finite scores for both models")
    completeness = wide.groupby(level="quarter").size()
    wide = wide.loc[wide.index.get_level_values("quarter").isin(
        completeness.index[completeness == len(COUNTRIES)]
    )]
    if wide.empty or set(wide.index.get_level_values("country")) != set(COUNTRIES):
        raise ValueError("No complete quarters for the three countries")
    losses = {col[4:]: wide[col][models] for col in columns}
    # This estimates the change in the loss gap, pairing the two editions
    # before resampling. Comparing the overlap of separate intervals cannot do this.
    losses["latest_minus_first"] = losses["latest"] - losses["first"]
    rows = []
    for label, matrix in losses.items():
        for length in (4, 8):
            fit = forecast_rankings(matrix, block_length=length, n_boot=9999, seed=20261213,
                                    studentization=studentization)
            pair = fit.pairwise.loc[("changes", "historical")]
            rows.append(dict(edition=label, block_length=length, periods=fit.n_periods,
                             cases=len(matrix), difference=pair.difference, std_error=pair.std_error,
                             lower=pair.lower, upper=pair.upper, p_adjusted=pair.p_adjusted,
                             estimable=pair.estimable, studentization=fit.studentization,
                             degenerate_draws=fit.n_degenerate_draws))
    return pd.DataFrame(rows)


def plot_comparison(details: pd.DataFrame, output: Path, *, spanish: bool = False) -> None:
    """Plot the change in relative performance when the evaluation vintage changes."""
    import matplotlib.pyplot as plt

    score = details[["wis_first", "wis_latest"]]
    groups = score.groupby(level=["country", "model"]).mean()
    gaps = groups.xs("changes", level="model") - groups.xs("historical", level="model")
    pooled = pooled_wis(details)
    difference = pooled.loc["changes"] - pooled.loc["historical"]
    rows = [*gaps.loc[list(COUNTRIES)].to_numpy(), difference["all"].to_numpy(),
            difference["excluding_2020_2021"].to_numpy()]
    labels = (["México", "Estados Unidos", "Canadá", "Conjunto", "Sin 2020–2021"] if spanish else
              ["Mexico", "United States", "Canada", "Pooled", "Excl. 2020–2021"])
    ink = "#193044"
    with plt.rc_context({"svg.hashsalt": "puremacro-gdp", "svg.fonttype": "none",
                         "text.color": ink, "xtick.color": ink, "ytick.color": ink}):
        fig, ax = plt.subplots(figsize=(8.5, 3.8))
        fig.subplots_adjust(left=.23, right=.96, top=.80, bottom=.22)
        ax.axvline(0, color=ink, lw=1)
        ax.axhline(2.5, color="#d6dfe6", lw=.9)
        for i, (a, b) in enumerate(rows):
            ax.plot([a, b], [i, i], color="#92a5b1", lw=2)
        for j, (label, marker, color) in enumerate([
            ("Primera edición" if spanish else "First edition", "o", "#126c92"),
            ("Agosto de 2026" if spanish else "August 2026", "D", "#bb4d17"),
        ]):
            ax.scatter([r[j] for r in rows], range(len(rows)), marker=marker, s=70,
                       color=color, label=label, zorder=4, edgecolors="white")
        ax.set(ylim=(4.5, -.5), xlim=(-.17, .1), yticks=range(len(rows)), yticklabels=labels)
        ax.set_xlabel("WIS medio de cambios menos WIS medio histórico (pp)" if spanish else
                      "Mean WIS of changes minus mean WIS of historical growth (pp)",
                      labelpad=10, color=ink)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.03), frameon=False, ncol=2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.grid(axis="x", color="#e0e7eb", lw=.7)
        ax.set_axisbelow(True)
        fig.savefig(output, metadata={"Date": None, "Creator": "PureMacro"})
        plt.close(fig)
        # The Matplotlib SVG backend emits trailing spaces inside path data.
        svg = output.read_text(encoding="utf-8")
        output.write_text("".join(line.rstrip() + "\n" for line in svg.splitlines()), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--details", action="store_true", help="emit a CSV of forecasts and losses")
    output.add_argument("--rankings", action="store_true", help="emit paired intervals on complete quarters")
    parser.add_argument("--revision-months", type=int, help="also evaluate at this age after first release")
    parser.add_argument("--studentization", choices=("fixed", "resample"), default="fixed",
                        help="standard error used inside the bootstrap for --rankings")
    parser.add_argument("--figures", type=Path, help="directory for the English and Spanish SVGs")
    args = parser.parse_args()
    if not args.rankings and args.studentization != "fixed":
        parser.error("--studentization requires --rankings")
    if args.figures and args.revision_months is not None:
        parser.error("Figures use the full first/latest sample. Omit --revision-months to regenerate.")
    runs = {country: replay(panel, revision_months=args.revision_months)
            for country, panel in load_growth().items()}
    details = pd.concat({c: r.details.join(r.quantiles.add_prefix("q")) for c, r in runs.items()},
                        names=["country"])
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        for lang in ("en", "es"):
            plot_comparison(details, args.figures / f"gdp_vintages.{lang}.svg", spanish=lang == "es")
    if args.rankings:
        print(ranking_table(details, studentization=args.studentization).to_csv(index=False), end="")
        return
    if args.details:
        print(details.to_csv(), end="")
        return
    print(pd.concat({c: r.summary() for c, r in runs.items()}, names=["country"]).round(5))
    print("\nMean WIS across country-quarters (percentage points)")
    if args.revision_months is None:
        print(pooled_wis(details).round(5))
    else:
        matched = details.loc[~details.fixed_censored]
        print(f"{args.revision_months} months after first observation, "
              f"{len(matched)//2} of {len(details)//2} targets eligible")
        print(matched.groupby("model")[["wis_first", "wis_fixed", "wis_latest"]].mean().round(5))


if __name__ == "__main__":
    main()

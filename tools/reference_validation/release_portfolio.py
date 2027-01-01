"""Offline first-release CPI forecast errors and chronological portfolio stress.

Run python -m tools.reference_validation.release_portfolio --output report.json
using the included extract of dated observations and the same French archives
as portfolio_selection.py. Pass --nowcasts /path/to/nowcast_month.json to
recompute the selected observation pairs from the Cleveland Fed chart archive.
The archive changes daily. The original SHA256 and source URLs are recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
import pandas as pd
import scipy

import puremacro

from puremacro import asset_pricing as ap
from puremacro.asset_pricing.releases import match_inflation_releases
from puremacro.fetch.kenfrench_factors import DATASETS
from tools.reference_validation import portfolio_selection as reference

REPORT = Path(__file__).with_suffix(".json")
PAIRS_SHA256 = "236c0932cb8bb758898c1497f2f50887927f91a7eddabc1e371d81033f90b4e4"
CHART = "https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json?sc_lang=en"
FAQ = "https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting"
TIMING = ("https://www.clevelandfed.org/publications/economic-commentary/2023/"
          "ec-202306-real-time-assessment-inflation-nowcasting-cleveland-fed")
ZONE = "America/New_York"
MONTHS = pd.period_range("2014-12", "2025-10", freq="M")
SCORE = pd.period_range("2020-01", "2025-12", freq="M")
WINDOW, LAG, ALPHA, CAP, BPS = 60, 2, .1, .20, 10.
UNITS = {"cpi_error": "percentage points, monthly SA, nonannualized"}
# Day of month by publication year, Jan-Dec, from annual schedules of
# selected releases at https://www.bls.gov/schedule/{year}/home.htm.
# Each CPI release here is scheduled at 08:30 Eastern. The October 2025
# index had no November release. The comparison ends before that gap.
BLS_DAYS = {
    2014: (16, 20, 18, 15, 15, 17, 22, 19, 17, 22, 20, 17),
    2015: (16, 26, 24, 17, 22, 18, 17, 19, 16, 15, 17, 15),
    2016: (20, 19, 16, 14, 17, 16, 15, 16, 16, 18, 17, 15),
    2017: (18, 15, 15, 14, 12, 14, 14, 11, 14, 13, 15, 13),
    2018: (12, 14, 13, 11, 10, 12, 12, 10, 13, 11, 14, 12),
    2019: (11, 13, 12, 10, 10, 12, 11, 13, 12, 10, 13, 11),
    2020: (14, 13, 11, 10, 12, 10, 14, 12, 11, 13, 12, 10),
    2021: (13, 10, 10, 13, 12, 10, 13, 11, 14, 13, 10, 10),
    2022: (12, 10, 10, 12, 11, 10, 13, 10, 13, 13, 10, 13),
    2023: (12, 14, 14, 12, 10, 13, 12, 10, 13, 12, 14, 12),
    2024: (11, 13, 12, 10, 15, 12, 11, 14, 11, 10, 13, 11),
    2025: (15, 12, 12, 10, 13, 11, 15, 12, 11, 24, None, 18),
}


def _date(month: pd.Period, day: int, time: str) -> pd.Timestamp:
    return pd.Timestamp(f"{month}-{day:02d} {time}", tz=ZONE)


def _publication(ref: pd.Period) -> pd.Timestamp:
    month = ref + 1
    day = BLS_DAYS[month.year][month.month - 1]
    if day is None:
        raise ValueError(f"No BLS release for {ref}")
    return _date(month, day, "08:30")


def _observations(chart, name, ref):
    series, = (s for s in chart["dataset"] if s["seriesname"] == name)
    for point in series["data"]:
        raw = point["value"]
        if raw == "":
            continue
        label, stamp, number, _ = point["tooltext"].split("{br}", 3)
        if label != name or float(number) != float(raw):
            raise ValueError("Inconsistent Cleveland chart label")
        month, day = map(int, stamp.split("/"))
        if month not in (ref.month, (ref + 1).month):
            raise ValueError("Ambiguous chart year")
        observed = ref if month == ref.month else ref + 1
        yield _date(observed, day, "23:59:59"), raw


def extract(raw: bytes) -> list[list[str]]:
    """Cross-check both sources. Keep the last forecast day strictly before CPI."""
    selected = {}
    for chart in json.loads(raw):
        ref = pd.Period(chart["chart"]["subcaption"], freq="M")
        if ref + 1 not in MONTHS:
            continue
        if (ref in selected or chart["chart"]["yaxisname"] != "Month-over-month percent change"):
            raise ValueError("Duplicate reference month or wrong units")
        actual, = _observations(chart, "Actual CPI Inflation", ref)
        if actual[0].date() != _publication(ref).date():
            raise ValueError(f"Cleveland/BLS publication date mismatch for {ref}")
        vintages = list(_observations(chart, "CPI Inflation", ref))
        eligible = [(d, val) for d, val in vintages if d < _publication(ref)]
        if not eligible or len({d for d, _ in eligible}) != len(eligible):
            raise ValueError("Missing or ambiguous nowcast")
        date, estimate = max(eligible)
        selected[ref] = [str(ref), str(date.date()), estimate, str(actual[0].date()), actual[1]]
    if sorted(selected) != list(MONTHS - 1):
        raise ValueError("Incomplete CPI panel")
    return [selected[m - 1] for m in MONTHS]


def match(data):
    priors, releases = [], []
    for month, day, estimate, date, actual in data:
        ref = pd.Period(month, freq="M")
        publication = _publication(ref)
        forecast = pd.Timestamp(day + " 23:59:59", tz=ZONE)
        if date != str(publication.date()) or forecast >= publication:
            raise ValueError("Invalid release calendar or forecast timing")
        priors.append((ref, forecast, float(estimate)))
        releases.append((ref, publication, float(actual)))
    observations = match_inflation_releases(
        pd.DataFrame(releases, columns=["reference_month", "released_at", "actual"]),
        pd.DataFrame(priors, columns=["reference_month", "forecast_at", "forecast"]),
        as_of=pd.Timestamp("2025-10-31 23:59:59", tz=ZONE),
        release_unit="mom_sa_pct", forecast_unit="mom_sa_pct")
    if not observations.index.tz_localize(None).to_period("M").equals(MONTHS):
        raise ValueError("CPI publication dates must match the frozen calendar")
    return observations


def _closes(months):
    # Calendar month labels only. French files supply no intraday timestamps.
    return (months.to_timestamp("M") + pd.Timedelta("23:59:59")).tz_localize(ZONE)


def decision(r, factor):
    """The factor-release date lies inside the calendar return interval."""
    if len(r) != WINDOW or not r.index.equals(factor.index):
        raise ValueError("Fit requires 60 aligned, completed release months")
    fit = ap.fit_macro_exposures(r, factor, available_at=pd.Series(r.index, index=r.index),
                                 as_of=r.index[-1], units=UNITS, hac_lags=3)
    stress = factor.quantile(.90)
    scenario = fit.scenarios(stress, units=UNITS)
    # Reference by a centered scalar regression, without the exposure API.
    x = factor.iloc[:, 0].to_numpy()
    y = r.to_numpy()
    dx = x - x.mean()
    beta = dx @ (y - y.mean(axis=0)) / (dx @ dx)
    changed = y + np.outer(stress.iloc[0] - x, beta)
    np.testing.assert_allclose(fit.loadings.iloc[:, 0], beta, atol=1e-12, rtol=1e-11)
    np.testing.assert_allclose(scenario.returns, changed, atol=1e-12, rtol=1e-11)
    targets = {"historical": fit.scenarios().optimize(alpha=ALPHA, max_weight=CAP).as_series(),
               "stress": scenario.optimize(alpha=ALPHA, max_weight=CAP).as_series()}
    return targets, float(stress.iloc[0]), float(fit.r_squared.median())


def evaluate(raw, observations):
    assets, rf = reference.panel(raw)
    periods = pd.period_range(MONTHS[0], SCORE[-1], freq="M")
    dates = _closes(periods)
    risky = assets.loc[periods.to_timestamp("M")].set_axis(dates)
    cash = rf.loc[periods.to_timestamp("M")].set_axis(dates)
    labels = _closes(MONTHS)
    if not ((observations.index < labels).all()
            and (observations.index > _closes(MONTHS - 1)).all()):
        raise ValueError("CPI publication is outside its return interval")
    factors = pd.DataFrame({"cpi_error": observations.surprise.to_numpy()}, index=labels)

    scored = _closes(SCORE)
    schedule = {name: [] for name in ("historical", "stress", "equal_weight")}
    cutoffs, thresholds, fits = [], [], []
    for t in range(WINDOW - 1, len(labels)):
        start = t + 1 - WINDOW
        weights, threshold, median_r2 = decision(
            risky.iloc[start:t + 1], factors.iloc[start:t + 1])
        if observations.index[t] > dates[t] or dates[t + LAG] != scored[len(cutoffs)]:
            raise AssertionError("Release or return ahead of its permitted date")
        weights["equal_weight"] = ap.equal_weight(risky.columns)
        for name, target in weights.items():
            schedule[name].append(target)
        cutoffs.append(dates[t])
        thresholds.append(threshold)
        fits.append(median_r2)

    results, series = {}, {}
    for name, weights in schedule.items():
        targets = pd.DataFrame(weights, index=cutoffs)
        run = ap.backtest_portfolio(risky, targets, execution_lag=LAG, cash_returns=cash, cost_bps=BPS)
        ledger = run.ledger.loc[scored]
        np.testing.assert_allclose(run.weights.loc[ledger.index], targets, atol=1e-12, rtol=0.)
        net = series[name] = ledger.net_return
        results[name] = {
            "monthly_es": reference.realized_es(net.to_numpy()),
            "annual_gross_turnover": float(12 * ledger.turnover.mean()),
            "annual_trading_cost_bps": float(12 * 10_000 * ledger.cost.mean()),
            "net_cagr": float((1 + net).prod() ** (12 / len(net)) - 1),
            "input_sha256": run.input_sha256,
        }
    bootstrap = dict(block_length=6, n_boot=4999, seed=1234, confidence=.95)
    delta = ap.compare_expected_shortfall(pd.DataFrame({"stress": series["stress"]}),
                                          series["historical"], alpha=ALPHA, **bootstrap)
    diff = delta.loc["stress"]
    np.testing.assert_allclose(diff.difference,
                               results["stress"]["monthly_es"] - results["historical"]["monthly_es"])
    return {
        "first_decision": str(cutoffs[0].date()), "last_decision": str(cutoffs[-1].date()),
        "score_months": len(SCORE), "first_return": str(SCORE[0]), "last_return": str(SCORE[-1]),
        "p90_surprise_pp_range": [min(thresholds), max(thresholds)],
        "median_of_fold_median_r_squared": float(np.median(fits)),
        "results": results,
        "paired_monthly_es_stress_minus_historical": {**bootstrap, **diff.to_dict()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nowcasts", type=Path)
    parser.add_argument("--portfolios-zip", type=Path)
    parser.add_argument("--factors-zip", type=Path)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    if (args.portfolios_zip is None) != (args.factors_zip is None):
        parser.error("Supply both French archives or neither")
    raw = reference.archives(args.portfolios_zip, args.factors_zip)
    hashes = {DATASETS[k]: hashlib.sha256(v).hexdigest() for k, v in raw.items()}
    baseline = json.loads(Path(reference.__file__).with_suffix(".json").read_text())
    if hashes != baseline["archive_sha256"]:
        raise ValueError("French vintage differs from portfolio_selection.json")
    if args.nowcasts is None:
        saved = json.loads(REPORT.read_text())["source"]
        data, digest = saved["pairs"], saved["chart_sha256"]
    else:
        body = args.nowcasts.read_bytes()
        data, digest = extract(body), hashlib.sha256(body).hexdigest()
    if hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest() != PAIRS_SHA256:
        raise ValueError("CPI vintages differ from the frozen comparison")
    observations = match(data)
    package = Path(puremacro.__file__).parent
    files = [Path(__file__), Path(reference.__file__)]
    files.extend(package / "asset_pricing" / f"{name}.py"
                 for name in ("releases", "macro_exposure", "backtest", "tail_risk"))
    files.extend([package / "_tail_risk.py", package / "fetch/kenfrench_factors.py"])
    report = {
        "versions": {"puremacro": puremacro.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "file_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "design": {
            "inflation": "US headline CPI, seasonally adjusted monthly percent change, nonannualized",
            "surprise": "First reported value less last prior-day Cleveland Fed model nowcast in pp. Not survey consensus.",
            "time": "BLS scheduled 08:30 America/New_York, matched to Cleveland actual day. Forecast archive has day precision only. Use 23:59:59 ET on its stamped day.",
            "exposure": "Calendar return month containing disclosure, including days before the release. Descriptive, not a release-window causal estimate.",
            "execution": "Assume month returns known at month end. Fit through close t. Execute at close t+1. First return t+2. Last fit Oct 2025 before missing November release.",
            "assets": "25 revised US size/book-to-market portfolios. No point-in-time availability guarantee. Fees cover trades between portfolios including entry, excluding internal turnover.",
            "uncertainty": "Paired circular block percentiles conditional on observed net returns. No refitting or selection correction.",
            "window_months": WINDOW, "lag": LAG, "step_months": 1, "asset_cap": CAP,
            "cost_bps": BPS, "tail_fraction": ALPHA, "stress_quantile": .90,
        },
        "study": evaluate(raw, observations),
        "source": {
            "chart": CHART, "chart_sha256": digest, "definition": FAQ, "real_time_note_3": TIMING,
            "bls_calendars": [f"https://www.bls.gov/schedule/{y}/home.htm" for y in BLS_DAYS],
            "french_sha256": hashes, "pairs_sha256": PAIRS_SHA256,
            "columns": ["reference_month", "forecast_date", "forecast_pct", "first_release_date", "actual_pct"],
            "pairs": data,
        },
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

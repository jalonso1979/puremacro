"""CPI errors and returns strictly after publication, versus full release months.

From the checkout, supply --daily-zip 25_Portfolios_5x5_Daily_CSV.zip and
optionally --monthly-zip 25_Portfolios_5x5_CSV.zip (otherwise use the original
study's local cache). Both archives must match the 202610 CRSP vintage.
--audit-calendar independently regenerates the XNYS trading calendar using
exchange-calendars 4.13.5, an optional validation dependency only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd

from puremacro import asset_pricing as ap
from puremacro.asset_pricing.event_returns import post_release_returns
from puremacro.fetch import kenfrench_factors as french
from tools.reference_validation import portfolio_selection as reference
from tools.reference_validation import release_portfolio as cpi

DAILY = "25_Portfolios_5x5_Daily_CSV.zip"
DAILY_SHA = "996b27339a8b9285b69398e7651ecaf5b47fa2942c17a50d01ef6861ffe2105c"
CLOCK_SHA = "c9f93fb7cabdbe64d35fd6f8605d2bc440e9fb2f8fe8c1cfa508c36e11593e84"
# Fixed before estimation. All releases from January 2020 to the last before
# the unmatched October 2025 reference month belong to the evaluation period.
SPLIT = pd.Timestamp("2020-01-01", tz=cpi.ZONE)
HAC, BLOCK, DRAWS, SEED = 3, 6, 4999, 1234
# XNYS 13:00 ET closes in the frozen panel. Validate the entire schedule
# against its timestamp digest, including extraordinary market closures.
EARLY = """
2014-11-28 2014-12-24 2015-11-27 2015-12-24 2016-11-25 2017-07-03
2017-11-24 2018-07-03 2018-11-23 2018-12-24 2019-07-03 2019-11-29
2019-12-24 2020-11-27 2020-12-24 2021-11-26 2022-11-25 2023-07-03
2023-11-24 2024-07-03 2024-11-29 2024-12-24 2025-07-03
""".split()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _clock(days, audit=False):
    hours = np.where(days.isin(pd.to_datetime(EARLY)), 13, 16)
    closes = (days + pd.to_timedelta(hours, unit="h")).tz_localize(cpi.ZONE)
    digest = _sha("\n".join(closes.strftime("%Y-%m-%dT%H:%M:%S%z")).encode())
    if digest != CLOCK_SHA:
        raise ValueError("Daily timestamps differ from the frozen XNYS calendar")
    if audit:
        import exchange_calendars as xc
        market = xc.get_calendar("XNYS", start="2014-11-01", end="2025-10-31")
        published = pd.DatetimeIndex(market.schedule.close).tz_convert(cpi.ZONE)
        if len(closes) != len(published) or not (closes == published).all():
            raise ValueError("Independent XNYS calendar disagrees with daily closes")
    return closes


def _daily(raw, audit):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        text = archive.read("25_Portfolios_5x5_Daily.csv").decode("latin-1")
    if "202610 CRSP database" not in text[:100]:
        raise ValueError("Wrong daily CRSP vintage")
    first = text.split("Average Value Weighted Returns -- Daily", 1)[1].strip().split("\r\n\r\n")[0]
    panel = pd.read_csv(io.StringIO(first), index_col=0, na_values=[-99.99, -999.])
    panel.index = pd.to_datetime(panel.index.astype(str), format="%Y%m%d")
    daily = panel.loc["2014-11":"2025-10"] / 100.
    if daily.shape != (2766, 25) or not np.isfinite(daily.to_numpy()).all():
        raise ValueError("Incomplete daily panel")
    return daily.set_axis(_clock(daily.index, audit))


def matched_samples(daily, monthly, observations):
    # Each daily row ends at the exchange close on its label date. Its
    # opening valuation is at the preceding session close.
    ends = daily.index
    starts = pd.Series(ends[:-1], index=ends[1:])
    events = post_release_returns(
        daily.iloc[1:], observations.index, interval_starts=starts,
        as_of=ends[-1], max_delay="4D")
    # Independent calendar-day selection, including Good Friday disclosures.
    for announced, start, finish in zip(observations.index, events.starts, events.ends):
        later = ends[ends > announced]
        if (start, finish) != (later[0], later[1]):
            raise AssertionError("First complete return after CPI was misaligned")
    aligned = events.returns.set_axis(pd.DatetimeIndex(events.ends))
    np.testing.assert_array_equal(aligned, daily.loc[aligned.index])
    month_labels = observations.index.tz_localize(None).to_period("M")
    close_months = ends.tz_localize(None).to_period("M")
    month_ends = pd.Series(ends, index=close_months).groupby(level=0).max()
    broad = monthly.loc[month_labels.to_timestamp()].set_axis(pd.DatetimeIndex(month_ends.loc[month_labels]))
    if not broad.columns.equals(aligned.columns) or not np.isfinite(broad.to_numpy()).all():
        raise ValueError("Mismatch between the monthly and daily portfolios")
    if not (month_ends.loc[month_labels - 1].array < observations.index).all():
        raise ValueError("Monthly control must start before CPI")
    if not (aligned.index <= broad.index).all():
        raise ValueError("Post-release interval crosses the comparison month")
    return events, {"release_month": broad, "after_release": aligned}


def exposure(frame, error):
    # First 25 columns are the original portfolios. The last is an equal
    # split rebalanced at each measured interval's starting valuation.
    panel = frame.assign(equal_split=frame.mean(axis=1))
    shocks = pd.DataFrame({"cpi_error": error}, index=panel.index)
    fit = ap.fit_macro_exposures(panel, shocks, available_at=pd.Series(panel.index, index=panel.index),
                                 as_of=panel.index[-1], units=cpi.UNITS, hac_lags=HAC)
    dx = error - error.mean()
    y = panel.to_numpy()
    dy = y - y.mean(axis=0)
    beta = dx @ dy / (dx @ dx)
    correlation = dx @ dy / np.sqrt((dx @ dx) * (dy**2).sum(axis=0))
    np.testing.assert_allclose(fit.loadings.cpi_error, beta, atol=1e-12)
    np.testing.assert_allclose(fit.r_squared, correlation**2, atol=1e-12)
    stats = {
        "median_portfolio_r_squared": float(np.median(correlation[:-1]**2)),
        "equal_split_correlation": float(correlation[-1]),
        "equal_split_return_pp_per_0.1pp_error": float(10 * beta[-1]),
        "equal_split_hac_se_same_units": float(10 * fit.standard_errors.iloc[-1, 0]),
    }
    return stats, y[:, -1]


def paired(error, broad, after):
    """Circular blocks of the same event dates for both return intervals."""
    rng = np.random.default_rng(SEED)
    n = len(error)
    starts = rng.integers(n, size=(DRAWS, (n + BLOCK - 1) // BLOCK))
    indices = ((starts[:, :, None] + np.arange(BLOCK)) % n).reshape(DRAWS, -1)[:, :n]

    def centered(x):
        v = x[indices]
        return v - v.mean(axis=1, keepdims=True)

    x = centered(error)

    def corr(y):
        c = centered(y)
        return (c*x).sum(axis=1) / np.sqrt((x*x).sum(axis=1)*(c*c).sum(axis=1))

    return np.quantile(corr(after) - corr(broad), [.025, .975]).tolist()


def compare(daily, monthly, observations):
    events, panels = matched_samples(daily, monthly, observations)
    # Published monthly portfolios can differ from compounding rounded
    # daily panel rows. Keep the primary benchmark and quantify this gap.
    months = observations.index.tz_localize(None).to_period("M")
    day_month = daily.index.tz_localize(None).to_period("M")
    chained = (1 + daily).groupby(day_month).prod().loc[months] - 1
    broad = panels["release_month"]
    chained.index = broad.index
    gap = (chained - broad).abs().to_numpy() * 10_000
    peak_row, peak_col = np.unravel_index(gap.argmax(), gap.shape)
    exceptional = events.starts.dt.date != observations.index.date
    windows = [[d.isoformat(), a.isoformat(), b.isoformat()]
               for d, a, b in zip(observations.index, events.starts, events.ends)]
    report = {
        "sessions": len(daily), "observations": len(observations),
        "monthly_check_abs_bp": {
            "median": float(np.median(gap)), "p95": float(np.quantile(gap, .95)),
            "max": float(gap.max()), "max_month": str(months[peak_row]),
            "max_asset": str(broad.columns[peak_col]),
        },
        "same_day_starts": int((~exceptional).sum()),
        "delayed_starts_release_start_end": [w for w, delay in zip(windows, exceptional) if delay],
        "release_start_end_sha256": _sha(json.dumps(windows).encode()),
    }
    for name, selected in (("development", observations.index < SPLIT),
                           ("evaluation", observations.index >= SPLIT)):
        error = observations.surprise.to_numpy()[selected]
        summary = {"events": len(error)}
        series = {}
        for label, panel in panels.items():
            summary[label], series[label] = exposure(panel.loc[selected], error)
        summary["sensitivity_compounded_month"], _ = exposure(chained.loc[selected], error)
        summary["equal_split_correlation_after_minus_month"] = (
            summary["after_release"]["equal_split_correlation"]
            - summary["release_month"]["equal_split_correlation"])
        summary["paired_95pct_percentiles"] = paired(error, series["release_month"],
                                                     series["after_release"])
        report[name] = summary
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-zip", required=True, type=Path)
    parser.add_argument("--monthly-zip", type=Path)
    parser.add_argument("--audit-calendar", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    raw = args.daily_zip.read_bytes()
    monthly_raw = (args.monthly_zip.read_bytes() if args.monthly_zip else
                   reference.archives(None, None)["25_size_bm"])
    source = json.loads(cpi.REPORT.read_text())["source"]
    monthly_name = french.DATASETS["25_size_bm"]
    if (_sha(raw) != DAILY_SHA or _sha(monthly_raw) != source["french_sha256"][monthly_name]):
        raise ValueError("French daily or monthly vintage differs from the pinned 202610 archives")
    pairs = source["pairs"]
    if _sha(json.dumps(pairs, separators=(",", ":")).encode()) != cpi.PAIRS_SHA256:
        raise ValueError("Changed release extract")
    daily = _daily(raw, args.audit_calendar)
    monthly = french._parse(monthly_raw, "M", value_weighted=True)
    observations = cpi.match(pairs)
    report = {
        "sources": {
            "driver_sha256": _sha(Path(__file__).read_bytes()),
            "helper_sha256": _sha(Path(ap.__file__).with_name("event_returns.py").read_bytes()),
            "releases": "release_portfolio.json", "pairs_sha256": cpi.PAIRS_SHA256,
            "daily": french._BASE + DAILY, "daily_sha256": DAILY_SHA,
            "monthly": french._BASE + monthly_name, "monthly_sha256": _sha(monthly_raw),
            "portfolio_definition": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/tw_5_ports.html",
            "daily_returns": "https://www.crsp.org/crsp_pdf/crsp-us-stock-indexes-databases-data-descriptions-guide-crspaccess/#page=74",
            "market_hours": "https://www.nyse.com/trade/hours-calendars",
            "calendar": "exchange-calendars 4.13.5, XNYS. Scheduled market closes, not tick observations.",
            "xnys_closes_sha256": CLOCK_SHA, "early_closes": EARLY,
        },
        "design": {
            "time_zone": cpi.ZONE,
            "periods": "Development 2014-12 to 2019-12. Fixed evaluation 2020-01 to 2025-10. Separate regressions.",
            "interval": "From first XNYS close strictly after scheduled CPI release to following close. Excludes the release session and misses the immediate reaction.",
            "control": "Published release-month return includes trading before the announcement. Different horizons. Compare correlations as well as slopes.",
            "sensitivity": "After checking alignment, also compound daily rows by calendar month. These and published monthly returns need not coincide.",
            "assets": "Same 25 value-weighted size / book-to-market portfolios. Equal split starts each measurement interval with 1/25 per portfolio.",
            "limits": "Revised research returns. Daily CRSP valuations may use closing quotes. No tick-level timing, tradability, identification or forecasting claim.",
            "errors": "First monthly SA headline CPI less last strictly prior Cleveland Fed nowcast, pp.",
            "hac_lags": HAC, "block_length": BLOCK, "draws": DRAWS, "seed": SEED,
            "intervals": "Pointwise circular block bootstrap for paired correlation difference within each period. Assumes local stationarity.",
        },
        "study": compare(daily, monthly, observations),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Apply the frozen portfolio rules to the 17 original US-listed WEBS funds.

Run from the source root with
    python -m tools.reference_validation.investable_portfolio \
        --data-dir ../transitions/finance --output /tmp/etf-summary.json

Use --fetch to populate a directory outside the repository from the Federal
Register and iShares. Existing files are reused. Pages can change. Compare
both HTML and extracted growth-series hashes before claiming a replication.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import platform
import time

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd
import scipy

import puremacro
from puremacro import asset_pricing as ap
from tools.reference_validation import conditional_portfolio as rules


ROOT = Path(__file__).resolve().parents[2]
REGISTER = "https://www.govinfo.gov/content/pkg/FR-1996-05-29/html/96-13388.htm"
INCEPTION = "https://www.sec.gov/Archives/edgar/data/930667/000119312504160994/d497.htm"
SPLIT_NOTICE = "https://www.sec.gov/Archives/edgar/data/930667/000119312516737784/d231942d497.htm"
# Countries in Federal Register order. Map by issuer product number and
# independently check country name, ticker and inception in every snapshot.
COHORT = {
    "EWA": (239607, "Australia"),
    "EWO": (239609, "Austria"),
    "EWK": (239610, "Belgium"),
    "EWC": (239615, "Canada"),
    "EWQ": (239648, "France"),
    "EWG": (239650, "Germany"),
    "EWH": (239657, "Hong Kong"),
    "EWI": (239664, "Italy"),
    "EWJ": (239665, "Japan"),
    "EWM": (239669, "Malaysia"),
    "EWW": (239670, "Mexico"),
    "EWN": (239671, "Netherlands"),
    "EWS": (239678, "Singapore"),
    "EWP": (239683, "Spain"),
    "EWD": (239684, "Sweden"),
    "EWL": (239685, "Switzerland"),
    "EWU": (239690, "United Kingdom"),
}
SPLITS = {"EWI": 2, "EWJ": 4, "EWM": 4, "EWS": 2, "EWU": 2}
LEVELS = pd.period_range("2001-02", "2025-12", freq="M")
SCORE = pd.period_range("2021-07", "2025-12", freq="M")
DECISIONS = SCORE[::rules.STEP] - rules.LAG


def url(ticker):
    number, country = COHORT[ticker]
    name = country.lower().replace(" ", "-")
    return f"https://www.ishares.com/us/products/{number}/ishares-msci-{name}-etf"


def download(folder):
    from urllib.request import urlopen

    if folder.resolve().is_relative_to(ROOT):
        raise ValueError("Keep the issuer snapshots outside the source tree")
    folder.mkdir(parents=True, exist_ok=True)
    pages = {"register": REGISTER, **{key: url(key) for key in COHORT}}
    for name, address in pages.items():
        path = folder / f"{name}.html"
        if path.exists():
            continue
        with urlopen(address, timeout=45) as response:
            raw = response.read()
        with path.open("xb") as f:
            f.write(raw)
        time.sleep(1)


def check_cohort(register):
    countries = [country for _, country in COHORT.values()]
    expected = ", ".join(countries[:-1]) + ", and the " + countries[-1] + "."
    if expected not in " ".join(register.split()):
        raise ValueError("The 1996 Federal Register country roster does not match")


def section(page, tag):
    """Decode only the issuer's embedded public data for a named section."""
    position = page.index(f'"fullName":"performance.{tag}"')
    start = page.rindex('{"name"', 0, position)
    return json.JSONDecoder().raw_decode(page, start)[0]


def growth_series(point):
    dates = pd.to_datetime(point["asOfDate"], format="%Y%m%d").to_period("M")
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("Non-unique or unordered fund observations")
    growth = pd.Series(point["value"], index=dates, dtype=float).reindex(LEVELS)
    missing = growth.index[~np.isfinite(growth) | (growth <= 0)]
    if len(missing):
        raise ValueError(f"Incomplete fund history {list(map(str, missing))}. "
                         "Investigate closure or missing observations and obtain terminal proceeds.")
    return growth


def annual_check(returns, calendar):
    """Compare compounded chart observations with the separate NAV return table."""
    types = calendar["properties"]["returnTypes"].split(",")
    column = types.index("annualNav")
    differences = {}
    for k in ("oneYear", "twoYear", "threeYear", "fourYear", "fiveYear"):
        row = calendar["dataPointsByNameMap"][k]
        year = int(row["asOfDate"]) // 10_000
        if year > LEVELS[-1].year:
            continue
        stated = float(row["value"][column]) / 100
        gross = 1 + returns[returns.index.year == year].to_numpy()
        # The displayed monthly returns generally have 1 bp precision. Bound
        # annual compounding error by moving all months half a bp together.
        if len(gross) != 12 or not np.prod(gross - .00005) <= 1 + stated <= np.prod(gross + .00005):
            raise ValueError(f"Failed issuer annual NAV check in {year}")
        differences[year] = abs(np.prod(gross) - 1 - stated) * 10_000
    if not differences:
        raise ValueError("No annual NAV check available")
    return differences


def read_fund(ticker, raw):
    page = html.unescape(raw.decode("utf-8"))
    chart = section(page, "chart")
    points = chart["dataPointsByNameMap"]
    if (points["ticker"]["value"] != ticker
            or points["fundName"]["value"] != f"iShares MSCI {COHORT[ticker][1]} ETF"
            or points["currencySymbol"]["value"] != "$"
            or str(section(page, "inceptionDate")["value"]) != "19960312"
            or "MONTHLY_PERFORMANCE" not in chart["properties"]["chartType"].split(",")
            or "reinvestment of dividends and capital gains" not in page
            or "Fund expenses, including management fees and other expenses were deducted" not in page):
        raise ValueError(f"Verify {ticker} issuer identity and total-return convention")
    data = points["performanceData"]
    levels = growth_series(data)
    returns = levels.pct_change(fill_method=None).iloc[1:]
    annual = annual_check(returns, section(page, "returns.calendar"))
    ex_dates = section(page, "distributions.table.exDate")["value"]
    amounts = section(page, "distributions.table.totalDistribution")["value"]
    distributions = sum(20010301 <= int(d) <= 20251231 and float(amount) > 0
                        for d, amount in zip(ex_dates, amounts, strict=True))
    if not distributions:
        raise ValueError(f"No positive distributions available for {ticker}")
    if ticker in SPLITS:
        # Flag a move larger than half the split in log units. This sanity
        # check does not purport to reconstruct individual cash entitlements.
        ratio = 1 + returns.loc["2016-11"]
        if not 1 / np.sqrt(SPLITS[ticker]) < ratio < np.sqrt(SPLITS[ticker]):
            raise ValueError(f"Check unadjusted reverse split for {ticker}")
    return returns, {
        "country": COHORT[ticker][1], "issuer_url": url(ticker),
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "growth_sha256": hashlib.sha256(levels.to_numpy(dtype="<f8").tobytes()).hexdigest(),
        "first_chart_row": str(data["asOfDate"][0]), "last_chart_row": str(data["asOfDate"][-1]),
        "positive_distribution_rows": distributions,
        "annual_nav_checks": len(annual), "maximum_annual_nav_error_bps": float(max(annual.values())),
    }


def panel(folder):
    register = (folder / "register.html").read_bytes()
    check_cohort(register.decode("utf-8"))
    returns, metadata = {}, {}
    for ticker in COHORT:
        returns[ticker], metadata[ticker] = read_fund(ticker, (folder / f"{ticker}.html").read_bytes())
    data = pd.DataFrame(returns)
    data.index = data.index.to_timestamp("M")
    return data, metadata, hashlib.sha256(register).hexdigest()


def targets(history):
    """Estimate GMV once per origin. Apply the original dated training rules."""
    dates = history.index[rules.WINDOW - 1::rules.STEP]
    dates = dates[dates <= DECISIONS[-1].to_timestamp("M")]
    scored = DECISIONS.to_timestamp("M")
    if not dates[rules.VALIDATION + rules.MATURITY - 1:].equals(scored):
        raise ValueError("Insufficient history or changed training chronology")
    equal = ap.equal_weight(history.columns)
    cache = pd.DataFrame(np.nan, index=dates, columns=history.columns)
    orders = {key: pd.DataFrame(np.nan, index=scored, columns=history.columns) for key in rules.METHODS}
    diagnostics, failures = [], []
    errors = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)
    compounded = 1 + history
    for lag in range(1, rules.STEP):
        compounded *= 1 + history.shift(lag)
    compounded -= 1
    for date in dates:
        past = history.loc[:date]
        try:
            gmv = rules.reference.minimum_variance(past.tail(rules.WINDOW).copy())
        except errors as exc:
            failures.append(dict(decision=str(date.date()), method=rules.GMV, error=str(exc)))
            continue
        cache.loc[date] = gmv
        if date not in scored:
            continue
        orders[rules.EQUAL].loc[date] = equal
        orders[rules.GMV].loc[date] = gmv
        orders[rules.HALF].loc[date] = (equal + gmv) / 2
        known = cache.loc[:date]
        for key, bandwidth in ((rules.UNCONDITIONAL, None), (rules.CONDITIONAL, rules.BANDWIDTH)):
            if known.isna().any().any():
                failures.append(dict(decision=str(date.date()), method=key, error="Missing GMV history"))
                continue
            try:
                fit = ap.conditional_shrinkage(
                    past, known, execution_lag=rules.LAG, horizon=rules.STEP, bandwidth=bandwidth,
                    state_window=rules.STATE_WINDOW, validation_window=rules.VALIDATION,
                    min_observations=rules.VALIDATION,
                )
                slope, unconstrained = rules.audit_fit(fit, date, known, compounded.loc[:date])
            except errors as exc:
                failures.append(dict(decision=str(date.date()), method=key, error=str(exc)))
                continue
            orders[key].loc[date] = fit.as_series()
            diagnostics.append(dict(method=key, decision=date, shrinkage=fit.shrinkage, slope=slope,
                                    unconstrained=unconstrained, effective_n=fit.effective_n,
                                    degenerate=fit.degenerate))
    if not failures:
        for name, frame in orders.items():
            if (frame.isna().any().any() or frame.max().max() > rules.CAP + 1e-10
                    or not np.allclose(frame.sum(axis=1), 1., atol=1e-10, rtol=0.)):
                raise AssertionError(f"Invalid targets for {name}")
    return orders, pd.DataFrame(diagnostics), failures


def score(history, orders, fits):
    # All members were launched on the same date. All remain in the fixed
    # cohort through this sample. No future chart availability selects a fund.
    eligible = pd.DataFrame(
        {name: history.index >= pd.Timestamp("1996-03-12") for name in COHORT}, index=history.index)
    metrics, hashes = {}, {}
    for cost in rules.FEES:
        runs = {
            name: ap.backtest_portfolio(history, w, execution_lag=rules.LAG, eligibility=eligible,
                                        cost_bps=cost)
            for name, w in orders.items()
        }
        ledgers = {name: run.ledger.loc[SCORE.to_timestamp("M")] for name, run in runs.items()}
        by_method = {name: rules.summarize(ledger) for name, ledger in ledgers.items()}
        for name, ledger in ledgers.items():
            if ledger.accounting_residual.max() > 1e-12 * ledger.wealth.max():
                raise AssertionError("Self-financing identity failed")
            by_method[name]["annual_turnover_excluding_entry"] = float(
                ledger.turnover.iloc[1:].sum() * 12 / len(ledger))
        metrics[f"{cost:g}"] = by_method
        hashes[f"{cost:g}"] = {name: run.input_sha256 for name, run in runs.items()}
        if cost == rules.COST_BPS:
            paired = rules.paired_intervals(pd.DataFrame({k: v.net_return for k, v in ledgers.items()}))
            for name, entries in paired.items():
                for metric, interval in entries.items():
                    interval["difference"] = by_method[rules.CONDITIONAL][metric] - by_method[name][metric]
    return dict(results_by_fee_bps=metrics, backtest_input_sha256=hashes,
                conditional_minus_benchmark=paired,
                fit_diagnostics={k: rules.fit_statistics(group) for k, group in fits.groupby("method")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download missing public snapshots")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.fetch:
        download(args.data_dir)
    history, sources, register_sha = panel(args.data_dir)
    paths = [Path(__file__), Path(rules.__file__), Path(rules.reference.__file__)]
    paths += [Path(puremacro.__file__).resolve().parent / "asset_pricing" / f"{m}.py"
              for m in ("allocation", "backtest", "shrinkage")]
    hashes = {str(path.resolve().relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in paths}
    orders, fits, failures = targets(history)
    result = {
        "cohort": {
            "roster_1996_05_29": REGISTER, "roster_sha256": register_sha,
            "inception_1996_03_12": INCEPTION, "funds": sources,
            "eligibility": "The May 1996 country list fixes eligibility for all 17 original funds "
                           "throughout the study. No subsequent additions, exclusions or index backfills.",
            "observed_fund_terminations": 0,
            "terminal_policy": "No cohort fund terminated during this window. Stop on missing "
                               "history or an early final observation. Require documented final "
                               "cash or successor proceeds before extending this fixed-cohort design.",
            "corporate_actions": "Issuer USD fund growth incorporates reinvested distributions "
                                 "and fund expenses. No extra dividend or split adjustment. "
                                 "Cross-check calendar NAV returns against 0.5 bp monthly rounding "
                                 "bounds and flag mechanical 2016 reverse-split jumps.",
            "split_notice": SPLIT_NOTICE, "reverse_split_2016_11_07_one_for": SPLITS,
        },
        "scope": "Separate retrospective fund universe. All 17 survived. Rounded NAV performance "
                 "does not measure tradable closing prices, spreads, tax, or fractional-share cash. "
                 "No exchange-wide survivorship or realized delisting test.",
        "versions": {"python": platform.python_version(), "puremacro": puremacro.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "file_sha256": hashes, "candidate_errors": failures,
        "design": {
            "rules": rules.METHODS, "first_return": str(LEVELS[1]),
            "first_training_decision": str(LEVELS[rules.WINDOW]),
            "first_training_outcome_end": str(LEVELS[rules.WINDOW + rules.LAG + rules.STEP - 1]),
            "last_training_outcome_before_first_decision": str(
                DECISIONS[0] - rules.MATURITY * rules.STEP + rules.LAG + rules.STEP - 1),
            "first_scored_decision": str(DECISIONS[0]), "first_scored_return": str(SCORE[0]),
            "last_scored_return": str(SCORE[-1]), "months": len(SCORE), "decisions": len(DECISIONS),
            "ledoit_wolf_months": rules.WINDOW, "rebalance_months": rules.STEP,
            "execution_lag_rows": rules.LAG, "max_weight": rules.CAP, "fixed_equal_share": .5,
            "timing": "Use data through the decision close. Trade at next month-end NAV and earn "
                      "the following month. Cash receives zero before the first order.",
            "completed_training_quarters": rules.VALIDATION,
            "state": "Trailing sample volatility of cross-sectional mean monthly returns",
            "state_months": rules.STATE_WINDOW, "gaussian_bandwidth_in_training_sd": rules.BANDWIDTH,
            "fees_bps_each_side": rules.FEES, "primary_cost_bps": rules.COST_BPS,
            "entry": "Initial purchase charged. Annual turnover sums purchases and sales.",
            "tail_probability": rules.ALPHA, "tail_mass_months": len(SCORE) * rules.ALPHA,
            "paired_bootstrap": {"block_months": rules.BLOCK, "draws": rules.DRAWS, "seed": rules.SEED,
                                 "scope": "Pointwise 95% circular block percentiles on net returns at "
                                          "the primary fee. No refitting. Few independent blocks."},
        },
    }
    if not failures:
        result.update(score(history, orders, fits))
    summary = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(summary, encoding="utf-8")
    else:
        print(summary, end="")
    if failures:
        raise SystemExit("Candidate failures recorded. No partial comparison.")


if __name__ == "__main__":
    main()

"""Replay the 17-country NAV orders at month-end exchange closing prices.

python -m tools.reference_validation.execution_portfolio \
    --nav-dir ../transitions/finance --price-dir ../execution/finance \
    --output /tmp/execution-summary.json

Use --fetch only to create missing snapshots outside the repository. Stock
Analysis is a rolling five-year history. A current download may no longer
cover the frozen daily check. No network calls occur during an offline run.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import html
import json
import os
from pathlib import Path
import platform
import re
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
from tools.reference_validation import investable_portfolio as nav

rules = nav.rules
BASELINE = Path(nav.__file__).with_suffix(".json")
MONTHS = pd.period_range("2020-12", "2025-12", freq="M")
SCORE = nav.SCORE.to_timestamp("M")
EARN = SCORE[::rules.STEP]
CLOSES = nav.SCORE[::rules.STEP] - 1
DAILY_START = pd.Timestamp("2021-12-31")
SETTLEMENT_CHANGE = pd.Timestamp("2024-05-28")
SEC = ("https://www.investor.gov/introduction-investing/general-resources/news-alerts/"
       "alerts-bulletins/investor-bulletins/new-t1-settlement-cycle-what-investors-need-know-investor-bulletin")
NYSE = ("https://ir.theice.com/press/news-details/2020/"
        "NYSE-Group-Announces-2021-2022-and-2023-Holiday-and-Early-Closings-Calendar/default.aspx")
DTC = "https://www.dtcc.com/Globals/PDFs/2021/December/20/16271-21"
MONTHLY_URL = "https://www.digrin.com/stocks/detail/{ticker}/price"
DAILY_URL = "https://api.stockanalysis.com/api/symbol/e/{ticker}/history?range=5Y"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(folder):
    from urllib.request import urlopen

    if folder.resolve().is_relative_to(nav.ROOT):
        raise ValueError("Keep raw price snapshots outside the source tree")
    folder.mkdir(parents=True, exist_ok=True)
    for ticker in nav.COHORT:
        for suffix, url in (("dg.html", MONTHLY_URL), ("sa.json", DAILY_URL)):
            path = folder / f"{ticker}-{suffix}"
            if not path.exists():
                with urlopen(url.format(ticker=ticker), timeout=45) as response:
                    raw = response.read()
                with path.open("xb") as out:
                    out.write(raw)
                time.sleep(1)


def monthly_prices(ticker, raw):
    page = raw.decode("utf-8")
    if (f"iShares MSCI {nav.COHORT[ticker][1]} ETF ({ticker}) price history" not in page
            or "<th>Adjusted price</th><th>Real price</th>" not in page):
        raise ValueError(f"{ticker} monthly price identity or columns changed")
    pattern = (r'<td>([a-zA-Z]+ \d{4}) </td>\s*'
               r'<td><span [^>]*title="([\d.]+) USD".*?</td>\s*'
               r'<td><span [^>]*title="([\d.]+) USD"')
    prices = pd.DataFrame(re.findall(pattern, page), columns=["month", "adjusted", "close"])
    prices.index = pd.to_datetime(prices.pop("month"), format="%B %Y").dt.to_period("M")
    if prices.index.has_duplicates:
        raise ValueError(f"{ticker} duplicate monthly price")
    prices = prices.astype(float).reindex(MONTHS)
    missing = MONTHS[(~np.isfinite(prices) | (prices <= 0)).any(axis=1)]
    if len(missing):
        raise ValueError(f"{ticker} missing or invalid price {list(map(str, missing))}")
    return prices


def daily_closes(ticker, raw):
    rows = pd.DataFrame(json.loads(raw)["data"])
    dates = pd.to_datetime(rows["t"], format="%Y-%m-%d")
    daily = pd.Series(rows["c"].to_numpy(float), index=dates).sort_index().loc[
        DAILY_START:MONTHS[-1].to_timestamp("M")]
    # 31 Dec 2021 plus 251, 250, 252 and 250 US trading days.
    counts = daily.index.year.value_counts().to_dict()
    if (daily.index.has_duplicates or counts != {2021: 1, 2022: 251, 2023: 250, 2024: 252, 2025: 250}
            or daily.index[0] != DAILY_START or (daily.index.dayofweek > 4).any()
            or daily.index[-1] != MONTHS[-1].to_timestamp("M")
            or not np.isfinite(daily).all() or (daily <= 0).any()):
        raise ValueError(f"{ticker} requires the complete archived Stock Analysis daily window")
    return daily


def distributions(page):
    def values(key):
        return nav.section(page, "distributions.table." + key)["value"]

    events = pd.DataFrame({
        "ex": pd.to_datetime(values("exDate"), format="%Y%m%d"),
        "pay": pd.to_datetime(values("payableDate"), format="%Y%m%d"),
        "cash": np.asarray(values("totalDistribution"), dtype=float),
    }).set_index("ex").sort_index().loc["2021":"2025"]
    if (events.index.has_duplicates or not np.isfinite(events.cash).all() or events.pay.isna().any()
            or (events.cash < 0).any() or (events.pay < events.index).any()
            or not (events.cash > 0).any()):
        raise ValueError("Invalid distribution history or payment date")
    return events[events.cash > 0]


def official_returns(page):
    if "Beginning 8/10/20, the market price returns are calculated using the closing price" not in page:
        raise ValueError("Check the issuer's closing-price convention")
    calendar = nav.section(page, "returns.calendar")
    col = calendar["properties"]["returnTypes"].split(",").index("annualMarketPrice")
    entries = calendar["dataPointsByNameMap"]
    years = [entries[k] for k in ("oneYear", "twoYear", "threeYear", "fourYear", "fiveYear")]
    official = pd.Series({int(r["asOfDate"]) // 10000: float(r["value"][col]) / 100 for r in years})
    if set(official.index) != set(range(2021, 2026)) or not np.isfinite(official).all():
        raise ValueError("Archive must include all five annual market returns")
    return official


def annual_error_bps(gross, official):
    yearly = gross.groupby(gross.index.year).prod() - 1
    return float((yearly - official.loc[yearly.index]).abs().max() * 10_000)


def verify(ticker, monthly, daily, events, official):
    """Keep annual close-based checks separate from the original NAV audit."""
    last = daily.groupby(daily.index.to_period("M")).last()
    discrepancy = (monthly.close.loc[last.index] - last).abs()
    if len(last) != 49 or discrepancy.max() > .0010001:
        raise ValueError(f"{ticker} monthly and daily closes disagree")
    ex_cash = events.cash.loc[DAILY_START + pd.Timedelta(days=1):]
    if not ex_cash.index.isin(daily.index).all():
        raise ValueError(f"{ticker} missing ex-date close")
    daily_gross = (daily + ex_cash.reindex(daily.index, fill_value=0.)) / daily.shift()
    adjusted_error = annual_error_bps(monthly.adjusted.pct_change().iloc[1:] + 1, official)
    daily_error = annual_error_bps(daily_gross.iloc[1:], official)
    # Sanity checks, not rounding guarantees. The vendors' adjustment and
    # reinvestment conventions need not match those of the fund issuer.
    if max(adjusted_error, daily_error) > 10:
        raise ValueError(f"{ticker} recheck distributions, splits and price adjustments")
    return {
        "max_close_discrepancy_usd": float(discrepancy.max()),
        "max_annual_adjusted_error_bps": adjusted_error,
        "max_annual_daily_ex_reinvestment_error_bps": daily_error,
    }


@dataclass
class Inputs:
    history: pd.DataFrame
    orders: dict
    closes: pd.DataFrame
    events: pd.DataFrame
    market: pd.DataFrame
    adjusted: pd.DataFrame
    sessions: pd.DatetimeIndex
    checks: dict


def load_inputs(nav_dir, price_dir):
    original = json.loads(BASELINE.read_bytes())
    history, metadata, register = nav.panel(nav_dir)
    if register != original["cohort"]["roster_sha256"]:
        raise ValueError("Roster snapshot changed")
    orders, _, failures = nav.targets(history)
    if failures:
        raise ValueError(f"Failed original portfolio decisions {failures}")
    checks, prices, cash, events, annual = {}, {}, {}, {}, {}
    sessions = None
    for ticker in nav.COHORT:
        if metadata[ticker]["growth_sha256"] != original["cohort"]["funds"][ticker]["growth_sha256"]:
            raise ValueError(f"{ticker} NAV history differs from the original study")
        monthly_raw = (price_dir / f"{ticker}-dg.html").read_bytes()
        daily_raw = (price_dir / f"{ticker}-sa.json").read_bytes()
        prices[ticker] = monthly_prices(ticker, monthly_raw)
        daily = daily_closes(ticker, daily_raw)
        if sessions is not None and not sessions.equals(daily.index):
            raise ValueError(f"{ticker} different daily calendar")
        sessions = daily.index
        page = html.unescape((nav_dir / f"{ticker}.html").read_text(encoding="utf-8"))
        annual[ticker] = official_returns(page)
        events[ticker] = distributions(page)
        cash[ticker] = events[ticker].cash.groupby(events[ticker].index.to_period("M")).sum()
        check = verify(ticker, prices[ticker], daily, events[ticker], annual[ticker])
        checks[ticker] = {
            "nav_and_actions_sha256": metadata[ticker]["raw_sha256"],
            "monthly_sha256": sha(monthly_raw), "daily_sha256": sha(daily_raw),
            "close_series_sha256": sha(prices[ticker].close.to_numpy(dtype="<f8").tobytes()),
            **check,
        }
    closes, adjusted = [pd.DataFrame({k: v[col] for k, v in prices.items()})
                        for col in ("close", "adjusted")]
    closes.index = closes.index.to_timestamp("M")
    amounts = pd.DataFrame(cash).reindex(MONTHS)
    amounts.index = closes.index
    # No in-window splits. Each opening share receives the sum of that
    # month's cash entitlements once, at the final close of the month.
    market = ap.total_return_panel(closes, distributions=amounts).returns
    for ticker in nav.COHORT:
        checks[ticker]["max_annual_month_end_reinvestment_error_bps"] = annual_error_bps(
            1 + market[ticker], annual[ticker])
    adjusted.index = closes.index
    start = nav.DECISIONS[0].to_timestamp("M")
    payouts = pd.concat(events, names=["ticker", "ex"]).reset_index()
    return Inputs(history, orders, closes, payouts, market.loc[start:],
                  adjusted.pct_change().loc[start:], sessions, checks)


def replay_inputs(nav_dir, price_dir):
    """Return calendar month-end returns and original NAV decisions for replay."""
    panel = load_inputs(nav_dir, price_dir)
    return panel.market, panel.orders


def share_ledger(closes, events, orders, cost_bps, *, defer=False):
    """Independent dollar/share accounting, including a payable-date sensitivity.

    At a rebalance, only liquid wealth is invested. Delayed payments stay in
    cash until the next rebalance. Same-month distributions automatically
    reinvest in their own fund before that month's closing trades.
    """
    dates = closes.index
    targets = orders.copy()
    targets.index = (orders.index.to_period("M") + rules.LAG).to_timestamp("M")
    if not targets.index.isin(dates[1:]).all() or targets.index[0] != dates[1]:
        raise ValueError("Missing opening price or incorrectly timed order")
    shares = np.zeros(closes.shape[1])
    cash = wealth = 1.
    due = {}
    ledger, trades = [], []
    grouped = {month: rows for month, rows in events.groupby(events.ex.dt.to_period("M"))}
    for i, date in enumerate(dates[1:]):
        month = date.to_period("M")
        start, end = closes.iloc[i].to_numpy(), closes.iloc[i + 1].to_numpy()
        opening = wealth
        change = np.zeros_like(shares)
        fee = 0.
        if date in targets.index:
            previous = shares * start
            available = cash + previous.sum()
            weights = targets.loc[date, closes.columns].to_numpy()
            # Independent fixed point for post-fee invested dollars.
            for _ in range(12):
                new = (available - fee) * weights
                change = new - previous
                fee = np.abs(change).sum() * cost_bps / 10_000
            if abs(new.sum() + fee - available) > 1e-12 * opening:
                raise AssertionError("Trade exceeds liquid wealth")
            shares = new / start
            cash = 0.
        cash += due.pop(month, 0.)
        reinvest = np.zeros_like(shares)
        if month in grouped:
            for row in grouped[month].itertuples():
                j = closes.columns.get_loc(row.ticker)
                dividend = row.cash * shares[j]
                payment = row.pay.to_period("M")
                if defer and payment > month:
                    due[payment] = due.get(payment, 0.) + dividend
                else:
                    reinvest[j] += dividend
        shares += reinvest / end
        wealth = cash + shares @ end + sum(due.values())
        ledger.append([wealth / opening - 1, abs(change).sum() / opening, fee / opening,
                       sum(due.values()) / wealth, cash / wealth])
        trades.append(change / opening)
    return (pd.DataFrame(ledger, index=dates[1:],
                         columns=["net_return", "turnover", "cost", "restricted", "cash"]),
            pd.DataFrame(trades, index=dates[1:], columns=closes.columns))


def schedule(sessions):
    """Infer conventional due dates only. A trading day need not be a settlement day."""
    last = sessions.to_series().groupby(sessions.to_period("M")).last()
    # Both early quarter ends were regular weekdays on the NYSE calendar.
    early = pd.to_datetime(["2021-06-30", "2021-07-01", "2021-07-02",
                            "2021-09-30", "2021-10-01", "2021-10-04"])
    calendar = early.append(sessions)
    entries = []
    for decision, month, earned in zip(nav.DECISIONS, CLOSES, EARN, strict=True):
        close = month.to_timestamp("M") if month < DAILY_START.to_period("M") else last[month]
        days = 2 if close < SETTLEMENT_CHANGE else 1
        settlement = calendar[calendar.get_loc(close) + days]
        entries.append({"decision_month": str(decision), "close": str(close.date()),
                        "first_return_month": str(earned.to_period("M")),
                        "settlement_lag": days, "indicative_due": str(settlement.date())})
    return entries


def summary(ledger):
    out = rules.summarize(ledger)
    out["annual_turnover_excluding_entry"] = float(ledger.turnover.iloc[1:].sum() * 12 / len(ledger))
    return out


def compare(panel):
    original = json.loads(BASELINE.read_bytes())
    results, diagnostics, market_net = {}, {}, {}
    for cost in rules.FEES:
        key = f"{cost:g}"
        results[key] = {}
        for name, targets in panel.orders.items():
            def simulate(returns):
                return ap.backtest_portfolio(returns, targets, execution_lag=rules.LAG, cost_bps=cost)

            market = simulate(panel.market)
            nav_run = simulate(panel.history.loc[panel.market.index])
            pd.testing.assert_frame_equal(market.targets, nav_run.targets, check_exact=True)
            observed = market.ledger.loc[SCORE]
            baseline = nav_run.ledger.loc[SCORE]
            quoted = summary(observed)
            benchmark = summary(baseline)
            for metric, value in original["results_by_fee_bps"][key][name].items():
                np.testing.assert_allclose(benchmark[metric], value, rtol=0, atol=1e-11)
            # The opening close is the month before the first return.
            prices = panel.closes.loc[CLOSES[0].to_timestamp("M"):]
            manual, trades = share_ledger(prices, panel.events, targets, cost)
            np.testing.assert_allclose(manual[["net_return", "turnover", "cost"]],
                                       observed[["net_return", "turnover", "cost"]], rtol=0, atol=1e-12)
            np.testing.assert_allclose(trades, market.trades.loc[SCORE], rtol=0, atol=1e-12)
            if not observed.index[observed.turnover > 0].equals(EARN):
                raise AssertionError("Unexpected execution dates")
            results[key][name] = quoted
            if cost != rules.COST_BPS:
                continue
            market_net[name] = observed.net_return
            delayed, _ = share_ledger(prices, panel.events, targets, cost, defer=True)
            vendor = simulate(panel.adjusted).ledger.loc[SCORE]
            ci = ap.compare_expected_shortfall(
                observed.net_return.to_frame(name), baseline.net_return, alpha=rules.ALPHA,
                block_length=rules.BLOCK, n_boot=rules.DRAWS, seed=rules.SEED).iloc[0]
            differences = {k: v - benchmark[k] for k, v in quoted.items()}
            np.testing.assert_allclose(ci.difference, differences["net_monthly_es_10pct"], atol=1e-12)
            diagnostics[name] = {
                "market_input_sha256": market.input_sha256,
                "same_orders_nav": benchmark, "market_minus_nav": differences,
                "es_difference_interval": [float(ci.lower), float(ci.upper)],
                "max_absolute_monthly_return_gap_bps": float(
                    (observed.net_return - baseline.net_return).abs().max() * 10_000),
                "traded_legs_over_1e_12": int((trades.abs() > 1e-12).to_numpy().sum()),
                "maximum_restricted_fraction": float(delayed.restricted.max()),
                "payable_date_sensitivity": summary(delayed),
                "vendor_adjusted_sensitivity": summary(vendor),
            }
    comparisons = rules.paired_intervals(pd.DataFrame(market_net))
    primary = results[f"{rules.COST_BPS:g}"]
    for method, ranges in comparisons.items():
        for metric, bounds in ranges.items():
            bounds["difference"] = primary[rules.CONDITIONAL][metric] - primary[method][metric]
    return {"market_by_fee_bps": results, "at_primary_fee": diagnostics,
            "market_conditional_minus_benchmark": comparisons}


def report(panel):
    schedule_rows = schedule(panel.sessions)
    scored = panel.events[panel.events.ex.dt.to_period("M").isin(nav.SCORE)]
    late = scored[scored.ex.dt.to_period("M") < scored.pay.dt.to_period("M")]
    files = [Path(__file__), BASELINE, Path(nav.__file__), Path(rules.__file__),
             Path(rules.reference.__file__)]
    files += [Path(ap.__file__).parent / f"{name}.py" for name in (
        "allocation", "shrinkage", "corporate_actions", "execution", "backtest", "tail_risk")]
    checks = pd.DataFrame.from_dict(panel.checks, orient="index")
    return {
        "scope": "Retrospective USD replay of 17 surviving original country funds. "
                 "These are observed monthly prices, not broker fills or contemporaneous quotes.",
        "sources": {
            "nav_rules_and_issuer_urls": str(BASELINE.relative_to(nav.ROOT)),
            "raw_monthly_url": MONTHLY_URL, "raw_daily_url": DAILY_URL,
            "daily_history_description": "https://stockanalysis.com/etf/ewa/history/",
            "nyse_calendar": NYSE, "settlement_rule": SEC, "dtc_2021_year_end_notice": DTC,
            "per_fund": panel.checks,
        },
        "versions": {"python": platform.python_version(), "puremacro": puremacro.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "file_sha256": {str(f.resolve().relative_to(nav.ROOT)): sha(f.read_bytes()) for f in files},
        "coverage": {
            "funds": len(nav.COHORT), "score_months": len(SCORE),
            "price_boundaries_including_entry": (len(SCORE) + 1) * len(nav.COHORT),
            "scheduled_fund_closes": len(EARN) * len(nav.COHORT),
            "missing_monthly_closes": int(panel.closes.isna().sum().sum()),
            "daily_check_start": str(DAILY_START.date()), "daily_check_end": str(SCORE[-1].date()),
            "daily_rows_per_fund": len(panel.sessions),
            "overlap_month_end_prices_checked": len(panel.sessions.to_period("M").unique()) * len(nav.COHORT),
            "scheduled_closes_without_daily_verification": int(sum(
                row["close"] < str(DAILY_START.date()) for row in schedule_rows)) * len(nav.COHORT),
            "observed_bid_ask_pairs": 0, "observed_fills": 0, "observed_settlements": 0,
            "positive_ex_cash_events": len(scored),
            "positive_events_without_daily_ex_close": int((scored.ex < DAILY_START).sum()),
            "cross_month_receivables": [
                {"ticker": row.ticker, "ex": str(row.ex.date()), "payable": str(row.pay.date())}
                for row in late.itertuples()],
            "calendar_checks": "Compare with iShares annual market-price returns for 2021-25 "
                               "(85), daily ex-date reinvestment only for 2022-25 (68). "
                               "Differences can include price rounding and reinvestment conventions.",
            "worst_discrepancies": checks.select_dtypes("number").max().to_dict(),
        },
        "design": {
            "returns": "Digrin real USD closes plus iShares ex-date cash per opening share pooled "
                       "until month-end and reinvested without a separate charge. No in-window split "
                       "applied. The price and NAV return gap includes reinvestment and rounding effects. "
                       "The five 2016 reverse splits predate the price window. The separate vendor "
                       "adjusted-price sensitivity adds no cash.",
            "timing": "Freeze NAV targets. Each executes at the following month's closing price. "
                      "The next monthly return includes trading fees. The first two closes use the "
                      "NYSE calendar, subsequent close dates use Stock Analysis daily observations.",
            "payment": "Primary replay reinvests all entitlements at month-end. The payable-date "
                       "sensitivity values unpaid receivables at par but invests only liquid wealth. "
                       "Delayed payments remain in cash after payment until the next rebalance.",
            "settlement": "Indicative due dates count subsequent exchange sessions under T+2, "
                          "then T+1 from 28 May 2024. They are not confirmed clearing dates. "
                          "Assume matched buys and sales fund one another. Broker cash availability, "
                          "bid-ask spreads, taxes, slippage and market impact are unobserved.",
            "fees_bps_each_side": rules.FEES, "primary_cost_bps": rules.COST_BPS,
            "decision_lag_rows": rules.LAG, "rebalance_every_months": rules.STEP,
            "entry": "Fully invested fractional shares. Entry charged. Both purchase and sale count.",
            "uncertainty": "Pointwise 95% paired circular block percentiles on fixed net paths. "
                           "Only 5.4 monthly observations of tail mass. Few independent blocks.",
            "tail_probability": rules.ALPHA, "block_months": rules.BLOCK,
            "draws": rules.DRAWS, "seed": rules.SEED, "schedule": schedule_rows,
        },
        **compare(panel),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav-dir", required=True, type=Path)
    parser.add_argument("--price-dir", required=True, type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.fetch:
        nav.download(args.nav_dir)
        fetch(args.price_dir)
    result = report(load_inputs(args.nav_dir, args.price_dir))
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()

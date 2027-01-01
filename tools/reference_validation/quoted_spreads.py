"""Compare published trailing ETF quote medians with short-window EDGE estimates.

From the source root run with bidask==2.1.5 installed for validation only:
    python -m tools.reference_validation.quoted_spreads \
        --nav-dir ../transitions/finance --price-dir ../execution/finance

Offline. Requires the original issuer and daily files pinned by execution_portfolio.
The 2026 snapshot never enters the earlier portfolio simulations.
"""
from __future__ import annotations

import argparse
import html
from importlib.metadata import version
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from puremacro import asset_pricing as ap
from tools.reference_validation import execution_portfolio as study

END = pd.Timestamp("2026-12-31")
START = END - pd.Timedelta(days=29)
# Dec 24 was an early close. Dec 25 was the only weekday closure in the window.
SESSIONS = pd.bdate_range(START, END).drop(pd.Timestamp("2026-12-25"))
BASE = Path(study.__file__).with_suffix(".json")


def quote_bps(page):
    """Read the rounded issuer disclosure exactly at its published precision."""
    key = '"thirtyDayMedianBidAskSpread":'
    if page.count(key) != 1:
        raise ValueError("expected one issuer spread disclosure")
    detail, _ = json.JSONDecoder().raw_decode(page, page.index(key) + len(key))
    required = ("10 second interval", "30 calendar days", "midpoint of the NBBO",
                "rounded to the nearest hundredth")
    if (detail["formattedAsOfDate"] != "Dec 31, 2026" or detail["visible"] is not True
            or not all(x in detail["infoBubble"] for x in required)):
        raise ValueError("unexpected spread publication date or convention")
    value = detail["formattedValue"]
    if not re.fullmatch(r"[0-9]+\.[0-9]{2}%", value):
        raise ValueError("expected a percentage at one basis point precision")
    return int(value[:-1].replace(".", ""))


def bars(raw):
    rows = pd.DataFrame(json.loads(raw)["data"])
    rows.index = pd.to_datetime(rows.pop("t"), format="%Y-%m-%d")
    window = rows.sort_index().loc[START:END, list("ohlca")].astype(float)
    if not window.index.equals(SESSIONS):
        raise ValueError("expected every December session in the 30-day window exactly once")
    if not np.isfinite(window.to_numpy()).all() or (window <= 0).any().any():
        raise ValueError("incomplete or nonpositive OHLC or adjusted close")
    prices = window[list("ohlc")]
    return prices, prices.mul(window.a / window.c, axis=0)


def distribution_check(page, raw, adjusted):
    """Check the dates of material vendor factor moves independently of EDGE."""
    dates = study.nav.section(page, "distributions.table.exDate")["value"]
    values = study.nav.section(page, "distributions.table.totalDistribution")["value"]
    cash = pd.Series(values, index=pd.to_datetime(list(map(str, dates)), format="%Y%m%d"), dtype=float)
    cash = cash.sort_index().loc[START:END]
    if (cash.index.has_duplicates or not cash.index.isin(SESSIONS[1:]).all()
            or not np.isfinite(cash).all() or (cash < 0).any()):
        raise ValueError("invalid issuer distribution dates or amounts")
    # Vendor price rounding can move the ratio slightly on ordinary dates.
    jumps = (adjusted.c / raw.c).diff().abs()
    positive = cash[cash > 0].index
    if not jumps[jumps > 1e-4].index.equals(positive):
        raise ValueError("adjustment factor moves above 0.0001 disagree with issuer ex-dates")
    return positive.strftime("%Y-%m-%d").tolist()


def estimates(series):
    from bidask import edge

    panels = [pd.DataFrame({k: x[col] for k, x in series.items()}) for col in "ohlc"]
    signed = ap.edge_spread(*panels, window=len(SESSIONS), signed=True).iloc[-1] * 10_000
    oracle = np.array([edge(*x.to_numpy().T, sign=True) for x in series.values()]) * 10_000
    if not np.isfinite(signed).all():
        raise ValueError("unidentified EDGE estimate")
    np.testing.assert_allclose(signed, oracle, rtol=0, atol=1e-8)
    return signed, float(np.max(np.abs(signed.to_numpy() - oracle)))


def summarize(quoted, signed):
    return {
        "negative_estimates": int((signed < 0).sum()),
        "median_signed_bps": float(signed.median()),
        "median_magnitude_bps": float(signed.abs().median()),
        "spearman_magnitude_vs_quote": float(signed.abs().corr(quoted, method="spearman")),
    }


def benchmark(nav_dir, price_dir):
    if version("bidask") != "2.1.5":
        raise ValueError("use bidask==2.1.5 for independent verification")
    pins = json.loads(BASE.read_bytes())["sources"]["per_fund"]
    source, published, raw, adjusted = {}, {}, {}, {}
    for ticker in study.nav.COHORT:
        issuer = (nav_dir / f"{ticker}.html").read_bytes()
        daily = (price_dir / f"{ticker}-sa.json").read_bytes()
        if (study.sha(issuer) != pins[ticker]["nav_and_actions_sha256"]
                or study.sha(daily) != pins[ticker]["daily_sha256"]):
            raise ValueError(f"{ticker} snapshot differs from execution_portfolio.json")
        page = html.unescape(issuer.decode("utf-8"))
        published[ticker] = quote_bps(page)
        raw[ticker], adjusted[ticker] = bars(daily)
        source[ticker] = {
            "issuer": study.nav.url(ticker), "issuer_sha256": study.sha(issuer),
            "daily_sha256": study.sha(daily),
            "positive_ex_dates": distribution_check(page, raw[ticker], adjusted[ticker]),
        }

    quoted = pd.Series(published)
    signed, raw_error = estimates(raw)
    rescaled, adj_error = estimates(adjusted)
    results = pd.DataFrame({"median_quoted_full_bps": quoted, "signed_edge_full_bps": signed,
                            "adjusted_signed_edge_full_bps": rescaled})
    files = [Path(__file__), BASE, Path(study.__file__), Path(study.nav.__file__),
             Path(ap.__file__).with_name("spreads.py")]
    return {
        "sources": {
            "raw_input_pins": BASE.name, "per_fund": source, "daily_template": study.DAILY_URL,
            "quote_method": "https://www.law.cornell.edu/cfr/text/17/270.6c-11",
            "calendar": "https://www.nyse.com/trade/hours-calendars",
            "reference": "https://doi.org/10.1016/j.jfineco.2024.103916",
            "oracle": "https://github.com/eguidotti/bidask", "bidask": version("bidask"),
            "file_sha256": {str(f.relative_to(study.nav.ROOT)): study.sha(f.read_bytes()) for f in files},
        },
        "design": {
            "start": str(START.date()), "end": str(END.date()), "calendar_days": 30,
            "sessions": SESSIONS.strftime("%Y-%m-%d").tolist(), "funds": len(results),
            "quoted": "Issuer median full NBBO spread divided by midpoint, sampled every ten seconds, rounded to 1 bp.",
            "effective": "Signed EDGE estimate of full effective spread using 21 daily OHLC bars. Magnitudes take absolute values. Negative signs flag negative estimates of squared spread.",
            "sensitivity": "Chosen after inspecting raw estimates. Multiply each OHLC bar by adjusted close / close. Check absolute factor changes above 0.0001 against positive issuer ex-dates.",
            "limits": "One retrospective cross-section. Different quantities, aggregation and sampling. Rank correlations are descriptive. No trade-level quotes or fills on these funds. Never used for 2021-25 orders.",
        },
        "checks": {"oracle_max_error_bps": {"raw": raw_error, "adjusted": adj_error},
                   "positive_distributions": sum(len(x["positive_ex_dates"]) for x in source.values())},
        "median_quoted_full_bps": float(quoted.median()),
        "raw": summarize(quoted, signed), "adjusted": summarize(quoted, rescaled),
        "per_fund": results.to_dict(orient="index"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav-dir", type=Path, required=True)
    parser.add_argument("--price-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    report = benchmark(args.nav_dir, args.price_dir)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

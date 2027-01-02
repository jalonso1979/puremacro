"""Check the final price-to-cash interval for each dated issuer closure.

Download https://www.ishares.com/us/products/closed-funds/updates outside
the source tree and pass --html PATH. Retain only aggregate evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from html import unescape
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from puremacro import asset_pricing as ap


SOURCE = "https://www.ishares.com/us/products/closed-funds/updates"
ROOT = Path(__file__).resolve().parents[2]


def parse(raw):
    tables = re.findall(r"<table\b.*?</table>", raw.decode("utf-8"), re.S)
    table, = [t for t in tables if "Closing price on final trading day of fund" in t
              and "Final distribution rate" in t]
    records = []
    for row in re.findall(r"<tr\b.*?</tr>", table, re.S):
        if "<th" in row:
            continue
        name, last, payout = [
            unescape(re.sub("<[^>]+>", "", cell)).strip()
            for cell in re.findall(r"<td\b.*?</td>", row, re.S)
        ]
        ticker = re.search(r"\(([A-Z]+)\)$", name)
        if ticker is None:
            raise ValueError("unrecognized fund name")
        entries = []
        for text in (last, payout):
            value, date = text.split(" as of ")
            if not re.fullmatch(r"\$\d+(?:\.\d+)?", value):
                raise ValueError("unrecognized dollar amount")
            entries.extend([datetime.strptime(date, "%m/%d/%Y"), float(value[1:])])
        records.append((ticker[1], *entries))
    if not records or len({(r[0], r[1]) for r in records}) != len(records):
        raise ValueError("missing or duplicate closures")
    return records


def audit(records):
    excluded, delays, errors, signs = [], [], [], []
    for ticker, last, price, paid, amount in records:
        if paid < last or price <= 0 or amount <= 0:
            raise ValueError(f"review closure terms for {ticker}")
        if paid == last:
            excluded.append(ticker)
            continue
        # One share, owned before the last close. Keep the intervening
        # dates inside one interval. There are no interim trading decisions.
        dates = pd.DatetimeIndex([last, paid])
        quotes = pd.DataFrame({ticker: [price, np.nan]}, index=dates)
        cash = pd.DataFrame({ticker: [np.nan, amount]}, index=dates)
        panel = ap.total_return_panel(quotes, settlement_cash=cash)
        run = ap.backtest_portfolio(
            panel.returns, panel.returns * np.nan, eligibility=panel.eligibility,
            settlements=panel.settlements, initial_wealth=price,
            initial_weights=pd.Series({ticker: 1.}), check_scale=False)
        ledger = run.ledger.iloc[0]
        if ledger.turnover != 0 or ledger.cost != 0:
            raise AssertionError("unexpected trade during cash redemption")
        errors.append(max(abs(ledger.wealth - amount), abs(ledger.settlement_cash - amount),
                          abs(price*(1 + ledger.net_return) - amount)))
        signs.append(np.sign(amount - price))
        delays.append((paid - last).days)
    if not errors or max(errors) > 1e-10:
        raise AssertionError("final payment did not reconcile")
    return {
        "issuer_rows": len(records), "intervals_reconciled": len(errors),
        "same_date_excluded": sorted(excluded),
        "minimum_calendar_days": min(delays), "maximum_calendar_days": max(delays),
        "over_14_calendar_days": sum(d > 14 for d in delays),
        "below_last_close": signs.count(-1), "above_last_close": signs.count(1),
        "at_last_close": signs.count(0), "maximum_dollar_discrepancy": float(max(errors)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.html.read_bytes()
    records = parse(raw)
    modules = [Path(__file__).resolve(),
               *(Path(ap.__file__).parent / name for name in ("corporate_actions.py", "backtest.py"))]
    report = {
        "source": SOURCE, "source_sha256": hashlib.sha256(raw).hexdigest(),
        "file_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                        for f in modules},
        "first_final_close": min(r[1] for r in records).date().isoformat(),
        "last_final_close": max(r[1] for r in records).date().isoformat(),
        "scope": "Independent one-share reconciliations, including term maturities. "
                 "Use the reported final distribution date, without broker settlement timing "
                 "or separate interim distributions. Same-day rows have no dated return interval. "
                 "No selection, trading performance or causal inference.",
        **audit(records),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

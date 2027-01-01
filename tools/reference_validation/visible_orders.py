"""Audit completed visible SPY orders in a public Nasdaq TotalView-ITCH sample.

Download the SPY 30-level ZIP from https://php.lobsterdata.com/info/DataSamples.php
outside the repository. Run from the source root with
    python -m tools.reference_validation.visible_orders --archive ../calibration/quotes/spy.zip

Only aggregate diagnostics are retained. The proxy decision time is the
submission of the displayed order on Nasdaq. Customer instructions, national
quotes, fees and rebates are unavailable. This is a separate historical
example from the 17 iShares funds, with no transfer of cost estimates.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import NamedTuple
from zipfile import ZipFile

import numpy as np
import pandas as pd

from puremacro import asset_pricing as ap

SAMPLE = "https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_SPY_2012-06-21_30.zip"
SHA256 = "b71c9717cc94f41cb6e0259fa784aae5b6d1ca20d81101f615f0965168bec8be"
PREFIX = "SPY_2012-06-21_34200000_37800000_"
DAY = pd.Timestamp("2012-06-21", tz="America/New_York").tz_convert("UTC")
SECOND = 1_000_000_000
START, END = 34260 * SECOND, 34320 * SECOND


class Event(NamedTuple):
    row: int
    ns: int
    kind: int
    oid: int
    size: int
    price: int
    side: int
    ask: int
    ask_size: int
    bid: int
    bid_size: int

    @property
    def valid(self):
        return self.ask > self.bid > 0 and min(self.ask_size, self.bid_size) > 0


def nanoseconds(field):
    # Avoid binary floating point for times. Trailing zeros can be absent.
    sec, _, fraction = field.partition(b".")
    if not sec.isdigit() or len(fraction) > 9 or (fraction and not fraction.isdigit()):
        raise ValueError("invalid seconds since midnight")
    return int(sec) * SECOND + int(fraction.ljust(9, b"0"))


def read_events(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("expected the original LOBSTER SPY 30-level ZIP")
    with ZipFile(archive) as z, z.open(PREFIX + "message_30.csv") as messages, \
            z.open(PREFIX + "orderbook_30.csv") as books:
        for i, message in enumerate(messages):
            time, *fields = message.strip().split(b",")
            ns = nanoseconds(time)
            if ns >= END:
                return
            # The book at row i already reflects event i.
            top = books.readline().split(b",", 4)[:4]
            yield Event(i, ns, *map(int, fields), *map(int, top))
        raise ValueError("sample ends before 09:32 ET")


def select(events):
    """Join resting IDs in sequence. Record the last strictly earlier snapshot."""
    orders, fills, quotes, prior, rejected = {}, {}, {}, {}, {}
    cancelled = set()
    counts = Counter()
    last = strict = None
    changed = False
    for e in events:
        if e.ns >= END:
            break
        if last is not None and e.ns < last.ns:
            raise ValueError("out-of-order timestamp")
        if e.kind not in (1, 2, 3, 4, 5):
            raise ValueError("unexpected cross, halt or event type")
        if last is None or e.ns > last.ns:
            strict, changed = last, False
        elif strict is not None:
            changed |= (last.ask, last.bid) != (strict.ask, strict.bid) or not last.valid
        last = quotes[e.ns] = e  # Final snapshot at each timestamp, including invalid ones.
        if e.ns < START:
            continue
        counts["messages"] += 1
        if e.kind == 5:
            counts["hidden_fills"] += 1
            continue
        if e.kind == 1:
            if e.oid in orders or e.side not in (-1, 1) or e.size <= 0 or e.price <= 0:
                raise ValueError("invalid or duplicate submission")
            orders[e.oid], fills[e.oid] = e, []
        elif e.oid not in orders:
            if e.kind == 4:
                counts["visible_fills_without_window_submission"] += 1
            continue
        elif e.kind in (2, 3):
            cancelled.add(e.oid)
            continue
        else:
            order = orders[e.oid]
            if e.side != order.side or e.price != order.price or e.size <= 0:
                raise ValueError("visible execution disagrees with resting order")
            fills[e.oid].append(e)
        if strict is None or not strict.valid or e.ns - strict.ns > SECOND:
            rejected[e.oid] = "missing_invalid_or_stale"
        elif changed:
            rejected.setdefault(e.oid, "ambiguous_same_time_quote")
        else:
            prior[e.row] = strict

    included = []
    reasons = Counter({k: 0 for k in ("cancelled_or_reduced", "incomplete_at_cutoff",
                                       "missing_invalid_or_stale", "ambiguous_same_time_quote")})
    counts["submissions"] = len(orders)
    for oid, order in orders.items():
        parts = fills[oid]
        total = sum(f.size for f in parts)
        if total > order.size:
            raise ValueError("visible executions exceed submitted shares")
        counts["visible_fills_with_window_submission"] += len(parts)
        counts["partly_filled_orders"] += int(0 < total < order.size)
        if oid in cancelled:
            reasons["cancelled_or_reduced"] += 1
        elif total < order.size:
            reasons["incomplete_at_cutoff"] += 1
        elif oid in rejected:
            reasons[rejected[oid]] += 1
        else:
            included.append((order, parts))
    if not included:
        raise ValueError("no eligible completed orders")
    counts["included_orders"] = len(included)
    counts["included_fills"] = sum(len(f) for _, f in included)
    counts["included_multiple_fills"] = sum(len(f) > 1 for _, f in included)
    counts["included_buy_orders"] = sum(o.side == 1 for o, _ in included)
    counts["included_sell_orders"] = len(included) - counts["included_buy_orders"]
    counts["included_shares"] = sum(o.size for o, _ in included)
    return included, prior, [q for q in quotes.values() if q.valid], dict(counts), dict(reasons)


def stamp(ns):
    return DAY + pd.Timedelta(ns, unit="ns")


def evaluate(events):
    selected, prior, quotes, counts, reasons = select(events)
    book = pd.DataFrame([(stamp(q.ns), q.bid / 10_000, q.ask / 10_000) for q in quotes],
                        columns=["quoted_at", "bid", "ask"])
    book["asset"] = "SPY"
    orders, fills, expected, times, ages = [], [], [], [], []
    for order, parts in selected:
        d = prior[order.row]
        oid = str(order.oid)
        orders.append((oid, "SPY", stamp(order.ns), order.side * order.size))
        ages.append(order.ns - d.ns)
        for f in parts:
            m = prior[f.row]
            q = f.side * f.size
            # Row numbers distinguish multiple fills in the same nanosecond.
            fills.append((str(f.row), oid, stamp(f.ns), q, f.price / 10_000, 0.))
            times.append((stamp(d.ns), stamp(m.ns)))
            ages.append(f.ns - m.ns)
            # Independent integer arithmetic in half-units of $0.0001.
            ref, mid = d.ask + d.bid, m.ask + m.bid
            expected.append((abs(q) * ref, q * (mid - ref), q * (2 * f.price - mid),
                             q * (2 * f.price - ref), abs(q) * (m.ask - m.bid)))

    result = ap.implementation_shortfall(
        pd.DataFrame(orders, columns=["order_id", "asset", "decision_at", "quantity"]),
        pd.DataFrame(fills, columns=["fill_id", "order_id", "filled_at", "quantity",
                                     "price", "commission"]), book, max_age="1s")
    actual = result.fills
    decision = actual.order_id.map(result.orders.decision_quote_at)
    if list(zip(decision, actual.fill_quote_at)) != times:
        raise AssertionError("matched timestamp differs from independent event sequence")
    fields = ["decision_notional", "timing_cost", "spread_cost", "execution_cost", "quoted_cost"]
    expected = np.asarray(expected, dtype=np.int64)
    values = expected / 20_000
    np.testing.assert_allclose(actual[fields], values, rtol=1e-13, atol=1e-8)
    by_order = np.add.reduceat(expected, np.cumsum([0] + [len(f) for _, f in selected[:-1]]), axis=0)
    np.testing.assert_allclose(result.orders[fields], by_order / 20_000, rtol=1e-13, atol=1e-8)
    totals = expected.sum(axis=0) / 20_000
    np.testing.assert_allclose(result.totals[fields], totals, rtol=1e-13, atol=1e-7)
    np.testing.assert_allclose(result.totals.shortfall, totals[3], atol=1e-7, rtol=0)
    np.testing.assert_allclose(result.totals[[f"{k}_bps" for k in fields[1:]]],
                               totals[1:] * 10_000 / totals[0], rtol=0, atol=1e-9)
    return {
        "sample": counts, "excluded_orders": reasons,
        "checks": {"max_prior_snapshot_age_ns": max(ages),
                   "max_fill_error_usd": float(np.abs(actual[fields].to_numpy() - values).max()),
                   "max_aggregate_error_usd": float(np.abs(result.totals[fields] - totals).max())},
        "gross_usd": dict(zip(fields, totals.tolist())),
        "gross_bps": dict(zip(fields[1:], (totals[1:] * 10_000 / totals[0]).tolist())),
    }


def benchmark(archive):
    files = [Path(__file__), Path(ap.__file__).with_name("shortfall.py")]
    return {
        "sources": {
            "sample": SAMPLE, "archive_sha256": SHA256,
            "description": "https://php.lobsterdata.com/info/DataSamples.php",
            "fields": "https://php.lobsterdata.com/info/DataStructure.php",
            "file_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        },
        "design": {
            "venue": "Nasdaq TotalView-ITCH via LOBSTER, SPY on 2012-06-21. Venue quotes only.",
            "clock": "First minute after 09:30 ET supplies prior snapshots. Include visible submissions and fills in [09:31:00, 09:32:00) ET.",
            "orders": "Resting side. Use message type 1 as a proxy for decision time. Match type 4 by order ID. Exclude any type 2/3 reduction or deletion, then orders incomplete at cutoff, then quote failures. Ignore hidden executions.",
            "matching": "Use last strictly earlier top of book, maximum snapshot age one second. Exclude missing, crossed, locked or empty quotes and ambiguous same-time price changes. Deeper updates may repeat the same top.",
            "checks": "Compare matched timestamps with a sequential scan. Check each fill, order and total using integer arithmetic in units of $0.00005.",
            "costs": "Multiply signed shares by the difference between fill price and submission midpoint. Split this into midpoint movement and execution versus fill midpoint. Quoted cost is the hypothetical cost of crossing the spread. Gross bps use total absolute submission midpoint notional.",
            "limits": "Selected completed displayed orders in a single minute. Excludes unfilled opportunity costs. No customer timestamps, consolidated quotes, fees or rebates. Pass zero commission solely to compute pre-fee figures. No inference for the 17 country funds.",
        },
        **evaluate(read_events(archive)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(benchmark(args.archive), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

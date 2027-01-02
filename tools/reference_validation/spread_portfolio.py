"""How sensitive are the fixed 17-country orders to estimated trading costs?

Run with the same --price-dir and --nav-dir as execution_portfolio. The
standalone audit also requires the original authors' bidask==2.1.5 in the
validation environment. No external package is used for portfolio execution.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from puremacro import asset_pricing as ap
from tools.reference_validation import execution_portfolio as study


SESSIONS = "613b4ce4a6290dfb3c955a41c6e9c9ed27af425c8f13a223185b28316754987d"
WINDOW = 60


def prices(folder):
    series, digests = {}, {}
    for name in study.nav.COHORT:
        raw = (folder / f"{name}-sa.json").read_bytes()
        close = study.daily_closes(name, raw)
        days = "\n".join(close.index.strftime("%Y-%m-%d")).encode()
        if study.sha(days) != SESSIONS:
            raise ValueError(f"{name} missing or unexpected XNYS session")
        quotes = pd.DataFrame(json.loads(raw)["data"])
        quotes.index = pd.to_datetime(quotes.t)
        series[name] = quotes.loc[close.index, list("ohlc")].astype(float)
        np.testing.assert_allclose(series[name].c, close, atol=0., rtol=0.)
        digests[name] = study.sha(raw)
    return [pd.DataFrame({k: x[field] for k, x in series.items()}) for field in "ohlc"], digests


def estimate(panels):
    from bidask import edge

    if version("bidask") != "2.1.5":
        raise ValueError("the reference check uses bidask==2.1.5")
    dates = panels[0].index
    signed = ap.edge_spread(*panels, window=WINDOW, signed=True)
    rows, audit = [], []
    for month in study.CLOSES:
        ids = np.flatnonzero(dates.to_period("M") == month)
        if not len(ids) or ids[-1] < WINDOW:
            if month.year != 2021:
                raise ValueError(f"no trailing spread for {month}")
            continue
        end = ids[-1]  # Last session of fill month. Exclude that entire day.
        row = signed.iloc[end - 1]
        if row.isna().any():
            raise ValueError(f"unidentified spread at {month}")
        windows = [x.iloc[end-WINDOW:end].to_numpy().T for x in panels]
        oracle = np.array([edge(*bars, sign=True) for bars in zip(*windows)])
        np.testing.assert_allclose(row, oracle, rtol=1e-9, atol=1e-12)
        rows.append(row.to_numpy())
        audit.append(dict(execution_close=str(dates[end].date()),
                          first_bar=str(dates[end-WINDOW].date()),
                          last_bar=str(dates[end-1].date()),
                          max_abs_error=float(np.max(np.abs(row.to_numpy()-oracle)))))
    index = pd.to_datetime([x["execution_close"] for x in audit]).to_period("M").to_timestamp("M")
    if not index.equals(study.CLOSES[3:].to_timestamp("M")):
        raise AssertionError("expected every quarterly fill after 2021")
    return pd.DataFrame(rows, index=index, columns=signed.columns), audit


def compare(market, orders, signed):
    # Replace the flat rate. A half-spread is a one-way trading cost only
    # under a symmetric midpoint convention. This is a sensitivity exercise.
    results = {}
    for case, rates in [("flat", None), ("absolute", signed.abs()),
                        ("zero_negative", signed.clip(lower=0))]:
        common = study.rules.COST_BPS if rates is None else 0.
        costs = None
        if rates is not None:
            panel = (5_000 * rates).reindex(market.index)
            panel.loc[study.CLOSES[:3].to_timestamp("M")] = study.rules.COST_BPS
            costs = ap.ExecutionCosts(panel, panel)
        results[case] = {}
        for name, target in orders.items():
            run = ap.backtest_portfolio(market, target, execution_costs=costs,
                                        execution_lag=study.rules.LAG, cost_bps=common)
            ledger = run.ledger.loc[study.SCORE]
            if ledger.accounting_residual.max() > 1e-12:
                raise AssertionError("self-financing error")
            if costs is not None:
                actual = run.trades.loc[study.EARN].abs().to_numpy()
                priced = costs.buy_bps.loc[study.CLOSES.to_timestamp("M")].to_numpy()
                np.testing.assert_allclose(run.ledger.cost.loc[study.EARN],
                                           (actual * priced).sum(axis=1)/10_000, atol=1e-14)
                pd.testing.assert_frame_equal(ap.replay_backtest(run.to_json()).ledger,
                                              run.ledger, check_exact=True)
            results[case][name] = {**study.rules.summarize(ledger), "input_sha256": run.input_sha256}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav-dir", type=Path, required=True)
    parser.add_argument("--price-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    market, orders = study.replay_inputs(args.nav_dir, args.price_dir)
    panels, hashes = prices(args.price_dir)
    signed, audit = estimate(panels)
    modules = [Path(__file__), Path(study.__file__),
               *(Path(ap.__file__).with_name(k+".py") for k in ("execution", "spreads", "backtest"))]
    report = {
        "sources": {
            "reference": "https://doi.org/10.1016/j.jfineco.2024.103916",
            "oracle": "https://github.com/eguidotti/bidask", "bidask": version("bidask"),
            "same_orders_and_prices": "execution_portfolio.json",
            "daily_template": study.DAILY_URL, "raw_sha256": hashes,
            "session_calendar": "exchange-calendars 4.13.5 XNYS, 2021-12-31 through 2025-12-31",
            "sessions_sha256": SESSIONS,
            "file_sha256": {str(f.relative_to(study.nav.ROOT)): study.sha(f.read_bytes()) for f in modules},
        },
        "design": {
            "window": WINDOW, "lag_sessions": 1,
            "flat_bps": study.rules.COST_BPS,
            "fallback_months": list(study.CLOSES[:3].astype(str)),
            "estimates": int(signed.size), "negative_estimates": int((signed < 0).sum().sum()),
            "one_way_median_bps_absolute": float(np.median(np.abs(signed.to_numpy()))*5000),
            "sensitivity": "Charge half the absolute EDGE estimate each way, then repeat with negative estimates set to zero. Keep the flat fee only where no trailing history exists in 2021.",
            "limits": "Unadjusted daily bars. Estimates of effective spreads can reflect volatility and distributions. Closing prices treated as marks, with a symmetric cost. No observed historical quotes at the fill, order depth, commissions or broker receipts.",
        },
        "windows": audit, "results": compare(market, orders, signed),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

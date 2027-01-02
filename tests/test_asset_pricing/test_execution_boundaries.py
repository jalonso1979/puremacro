"""High-resolution event boundaries and independent mark-to-cash arithmetic."""
import numpy as np
import pandas as pd
import pytest

from puremacro import asset_pricing as ap


def _clock():
    # Same local hour twice in New York. The first row is an exact second,
    # and the next two ISO timestamps use nanoseconds and microseconds.
    start = pd.Timestamp("2024-11-03T05:59:59Z")
    return start + pd.to_timedelta([0, 1, 1_000_001_000, 2_000_000_000], unit="ns")


@pytest.mark.parametrize("zone", [None, "UTC", "America/New_York"])
def test_mixed_iso_precision_replays_costs_withdrawal_and_settlement(zone):
    dates = _clock().tz_convert(zone)

    def panel(rows):
        return pd.DataFrame(rows, index=dates, columns=["A", "B"])

    r = panel([[0., 0.], [0., .1], [0., -.1], [.05, np.nan]])
    targets = panel([[0., 1.], [np.nan, np.nan], [1., 0.], [np.nan, np.nan]]).dropna()
    buy = panel([[0., 100.], [0., 0.], [400., np.nan], [0., np.nan]])
    sell = panel([[200., 0.], [0., 300.], [0., np.nan], [0., np.nan]])
    settlements = panel([[False, False], [False, False], [False, True], [False, False]])
    args = dict(initial_wealth=100., initial_weights=pd.Series({"A": 1., "B": 0.}),
                cash_flows=pd.Series([-20.], index=dates[1:2]), execution_lag=1,
                settlements=settlements, execution_costs=ap.ExecutionCosts(buy, sell))
    run = ap.backtest_portfolio(r, targets, **args)
    # Sell all A and buy B at the previous close. Pay the withdrawal at
    # the new close, when B's bid differs. Redeem B before buying A again.
    invested = 98 / 1.01
    sold = 20 / .97
    after = invested * 1.1 - sold
    redeemed = after * .9
    np.testing.assert_allclose(run.ledger.wealth, [100., after, redeemed, redeemed / 1.04 * 1.05])
    np.testing.assert_allclose(run.ledger.settlement_cash, [0., 0., redeemed, 0.])
    np.testing.assert_allclose(run.ledger.cost,
                               [0., (2 + .01 * invested + .03 * sold) / 100, 0., .04 / 1.04])
    np.testing.assert_allclose(run.ledger.turnover.iloc[1], (100 + invested + sold) / 100)
    np.testing.assert_allclose(run.trades.iloc[1], [-1., (invested - sold) / 100])
    replay = ap.replay_backtest(run.to_json())
    assert replay.input_sha256 == run.input_sha256
    for table in ("trades", "weights", "ledger", "targets"):
        pd.testing.assert_frame_equal(getattr(replay, table), getattr(run, table), check_exact=True)


def test_quotes_do_not_cross_assets_or_collapse_distinct_instants_at_clock_change():
    t = _clock().tz_convert("America/New_York")
    ns = pd.Timedelta(1, unit="ns")
    orders = pd.DataFrame([("a", "A", t[1], 10), ("b", "B", t[1], -20)],
                          columns=["order_id", "asset", "decision_at", "quantity"])
    fills = pd.DataFrame([("y", "b", t[2], -3, 35., 0.), ("x", "a", t[2], 5, 15., .25)],
                         columns=["fill_id", "order_id", "filled_at", "quantity",
                                  "price", "commission"])
    quotes = pd.DataFrame([
        ("A", t[2], 999., 1000.),  # unavailable to a fill with this same timestamp
        ("A", t[0], 9., 11.),
        ("B", t[0], 29., 31.),
        ("A", t[2] - ns, 13., 15.),
        ("B", t[2] - ns, 35., 37.),
        ("B", t[3] - ns, 31., 33.),
        ("A", t[3] - ns, 17., 19.),
    ], columns=["asset", "quoted_at", "bid", "ask"])
    quotes["quoted_at"] = quotes.quoted_at.dt.tz_convert("UTC")
    report = ap.implementation_shortfall(orders, fills, quotes, max_age=ns, horizon_at=t[3])
    np.testing.assert_allclose(report.orders.shortfall, [5 * 5 + .25 + 5 * 8, -3 * 5 - 17 * 2])
    assert report.totals.decision_notional == 700.
    assert report.totals.shortfall_bps == pytest.approx((65.25 - 49) * 10_000 / 700)
    assert (report.fills.fill_quote_at == t[2] - ns).all()
    with pytest.raises(ValueError, match="stale quote for B at filled_at"):
        ap.implementation_shortfall(orders, fills, quotes.drop(index=4),
                                    max_age=ns, horizon_at=t[3])

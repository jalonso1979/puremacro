"""Reconcile independent cash/share examples and enforce quote timing."""
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from puremacro.asset_pricing import ExecutionReport, implementation_shortfall


def _time(seconds):
    return pd.Timestamp("2024-02-01 15:00:00Z") + pd.Timedelta(seconds=seconds)


def _book():
    orders = pd.DataFrame([
        ("buy", "A", _time(0), 10.),
        ("sell", "B", _time(0), -5.),
        ("miss", "C", _time(1), -2.),
    ], columns=["order_id", "asset", "decision_at", "quantity"])
    # Deliberately not in event order.
    fills = pd.DataFrame([
        ("b2", "buy", _time(5), 3., 99.5, .30),
        ("s1", "sell", _time(3), -5., 77., 1.),
        ("b1", "buy", _time(3), 4., 101.5, .20),
    ], columns=["fill_id", "order_id", "filled_at", "quantity", "price", "commission"])
    quotes = pd.DataFrame([
        ("B", _time(2), 77., 79.),
        ("C", _time(0), 24., 26.),
        ("A", _time(2), 100., 102.),
        ("A", _time(4), 99., 101.),
        ("B", _time(-1), 79., 81.),
        ("A", _time(-1), 99., 101.),
        ("A", _time(9), 102., 104.),
        ("C", _time(9), 27., 29.),
    ], columns=["asset", "quoted_at", "bid", "ask"])
    return orders, fills, quotes


@pytest.mark.pyodide_smoke
def test_cash_flows_and_counterfactual_reconcile_for_mixed_sides():
    report = implementation_shortfall(*_book(), max_age="1s", horizon_at=_time(10))
    assert isinstance(report, ExecutionReport)
    f, o, total = report.fills, report.orders, report.totals
    assert list(f.index) == ["b2", "s1", "b1"]
    assert list(o.index) == ["buy", "sell", "miss"]
    assert list(o.n_fills) == [2, 1, 0]
    np.testing.assert_allclose(o.filled_quantity, [7, -5, 0])
    np.testing.assert_allclose(o.remaining_quantity, [3, 0, -2])
    np.testing.assert_allclose(f.decision_mid, [100, 80, 100])
    np.testing.assert_allclose(f.fill_mid, [100, 78, 101])
    np.testing.assert_allclose(f.touch, [101, 77, 102])
    np.testing.assert_allclose(f.quoted_cost, [3, 5, 4])
    np.testing.assert_allclose(f.price_improvement, [4.5, 0, 2])
    np.testing.assert_allclose(f.spread_cost, [-1.5, 5, 2])
    np.testing.assert_allclose(f.timing_cost, [0, 10, 4])
    np.testing.assert_allclose(f.execution_cost, [-1.2, 16, 6.2])
    np.testing.assert_allclose(o.execution_cost, [5, 16, 0])
    np.testing.assert_allclose(o.opportunity_cost, [9, 0, -6])
    assert pd.isna(o.loc["sell", "horizon_quote_at"])  # no terminal quote needed
    assert f.loc["s1", "fill_quote_at"] == _time(2)
    # Difference between paper and actual profit, including terminal positions.
    # A buys 10 on paper, 7 in reality. B sells all 5. C remains untraded.
    paper_pnl = 10 * (103 - 100) - 5 * (78 - 80) - 2 * (28 - 25)
    actual_pnl = 4 * (103 - 101.5) + 3 * (103 - 99.5) - 5 * (78 - 77) - 1.5
    assert total.shortfall == pytest.approx(paper_pnl - actual_pnl)
    np.testing.assert_allclose(o.shortfall, [14., 16., -6.])
    np.testing.assert_allclose(o.shortfall_bps, [140., 400., -1200.])
    assert total.decision_notional == 1450.
    assert total.shortfall_bps == pytest.approx(10_000 * 24 / 1450)
    for level in [f, o, total]:
        np.testing.assert_allclose(level.spread_cost, level.quoted_cost - level.price_improvement)
        np.testing.assert_allclose(level.execution_cost_bps, level.timing_cost_bps +
                                   level.spread_cost_bps + level.commission_bps)
    for name in ("commission", "price_improvement", "timing_cost", "spread_cost", "execution_cost"):
        assert total[name] == pytest.approx(f[name].sum())
        assert total[name] == pytest.approx(o[name].sum())
        assert total[name + "_bps"] == pytest.approx(
            f[name + "_bps"] @ f.decision_notional / total.decision_notional)
    assert_frame_equal(report.to_frame(), o.reset_index())


def test_missing_horizon_is_unknown_only_for_unfilled_shares_and_the_book():
    orders, fills, quotes = _book()
    result = implementation_shortfall(orders, fills, quotes, max_age="2s")
    for key in ["opportunity_cost", "shortfall", "shortfall_bps"]:
        assert result.orders[key].isna().tolist() == [True, False, True]
        assert pd.isna(result.totals[key])
    assert result.totals.execution_cost == pytest.approx(21.)
    assert result.orders.loc["sell", "shortfall"] == 16.
    # A book without any fills has no paid commissions, but can still lose money.
    empty = pd.DataFrame(columns=fills.columns)
    horizons = pd.Series({"miss": _time(10), "sell": _time(3), "buy": _time(10)})
    untraded = implementation_shortfall(orders, empty, quotes, max_age="1s", horizon_at=horizons)
    assert untraded.fills.empty
    assert untraded.totals.execution_cost == 0
    assert untraded.totals.shortfall == 10 * 3 + (-5) * (-2) + (-2) * 3


def test_exact_matching_requires_opt_in_no_lookahead_to_other_assets_or_times():
    orders, fills, quotes = _book()
    base = implementation_shortfall(orders, fills, quotes, max_age="1s", horizon_at=_time(10))
    for t, mid in [(0, 101.), (3, 102.), (10, 105.), (11, 999.)]:
        quotes.loc[len(quotes)] = ["A", _time(t), mid, mid]
    strict = implementation_shortfall(orders, fills, quotes, max_age="1s", horizon_at=_time(10))
    assert_frame_equal(base.fills, strict.fills)
    assert_frame_equal(base.orders, strict.orders)
    inclusive = implementation_shortfall(orders, fills, quotes, max_age="1s",
                                         horizon_at=_time(10), allow_exact_matches=True)
    assert inclusive.orders.loc["buy", "decision_mid"] == 101.
    assert inclusive.fills.loc["b1", "fill_mid"] == 102.
    assert inclusive.fills.loc["s1", "fill_mid"] == 78.
    assert inclusive.orders.loc["buy", "horizon_mid"] == 105.
    assert inclusive.orders.loc["buy", "opportunity_cost"] == 12.


def test_tied_fills_fractional_shares_multiple_zones_and_snapshot_ownership():
    orders, fills, quotes = _book()
    orders = orders.iloc[:1].copy()
    orders["quantity"] = .3
    orders["decision_at"] = ["2024-02-01T10:00:00-05:00"]
    fills = fills.loc[[2, 0]].copy()
    fills["quantity"] = [.1, .2]
    fills["filled_at"] = ["2024-02-01T16:00:03+01:00", "2024-02-01T15:00:03Z"]
    fills["asset"] = "A"
    frames = [orders, fills, quotes]
    originals = [t.copy() for t in frames]
    result = implementation_shortfall(*frames, max_age=pd.Timedelta(seconds=1))
    assert result.orders.remaining_quantity.iloc[0] == 0
    assert result.totals.shortfall == pytest.approx(.1 * 1.5 - .2 * .5 + .5)
    assert result.orders.decision_at.iloc[0] == _time(0)
    for frame, before in zip(frames, originals):
        assert_frame_equal(frame, before)
    fills["quantity"] = 0.
    orders["asset"] = "changed"
    quotes["bid"] = 0.
    display = result.to_dataframe()
    display["shortfall"] = -100.
    assert result.orders.asset.iloc[0] == "A"
    assert result.orders.shortfall.iloc[0] == pytest.approx(.55)
    assert result.fills.quantity.sum() == pytest.approx(.3)


@pytest.mark.parametrize(("table", "row", "field", "value", "match"), [
    (0, 0, "order_id", "sell", "duplicate order_id"),
    (0, 0, "asset", " ", "nonempty"),
    (0, 0, "quantity", 0., "zero"),
    (0, 0, "quantity", np.nan, "finite"),
    (1, 0, "fill_id", "b1", "duplicate fill_id"),
    (1, 0, "order_id", "unknown", "unknown order_id"),
    (1, 0, "quantity", -3., "wrong side"),
    (1, 0, "quantity", 7., "exceed"),
    (1, 1, "quantity", -5.00001, "exceed"),
    (1, 1, "filled_at", _time(-10), "precedes"),
    (1, 2, "price", 0., "positive fill price"),
    (1, 2, "commission", -1., "commission"),
    (1, 1, "price", np.inf, "finite"),
    (2, 0, "bid", 80., "bid <= ask"),
    (2, 1, "ask", np.nan, "finite"),
    (2, 2, "bid", 0., "bid <= ask"),
    (2, 3, "quoted_at", _time(2), "duplicate quote"),
    (2, 5, "quoted_at", _time(0), "stale quote.*decision_at"),
    (2, 2, "quoted_at", _time(4.5), "stale quote.*filled_at"),
    (2, 6, "quoted_at", _time(10.01), "stale quote.*horizon_at"),
])
def test_invalid_records_fail_closed(table, row, field, value, match):
    frames = _book()
    frames[table].loc[row, field] = value
    with pytest.raises(ValueError, match=match):
        implementation_shortfall(*frames, max_age="1s", horizon_at=_time(10))


def test_strict_contract_for_costs_dates_and_durations():
    orders, fills, quotes = _book()
    for age in (0, -1, "0s", pd.NaT, "-1s", None):
        with pytest.raises(ValueError, match="max_age"):
            implementation_shortfall(orders, fills, quotes, max_age=age)
    with pytest.raises(ValueError, match="boolean"):
        implementation_shortfall(orders, fills, quotes, max_age="1s", allow_exact_matches="False")
    for horizon in (_time(-1), _time(4), pd.Series({"sell": _time(10)})):
        with pytest.raises(ValueError, match="horizon_at"):
            implementation_shortfall(orders, fills, quotes, max_age="1s", horizon_at=horizon)
    with pytest.raises(ValueError, match="asset"):
        implementation_shortfall(orders, fills.assign(asset="A"), quotes, max_age="1s")
    with pytest.raises(ValueError, match="commission"):
        implementation_shortfall(orders, fills.drop(columns="commission"), quotes, max_age="1s")
    with pytest.raises(ValueError, match="numeric"):
        implementation_shortfall(orders, fills.assign(price=True), quotes, max_age="1s")
    with pytest.raises(ValueError, match="timezone-aware"):
        implementation_shortfall(orders, fills, quotes, max_age="1s", horizon_at="2024-02-01")
    for i, field in enumerate(["decision_at", "filled_at", "quoted_at"]):
        data = _book()
        data[i][field] = data[i][field].dt.tz_localize(None)
        with pytest.raises(ValueError, match="timezone-aware"):
            implementation_shortfall(*data, max_age="1s")

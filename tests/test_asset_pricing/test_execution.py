"""Independent purchase, liquidation, cash-flow and dual checks."""
import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from puremacro import asset_pricing as ap


def _data(rows):
    return pd.DataFrame(rows, columns=["A", "B"], dtype=float,
                        index=pd.date_range("2020-03-06", periods=len(rows), tz="US/Eastern"))


@pytest.mark.pyodide_smoke
def test_delayed_fill_buys_at_ask_sells_at_bid_then_replays():
    r = _data([[0, 0], [0, 0], [.1, .01], [0, -.01]])
    mid = _data([[100, 100], [100, 100], [110, 101], [110, 99.99]])
    bid = _data([[95, 99], [98, 97], [108, 100], [109, 97]])
    ask = _data([[107, 102], [101, 104], [112, 103], [111, 102]])
    costs = ap.ExecutionCosts.from_quotes(bid, ask, mark=mid)
    # Orders after closes 0 and 1 fill at closes 1 and 2 respectively.
    run = ap.backtest_portfolio(r, _data([[1, 0], [0, 1]]), initial_wealth=101.,
                                execution_costs=costs)
    assert_allclose(run.ledger.wealth, [101., 101., 110., 108./103 * 99.99])
    assert_allclose(run.ledger.cost, [0., 0., 1/101, (2+108./103*2)/110])
    assert_allclose(run.ledger.execution_cost, run.ledger.cost)
    assert run.ledger.accounting_residual.max() < 1e-12
    text = run.to_json()
    assert json.loads(text)["schema"] == "puremacro.backtest.v4"
    costs.buy_bps.iloc[:, :] = 0.
    again = ap.replay_backtest(text)
    for key in ("ledger", "weights", "trades"):
        assert_frame_equal(getattr(again, key), getattr(run, key), check_exact=True)
    assert again.to_json() == text


def test_withdrawal_sells_at_close_after_drift_and_before_new_order():
    r = _data([[0, 0], [.1, -.1]])
    costs = ap.ExecutionCosts(_data([[10, 10], [0, 0]]), _data([[0, 0], [100, 300]]))
    flow = pd.Series([-10.], index=r.index[1:])
    run = ap.backtest_portfolio(r, _data([[.5, .5]]), initial_wealth=100.2,
                                cost_bps=10, cash_flows=flow, execution_lag=1,
                                execution_costs=costs)
    sale = 10 / (1 - .55*.011 - .45*.031)
    last = run.ledger.iloc[-1]
    assert_allclose(last.wealth, 100-sale)
    assert_allclose(last.cost, (.2 + sale - 10)/100.2)
    assert_allclose(last.execution_cost, (.1 + sale * .019)/100.2)
    assert_allclose(last.turnover, (100+sale)/100.2)
    assert_allclose(run.trades.iloc[-1], (np.array([50., 50.])-sale*np.array([.55,.45]))/100.2)
    assert last.accounting_residual < 1e-12
    assert_frame_equal(run.ledger, ap.replay_backtest(run.to_json()).ledger)


def test_policy_cannot_see_or_change_fill_rates():
    r = _data([[0, 0]]*3)
    # Exercise mutable NumPy labels even when the default strings use Arrow.
    r.columns = pd.Index(["A", "B"], dtype=object)
    costs = ap.ExecutionCosts(_data([[5, 5], [40, 15], [0, 0]]), r)
    def policy(history, state):
        assert state.buy_bps.name == state.sell_bps.name == state.date
        assert state.buy_bps.A == [5, 40, 0][len(history)-1]
        state.buy_bps.iloc[:] = 0.
        state.sell_bps.iloc[:] = 100.
        for series in (state.buy_bps, state.sell_bps):
            names = series.index.values
            if names.flags.writeable:
                names[0] = "modified"
        assert list(history) == ["A", "B"]
        return pd.Series([1., 0.], index=r.columns) if len(history) == 1 else None

    run = ap.backtest_policy(r, policy, min_history=1, execution_costs=costs)
    assert_allclose(run.ledger.wealth, [1, 1, 1/1.004])
    assert_frame_equal(costs.sell_bps, r)
    assert_frame_equal(run.ledger, ap.replay_backtest(run.to_json()).ledger)


def test_missing_side_on_trade_fails_redemption_needs_no_quote():
    r = _data([[.01, 0], [np.nan, 0]])
    rates = _data([[np.nan, 100], [np.nan, np.nan]])
    costs = ap.ExecutionCosts(rates, rates)
    prior = pd.Series([1., 0.], index=r.columns)
    options = dict(execution_costs=costs, initial_weights=prior, execution_lag=1)
    with pytest.raises(ValueError, match="missing execution costs.*A.*2020-03-06"):
        ap.backtest_portfolio(r, _data([[0, 1]]), **options)
    run = ap.backtest_portfolio(r, _data([[0, 1]]), settlements=r.eq(.01), **options)
    assert_allclose(run.ledger.wealth, [1.01, 1.])
    assert_frame_equal(run.ledger, ap.replay_backtest(run.to_json()).ledger)
    with pytest.raises(ValueError, match="missing execution costs"):
        ap.backtest_portfolio(r, _data([[0, 1]]), settlements=r.eq(.01),
                              cash_flows=pd.Series([-.1], index=r.index[-1:]), **options)


def test_alignment_crossed_and_nonfinite_quotes_fail_closed():
    x = _data([[100, 100]]*3)
    costs = ap.ExecutionCosts.from_quotes(x-1, x+1)
    assert_allclose(costs.buy_bps, 100.)
    assert_allclose(costs.sell_bps, 100.)
    for bid, ask in [(x+1,x), (x*0,x), (x,x*3)]:
        with pytest.raises(ValueError):
            ap.ExecutionCosts.from_quotes(bid, ask, mark=x)
    for frame in (x.iloc[:, ::-1], x.iloc[1:], x * np.inf, x * np.nan, x.astype(bool),
                  x.astype(complex), -x, x * 100):
        with pytest.raises(ValueError):
            ap.ExecutionCosts(x, frame)
    with pytest.raises(ValueError, match="exact return"):
        ap.backtest_portfolio(x.iloc[1:]*0, x.iloc[1:]*0, execution_costs=costs)
    with pytest.raises(ValueError, match="combined"):
        ap.backtest_portfolio(x*0, x*0, execution_costs=costs, cost_bps=9900)
    costs.buy_bps.iloc[0, 0] = -1
    with pytest.raises(ValueError, match="buy_bps"):
        ap.backtest_portfolio(x*0, x*0, execution_costs=costs)


def test_side_aware_optimizer_prices_net_floor_and_reproduces_execution():
    # Sell A to fund B at 2% on sales and 1% on buys including common commission.
    r = _data([[.01, -.05], [.01, .21]])
    opts = dict(previous_weights=[1., 0.], cost_bps=10, buy_bps=pd.Series({"B":90., "A":0.}),
                sell_bps=[190., 0.], target_return=.026, max_cash=0., alpha=.5)
    out = ap.rebalance_expected_shortfall(r, **opts)
    sale = .016 / (1.08*.98/1.01 - 1.01)
    purchase = sale * .98/1.01
    assert_allclose(out.trades, [-sale, purchase], atol=1e-10)
    assert_allclose(out.expected_return, .026)
    assert_allclose(out.fee, .02*sale + .01*purchase)
    assert_allclose(out.expected_shortfall, 1 - (1-sale)*1.01 - purchase*.95)
    assert out.optimality_gap < 1e-10
    actual = _data([[0, 0], [.01, -.05]])
    run = ap.backtest_portfolio(
        actual, pd.DataFrame([out.as_series()], index=r.index[:1]), cost_bps=10, execution_lag=1,
        initial_weights=pd.Series(opts["previous_weights"], index=r.columns),
        execution_costs=ap.ExecutionCosts(_data([[0, 90]]*2), _data([[190, 0]]*2)))
    assert_allclose(run.ledger.net_return.iat[1], -out.expected_shortfall)
    assert_allclose(run.trades.iloc[1], out.trades)
    with pytest.raises(ValueError, match="infeasible"):
        ap.rebalance_expected_shortfall(r, **{**opts, "target_return": .06})


def test_shadow_with_side_costs_and_no_trade_region():
    r = _data([[-.01, .03], [.01, .05]])
    opts = dict(previous_weights=[1., 0.], cost_bps=10, buy_bps=[0., 90.], sell_bps=[190., 0.])
    a = ap.rebalance_expected_shortfall(r, max_turnover=.6, **opts)
    b = ap.rebalance_expected_shortfall(r, max_turnover=.60001, **opts)
    assert_allclose(a.turnover_shadow_price, (a.expected_shortfall-b.expected_shortfall)/1e-5)
    assert a.turnover_shadow_price > 0
    assert not ap.rebalance_expected_shortfall(r, **{**opts, "sell_bps": 320}).trade_required
    for bad in ([5., -1.], 9990., [np.nan, 0.], pd.Series({"wrong":1.}),
                [True, False], np.array([1+2j, 4.])):
        with pytest.raises(ValueError, match="buy_bps"):
            ap.rebalance_expected_shortfall(r, **{**opts, "buy_bps":bad})

"""Share accounting with splits, dividends, delayed listings and cash exits."""
import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro import asset_pricing as ap


def data():
    prices = pd.DataFrame(
        {"A": [100, 50, 52, np.nan, np.nan], "B": [np.nan, 10, 10, 12, 12]},
        index=pd.date_range("2020-01-01", periods=5), dtype=float)
    actions = {k: prices * np.nan for k in ("splits", "distributions", "settlement_cash")}
    actions["splits"].iloc[1, 0] = 2
    actions["distributions"].iloc[1, 0] = 1
    actions["distributions"].iloc[3, 0] = 2
    actions["settlement_cash"].iloc[3, 0] = 44
    return prices, actions


@pytest.mark.pyodide_smoke
def test_settlement_cash_available_for_withdrawal_then_interest_and_replay():
    prices, events = data()
    panel = ap.total_return_panel(prices, **events)
    assert_allclose(panel.returns.A, [.01, .04, 46/52 - 1, np.nan])
    assert_allclose(panel.returns.B, [np.nan, 0, .2, 0])
    assert_allclose(panel.eligibility.A, [1, 1, 1, 0])
    assert_allclose(panel.eligibility.B, [0, 1, 1, 1])
    snapshots = []

    def observe(history, state):
        snapshots.append((state.weights.copy(), state.settled.copy(), state.cash))
        state.settled[:] = True

    run = ap.backtest_policy(
        panel.returns, observe, min_history=1, initial_wealth=100, cost_bps=75,
        cash_returns=.01, initial_weights=pd.Series({"A": 1., "B": 0.}),
        eligibility=panel.eligibility, settlements=panel.settlements,
        cash_flows=pd.Series([-40.], index=prices.index[3:4]))
    # A dividend buys 0.02 additional shares at 50. All 2.02 shares
    # redeem at 44 plus the final 2 distribution, without an extra sale.
    payout = 2.02 * 46
    assert_allclose(run.ledger.wealth, [101, 2.02*52, payout-40, 1.01*(payout-40)])
    assert_allclose(run.ledger.net_return, [.01, .04, 46/52-1, .01])
    assert_allclose(run.ledger.settlement_cash, [0, 0, payout, 0])
    assert_allclose(run.ledger[["turnover", "cost", "accounting_residual"]], 0, atol=1e-12)
    assert_allclose([s[1].A for s in snapshots], [0, 0, 1, 1])
    assert not any(s[1].B for s in snapshots)
    assert_allclose(snapshots[2][0], 0)
    assert snapshots[2][2] == pytest.approx(payout-40)
    saved = run.to_json()
    assert json.loads(saved)["schema"] == "puremacro.backtest.v3"
    replay = ap.replay_backtest(saved)
    pd.testing.assert_frame_equal(run.ledger, replay.ledger, check_exact=True)
    assert replay.to_json() == saved


def test_explicit_zero_is_total_loss_and_pending_reentry_is_rejected():
    prices, events = data()
    events["distributions"].iloc[3, 0] = 0.
    events["settlement_cash"].iloc[3, 0] = 0.
    panel = ap.total_return_panel(prices, **events)
    opts = dict(initial_weights=pd.Series({"A": .5, "B": 0}),
                settlements=panel.settlements, check_scale=False)
    targets = panel.returns * np.nan
    result = ap.backtest_portfolio(panel.returns, targets, **opts)
    assert_allclose(result.ledger.wealth.iloc[-2:], .5)
    targets.iloc[1] = [.8, .2]
    with pytest.raises(ValueError, match="exposure after settlement"):
        ap.backtest_portfolio(panel.returns, targets, **opts)
    targets.iloc[1] = [0., 1.]
    result = ap.backtest_portfolio(panel.returns, targets, **opts)
    assert_allclose(result.weights.iloc[-1], [0., 1.])


def test_reverse_split_and_two_simultaneous_cash_redemptions():
    prices, events = data()
    prices.iloc[1, 0] = 200
    events["splits"].iloc[1, 0] = .5
    prices.iloc[3:, 1] = np.nan
    events["settlement_cash"].iloc[3, 1] = 11
    panel = ap.total_return_panel(prices, **events)
    assert panel.returns.A.iloc[0] == pytest.approx(.01)
    targets = panel.returns * np.nan
    targets.iloc[0] = [.6, .4]
    run = ap.backtest_portfolio(panel.returns, targets, settlements=panel.settlements,
                                eligibility=panel.eligibility, check_scale=False)
    assert_allclose(run.ledger.settlement_cash.iloc[2], .6 * 46/52 + .4 * 1.1)
    assert_allclose(run.weights.iloc[3], 0.)


@pytest.mark.parametrize("issue", ["duplicate", "late", "missing", "unaligned", "float"])
def test_invalid_settlement_flags(issue):
    prices, events = data()
    panel = ap.total_return_panel(prices, **events)
    flags = panel.settlements.copy()
    if issue == "duplicate":
        flags.iloc[0, 0] = True
    if issue == "late":
        flags.iloc[0, 1] = True
    if issue == "missing":
        panel.returns.iloc[2, 0] = np.nan
    if issue == "unaligned":
        flags = flags.iloc[::-1]
    if issue == "float":
        flags = flags.astype(float)
    with pytest.raises(ValueError, match="settlement"):
        ap.backtest_portfolio(panel.returns, panel.returns * np.nan, settlements=flags)


@pytest.mark.parametrize("issue", [
    "gap", "no_terminal", "resumes", "quote_and_cash", "negative", "zero_ratio",
    "prelisting", "wrong_order", "infinite", "bool", "zero_price", "empty_asset",
])
def test_invalid_price_and_action_sequences(issue):
    prices, events = data()
    if issue == "gap":
        prices.iloc[1, 0] = np.nan
    if issue == "no_terminal":
        events.pop("settlement_cash")
    if issue == "resumes":
        prices.iloc[-1, 0] = 100
    if issue == "quote_and_cash":
        prices.iloc[3, 0] = 44
    if issue == "negative":
        events["settlement_cash"].iloc[3, 0] = -1
    if issue == "zero_ratio":
        events["splits"].iloc[1, 0] = 0
    if issue == "prelisting":
        events["distributions"].iloc[1, 1] = 1
    if issue == "wrong_order":
        events["distributions"] = prices.iloc[:, ::-1]
    if issue == "infinite":
        prices.iloc[0, 0] = np.inf
    if issue == "bool":
        events["splits"] = prices.notna()
    if issue == "zero_price":
        prices.iloc[0, 0] = 0
    if issue == "empty_asset":
        prices["unknown"] = np.nan
    with pytest.raises(ValueError):
        ap.total_return_panel(prices, **events)

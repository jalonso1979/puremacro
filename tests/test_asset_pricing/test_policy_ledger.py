"""Portfolio decisions, actual execution and end-of-period cash flows."""
import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro import asset_pricing as ap


def panel(rows):
    return pd.DataFrame(rows, index=pd.date_range("2023-01-01", periods=len(rows), freq="MS"),
                        columns=["A", "B"], dtype=float)


@pytest.mark.pyodide_smoke
def test_two_asset_ledger_with_pending_order_and_withdrawal():
    r = panel([[.1, 0], [0, .1], [0, .1], [0, 0]])
    seen = []

    def policy(history, state):
        seen.append(state)
        assert history.index[-1] == state.date
        if len(seen) == 1:
            return pd.Series([.6, .4], index=history.columns)
        return None

    cash_flows = pd.Series([-10., -19.8, 3.], index=r.index[1:])
    run = ap.backtest_policy(
        r, policy, min_history=1, cost_bps=100, initial_wealth=100,
        initial_weights=pd.Series({"B": .4, "A": .4}), cash_flows=cash_flows)
    # At the first two closes only the initial shares earn returns.
    assert_allclose(seen[0].weights, [44/104, 40/104])
    assert_allclose(seen[1].weights, [44/98, 44/98])
    assert_allclose([s.cash for s in seen], [20, 10, 0, 3])
    assert seen[1].cash_flow == -10 and seen[1].execution_lag == 2
    assert list(seen[1].pending.index) == [r.index[0]]
    assert_allclose(seen[1].pending.iloc[0], [.6, .4])
    assert all(seen[t].pending.empty for t in [0, 2, 3])

    # The A purchase and B sale gross .2 times post-cost wealth. The
    # withdrawal needs a further $20 sale to net $19.80 at the close.
    invested = 98 / 1.002
    remaining = invested * 1.04 - 20
    proportions = np.array([.6, .44]) / 1.04
    assert_allclose(run.weights.iloc[2], [.6, .4])
    assert_allclose(run.weights.iloc[3], proportions)
    assert_allclose(seen[2].weights, proportions)
    assert_allclose(run.trades.iloc[2] * 98, invested*np.array([.6, .4]) - 44 - 20*proportions)
    assert_allclose(run.ledger.wealth, [104, 98, remaining, remaining + 3])
    assert_allclose(run.ledger.withdrawal_turnover, [0, 0, 20/98, 0])
    assert_allclose(run.ledger.turnover, [0, 0, (.2*invested + 20)/98, 0])
    assert_allclose(run.ledger.cost, .01 * run.ledger.turnover)
    assert_allclose(run.ledger.net_return, [.04, 4/104, (remaining + 19.8)/98 - 1, 0], atol=1e-15)
    before = run.ledger.wealth.shift(1, fill_value=100.)
    assert_allclose(before * (1 + run.ledger.net_return) + run.ledger.cash_flow, run.ledger.wealth)
    assert run.ledger.accounting_residual.max() < 1e-12

    # Reload only observations, decisions and cash movements.
    record = run.to_json()
    assert json.loads(record)["schema"] == "puremacro.backtest.v2"
    replay = ap.replay_backtest(record)
    assert replay.to_json() == record and len(seen) == 4
    for key in ("ledger", "weights", "trades", "targets"):
        pd.testing.assert_frame_equal(getattr(run, key), getattr(replay, key), check_exact=True)
    edited = json.loads(record)
    edited["recipe"]["cash_flows"][0] = 5.
    with pytest.raises(ValueError, match="checksum"):
        ap.replay_backtest(json.dumps(edited))


@pytest.mark.parametrize("lag", [1, 2, 4])
def test_future_blind_policy_matches_static_orders_and_protects_snapshots(lag):
    r = panel(np.random.default_rng(41).normal(0, .02, (20, 2)))
    dates, pending = [], []

    def fixed(history):
        return pd.Series([.7, .2], index=history.columns)

    def policy(h, state):
        assert state.cost_bps == 25.
        assert len(h) == min(5, len(dates) + 3)
        dates.append(state.date)
        pending.append(list(state.pending.index))
        # The policy is free to mutate what it sees.
        h.iloc[:, :] = np.nan
        state.weights.iloc[:] = 0.
        state.pending.iloc[:, :] = 0.
        return fixed(h)

    options = dict(execution_lag=lag, cost_bps=25., cash_returns=.0002)
    expected = ap.backtest_portfolio(
        r, ap.walk_forward_weights(r, fixed, min_history=3, window=5), **options)
    result = ap.backtest_policy(r, policy, min_history=3, window=5, **options)
    assert dates == list(r.index[2:])
    for i, outstanding in enumerate(pending):
        assert outstanding == dates[max(0, i + 1 - lag):i]
    assert json.loads(result.to_json())["schema"] == "puremacro.backtest.v1"
    assert result.input_sha256 == expected.input_sha256
    pd.testing.assert_frame_equal(result.ledger, expected.ledger, check_exact=True)
    assert not r.isna().any().any()
    assert_allclose(result.targets.iloc[-1], [.7, .2])


@pytest.mark.parametrize("with_flows", [False, True])
def test_wide_fully_invested_targets_replay_exactly(with_flows):
    # Summing 25 copies of .04 can round to opposite sides of the unit
    # budget for a strided panel row and a contiguous policy vector.
    dates = pd.date_range("2018-01-01", periods=36, freq="MS")
    returns = pd.DataFrame(np.random.default_rng(52).normal(0, .03, (36, 25)),
                           index=dates, columns=[f"asset_{i}" for i in range(25)])
    options = dict(cost_bps=10., cash_returns=.001, execution_lag=2)
    if with_flows:
        options.update(initial_weights=ap.equal_weight(returns.columns),
                       cash_flows=pd.Series([.05, -.09], index=dates[[12, 22]]))
    seen = []

    def target(history):
        # On some dates the normalized weights can still sum one ulp above one.
        w = .04000000000000011 if history.index[-1].month == 6 else .04
        return pd.Series(w, index=history.columns)

    def policy(history, state):
        seen.append(state.cash_weight)
        return target(history)

    schedule = dict(min_history=3, rebalance_every=3)
    scheduled = ap.walk_forward_weights(returns, target, **schedule)
    static = ap.backtest_portfolio(returns, scheduled, **options)
    dynamic = ap.backtest_policy(returns, policy, **schedule, **options)
    replayed = ap.replay_backtest(dynamic.to_json())
    assert static.input_sha256 == dynamic.input_sha256 == replayed.input_sha256
    for field in ("ledger", "weights", "trades", "targets"):
        for other in (static, replayed):
            pd.testing.assert_frame_equal(getattr(dynamic, field), getattr(other, field),
                                          check_exact=True)
    assert min(seen) >= 0. and (dynamic.ledger.cash_weight >= 0.).all()
    if with_flows:
        assert dynamic.ledger.withdrawal_turnover.iloc[22] > 0


def test_no_order_means_drift_and_never_cancels_prior_decisions():
    r = panel([[0, 0], [.1, 0], [0, .1], [.1, 0], [0, 0]])
    prior = pd.Series({"B": .3, "A": .7})
    run = ap.backtest_policy(
        r, lambda h, s: pd.Series([.2, .8], index=r.columns) if len(h) == 1 else None,
        min_history=1, execution_lag=3, initial_weights=prior)
    assert_allclose(run.weights.iloc[0], [.7, .3])
    assert_allclose(run.weights.iloc[2], [.77/1.07, .3/1.07])
    assert_allclose(run.weights.iloc[3], [.2, .8])
    assert_allclose(run.weights.iloc[4], [.22/1.02, .8/1.02])
    assert list(run.ledger.index[run.ledger.turnover > 0]) == [r.index[3]]


def test_future_returns_and_external_flows_do_not_affect_earlier_decisions():
    r = panel([[0., .01], [.02, -.01], [-.03, .04], [.01, .01], [.02, .01], [.01, -.03]])

    def choose(h, s):
        if not s.pending.empty:
            return None
        return .5 * s.weights + .5 * (h.mean() == h.mean().max()).astype(float)

    original = ap.backtest_policy(r, choose, min_history=1, cash_flows=pd.Series([1.], r.index[-1:]))
    r.iloc[4:] *= -2
    changed = ap.backtest_policy(r, choose, min_history=1, cash_flows=pd.Series([.25], r.index[-1:]))
    pd.testing.assert_frame_equal(original.targets.iloc[:4], changed.targets.iloc[:4])
    pd.testing.assert_frame_equal(original.ledger.iloc[:4], changed.ledger.iloc[:4])
    assert not original.targets.equals(changed.targets)


@pytest.mark.pyodide_smoke
def test_cost_sensitive_decisions_can_skip_execution_and_use_drifted_positions():
    r = panel([[.005, 0], [.005, 0], [.005, 0], [.005, 0]])
    prior = pd.Series({"A": 0., "B": 1.})

    def policy(h, state):
        proposal = ap.rebalance_expected_shortfall(
            h, previous_weights=state.weights, cost_bps=state.cost_bps, max_cash=0.)
        return proposal.as_series() if proposal.trade_required else None

    expensive = ap.backtest_policy(
        r, policy, min_history=1, initial_weights=prior, execution_lag=1, cost_bps=100)
    cheap = ap.backtest_policy(
        r, policy, min_history=1, initial_weights=prior, execution_lag=1, cost_bps=1)
    assert expensive.targets.isna().all().all()
    assert_allclose(expensive.ledger.wealth, 1.)
    assert_allclose(cheap.ledger.wealth.iloc[-1], (1-.0001)/(1+.0001)*1.005**3)
    assert cheap.targets.dropna().shape == (1, 2)


@pytest.mark.parametrize("value", [
    pytest.param(pd.Series([1., 0.], index=["B", "A"]), id="misordered"),
    pytest.param(pd.Series([1., 0.], index=["A", "C"]), id="extra"),
    pytest.param(pd.Series([.5, np.nan], index=["A", "B"]), id="missing"),
    pytest.param(pd.Series([1., .1], index=["A", "B"]), id="leveraged"),
    pytest.param(pd.Series([-.1, .1], index=["A", "B"]), id="short"),
    pytest.param(np.array([.5, .5]), id="no-labels"),
])
def test_invalid_decisions_fail_even_on_final_date(value):
    with pytest.raises(ValueError, match="policy"):
        ap.backtest_policy(panel([[0, 0]]), lambda h, s: value, min_history=1)


def test_flows_initial_positions_and_eligibility_are_validated():
    r = panel([[0, 0], [.1, .1]])
    for invalid in [pd.Series([1., 2.], index=[r.index[1]]*2),
                    pd.Series([1.], index=[pd.Timestamp("2010")]), pd.Series([np.nan], r.index[:1])]:
        with pytest.raises(ValueError, match="cash_flows"):
            ap.backtest_policy(r, lambda h, s: None, cash_flows=invalid)
    for invalid in [pd.Series({"A": 1.}), pd.Series({"A": .5, "B": .6}),
                    pd.Series({"A": np.nan, "B": .5})]:
        with pytest.raises(ValueError, match="initial_weights"):
            ap.backtest_policy(r, lambda h, s: None, initial_weights=invalid)
    prior = pd.Series({"A": 1., "B": 0.})
    with pytest.raises(ValueError, match="ineligible"):
        ap.backtest_policy(r, lambda h, s: None, initial_weights=prior, eligibility=r < 0)
    with pytest.raises(ValueError, match="exhaust"):
        ap.backtest_policy(r, lambda h, s: None, cash_flows=pd.Series([-.995], r.index[:1]),
                           initial_weights=prior, cost_bps=100)
    with pytest.raises(ValueError, match="window"):
        ap.backtest_policy(r, lambda h, s: None, min_history=5, window=3)

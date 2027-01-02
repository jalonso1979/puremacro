"""Self-financing benchmark trades, holding regions and LP certificates."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro.asset_pricing import backtest_portfolio, optimize_expected_shortfall
from puremacro.asset_pricing.rebalance import rebalance_expected_shortfall as rebalance


def _scenarios(rows):
    return pd.DataFrame(rows, index=pd.date_range("2000", periods=len(rows)),
                        columns=list("abc")[:len(rows[0])])


def test_sell_and_buy_pay_fees_on_both_legs_and_reconcile_to_ledger():
    r = _scenarios([[-.02, .08], [-.04, .12]])
    prior = pd.Series({"b": .05, "a": .65})
    out = rebalance(r, previous_weights=prior, cost_bps=100, cash_return=.005,
                    max_weight=pd.Series({"b": .6, "a": 1.}))
    # Sell all a, buy b up to its post-fee cap. q + .01*(.65 + .6*q - .05) = 1.
    q = (1 - .006) / (1 + .006)
    assert out.trade_required
    assert list(out.as_series().index) == ["a", "b"]
    assert_allclose(out.weights, [0., .6], atol=1e-13)
    assert_allclose(out.cash_weight, .4)
    assert_allclose(out.trades, [-.65, .6*q - .05])
    assert_allclose(out.fee, 1 - q)
    assert_allclose(out.expected_shortfall, 1 - q*(1 + .6*.08 + .4*.005))
    assert_allclose(out.expected_return, q*(1 + .6*.10 + .4*.005) - 1)
    assert out.optimality_gap < 1e-10 and out.constraint_violation < 1e-10
    assert out.summary() and out.to_markdown()
    with pytest.raises(ValueError):
        out.trades[0] = 0

    # Enter prior at the first close and earn zero before the tested rebalance.
    realized = _scenarios([[0., 0.], [0., 0.], [-.02, .08]])
    targets = pd.DataFrame([prior, out.as_series()], index=realized.index[:2],
                           columns=realized.columns)
    run = backtest_portfolio(realized, targets, cost_bps=100, execution_lag=1,
                             cash_returns=pd.Series([0., 0., .005], index=realized.index))
    assert_allclose(run.trades.iloc[-1], out.trades)
    assert_allclose(run.ledger.iloc[-1][["cost", "turnover", "cash_weight", "net_return"]],
                    [out.fee, out.turnover, out.cash_weight, -out.expected_shortfall])


@pytest.mark.parametrize("extra", [0., .015, 1.02 * 1.01 / .99 - 1.02])
def test_hold_when_switch_gain_is_below_or_exactly_at_round_trip_cost(extra):
    r = _scenarios([[.02, .02 + extra], [.02, .02 + extra]])
    out = rebalance(r, previous_weights=[1., 0.], cost_bps=100)
    assert not out.trade_required
    assert out.fee == out.turnover == 0
    assert_allclose(out.weights, [1., 0.])
    assert_allclose(out.expected_return, .02)


def test_nominal_net_floor_requires_purchase_and_robustness_prices_actual_dollars():
    r = _scenarios([[-.03], [.11]])
    options = dict(previous_weights=[0.], cost_bps=100, cash_return=.002,
                   wasserstein_radius=.001, alpha=.25)
    assert not rebalance(r, **options).trade_required
    out = rebalance(r, target_return=.016, **options)
    # Buying x consumes 1.01*x of cash. Mean net return is .04*x + rf*b - .01*x.
    x = (.016 - .002) / (.04 - .01 - .002*1.01)
    b = 1 - 1.01*x
    assert_allclose(out.trades, [x])
    assert_allclose(out.weights, [x / (1 - .01*x)])
    assert_allclose(out.expected_return, .016)
    assert_allclose(out.expected_shortfall, .04*x - .002*b)
    assert_allclose(out.robust_expected_shortfall, out.expected_shortfall + .004*x)
    with pytest.raises(ValueError, match="infeasible"):
        rebalance(r, target_return=.035, **options)


def test_turnover_budget_limits_actual_notionals():
    r = _scenarios([[.01, .10], [.02, .11]])
    options = dict(previous_weights=[.8, .2], cost_bps=100)
    out = rebalance(r, max_turnover=.4, **options)
    # Purchases plus sales equal .4. Sales exceed purchases by the .004 fee.
    assert_allclose(out.trades, [-.202, .198])
    assert_allclose(out.weights, np.array([.598, .398]) / .996)
    assert_allclose(out.turnover, .4)
    assert_allclose(out.fee, .004)
    locked = rebalance(r, max_turnover=0., **options)
    assert not locked.trade_required
    with pytest.raises(ValueError, match="infeasible"):
        rebalance(r, max_turnover=.01, max_weight=.6, **options)


def test_nonuniform_probabilities_and_fixed_cash_share():
    r = _scenarios([[-.08], [-.02], [.07]])
    p = pd.Series([.1, .3, .6], index=r.index)
    out = rebalance(r, previous_weights=[.3], cost_bps=50, alpha=.25,
                    min_cash=.2, max_cash=.2, probabilities=p.iloc[::-1])
    q = (1 + .005*.3) / (1 + .005*.8)
    assert_allclose(out.cash_weight, .2)
    assert_allclose(out.expected_shortfall, 1 - q + q*.8*(.1*.08 + .15*.02)/.25)
    assert_allclose(out.expected_return, q*.8*(p @ r.a) - (1 - q))


@pytest.mark.parametrize("option, level, step", [
    ("max_weight", .6, 1e-6), ("min_cash", .3, -1e-6),
    ("max_cash", .4, 1e-6), ("max_turnover", .4, 1e-6),
])
def test_local_shadow_prices_match_resolves(option, level, step):
    r = _scenarios([[.01, .10], [.02, .11]])
    if option == "max_cash":
        r = -r
    options = dict(previous_weights=[.8, .2], cost_bps=100)
    out = rebalance(r, **options, **{option: level})
    relaxed = rebalance(r, **options, **{option: level + step})
    price = {"max_weight": out.weight_shadow_prices.sum(),
             "min_cash": out.min_cash_shadow_price,
             "max_cash": out.max_cash_shadow_price,
             "max_turnover": out.turnover_shadow_price}[option]
    assert price > 0
    assert_allclose(price, (out.expected_shortfall - relaxed.expected_shortfall) / abs(step),
                    rtol=2e-6)


def test_zero_cost_no_cash_matches_fully_invested_solution():
    r = _scenarios([[-.13, .02], [.03, -.04], [.05, -.11]])
    options = dict(alpha=.45, max_weight=.8, wasserstein_radius=.002)
    ref = optimize_expected_shortfall(r, **options)
    out = rebalance(r, previous_weights=[.1, .2], max_cash=0., cost_bps=0, **options)
    assert_allclose(out.weights, ref.weights)
    assert_allclose(out.robust_expected_shortfall, ref.robust_expected_shortfall)
    assert out.fee == 0


@pytest.mark.parametrize("kwargs", [
    dict(min_cash=.6, max_cash=.4), dict(max_weight=.3, max_cash=.1),
    dict(cost_bps=10_000), dict(cash_return=-1.), dict(previous_weights=[.3, .8]),
    dict(previous_weights=pd.Series({"a": .2, "z": .3})), dict(max_turnover=-.1),
])
def test_invalid_constraints(kwargs):
    options = dict(previous_weights=[.3, .2], cost_bps=10)
    with pytest.raises(ValueError):
        rebalance(_scenarios([[.01, .02]]), **(options | kwargs))


def test_extreme_stress_must_not_invent_turnover_to_burn_wealth():
    # With forced risk and worst-case loss above 100%, the relaxation can
    # profit from fictitious trading fees. No such solution may be reported.
    r = _scenarios([[.01, .10], [.02, .11]])
    with pytest.raises(RuntimeError, match="fictitious trades"):
        rebalance(r, previous_weights=[.8, .2], cost_bps=100,
                  wasserstein_radius=.5, max_cash=0.)


def test_failed_solver_never_substitutes_holdings(monkeypatch):
    failed = SimpleNamespace(status=4, success=False, message="numerical failure")
    monkeypatch.setattr("puremacro.asset_pricing.rebalance.linprog", lambda *a, **kw: failed)
    with pytest.raises(RuntimeError, match="numerical failure"):
        rebalance(_scenarios([[.01, .02]]), previous_weights=[.4, .6], cost_bps=10)

"""Conditional blending against analytic moments and independent dated ledgers."""
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from puremacro.asset_pricing import backtest_policy, walk_forward_weights
from puremacro.asset_pricing.shrinkage import conditional_shrinkage


def _problem():
    # In regime -1 the candidate has a quarter of 1/N's volatility.
    # In regime +1 it has four times as much. Covariances vanish in each.
    x = np.tile([-1, 1, -1, 1], 2) * np.repeat([.01, .04], 4)
    y = np.tile([-1, -1, 1, 1], 2) * np.repeat([.04, .01], 4)
    idx = pd.date_range("2010", periods=9)
    r = pd.DataFrame({"a": np.r_[0, x], "b": np.r_[0, 2*y - x]}, index=idx)
    w = pd.DataFrame({"a": 1., "b": 0.}, index=idx)
    state = pd.Series([-1.] * 4 + [1.] * 5, index=idx)
    return r, w, state


@pytest.mark.pyodide_smoke
def test_known_conditional_variances_and_unconditional_limit():
    r, w, state = _problem()

    def fit(bandwidth):
        return conditional_shrinkage(r, w, execution_lag=1, indicator=state,
                                     min_observations=8, bandwidth=bandwidth)

    pooled = fit(None)
    high = fit(.25)
    state.iloc[-1] = -1
    low = fit(.25)
    assert_allclose([pooled.shrinkage, high.shrinkage, low.shrinkage],
                    [.5, 16/17, 1/17], atol=1e-10)
    assert_allclose(high.as_series(), [9/17, 8/17])
    assert_allclose(high.conditional_variance, .04**2 / 17)
    assert_allclose([high.state_scale, high.effective_n, pooled.effective_n],
                    [np.sqrt(8/7), 4., 8.])
    assert not high.degenerate and high.n_obs == 8
    assert high.summary() and high.to_markdown()
    state[:] = 1
    constant = fit(.25)
    assert_allclose(constant.weights, pooled.weights)
    assert constant.state_scale == 0


def test_sparse_targets_and_compounding_match_independent_buy_and_hold_grid():
    idx = pd.date_range("2010", periods=11)
    rng = np.random.default_rng(15)
    r = pd.DataFrame(rng.normal(0, .03, (11, 3)), index=idx, columns=list("abc"))
    w = pd.DataFrame(rng.dirichlet(np.ones(3), size=6), index=idx[::2], columns=r.columns)
    out = conditional_shrinkage(r, w, execution_lag=2, horizon=3, state_window=3,
                                min_observations=3, validation_window=3)
    audit = out.validation
    assert list(audit.index) == list(idx[[2, 4, 6]])
    assert list(audit.outcome_date) == list(idx[[6, 8, 10]])
    assert out.last_outcome == idx[10]
    states = np.array([r.iloc[i-2:i+1].mean(axis=1).std() for i in [2, 4, 6, 10]])
    kernel = np.exp(-.5 * ((states[:-1] - states[-1]) / states[:-1].std(ddof=1))**2)
    kernel /= kernel.sum()
    assert_allclose(audit.indicator, states[:-1])
    assert_allclose(audit.kernel_weight, kernel)

    grid = np.linspace(0, 1, 10001)
    payoffs = []
    for i in [2, 4, 6]:
        dollars = (1 - grid[:, None]) * w.loc[idx[i]].to_numpy() + grid[:, None]/3
        for j in range(i + 2, i + 5):
            dollars *= 1 + r.iloc[j].to_numpy()
        payoffs.append(dollars.sum(axis=1) - 1)
    assert_allclose(audit.candidate_return, np.array(payoffs)[:, 0])
    assert_allclose(audit.equal_weight_return, np.array(payoffs)[:, -1])
    v = kernel @ ((payoffs - kernel @ payoffs)**2)
    assert_allclose(out.shrinkage, grid[v.argmin()], atol=5.1e-5)
    assert out.conditional_variance <= v.min() + 1e-15
    # The most recent historical target has not matured yet.
    w.loc[idx[8]] = [1., 0., 0.]
    other = conditional_shrinkage(r, w, execution_lag=2, horizon=3, state_window=3,
                                  min_observations=3, validation_window=3)
    pd.testing.assert_frame_equal(other.validation, audit)


def test_policy_is_invariant_to_future_returns_and_recomputed_candidates():
    rng = np.random.default_rng(73)
    r = pd.DataFrame(rng.normal(0, .02, (42, 2)), columns=["a", "b"],
                     index=pd.date_range("2020", periods=42))

    def evaluate(data):
        targets = walk_forward_weights(
            data, lambda h: h.std() / h.std().sum(), min_history=2, rebalance_every=2)

        def rule(history, state):
            fit = conditional_shrinkage(
                history, targets.loc[:state.date], execution_lag=state.execution_lag,
                horizon=2, state_window=2, min_observations=4, bandwidth=1.5)
            assert fit.last_outcome <= state.date
            return fit.as_series()

        return backtest_policy(data, rule, min_history=12, rebalance_every=2, cost_bps=10)

    original = evaluate(r)
    r.iloc[24:] *= -3
    altered = evaluate(r)
    pd.testing.assert_frame_equal(original.targets.iloc[:24], altered.targets.iloc[:24])
    pd.testing.assert_frame_equal(original.ledger.iloc[:24], altered.ledger.iloc[:24])


def test_constant_spread_selects_equal_weights_with_flag():
    r, w, state = _problem()
    w.iloc[:-1] = .5
    fit = conditional_shrinkage(r, w, indicator=state, execution_lag=1, min_observations=8)
    assert fit.degenerate and fit.shrinkage == 1
    assert_allclose(fit.weights, [.5, .5])
    with pytest.raises(ValueError):
        fit.weights[0] = .4


@pytest.mark.parametrize("kwargs, message", [
    (dict(bandwidth=0), "bandwidth"), (dict(bandwidth=np.nan), "bandwidth"),
    (dict(horizon=0), "horizon"), (dict(execution_lag=0), "execution_lag"),
    (dict(validation_window=3), "min_observations"),
    (dict(horizon=5), "completed decisions"),
])
def test_invalid_or_insufficient_history(kwargs, message):
    r, w, state = _problem()
    with pytest.raises(ValueError, match=message):
        conditional_shrinkage(r, w, indicator=state, min_observations=6, **kwargs)


def test_incomplete_weights_or_indicators_and_unsupported_kernel_raise():
    r, w, state = _problem()
    for frame in (w.iloc[:-1], w.iloc[:, ::-1], w * .8, w.mask(w == 0)):
        with pytest.raises(ValueError):
            conditional_shrinkage(r, frame, indicator=state, min_observations=6)
    with pytest.raises(ValueError, match="indicator"):
        conditional_shrinkage(r, w, indicator=state.iloc[:-1], min_observations=6)
    with pytest.raises(ValueError, match="support"):
        conditional_shrinkage(r, w, indicator=pd.Series(np.arange(9), index=r.index),
                               min_observations=6, bandwidth=1e-6)


def test_constant_returns_do_not_create_a_spurious_signal_by_rounding():
    r, w, state = _problem()
    r["a"], r["b"] = .011, .014
    fit = conditional_shrinkage(r, w, indicator=state, execution_lag=1, min_observations=8)
    assert fit.degenerate and fit.shrinkage == 1
    assert fit.equal_weight_variance == fit.candidate_variance == 0

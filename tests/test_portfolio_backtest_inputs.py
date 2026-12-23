"""How the simulators of ``puremacro.portfolio`` read dates, weights and cash.

References are one-line cash-flow computations written in each test.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.portfolio import (
    backtest_portfolio,
    black_litterman,
    shrink_covariance,
    simulate_wealth_glidepath,
)


def _returns(T: int, sd, freq: str, seed: int = 0, start: str = "2015-01-01") -> pd.DataFrame:
    sd = np.asarray(sd, dtype=float)
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((T, 1))
    data = 0.02 * sd + sd * (0.5 * common + np.sqrt(0.75) * rng.standard_normal((T, len(sd))))
    index = pd.date_range(start, periods=T, freq=freq)
    return pd.DataFrame(data, index=index, columns=["A", "B", "C", "D"][: len(sd)])


@pytest.fixture
def daily() -> pd.DataFrame:
    """Five years of daily returns whose last 60 days are three times as volatile."""
    R = _returns(1260, [0.012, 0.004, 0.008], "B")
    R.iloc[-60:] *= 3.2
    return R


@pytest.fixture
def monthly() -> pd.DataFrame:
    return _returns(120, [0.045, 0.020, 0.035, 0.015], "ME", seed=3)


# ---------------------------------------------------------------------------
# Observations per year
# ---------------------------------------------------------------------------


def test_daily_data_are_not_annualized_as_monthly(daily):
    w = np.array([0.5, 0.3, 0.2])
    with pytest.warns(UserWarning, match="252"):
        bt = backtest_portfolio(daily, w, rebalance="quarterly", tc_bps=0.0)
    # One rebalance every 252 // 4 = 63 days.
    assert int(np.sum(bt.turnover_series > 0)) == (len(daily) - 1) // 63
    net = bt.portfolio_returns.to_numpy()
    assert bt.annualized_vol == pytest.approx(np.sqrt(252) * net.std(ddof=1), rel=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        backtest_portfolio(daily, w, periods_per_year=252)
    with pytest.raises(ValueError, match="periods_per_year must be positive"):
        backtest_portfolio(daily, w, periods_per_year=0)


def test_intraday_data_need_an_explicit_number_of_periods():
    index = pd.date_range("2024-01-01", periods=200, freq="h")
    R = pd.DataFrame(np.random.default_rng(0).normal(0, 0.001, (200, 2)), index=index)
    with pytest.raises(ValueError, match="several observations per day"):
        backtest_portfolio(R, [0.5, 0.5])


# ---------------------------------------------------------------------------
# Weights: names and cash
# ---------------------------------------------------------------------------


def test_unknown_asset_names_raise(monthly):
    with pytest.raises(ValueError, match=r"\['Aa'\] match no asset"):
        backtest_portfolio(monthly, {"Aa": 0.6, "B": 0.4})
    named = backtest_portfolio(monthly, {"A": 0.6, "B": 0.4})
    np.testing.assert_allclose(named.weight_history[0], [0.6, 0.4, 0.0, 0.0])
    series = backtest_portfolio(monthly, pd.Series([0.4, 0.6], index=["B", "A"]))
    np.testing.assert_allclose(series.weight_history[0], [0.6, 0.4, 0.0, 0.0])


def test_weights_below_one_leave_cash():
    # One asset that returns 10% then -10%, half invested, cash at 1% per period.
    R = pd.DataFrame({"A": [0.10, -0.10]})
    with pytest.warns(UserWarning, match="0.5 of the portfolio is held in cash"):
        bt = backtest_portfolio(R, [0.5], rebalance="monthly", rf=0.12, periods_per_year=12, tc_bps=0)
    np.testing.assert_allclose(bt.portfolio_returns, [0.055, -0.045], atol=1e-15)
    with pytest.warns(UserWarning):
        hold = backtest_portfolio(R, [0.5], rebalance="buy_and_hold", rf=0.12, periods_per_year=12)
    # Buy and hold: 0.5 * 1.1 * 0.9 + 0.5 * 1.01**2.
    assert hold.equity_curve.iloc[-1] == pytest.approx(0.5 * 1.1 * 0.9 + 0.5 * 1.01**2, rel=1e-14)
    np.testing.assert_allclose(hold.metadata["cash_weights"], [0.5, 0.5 * 1.01 / 1.055])


def test_weights_above_one_are_rescaled_with_a_warning(monthly):
    with pytest.warns(UserWarning, match="rescaled to one"):
        bt = backtest_portfolio(monthly, [60, 40, 0, 0])
    np.testing.assert_allclose(bt.weight_history[0], [0.6, 0.4, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        backtest_portfolio(monthly, [0.3333, 0.3333, 0.3333, 0.0])  # rounding


def test_glidepath_cash_share(monthly):
    with pytest.warns(UserWarning, match="held in cash"):
        half = simulate_wealth_glidepath(monthly, weights=[0.5, 0, 0, 0], rf=0.02, n_sims=5)
    assert half.metadata["mu_annual"] == pytest.approx(0.5 * 12 * monthly["A"].mean() + 0.5 * 0.02)
    assert half.metadata["vol_annual"] == pytest.approx(0.5 * np.sqrt(12) * monthly["A"].std())


# ---------------------------------------------------------------------------
# Benchmark and allocation results
# ---------------------------------------------------------------------------


def test_dated_benchmark_is_matched_to_the_returns(monthly):
    long_history = pd.Series(np.linspace(-0.01, 0.02, 200),
                             index=pd.date_range("2010-01-31", periods=200, freq="ME"))
    bt = backtest_portfolio(monthly, [0.25] * 4, benchmark=long_history)
    expected = (1 + long_history.loc[monthly.index]).cumprod()
    np.testing.assert_allclose(bt.benchmark_equity, expected, rtol=1e-14)


def _bl_inputs(monthly):
    return dict(P=np.array([[1.0, -1.0, 0.0, 0.0]]), Q=[0.04 / 12], confidences=[0.7])


def test_glidepath_refuses_to_pass_monthly_statistics_off_as_annual(monthly):
    S = shrink_covariance(monthly)
    raw = black_litterman(S, [0.5, 0.3, 0.1, 0.1], **_bl_inputs(monthly))
    with pytest.warns(UserWarning, match="periods_per_year to black_litterman"):
        simulate_wealth_glidepath(raw, horizon_years=5, n_sims=10)
    annual = black_litterman(S, [0.5, 0.3, 0.1, 0.1], periods_per_year=12, **_bl_inputs(monthly))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim = simulate_wealth_glidepath(annual, horizon_years=5, n_sims=10)
    assert sim.metadata["vol_annual"] == pytest.approx(annual.volatility)

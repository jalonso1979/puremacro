"""Dated series are paired by date and missing values are refused in ``puremacro.portfolio``.

References are regressions and means on data merged by hand in the test.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.portfolio import (
    all_weather_portfolio,
    backtest_portfolio,
    classify_macro_quadrants,
    factor_attribution,
    hierarchical_risk_parity,
    optimize_portfolio,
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
def monthly() -> pd.DataFrame:
    return _returns(120, [0.045, 0.020, 0.035, 0.015], "ME", seed=3)


# ---------------------------------------------------------------------------
# Pairing by date
# ---------------------------------------------------------------------------


def _fund_and_factor(shift: int):
    rng = np.random.default_rng(11)
    dates = pd.date_range("2005-01-31", periods=241, freq="ME")
    market = pd.Series(rng.normal(0.005, 0.04, 241), index=dates, name="MKT")
    fund = 0.001 + 1.2 * market + rng.normal(0, 0.008, 241)
    return fund.iloc[: 241 - shift], market.iloc[shift:].to_frame()


def test_factor_attribution_pairs_by_date():
    fund, factor = _fund_and_factor(shift=1)
    assert len(fund) == len(factor)  # equal length, one month apart
    merged = pd.concat([fund.rename("y"), factor], axis=1, join="inner")
    X = np.column_stack([np.ones(len(merged)), merged["MKT"]])
    alpha, beta = np.linalg.lstsq(X, merged["y"], rcond=None)[0]
    with pytest.warns(UserWarning, match="paired by date"):
        res = factor_attribution(fund, factor, rolling_window=36)
    assert res.betas[0] == pytest.approx(beta, rel=1e-10)
    assert res.alpha == pytest.approx(12 * alpha, rel=1e-10)
    assert res.metadata["n_obs"] == len(merged) == 239
    assert res.rolling_betas.index[-1] == merged.index[-1]


def test_rolling_exposures_keep_the_dates_of_either_input():
    fund, factor = _fund_and_factor(shift=0)
    values = factor["MKT"].to_numpy()
    undated = [values, pd.Series(values), pd.DataFrame({"MKT": values})]
    pairs = [(fund, x) for x in undated] + [(fund.to_numpy(), factor), (pd.Series(fund.to_numpy()), factor)]
    for y, x in pairs:
        res = factor_attribution(y, x, rolling_window=36)
        assert list(res.rolling_betas.index) == list(fund.index[35:])
        assert res.betas[0] == pytest.approx(1.2, abs=0.05)
    labels = classify_macro_quadrants(pd.Series(values), fund)
    assert list(labels.index) == list(fund.index)
    neither = factor_attribution(pd.Series(fund.to_numpy()), pd.Series(values), rolling_window=36)
    assert list(neither.rolling_betas.index) == list(range(35, 241))


@pytest.mark.parametrize("as_label", [
    lambda d: d.strftime("%Y-%m-%d"),                  # what read_csv returns by default
    lambda d: pd.Index(d.date, dtype=object),
    lambda d: pd.Index([f"month {k}" for k in range(len(d))]),
    lambda d: pd.Index(np.arange(1700, 1700 + len(d))),    # years as integers
    lambda d: pd.RangeIndex(1700, 1700 + len(d)),
])
def test_labels_that_are_not_dates_and_disagree_are_reported(as_label):
    fund, factor = _fund_and_factor(shift=0)
    fund.index = factor.index = as_label(fund.index)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same = factor_attribution(fund, factor)                      # equal labels
        factor_attribution(fund.iloc[:-1], factor["MKT"].to_numpy()[:-1])   # nothing to compare
        factor_attribution(fund.iloc[:-1].reset_index(drop=True), factor.iloc[1:])
    assert same.betas[0] == pytest.approx(1.2, abs=0.05)
    late, early = fund.iloc[1:], factor.iloc[:-1]                    # one month apart
    macro = pd.Series(np.arange(240.0) % 7, index=early.index)
    calls = [
        lambda: factor_attribution(late, early),
        lambda: classify_macro_quadrants(late, macro),
        lambda: all_weather_portfolio(late.to_frame().assign(B=early["MKT"].to_numpy()), macro, macro),
        lambda: backtest_portfolio(late.to_frame().assign(B=early["MKT"].to_numpy()), [0.5, 0.5],
                                   benchmark=early["MKT"]),
    ]
    for call in calls:
        with pytest.warns(UserWarning, match="paired by position"):
            call()


def test_dates_against_text_labels_are_reported():
    fund, factor = _fund_and_factor(shift=1)
    for labels in (factor.index.strftime("%Y-%m-%d"), pd.Index(factor.index.date, dtype=object)):
        with pytest.warns(UserWarning, match="paired by position .* pd.to_datetime"):
            factor_attribution(fund, factor.set_axis(labels))


def test_month_start_and_month_end_stamps_of_the_same_month_pair_up():
    fund, factor = _fund_and_factor(shift=0)
    stamped = factor.set_axis(factor.index.to_period("M").to_timestamp())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = factor_attribution(fund, factor)
        b = factor_attribution(fund, stamped)
    assert b.betas[0] == pytest.approx(a.betas[0], rel=1e-14)


def test_incompatible_dates_raise(monthly):
    quarterly = pd.DataFrame({"F": np.linspace(0, 0.1, 120)},
                             index=pd.date_range("2015-03-31", periods=120, freq="QE"))
    with pytest.raises(ValueError, match="monthly but factor_returns is quarterly"):
        factor_attribution(monthly["A"], quarterly)
    old = pd.Series(np.random.default_rng(0).normal(size=120),
                    index=pd.date_range("1990-01-31", periods=120, freq="ME"))
    with pytest.raises(ValueError, match="no date in common"):
        all_weather_portfolio(monthly, old, old)
    with pytest.raises(ValueError, match="no return for 120 of the 120|no date in common"):
        backtest_portfolio(monthly, [0.25] * 4, benchmark=old / 100)


def test_quadrants_are_attached_to_the_returns_of_their_date(monthly):
    rng = np.random.default_rng(5)
    dates = pd.date_range("2010-01-31", periods=240, freq="ME")
    growth = pd.Series(rng.normal(2, 1, 240), index=dates)
    inflation = pd.Series(rng.normal(2, 1, 240), index=dates)
    with pytest.warns(UserWarning, match="paired by date"):
        res = all_weather_portfolio(monthly, growth, inflation)
    assert list(res.regime_labels.index) == list(monthly.index)
    up = growth.diff().loc[monthly.index] >= 0
    hot = inflation.diff().loc[monthly.index] >= 0
    share = float((up & ~hot).mean())
    assert res.regime_shares["goldilocks"] == pytest.approx(share)
    mean_a = 12 * monthly["A"][(up & ~hot).to_numpy()].mean()
    assert res.quadrant_returns.loc["goldilocks", "A"] == pytest.approx(mean_a)
    # Misaligned growth and inflation are paired by date too.
    with pytest.warns(UserWarning, match="paired by date"):
        labels = classify_macro_quadrants(growth.iloc[1:], inflation.iloc[:-1], method="demean")
    assert len(labels) == 238 and labels.index[0] == dates[1]
    with pytest.raises(ValueError, match="Unknown quadrant"):
        all_weather_portfolio(monthly, growth.loc[monthly.index], inflation.loc[monthly.index],
                              quadrant_probs={"goldylocks": 1.0, "reflation": 1.0})


def test_empty_quadrants_are_reported(monthly):
    trend = pd.Series(np.arange(120.0), index=monthly.index)
    with pytest.warns(UserWarning, match="fewer than three observations"):
        res = all_weather_portfolio(monthly, trend, trend)
    assert res.metadata["quadrants_without_own_covariance"] == [
        "goldilocks", "stagflation", "deflationary_bust"]


# ---------------------------------------------------------------------------
# Missing and mis-scaled returns
# ---------------------------------------------------------------------------


def test_missing_returns_raise_and_name_the_column(monthly):
    bad = monthly.copy()
    bad.iloc[5, 1] = np.nan
    growth = pd.Series(np.arange(120.0), index=monthly.index)
    calls = [
        lambda: optimize_portfolio(bad),
        lambda: hierarchical_risk_parity(bad),
        lambda: shrink_covariance(bad),
        lambda: backtest_portfolio(bad, [0.25] * 4),
        lambda: simulate_wealth_glidepath(bad),
        lambda: all_weather_portfolio(bad, growth, growth),
        lambda: factor_attribution(monthly["A"], bad[["B", "C"]]),
    ]
    for call in calls:
        with pytest.raises(ValueError, match=r"\['B'\]"):
            call()
    growth.iloc[0] = np.nan
    with pytest.raises(ValueError, match="growth values"):
        classify_macro_quadrants(growth, monthly["A"])


def test_percent_returns_are_flagged(monthly):
    with pytest.warns(UserWarning, match="look like percentages"):
        optimize_portfolio(100 * monthly, method="equal_weight")
    with pytest.raises(ValueError, match="below -100%"):
        backtest_portfolio(100 * monthly, [0.25] * 4)

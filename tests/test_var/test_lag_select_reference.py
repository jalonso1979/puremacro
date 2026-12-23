"""VAR lag selection against the textbook criteria and statsmodels.

The criteria are those of Luetkepohl (2005), *New Introduction to Multiple Time
Series Analysis*, section 4.3:

    AIC(m) = log|S(m)| + 2 m K^2 / T
    HQ(m)  = log|S(m)| + 2 log(log T) m K^2 / T
    SC(m)  = log|S(m)| + log(T) m K^2 / T

with ``S(m) = U'U / T`` the maximum-likelihood covariance and the same ``T``
observations for every order ``m = 1, ..., M``. The reference below computes
them from the normal equations.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.var.estimate import lag_select, select_lag_bic


def _var3(T: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Y = np.zeros((T + 60, n))
    for t in range(3, T + 60):
        Y[t] = 0.3 * Y[t - 1] + 0.35 * Y[t - 3] + rng.standard_normal(n)
    return Y[60:]


def _textbook_order(Y: np.ndarray, M: int, ic: str) -> int:
    T_all, K = Y.shape
    T = T_all - M
    target = Y[M:]
    penalty = {"aic": 2.0, "hq": 2.0 * np.log(np.log(T)), "bic": np.log(T)}[ic]
    crit = []
    for m in range(1, M + 1):
        X = np.hstack([np.ones((T, 1))] + [Y[M - j : T_all - j] for j in range(1, m + 1)])
        U = target - X @ np.linalg.solve(X.T @ X, X.T @ target)
        crit.append(np.log(np.linalg.det(U.T @ U / T)) + penalty * m * K**2 / T)
    return 1 + int(np.argmin(crit))


@pytest.mark.parametrize("ic", ["aic", "hq", "bic"])
def test_order_equals_the_textbook_criterion(ic):
    chosen = [lag_select(_var3(120, 4, s), maxlags=8, ic=ic) for s in range(30)]
    expected = [_textbook_order(_var3(120, 4, s), 8, ic) for s in range(30)]
    assert chosen == expected


def test_aic_finds_the_third_lag():
    """The degrees-of-freedom covariance added a second penalty of about
    n^2 p / T and stopped AIC at one lag in most of these samples."""
    chosen = [lag_select(_var3(120, 4, s), maxlags=8, ic="aic") for s in range(30)]
    assert np.mean(np.array(chosen) >= 3) > 0.6


def test_select_lag_bic_is_the_same_criterion():
    for s in range(15):
        Y = _var3(90, 3, s)
        assert select_lag_bic(Y, max_p=6) == _textbook_order(Y, 6, "bic")
        assert select_lag_bic(Y, max_lags=6) == lag_select(Y, max_lags=6, ic="bic")


def test_matches_statsmodels_select_order():
    var_model = pytest.importorskip("statsmodels.tsa.api").VAR
    datasets = pytest.importorskip("statsmodels.api").datasets
    raw = datasets.macrodata.load_pandas().data
    growth = 100 * np.log(raw[["realgdp", "realcons", "realinv", "m1"]]).diff().dropna()
    system = growth.assign(tbilrate=raw["tbilrate"], unemp=raw["unemp"])
    for data in (growth.to_numpy(), system.to_numpy()):
        for M in (4, 8):
            ics = var_model(data).select_order(M, trend="c").ics
            for ours, theirs in (("aic", "aic"), ("hq", "hqic"), ("bic", "bic")):
                # statsmodels also considers order 0; compare over 1..M.
                assert lag_select(data, M, ours) == 1 + int(np.argmin(ics[theirs][1:]))


def test_units_do_not_matter():
    Y = _var3(120, 3, 2)
    scaled = Y * np.array([1e-4, 1.0, 1e5]) + np.array([0.0, 3.0, 1e6])
    for ic in ("aic", "hq", "bic"):
        assert lag_select(scaled, 6, ic) == lag_select(Y, 6, ic)


def test_names_are_case_insensitive_and_unknown_names_raise():
    Y = _var3(120, 4, 0)
    assert lag_select(Y, 8, "AIC") == lag_select(Y, 8, "aic")
    for bad in ("OTHER_STRING", "", "fpe", None):
        with pytest.raises(ValueError, match="aic"):
            lag_select(Y, 4, bad)


@pytest.mark.parametrize("select", [
    lambda Y: lag_select(Y, 4, "aic"), lambda Y: select_lag_bic(Y, 4)])
def test_missing_values_raise_instead_of_returning_one_lag(select):
    Y = _var3(100, 2, 1)
    Y[10, 1] = np.nan
    with pytest.raises(np.linalg.LinAlgError, match="non-finite"):
        select(Y)
    with pytest.raises(np.linalg.LinAlgError, match="non-finite"):
        select(pd.DataFrame(Y))


def test_orders_the_sample_cannot_estimate_are_reported():
    """T = 30, n = 4: a VAR(m) leaves n residual degrees of freedom when
    30 - m - 1 - 4m >= 4, so m <= 5."""
    Y = _var3(30, 4, 3)
    with pytest.warns(RuntimeWarning, match="maxlags=8.*1 to 5"):
        p = lag_select(Y, maxlags=8, ic="bic")
    assert p == _textbook_order(Y, 5, "bic")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lag_select(Y, maxlags=3, ic="bic")
    with pytest.raises(ValueError, match="too short"):
        lag_select(Y[:9], maxlags=4)
    with pytest.raises(ValueError, match="maxlags"):
        lag_select(Y, maxlags=0)


def _var1(T: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Y = np.zeros((T + 30, n))
    for t in range(1, T + 30):
        Y[t] = 0.5 * Y[t - 1] + rng.standard_normal(n)
    return Y[30:]


@pytest.mark.parametrize("n, T, smaller", [(4, 45, 6), (3, 36, 6)])
def test_a_choice_that_nearly_saturates_the_sample_is_reported(n, T, smaller):
    """Samples of a VAR(1). With 8 lags each equation has T - 8 observations and
    1 + 8 n regressors, which leaves n residual degrees of freedom: 4 and 3.
    log|S(8)| is then so low that even BIC picks 6 to 8 lags in most samples.
    The order is the textbook one, so the sample must be named as the problem.
    """
    assert T - 8 - (1 + 8 * n) == n
    saturated = 0
    for seed in range(20):
        Y = _var1(T, n, seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            order = lag_select(Y)
        assert order == _textbook_order(Y, 8, "bic")
        left = T - 8 - (1 + order * n)
        assert (left < 3 * n) == bool(caught)
        if caught:
            saturated += 1
            assert caught[0].category is RuntimeWarning
            assert f"maxlags={smaller}" in str(caught[0].message)
        # The suggested limit is large enough to compare several orders.
        assert T - smaller - (1 + smaller * n) >= 3 * n
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert lag_select(Y, maxlags=smaller) <= 2
    assert saturated >= 10


def test_linearly_dependent_columns_raise():
    Y = _var3(100, 2, 4)
    with pytest.raises(np.linalg.LinAlgError):
        lag_select(np.column_stack([Y, Y[:, 0] + Y[:, 1]]), 3)
    with pytest.raises(np.linalg.LinAlgError, match="constant"):
        lag_select(np.column_stack([Y, np.ones(100)]), 3)

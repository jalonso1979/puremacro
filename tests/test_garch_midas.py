"""Tests for GARCH-MIDAS mixed-frequency volatility model (Engle, Ghysels & Sohn 2013)."""
import numpy as np
import pandas as pd
import pytest

from puremacro.midas import garch_midas, GarchMidasResult
from puremacro.volatility import garch_midas as garch_midas_vol


def test_garch_midas_exports_match():
    assert garch_midas is garch_midas_vol


def test_garch_midas_basic_rv():
    rng = np.random.default_rng(42)
    N = 800  # 40 periods of K=20
    K = 20
    L = 6
    eps = rng.normal(0, 1, N)
    returns = 0.005 + 0.02 * eps

    res = garch_midas(returns, x_lf=None, K=K, L=L)
    assert isinstance(res, GarchMidasResult)
    assert res.converged
    assert res.n_obs == N
    assert res.n_low == N // K
    assert len(res.weights) == L
    assert np.isclose(np.sum(res.weights), 1.0)
    assert len(res.tau) == N
    assert len(res.g) == N
    assert len(res.sigma) == N
    assert np.all(res.tau > 0)
    assert np.all(res.g > 0)
    assert np.all(res.sigma > 0)
    assert np.allclose(res.sigma, np.sqrt(res.tau * res.g))
    assert res.alpha >= 0
    assert res.beta >= 0
    assert res.alpha + res.beta < 1.0


def test_garch_midas_with_macro_variable():
    rng = np.random.default_rng(101)
    T = 50
    K = 22
    N = T * K
    L = 8

    macro_lf = rng.normal(1.5, 0.5, T)
    returns_hf = rng.normal(0.001, 0.015, N)

    res = garch_midas(returns_hf, x_lf=macro_lf, K=K, L=L)
    assert res.converged
    assert res.n_low == T
    assert res.n_obs == N
    assert res.w2 >= 1.0
    summary = res.summary()
    assert "GARCH-MIDAS (Engle-Ghysels-Sohn 2013)" in summary
    assert "persistence" in summary


def test_garch_midas_pandas_series():
    rng = np.random.default_rng(77)
    dates = pd.date_range("2020-01-01", periods=600, freq="B")
    r_series = pd.Series(rng.normal(0, 0.01, len(dates)), index=dates)

    res = garch_midas(r_series, K=20, L=5)
    assert isinstance(res.sigma, pd.Series)
    assert isinstance(res.tau, pd.Series)
    assert isinstance(res.g, pd.Series)
    assert (res.sigma.index == dates[: res.n_obs]).all()


def test_garch_midas_invalid_inputs():
    rng = np.random.default_rng(0)
    # Too short series: T <= L
    r_short = rng.normal(0, 1, 50)  # K=20 -> T=2, L=6 -> T <= L
    with pytest.raises(ValueError, match="requires T > L"):
        garch_midas(r_short, K=20, L=6)

    # Macro series too short
    r_long = rng.normal(0, 1, 200)  # T=10
    macro_short = rng.normal(0, 1, 5)  # len=5 < 10
    with pytest.raises(ValueError, match="x_lf length"):
        garch_midas(r_long, x_lf=macro_short, K=20, L=4)


# ---------------------------------------------------------------------------
# The maximum of the likelihood, in any unit
# ---------------------------------------------------------------------------
_K, _L = 22, 6


def _simulate(seed, T=72, theta=0.5, w2=4.0):
    """Percent returns whose long-run variance follows a persistent driver."""
    rng = np.random.default_rng(seed)
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = 0.8 * x[t - 1] + 0.6 * rng.standard_normal()
    lag = np.arange(1, _L + 1)
    w = (1 - lag / (_L + 1)) ** (w2 - 1)
    w /= w.sum()
    r, g, tau_prev = np.zeros(T * _K), 1.0, 1.0
    for t in range(T):
        tau = np.exp(theta * (w @ x[t - _L: t][::-1])) if t >= _L else 1.0
        for i in range(t * _K, (t + 1) * _K):
            if i:
                g = 0.05 + 0.07 * r[i - 1] ** 2 / tau_prev + 0.88 * g
            r[i], tau_prev = np.sqrt(tau * g) * rng.standard_normal(), tau
    return r, x


def _loglik(params, r, x):
    """The likelihood of Engle, Ghysels and Sohn (2013), equation by equation."""
    mu, m, theta, w2, alpha, beta = params
    if alpha <= 0 or beta < 0 or alpha + beta >= 0.999 or not 1.0 <= w2 <= 50.0:
        return -np.inf
    raw = np.array([(1 - j / (_L + 1)) ** (w2 - 1) for j in range(1, _L + 1)])
    w = raw / raw.sum()
    total, g, tau_prev = 0.0, 1.0, None
    for t in range(_L, len(r) // _K):
        tau = np.exp(m + theta * sum(w[j] * x[t - 1 - j] for j in range(_L)))
        for i in range(t * _K, (t + 1) * _K):
            g = (1 - alpha - beta) + alpha * (r[i - 1] - mu) ** 2 / (tau_prev or tau) + beta * g
            tau_prev = tau
            total -= 0.5 * (np.log(2 * np.pi * tau * g) + (r[i] - mu) ** 2 / (tau * g))
    return total


def _realised_variance(r):
    return (r[: len(r) // _K * _K].reshape(-1, _K) ** 2).sum(axis=1)


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("driver", [True, False], ids=["driver", "realised volatility"])
def test_garch_midas_does_not_depend_on_the_unit_of_the_returns(seed, driver):
    r, x = _simulate(seed)
    pct = garch_midas(r, x if driver else None, K=_K, L=_L)
    dec = garch_midas(r / 100, x if driver else None, K=_K, L=_L)
    n = (len(r) // _K - _L) * _K
    unit = 1.0 if driver else 100.0 ** 2      # the realised volatility is in squared units
    assert abs(pct.theta) > 1e-3
    np.testing.assert_allclose(
        [dec.theta / unit, dec.w2, dec.alpha, dec.beta, 100 * dec.mu, dec.loglik - n * np.log(100)],
        [pct.theta, pct.w2, pct.alpha, pct.beta, pct.mu, pct.loglik], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(100 * dec.sigma, pct.sigma, rtol=1e-5)
    # and the reported likelihood is that of the model at the reported parameters
    z = x if driver else _realised_variance(r)
    assert pct.loglik == pytest.approx(
        _loglik((pct.mu, pct.m, pct.theta, pct.w2, pct.alpha, pct.beta), r, z), abs=1e-6)


def test_garch_midas_does_not_depend_on_the_unit_of_the_driver():
    r, x = _simulate(4)
    base = garch_midas(r, x, K=_K, L=_L)
    for a, b in ((0.0, 1e-4), (100.0, 1.0), (5.0, 1e5)):
        res = garch_midas(r, a + b * x, K=_K, L=_L)
        np.testing.assert_allclose(
            [res.theta * b, res.m + res.theta * a, res.w2, res.loglik],
            [base.theta, base.m, base.w2, base.loglik], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(res.tau, base.tau, rtol=1e-3)
        np.testing.assert_allclose(res.sigma, base.sigma, rtol=1e-3)


def test_garch_midas_fills_the_lags_before_the_sample():
    """A driver near 6, such as an unemployment rate: tau must not start at a driver of zero."""
    r, x = _simulate(4)
    x = 6.0 + x
    res = garch_midas(r, x, K=_K, L=_L)
    first = _L * _K
    for t in (0, 2, _L - 1, _L, 40):
        lags = [x[max(t - 1 - j, 0)] for j in range(_L)]
        assert res.tau[t * _K] == pytest.approx(np.exp(res.m + res.theta * (res.weights @ lags)), rel=1e-9)
    assert res.sigma[:first].mean() == pytest.approx(r[:first].std(), rel=0.15)


@pytest.mark.parametrize("seed", [1, 6])
def test_garch_midas_reaches_the_best_likelihood_of_a_grid(seed):
    """The likelihood has a maximum on each side of theta = 0; the fit is the higher one."""
    from scipy.optimize import minimize

    r, _ = _simulate(seed, T=36, theta=0.0)
    rv = _realised_variance(r)
    res = garch_midas(r, K=_K, L=_L)
    best = max(
        -minimize(lambda p: -_loglik(p, r, rv), [r.mean(), np.log(r.var()) - th * rv.mean(), th, w2, 0.05, 0.85],
                  method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-4}).fun
        for th in (-0.02, 0.02) for w2 in (2.0, 15.0))
    assert res.loglik >= best - 1e-3


@pytest.mark.parametrize("driver, better", [
    (True, (-0.0139, -0.0233, 0.3409, 2.5009, 0.1463, 0.0)),
    (False, (-0.0251, 0.9174, -0.0433, 1.0, 0.1639, 0.0)),
], ids=["driver", "realised volatility"])
def test_garch_midas_finds_a_maximum_with_little_persistence(driver, better):
    """Eighteen months of data whose likelihood is highest at beta = 0, far from the usual 0.9."""
    r, x = _simulate(4, T=24, theta=0.0)
    res = garch_midas(r, x if driver else None, K=_K, L=_L)
    z = x if driver else _realised_variance(r)
    assert res.loglik >= _loglik(better, r, z) - 1e-3


def test_garch_midas_shows_a_small_theta():
    r, _ = _simulate(1)
    res = garch_midas(100 * r, K=_K, L=_L)      # basis points: theta is about 1e-5
    assert 0 < abs(res.theta) < 5e-5
    assert res.to_frame().loc["theta", "value"] == res.theta
    assert f"{res.theta:+.3e}" in res.summary()


def test_garch_midas_refuses_data_it_cannot_fit():
    r, x = _simulate(1, T=12)
    bad_r, bad_x = r.copy(), x.copy()
    bad_r[[3, 8]] = np.nan
    bad_x[2] = np.inf
    with pytest.raises(ValueError, match="returns_hf contains 2 missing or infinite"):
        garch_midas(bad_r, K=_K, L=_L)
    with pytest.raises(ValueError, match="x_lf contains 1 missing or infinite"):
        garch_midas(r, bad_x, K=_K, L=_L)
    with pytest.raises(ValueError, match="x_lf is constant"):
        garch_midas(r, np.full(12, 0.3), K=_K, L=_L)
    with pytest.raises(ValueError, match="returns_hf is constant"):
        garch_midas(np.full(12 * _K, 0.01), K=_K, L=_L)
    with pytest.raises(ValueError, match="w2_init must be between 1 and 50"):
        garch_midas(r, K=_K, L=_L, w2_init=0.5)

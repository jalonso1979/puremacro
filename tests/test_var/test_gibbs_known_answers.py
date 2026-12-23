"""VAR and local-projection samplers against posteriors known by other means.

* Conjugate posteriors (Minnesota Normal-inverse-Wishart, Bayesian local projection) are
  written out here from the textbook formulas and compared with the draws.
* The simulation smoother is compared with the conditional distribution of the stacked
  states given the stacked data, computed as one multivariate normal.
* The Gibbs samplers with no closed form are checked by simulation-based calibration
  (Cook, Gelman and Rubin 2006; Talts et al. 2018): with parameters drawn from the prior and
  data drawn from the model, the rank of the true value among the posterior draws is
  uniform if and only if the sampler targets the right posterior.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from puremacro.lp.bayesian import bayesian_lp
from puremacro.state_space import StateSpaceModel, simulation_smoother
from puremacro.var.bvar import _univariate_sigma, minnesota_gibbs
from puremacro.var.bvar_sv import bvar_sv
from puremacro.var.tvp import _draw_impact_row, tvp_var_fit, tvp_var_sv_fit


def _assert_mean_and_variance(draws, mean, var, limit=4.5):
    """Independent draws: exact mean and variance within ``limit`` standard errors."""
    n = len(draws)
    dev = draws - mean
    assert np.all(np.abs(dev.mean(axis=0)) < limit * np.sqrt(var / n))
    sq = dev ** 2
    assert np.all(np.abs(sq.mean(axis=0) - var) < limit * sq.std(axis=0) / math.sqrt(n))


# ---------------------------------------------------------------------------
# Conjugate posteriors
# ---------------------------------------------------------------------------

def test_minnesota_draws_follow_the_normal_inverse_wishart_posterior():
    """B | Sigma ~ N(B0, Sigma x Omega0), Sigma ~ IW(diag(sigma^2), n + 2) updated by hand.

    A coefficient is then Student t with nu - n + 1 degrees of freedom, and
    E[Sigma | Y] = S / (nu - n - 1)."""
    rng = np.random.default_rng(0)
    n, p, T = 2, 2, 60
    lam1, lam3, sd0 = 0.3, 1.0, 5.0
    Y = np.zeros((T, n))
    for t in range(1, T):
        Y[t] = np.array([[0.6, 0.1], [0.0, 0.8]]) @ Y[t - 1] + rng.standard_normal(n) * [1.0, 0.4]
    sigma = np.array([_univariate_sigma(Y[:, i], p) for i in range(n)])
    X = np.column_stack([np.ones(T - p)] + [Y[p - k:T - k] for k in range(1, p + 1)])
    prior_sd = np.concatenate([[sd0]] + [lam1 / (k ** lam3 * sigma) for k in range(1, p + 1)])
    B0 = np.zeros((1 + n * p, n))
    B0[1:1 + n] = np.eye(n)
    K0 = np.diag(1.0 / prior_sd ** 2)
    omega = np.linalg.inv(K0 + X.T @ X)
    B = omega @ (K0 @ B0 + X.T @ Y[p:])
    S = (np.diag(sigma ** 2) + Y[p:].T @ Y[p:] + B0.T @ K0 @ B0
         - B.T @ (K0 + X.T @ X) @ B)
    nu = n + 2 + T - p

    res = minnesota_gibbs(pd.DataFrame(Y), p=p, n_draws=60_000, burn=0, lambda1=lam1,
                          lambda3=lam3, intercept_prior_std=sd0, rng=np.random.default_rng(1))
    assert res["nu_post"] == nu
    np.testing.assert_allclose(res["A_mean"][0], B[1:1 + n].T, atol=1e-8)
    draws = np.concatenate(
        [res["intercept_draws"][:, None, :]] + [res["A_draws"][:, k].transpose(0, 2, 1)
                                                for k in range(p)], axis=1)
    var = np.outer(np.diag(omega), np.diag(S)) / (nu - n - 1)
    _assert_mean_and_variance(draws, B, var)
    df = nu - n + 1
    for i in range(n):
        z = (draws[:, 1, i] - B[1, i]) / math.sqrt(omega[1, 1] * S[i, i] / df)
        assert stats.kstest(z, stats.t(df).cdf).pvalue > 1e-3
    _assert_mean_and_variance(
        res["Sigma_draws"][:, 0, 0], S[0, 0] / (nu - n - 1),
        2.0 * (S[0, 0] / (nu - n - 1)) ** 2 / (nu - n - 3))


def test_bayesian_lp_draws_follow_the_reported_student_t():
    """beta_h | Y ~ t(nu): the standard error and the interval fix its scale and nu."""
    rng = np.random.default_rng(3)
    T = 120
    shock = rng.standard_normal(T)
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = 0.7 * y[t - 1] + 0.5 * shock[t] + rng.standard_normal()
    res = bayesian_lp(pd.Series(y, name="y"), pd.Series(shock, name="s"), horizons=2, lags=1,
                      n_draws=60_000, seed=4, alpha=0.10)
    draws = np.asarray(res.draws)
    beta, se = res["beta"].to_numpy(), res["se"].to_numpy()
    _assert_mean_and_variance(draws, beta, se ** 2)
    outside = np.mean((draws < res["lo"].to_numpy()) | (draws > res["hi"].to_numpy()), axis=0)
    assert np.all(np.abs(outside - 0.10) < 4.5 * math.sqrt(0.09 / len(draws)))


@pytest.mark.parametrize("missing", [False, True])
def test_simulation_smoother_draws_have_the_joint_conditional_distribution(missing):
    """Every variance and covariance of the stacked states, across periods included."""
    m, T = 2, 5
    A, Z = np.array([[0.8, 0.2], [0.0, 0.5]]), np.array([[1.0, 0.5]])
    Q, H, c, d = np.array([[1.0, 0.3], [0.3, 0.5]]), np.array([[0.4]]), np.array([0.2, -0.1]), [1.0]
    P0 = np.array([[2.0, 0.1], [0.1, 1.0]])
    model = StateSpaceModel(T=A, Z=Z, Q=Q, H=H, c=c, d=np.array(d))
    # Stack alpha = a + G e with e = (alpha_1 - a_1, eta_1, ..., eta_{T-1}).
    mean, G = np.zeros(m * T), np.zeros((m * T, m * T))
    G[:m, :m] = np.eye(m)
    for t in range(1, T):
        now, prev = slice(m * t, m * (t + 1)), slice(m * (t - 1), m * t)
        mean[now] = A @ mean[prev] + c
        G[now] = A @ G[prev]
        G[now, now] = np.eye(m)
    noise = np.zeros((m * T, m * T))
    for t in range(T):
        noise[m * t:m * (t + 1), m * t:m * (t + 1)] = P0 if t == 0 else Q
    prior = G @ noise @ G.T
    y = np.array([2.0, 0.5, -1.0, 3.0, 1.5])
    if missing:
        y[2] = np.nan
    seen = ~np.isnan(y)
    ZZ = np.kron(np.eye(T), Z)[seen]
    F = ZZ @ prior @ ZZ.T + 0.4 * np.eye(int(seen.sum()))
    gain = prior @ ZZ.T @ np.linalg.inv(F)
    post_mean = mean + gain @ (y[seen] - 1.0 - ZZ @ mean)
    post_cov = prior - gain @ ZZ @ prior

    rng = np.random.default_rng(7)
    n = 6_000
    draws = np.array([simulation_smoother(y, model, rng=rng, P0=P0).ravel() for _ in range(n)])
    _assert_mean_and_variance(draws, post_mean, np.diag(post_cov))
    dev = draws - post_mean
    sd = np.sqrt(np.diag(post_cov))
    corr_error = np.abs(dev.T @ dev / n - post_cov) / np.outer(sd, sd)
    assert corr_error.max() < 4.5 * math.sqrt(2.0 / n)


# ---------------------------------------------------------------------------
# Time-varying-parameter VAR with stochastic volatility
# ---------------------------------------------------------------------------

def test_impact_row_is_drawn_from_its_gaussian_posterior():
    """Weighted regression with a flat prior: N(a_hat, (X'WX)^{-1}). It used to be a_hat."""
    rng = np.random.default_rng(0)
    u, log_h = rng.standard_normal((40, 3)), rng.normal(0.0, 1.0, 40)
    weights = np.exp(-log_h)
    precision = (u[:, :2] * weights[:, None]).T @ u[:, :2]
    cov = np.linalg.inv(precision)
    mean = -cov @ (u[:, :2] * weights[:, None]).T @ u[:, 2]
    draws = np.array([_draw_impact_row(u[:, :2], u[:, 2], log_h, rng) for _ in range(20_000)])
    _assert_mean_and_variance(draws, mean, np.diag(cov))
    assert np.corrcoef(draws.T)[0, 1] == pytest.approx(
        cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]), abs=0.03)


def _two_equation_data(T=61, seed=2):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((T, 2))
    u = np.column_stack([e[:, 0], -0.7 * e[:, 0] + e[:, 1]])
    y = np.zeros((T, 2))
    for t in range(1, T):
        y[t] = 0.3 * y[t - 1] + u[t]
    return y, u[1:]


def test_posterior_spread_of_the_impact_matrix_is_not_understated():
    """With homoskedastic unit-variance innovations and a flat prior the posterior standard
    deviation of A[1, 0] is close to the regression standard error 1 / sqrt(sum u_1^2). The
    old sampler gave about a third of it."""
    y, u = _two_equation_data()
    res = tvp_var_sv_fit(y, p=1, n_draws=300, burn=60, rng=np.random.default_rng(5))
    se = 1.0 / math.sqrt(np.sum(u[:, 0] ** 2))
    assert 0.8 * se < res.A_draws[:, 1, 0].std() < 1.6 * se


def test_volatility_prior_scale_is_the_prior_scale():
    """W | h ~ IG((T - 1)/2 + 1, ssr/2 + W_prior_scale), so every draw exceeds
    W_prior_scale divided by a far quantile of the gamma variate. The argument used to set
    only the starting value, with 0.01 in the posterior whatever it was."""
    y, _ = _two_equation_data(T=31)
    res = tvp_var_sv_fit(y, p=1, n_draws=100, burn=10, W_prior_scale=20.0,
                         rng=np.random.default_rng(6))
    shape = (res.T_eff - 1) / 2 + 1.0
    assert res.W_draws.min() > 20.0 / stats.gamma(shape).ppf(1.0 - 1e-9)


def test_volatilities_do_not_depend_on_the_units_of_the_data():
    """Dividing the data by 1000 lowers every log variance by 2 log(1000), up to the weak
    N(0, 10) prior on their mean. A fixed offset of 1e-6 in log(nu^2 + c) added about 0.8 to
    the log variance of such data, a volatility nearly 50 percent too high."""
    y, _ = _two_equation_data(T=90)
    big = bvar_sv(y[:, :1], lags=1, n_draws=300, n_burn=150, n_chains=1, seed=1)
    small = bvar_sv(y[:, :1] / 1000.0, lags=1, n_draws=300, n_burn=150, n_chains=1, seed=1)
    gap = np.median(small.h_draws, axis=0) + 2.0 * math.log(1000.0) - np.median(big.h_draws, axis=0)
    assert abs(gap.mean()) < 0.15


@pytest.mark.parametrize("fit", [tvp_var_fit, tvp_var_sv_fit])
def test_priors_that_swamp_the_data_are_reported(fit):
    y, _ = _two_equation_data(T=31)
    with pytest.warns(UserWarning, match="Q_prior_scale = 0.0001 is large for these data"):
        fit(y / 200.0, p=1, n_draws=2, burn=1, rng=np.random.default_rng(0))


# ---------------------------------------------------------------------------
# Simulation-based calibration
# ---------------------------------------------------------------------------

def _assert_uniform_ranks(ranks, n_draws):
    """Normal scores of the ranks: mean 0, variance 1, and a Kolmogorov-Smirnov test."""
    for name, values in ranks.items():
        u = (np.array(values) + 0.5) / (n_draws + 1.0)
        z = stats.norm.ppf(u)
        m = len(z)
        assert abs(z.mean()) * math.sqrt(m) < 4.0, name
        assert abs(z.var(ddof=1) - 1.0) / math.sqrt(2.0 / m) < 4.0, name
        assert stats.kstest(u, "uniform").pvalue > 1e-4, name


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:.*prior_scale")
@pytest.mark.parametrize("stochastic_volatility", [False, True])
def test_tvp_var_is_calibrated(stochastic_volatility):
    """Seven observations of one series: too few for the sampler's data-based prior mean,
    which is then zero, so its prior is exactly the one simulated from here."""
    rng = np.random.default_rng(21)
    T, q, w_scale, n_keep = 7, 0.05, 0.05, 150
    ranks: dict = {}
    for _ in range(120):
        beta = 2.0 * rng.standard_normal(2)
        Q = np.atleast_2d(stats.invwishart(4, q * np.eye(2)).rvs(random_state=rng))
        root_Q = np.linalg.cholesky(Q)
        Sigma = float(1.0 / rng.gamma(1.5, 2.0))                    # IW(1, 3) in one dimension
        log_h, W = math.sqrt(10.0) * rng.standard_normal(), w_scale / rng.gamma(1.0)
        y, path, vol = [rng.standard_normal()], [], []
        for t in range(T):
            if t:
                beta = beta + root_Q @ rng.standard_normal(2)
                log_h += math.sqrt(W) * rng.standard_normal()
            sd = math.exp(log_h / 2.0) if stochastic_volatility else math.sqrt(Sigma)
            y.append(beta[0] + beta[1] * y[-1] + sd * rng.standard_normal())
            path.append(beta)
            vol.append(log_h)
        Y = np.array(y)[:, None]
        if not np.max(np.abs(Y)) < 1e6:
            continue
        kwargs = dict(p=1, n_draws=10 * n_keep, burn=200, Q_prior_scale=q, rng=rng)
        if stochastic_volatility:
            res = tvp_var_sv_fit(Y, W_prior_scale=w_scale, **kwargs)
            pairs = {"W": (res.W_draws[:, 0], W), "h_1": (res.log_h_draws[:, 0, 0], vol[0]),
                     "h_T": (res.log_h_draws[:, -1, 0], vol[-1])}
        else:
            res = tvp_var_fit(Y, **kwargs)
            pairs = {"Sigma": (res.Sigma_draws[:, 0, 0], Sigma)}
        pairs |= {"beta_1": (res.beta_draws[:, 0, 1], path[0][1]),
                  "beta_T": (res.beta_draws[:, -1, 1], path[-1][1]),
                  "intercept_1": (res.beta_draws[:, 0, 0], path[0][0]),
                  "Q_11": (res.Q_draws[:, 0, 0], Q[0, 0])}
        for name, (draws, true) in pairs.items():
            ranks.setdefault(name, []).append(int(np.sum(draws[::10] < true)))
    _assert_uniform_ranks(ranks, n_keep)


@pytest.mark.slow
def test_bvar_sv_is_calibrated():
    """One series, so that the Minnesota prior does not use the data: own lag N(1, 0.2^2)
    truncated to stationarity, and the documented priors of the volatility process."""
    rng = np.random.default_rng(22)
    T, lam, sd0, n_draws = 40, 0.2, 0.5, 200
    ranks: dict = {}
    for _ in range(200):
        b, phi = 1.0, 1.0
        while abs(b) >= 1.0:
            b = 1.0 + lam * rng.standard_normal()
        while abs(phi) >= 0.999:
            phi = 0.85 + math.sqrt(0.1) * rng.standard_normal()
        const, mu = sd0 * rng.standard_normal(), math.sqrt(10.0) * rng.standard_normal()
        var_h = 0.05 / rng.gamma(2.0)
        h = [mu + math.sqrt(var_h / (1.0 - phi ** 2)) * rng.standard_normal()]
        for _t in range(T - 1):
            h.append(mu + phi * (h[-1] - mu) + math.sqrt(var_h) * rng.standard_normal())
        y = [0.0]
        for t in range(T):
            y.append(const + b * y[-1] + math.exp(h[t] / 2.0) * rng.standard_normal())
        res = bvar_sv(np.array(y)[:, None], lags=1, n_draws=n_draws, n_burn=200, thin=4,
                      lambda1=lam, intercept_prior_std=sd0, n_chains=1,
                      seed=int(rng.integers(2 ** 31)))
        for name, (draws, true) in {
            "intercept": (res.beta_draws[:, 0, 0], const), "own lag": (res.beta_draws[:, 1, 0], b),
            "mu": (res.mu_draws[:, 0], mu), "phi": (res.phi_draws[:, 0], phi),
            "sigma_h": (res.sigma_h_draws[:, 0], math.sqrt(var_h)),
            "h_1": (res.h_draws[:, 0, 0], h[0]), "h_T": (res.h_draws[:, -1, 0], h[-1]),
        }.items():
            ranks.setdefault(name, []).append(int(np.sum(draws < true)))
    _assert_uniform_ranks(ranks, n_draws)

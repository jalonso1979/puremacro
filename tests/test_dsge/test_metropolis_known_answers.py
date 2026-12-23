"""Random-walk Metropolis samplers against exact means, variances and tail probabilities."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats

from puremacro.dsge.bayesian import estimate_dsge_bayesian
from puremacro.dsge.klein import BlanchardKahnError
from puremacro.dsge.priors import NormalPrior, UniformPrior
from puremacro.mcmc import multichain_ess, random_walk_metropolis


def _check(chains, mean, sd, tail_dist, limit=4.0):
    """z-scores of the mean, the variance and the 5 percent tails of (chains, draws)."""
    z = (chains - mean) / sd
    lo, hi = tail_dist.ppf([0.025, 0.975])
    for values, exact in ((z, 0.0), (z ** 2, 1.0),
                          (((chains < lo) | (chains > hi)).astype(float), 0.05)):
        se = values.std() / math.sqrt(multichain_ess(values))
        assert abs(values.mean() - exact) < limit * se, (values.mean(), exact, se)
    return (z ** 2).std() / math.sqrt(multichain_ess(z ** 2))


def test_metropolis_on_a_half_normal_and_a_correlated_normal():
    """Closed-form moments. The half-normal exercises rejection at a support bound."""
    half = stats.halfnorm
    runs = np.array([random_walk_metropolis(
        lambda x: -0.5 * float(x[0]) ** 2 if x[0] >= 0.0 else -np.inf, [1.0], [[1.5 ** 2]],
        20_000, seed=s, adapt_burnin=200)["chain"][:, 0] for s in range(4)])
    assert _check(runs, half.mean(), half.std(), half) < 0.05

    prec = np.linalg.inv(np.array([[1.0, 0.6], [0.6, 2.0]]))
    runs = np.array([random_walk_metropolis(
        lambda x: -0.5 * float(x @ prec @ x), np.zeros(2), 2.8 * np.linalg.inv(prec),
        20_000, seed=s, adapt_burnin=200)["chain"] for s in range(4)])
    assert _check(runs[:, :, 1], 0.0, math.sqrt(2.0), stats.norm(0.0, math.sqrt(2.0))) < 0.05


def _conjugate():
    y = np.random.default_rng(9).normal([0.4, -1.0], [0.5, 1.5], size=(30, 2))
    prec = 30 / np.array([0.25, 2.25]) + 1.0 / np.array([1.0, 4.0])
    mean = (y.sum(axis=0) / np.array([0.25, 2.25])) / prec
    priors = {"a": NormalPrior(0.0, 1.0), "b": NormalPrior(0.0, 2.0)}

    def loglik(theta):
        dev = (y - theta) / np.array([0.5, 1.5])
        return -0.5 * float(np.sum(dev ** 2))

    return loglik, priors, mean, prec ** -0.5


@pytest.mark.slow
def test_estimate_dsge_bayesian_on_a_conjugate_posterior():
    """Normal mean with a normal prior: the posterior is normal with known moments."""
    loglik, priors, mean, sd = _conjugate()
    res = estimate_dsge_bayesian(loglik, priors, n_draws=20_000, n_burn=1_000, n_chains=4, seed=3)
    np.testing.assert_allclose(res.mode, mean, atol=1e-4)
    np.testing.assert_allclose(res.mode_se, sd, rtol=1e-3)
    for i in range(2):
        assert _check(res.chains[:, :, i], mean[i], sd[i], stats.norm(mean[i], sd[i])) < 0.03


@pytest.mark.parametrize("units", [1e4, 1.0, 1e-3, 1e-4])
def test_the_standard_errors_at_the_mode_do_not_depend_on_the_units(units):
    """White noise with flat priors on its mean and standard deviation s: the mode is the
    sample mean and s, with standard errors s / sqrt(T) and s / sqrt(2 T). A step of 1e-4 in
    the parameters is longer than those for data in units of 1e-4, where the errors came out
    as nan, and is lost in rounding for data in units of 1e4, where they were 15 times too
    small."""
    n = 60
    y = units * (0.4 + 1.1 * np.random.default_rng(3).standard_normal(n))
    priors = {"mu": UniformPrior(-3.0 * units, 3.0 * units), "sd": UniformPrior(0.0, 5.0 * units)}

    def loglik(theta):
        return float(stats.norm(theta[0], theta[1]).logpdf(y).sum()) if theta[1] > 0 else -np.inf

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = estimate_dsge_bayesian(loglik, priors, initial_params=np.array([0.5, 1.0]) * units,
                                     n_draws=300, n_burn=100, n_chains=1, seed=0)
    exact = y.std() / np.sqrt([n, 2 * n])
    np.testing.assert_allclose(res.mode_se, exact, rtol=1e-3)
    np.testing.assert_allclose(res.mode, [y.mean(), y.std()], atol=1e-3 * exact[0])


def test_an_indeterminate_draw_is_rejected_not_fatal():
    """The Klein solver's own exception marks an infeasible draw, as in the SMC samplers;
    estimate_dsge_bayesian used to stop on it."""
    loglik, priors, mean, sd = _conjugate()
    cut = mean[0] + 0.3 * sd[0]

    def with_a_gap(theta):
        if theta[0] > cut:
            raise BlanchardKahnError("indeterminacy", 0, 1, np.array([0.5]))
        return loglik(theta)

    with pytest.warns(UserWarning, match="proposals inside the prior support .* had no likelihood"):
        res = estimate_dsge_bayesian(with_a_gap, priors, n_draws=400, n_burn=100, n_chains=1,
                                     seed=3)
    assert res.chains[:, :, 0].max() <= cut
    assert 0.05 < res.diagnostics["infeasible_share"] < 0.9
    assert res.acceptance_rate > 0.05

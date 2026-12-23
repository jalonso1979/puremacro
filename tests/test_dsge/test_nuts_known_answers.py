"""NUTS against targets whose moments and tails are known exactly.

Every reference value is a property of the target distribution (closed form through
``scipy.stats``) or a direct computation written here, never a number the sampler
produced. Each check is a z-score against the Monte Carlo error implied by the effective
sample size, with enough draws that a 5 percent error in a variance is detected.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats
from scipy.special import logsumexp

from puremacro.dsge.nuts import _build_tree, leapfrog, nuts_sample, nuts_step
from puremacro.mcmc import multichain_ess


def _gaussian(theta):
    return -0.5 * float(theta @ theta), -theta


def _logistic(theta):
    x = float(theta[0])
    return float(-x - 2.0 * np.logaddexp(0.0, -x)), np.array([-1.0 + 2.0 / (1.0 + math.exp(x))])


def _half_normal(theta):
    if theta[0] < 0.0:
        return -math.inf, np.zeros(1)
    return -0.5 * float(theta @ theta), -theta


def _beta_2_4(theta):
    x = float(theta[0])
    if not 0.0 < x < 1.0:
        return -math.inf, np.zeros(1)
    return math.log(x) + 3.0 * math.log1p(-x), np.array([1.0 / x - 3.0 / (1.0 - x)])


def _fixed_step_chains(target, start, eps, *, n_draws, n_chains=4, seed=0):
    """Chains of ``nuts_step`` at a fixed step size: no adaptation can hide a bias."""
    out = np.empty((n_chains, n_draws))
    for c, seq in enumerate(np.random.SeedSequence(seed).spawn(n_chains)):
        rng = np.random.default_rng(seq)
        theta = np.asarray(start, dtype=float)
        lp, grad = target(theta)
        for i in range(-50, n_draws):
            theta, lp, grad, *_ = nuts_step(
                theta, lp, grad, eps, target, np.ones(len(theta)), rng=rng)
            if i >= 0:
                out[c, i] = theta[0]
    return out


def _z(values, exact):
    """z-score of a chain average against its exact expectation."""
    return (values.mean() - exact) / (values.std() / math.sqrt(multichain_ess(values)))


def _assert_moments_and_tails(x, dist, limit=4.0):
    mean, var = dist.mean(), dist.var()
    lo, hi = dist.ppf(0.025), dist.ppf(0.975)
    scores = {
        "mean": _z(x, mean),
        "variance": _z((x - mean) ** 2, var),
        "tails": _z(((x < lo) | (x > hi)).astype(float), 0.05),
    }
    assert all(abs(z) < limit for z in scores.values()), scores
    # The Monte Carlo error is small enough for the z-scores to mean something: a 5
    # percent error in the variance is at least 2.5 standard errors.
    sq = (x - mean) ** 2
    assert sq.std() / math.sqrt(multichain_ess(sq)) < 0.02 * var


def test_tree_weights_are_the_unnormalised_phase_space_density():
    """Betancourt (2017, appendix A.2): the states of a trajectory are drawn with weights
    proportional to exp(-H). The sum over a subtree is recomputed here by brute force."""
    theta, p, eps = np.array([2.2]), np.array([0.4]), 1.1
    H0 = 0.5 * float(theta @ theta) + 0.5 * float(p @ p)
    state, log_w = (theta, p, -theta), []
    for _ in range(2):
        th, pp, lp, g = leapfrog(*state, eps, _gaussian, np.ones(1))
        state = (th, pp, g)
        log_w.append(H0 - (0.5 * float(th @ th) + 0.5 * float(pp @ pp)))
    # Starting in the tail, later states have lower energy, so some weights exceed one.
    assert max(log_w) > 0.1
    tree = _build_tree((theta, p, -theta), 1, 1, eps, H0, _gaussian, np.ones(1), 1000.0,
                       np.random.default_rng(0))
    assert tree.log_weight == pytest.approx(logsumexp(log_w), rel=1e-12)
    # Dual averaging, by contrast, does use the capped ratio min(1, exp(H0 - H)).
    assert tree.accept_sum == pytest.approx(sum(min(1.0, math.exp(w)) for w in log_w), rel=1e-12)


def test_a_distant_start_does_not_overflow_the_weights():
    """exp(H0 - H) overflows when the chain starts far in the tail; its log does not."""
    theta = np.array([60.0])                       # H0 - H reaches about 1800
    lp, grad = _gaussian(theta)
    rng = np.random.default_rng(3)
    with np.errstate(over="raise", invalid="raise"):
        for _ in range(20):
            theta, lp, grad, H, *_ = nuts_step(theta, lp, grad, 0.5, _gaussian, np.ones(1), rng=rng)
    assert np.isfinite(H) and abs(theta[0]) < 6.0


def test_standard_normal_variance_and_tails_at_a_large_step():
    """Exact values for N(0, 1): variance 1, P(|x| > 1.96) = 0.05. With the state weights
    capped at one the variance came out near 1.2 at this step size."""
    x = _fixed_step_chains(_gaussian, [0.0], 1.4, n_draws=8_000, seed=11)
    _assert_moments_and_tails(x, stats.norm)


@pytest.mark.parametrize("units", [2.0 ** -20, 2.0 ** 20])
def test_the_chain_does_not_depend_on_the_units_of_the_parameters(units):
    """Measured in other units the same target has the same chain, metric adaptation and
    chain starts included: exactly so when the units are a power of two, which floating
    point multiplies by without rounding. A variance used to be held above 1e-6, which cut
    the steps for the shocks of a model with data in decimals to a small fraction."""
    def run(scale):
        def target(theta):
            z = theta / (scale * np.array([1.0, 3.0]))
            return -0.5 * float(z @ z), -z / (scale * np.array([1.0, 3.0]))

        return nuts_sample(target, scale * np.array([0.5, -1.0]), n_draws=30, n_chains=2,
                           warmup=200, seed=0, mass_matrix_diag=scale ** 2 * np.array([2.0, 2.0]))

    base, other = run(1.0), run(units)
    np.testing.assert_allclose(other.draws / units, base.draws, rtol=1e-12)
    np.testing.assert_allclose(other.mass_matrix_diag / units ** 2, base.mass_matrix_diag,
                               rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("target, start, eps, dist", [
    (_gaussian, np.zeros(1), 0.3, stats.norm),
    (_gaussian, np.zeros(1), 0.9, stats.norm),
    (_gaussian, np.zeros(5), 1.4, stats.norm),
    (_logistic, np.zeros(1), 1.4, stats.logistic),
    (_logistic, np.zeros(1), 2.5, stats.logistic),
    (_half_normal, np.ones(1), 0.5, stats.halfnorm),
    (_half_normal, np.ones(1), 1.0, stats.halfnorm),
    (_beta_2_4, np.full(1, 0.3), 0.15, stats.beta(2, 4)),
])
def test_known_moments_across_targets_and_step_sizes(target, start, eps, dist):
    """Closed-form moments and quantiles from ``scipy.stats``, bounded supports included."""
    _assert_moments_and_tails(
        _fixed_step_chains(target, start, eps, n_draws=20_000, seed=29), dist)


@pytest.mark.slow
def test_adapted_sampler_on_a_correlated_gaussian():
    """The full driver, warmup included: covariance known by construction."""
    sd = np.array([0.1, 1.0, 5.0])
    corr = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, -0.3], [0.0, -0.3, 1.0]])
    cov = np.outer(sd, sd) * corr
    prec = np.linalg.inv(cov)
    mu = np.array([1.0, -2.0, 0.5])

    def target(theta):
        dev = theta - mu
        return -0.5 * float(dev @ prec @ dev), -prec @ dev

    res = nuts_sample(target, mu + 2.0 * sd, n_draws=10_000, n_chains=4, warmup=600, seed=5)
    for i in range(3):
        _assert_moments_and_tails(res.draws[:, :, i], stats.norm(mu[i], sd[i]))
    cross = (res.draws[:, :, 0] - mu[0]) * (res.draws[:, :, 1] - mu[1])
    assert abs(_z(cross, cov[0, 1])) < 4.0


def test_trajectories_stopped_by_a_prior_bound_are_not_divergences():
    """The energy error of a half-normal target at this step is tiny; about half of the
    transitions reach x < 0, where the density is zero, and used to be called divergent."""
    res = nuts_sample(_half_normal, np.ones(1), n_draws=2_000, n_chains=2, warmup=200, seed=1)
    diag = res.diagnostics
    assert diag["n_divergences"] == 0
    assert 0.2 < diag["support_exit_rate"] < 0.9
    assert res.draws.min() >= 0.0


def test_a_failing_integrator_is_still_a_divergence():
    """exp(-x^4) at a step far beyond stability: the energy error exceeds 1000."""
    def quartic(theta):
        return -float(theta[0] ** 4), -4.0 * theta ** 3

    res = nuts_sample(quartic, np.array([3.0]), n_draws=50, n_chains=1, warmup=0,
                      step_size=3.0, adapt_step_size=False, seed=2)
    assert res.diagnostics["n_divergences"] > 0
    assert res.diagnostics["support_exit_rate"] == 0.0


def test_saturated_trees_are_reported_against_the_cap_in_use():
    """20 dimensions at a small step need trajectories longer than 2^3 states."""
    res = nuts_sample(_gaussian, np.zeros(20), n_draws=100, n_chains=1, warmup=0,
                      step_size=0.05, adapt_step_size=False, max_tree_depth=3, seed=4)
    assert np.all(res.tree_depths == 3)
    assert res.diagnostics["max_tree_depth"] == 3
    assert res.diagnostics["max_tree_depth_hit_rate"] == 1.0


@pytest.mark.parametrize("init", [np.array([-1.0]), np.array([[1.0], [-1.0]])])
def test_a_start_outside_the_support_is_an_error(init):
    with pytest.raises(ValueError, match="starting point of chain"):
        nuts_sample(_half_normal, init, n_draws=10, n_chains=2, warmup=5)

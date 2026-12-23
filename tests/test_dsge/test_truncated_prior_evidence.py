"""Prior bounds and the marginal likelihood.

References: numerical integration of each prior density over its bounds, and the closed
form of ``log p(y)`` for a normal mean under a truncated normal prior,

    log p(y) = log N(y; m0 1, s^2 I + t0^2 11') + log P_post(bounds) - log P_prior(bounds),

which is Bayes' rule with the renormalised prior.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm

from puremacro.dsge import estimate_dsge
from puremacro.dsge.marginal import model_comparison
from puremacro.dsge.priors import (
    BetaPrior, GammaPrior, InvGammaPrior, NormalPrior, UniformPrior, WeibullPrior,
    log_prior_mass,
)
from puremacro.dsge.smc import smc_estimate
from puremacro.inference.smc import smc_sample
from puremacro.state_space import StateSpaceModel

_N, _S, _M0, _T0 = 30, 0.5, 0.0, 1.0
_LB = 0.6                                     # prior mass 1 - Phi(0.6) = 0.274


@pytest.mark.parametrize("prior", [
    NormalPrior(0.0, 1.0, lb=0.8),
    NormalPrior(0.0, 1.0, lb=-9.0, ub=-6.0),        # both bounds deep in one tail
    NormalPrior(0.3, 0.2),
    BetaPrior(0.5, 0.1, lb=0.5, ub=0.95),
    BetaPrior(0.2, 0.3, shift=-1.0, scale=2.0, lb=-0.2, ub=0.4),
    GammaPrior(1.0, 0.5, ub=1.2),
    GammaPrior(1.0, 0.3, shift=0.4, lb=0.6, ub=2.0),
    InvGammaPrior(0.5, 0.4, lb=0.3, ub=1.0),
    InvGammaPrior(0.5, 0.4, lb=0.3, ub=1.0, kind="type2"),
    WeibullPrior(1.0, 0.5, lb=0.5, ub=1.5),
    WeibullPrior(1.0, 0.3, shift=0.2, lb=0.7),
    UniformPrior(-1.0, 3.0),
])
def test_prior_mass_equals_the_integral_of_the_density_used(prior):
    lo = prior.lb if math.isfinite(prior.lb) else prior.mean - 12.0 * prior.std
    hi = prior.ub if math.isfinite(prior.ub) else prior.mean + 60.0 * prior.std
    mass, _ = quad(lambda x: float(prior.pdf(x)), lo, hi, points=[max(min(prior.mean, hi), lo)],
                   limit=400, epsabs=0.0, epsrel=1e-11)
    assert log_prior_mass({"x": prior})["x"] == pytest.approx(math.log(mass), abs=1e-7)


def _data():
    return np.random.default_rng(5).normal(1.2, _S, size=_N)


def _exact(y):
    """(log p(y) under the renormalised prior, log prior mass)."""
    cov = _S ** 2 * np.eye(_N) + _T0 ** 2 * np.ones((_N, _N))
    untruncated = multivariate_normal(np.full(_N, _M0), cov).logpdf(y)
    prec = _N / _S ** 2 + 1.0 / _T0 ** 2
    post_mean = (y.sum() / _S ** 2 + _M0 / _T0 ** 2) / prec
    log_mass = norm.logsf(_LB, _M0, _T0)
    return float(untruncated + norm.logsf(_LB, post_mean, prec ** -0.5) - log_mass), float(log_mass)


def _estimate(y, **kwargs):
    def observation_eq(params):
        return StateSpaceModel(T=np.zeros((1, 1)), Z=np.eye(1), Q=np.eye(1) * _S ** 2,
                               H=np.zeros((1, 1)), d=np.array([params["mu"]]))

    return estimate_dsge(
        pd.DataFrame({"y": y}), observation_eq=observation_eq,
        priors={"mu": NormalPrior(_M0, _T0, lb=_LB)}, observed_vars=["y"],
        initial_params={"mu": 0.9}, **(dict(n_draws=2_000, n_chains=1, burn_in=300) | kwargs))


@pytest.mark.filterwarnings("ignore:.*outside its declared support")
@pytest.mark.parametrize("method, tolerance", [("laplace", 1e-3), ("harmonic", 0.05)])
def test_evidence_with_and_without_the_omitted_prior_mass(method, tolerance):
    y = _data()
    exact, log_mass = _exact(y)
    res = _estimate(y)
    assert res.log_mdd(method, normalize_prior=True) == pytest.approx(exact, abs=tolerance)
    with pytest.warns(UserWarning, match=r"mass inside the bounds: mu 0\.274.*1\.294 log points"):
        as_before = res.log_mdd(method)
    assert as_before == pytest.approx(exact + log_mass, abs=tolerance)


@pytest.mark.filterwarnings("ignore:.*outside its declared support")
def test_model_comparison_passes_the_normalisation_on():
    y = _data()
    exact, log_mass = _exact(y)
    a, b = _estimate(y, seed=0), _estimate(y, seed=1, n_draws=1_000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = model_comparison({"a": a, "b": b}, normalize_prior=True)
    np.testing.assert_allclose(table["log_mdd"], exact, atol=1e-3)
    with pytest.warns(UserWarning, match="normalize_prior=True"):
        table = model_comparison({"a": a, "b": b})
    np.testing.assert_allclose(table["log_mdd"], exact + log_mass, atol=1e-3)


def test_bounds_that_cut_nothing_off_are_silent():
    from .test_posterior_evidence import _data as plain_data, _quiet_fit

    res = _quiet_fit(plain_data(), [1.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = res.log_mdd("laplace")
    assert res.log_mdd("laplace", normalize_prior=True) == plain


@pytest.mark.slow
def test_smc_evidence_is_the_one_under_the_renormalised_prior():
    """Both SMC samplers draw their first particles from the truncated prior, so their
    evidence is the renormalised one; the untruncated reading is 1.29 log points away."""
    y = _data()
    exact, log_mass = _exact(y)
    priors = {"mu": NormalPrior(_M0, _T0, lb=_LB)}

    def loglik(params):
        mu = params["mu"] if isinstance(params, dict) else float(params[0])
        return float(norm.logpdf(y, mu, _S).sum())

    def loglik_and_grad(theta):
        return loglik(theta), np.array([(y - theta[0]).sum() / _S ** 2])

    a = np.mean([smc_estimate(loglik, priors, n_particles=1_000, seed=s).mdd for s in range(4)])
    b = np.mean([smc_sample(loglik_and_grad, priors, n_particles=1_000, seed=s, mutation="hmc").log_mdd
                 for s in range(4)])
    assert a == pytest.approx(exact, abs=0.2)
    assert b == pytest.approx(exact, abs=0.2)
    assert abs(log_mass) > 1.2

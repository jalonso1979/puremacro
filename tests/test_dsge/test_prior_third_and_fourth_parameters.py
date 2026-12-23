"""PRIOR_P3 and PRIOR_P4 of an ``estimated_params`` block, against Dynare 7.2.

The reference log-densities and supports were computed with Dynare 7.2's own functions
under Octave 11: the hyperparameters from ``inverse_gamma_specification``,
``gamma_specification`` and ``weibull_specification``, the density from ``priordens(x,
shape, p6, p7, p3, p4)`` and the support from ``prior_bounds`` with ``prior_trunc = 0``.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import invgamma

from puremacro.dsge._estimated_params import parse_estimated_params
from puremacro.dsge.priors import (
    InvGammaPrior, _sample_prior, ensure_prior, grad_log_prior, log_prior_mass,
)
from puremacro.dsge.validation_scorecard import _compute_prior_moments

_DYNARE = [
    # (declaration after the name, {x: priordens(x)}, prior_bounds)
    ("inv_gamma_pdf, 0.1, 2, 0.05",
     {0.04: -math.inf, 0.06: -0.5885941787, 0.08: 3.192586453, 0.1: 2.226102712,
      0.5: -4.051891666}, (0.05, math.inf)),
    ("inv_gamma1_pdf, 0.6, 0.2, 0.3, 0.9",
     {0.35: -23.39533138, 0.5: 1.531341928, 0.7: 0.1168986979, 1.0: -1.923822775},
     (0.3, math.inf)),
    ("gamma_pdf, 0.5, 0.4, 0.1, 0.6",
     {0.3: 0.4162907319, 0.59: -0.3087092681, 0.61: -0.3587092681, 0.9: -1.083709268},
     (0.1, math.inf)),
    ("weibull_pdf, 1.0, 0.3, 0.2, 1.2",
     {0.5: -0.9479244754, 1.0: 0.2372844809, 1.3: -0.2458831329}, (0.2, math.inf)),
    # prior_bounds truncates the normal at P3 and P4; priordens does not renormalise it.
    ("normal_pdf, 0.2, 0.3, 0, 1", {0.5: -0.2149657289, -0.1: -math.inf, 1.1: -math.inf},
     (0.0, 1.0)),
]


def _prior(declaration):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*fourth prior parameter.*")
        ep = parse_estimated_params(
            f"estimated_params; g, {declaration}; end;", shocks=["e"], params=["g"])
    return ep.priors()["g"]


@pytest.mark.parametrize("declaration, density, bounds", _DYNARE)
def test_density_and_support_are_dynares(declaration, density, bounds):
    prior = _prior(declaration)
    assert (prior.lb, prior.ub) == bounds
    for x, expected in density.items():
        assert float(prior.logpdf(x)) == pytest.approx(expected, rel=1e-8, abs=1e-8)


@pytest.mark.parametrize("shape", ["inv_gamma_pdf", "inv_gamma2_pdf"])
def test_an_explicit_zero_is_the_bound(shape):
    """Dynare's prior_bounds returns P3 as the lower bound, 0 included. It matters for a
    shock to data in decimals: most of this prior lies between 0 and 2e-4."""
    prior = _prior(f"{shape}, 0.0002, 0.0002, 0")
    assert (prior.lb, prior.ub) == (0.0, math.inf)
    assert log_prior_mass({"g": prior})["g"] == pytest.approx(0.0, abs=1e-9)
    assert math.isfinite(float(prior.logpdf(8e-5)))


def test_the_shifted_type_2_inverse_gamma_has_the_declared_moments():
    """``x - P3 ~ InvGamma(nu/2, s/2)`` with ``nu = 4 + 2 (m/sd)^2`` and ``s = m (nu - 2)``,
    ``m = P1 - P3``, so that P1 is the mean of x. Dynare 7.2 has the same nu (8.5 here) but
    ``s = P1 (nu - 2)`` (3.9 instead of 1.95), which puts the mean at P1 + P3 = 0.9; with
    P3 = 0 the two agree. The declared mean is what the file asks for."""
    prior = _prior("inv_gamma2_pdf, 0.6, 0.2, 0.3")
    exact = invgamma(8.5 / 2.0, loc=0.3, scale=1.95 / 2.0)
    assert (exact.mean(), exact.std()) == pytest.approx((0.6, 0.2))
    for x in (0.35, 0.5, 0.7, 1.0):
        assert float(prior.logpdf(x)) == pytest.approx(exact.logpdf(x), rel=1e-10)
    # Dynare's formulas at P3 = 0: nu = 2 (2 + m^2/sd^2), s = 2 m (1 + m^2/sd^2).
    unshifted = _prior("inv_gamma2_pdf, 0.6, 0.2")
    s, nu = 2.0 * 0.6 * 10.0, 22.0
    for x in (0.5, 1.0):
        assert float(unshifted.logpdf(x)) == pytest.approx(
            invgamma(nu / 2.0, scale=s / 2.0).logpdf(x), rel=1e-10)


@pytest.mark.parametrize("kind", ["type1", "type2"])
def test_a_shifted_inverse_gamma_is_consistent_everywhere(kind):
    """The mean and standard deviation are those of the variable itself, checked by
    integrating the density; the gradient against differences of it; the sampler against
    the integrated moments."""
    prior = InvGammaPrior(0.6, 0.15, shift=0.3, kind=kind)
    assert prior.lb == 0.3
    pdf = lambda x: float(prior.pdf(x))                                   # noqa: E731
    moments = [quad(lambda x, k=k: x ** k * pdf(x), 0.3, np.inf, limit=300)[0] for k in range(3)]
    assert moments[0] == pytest.approx(1.0, abs=1e-8)
    assert moments[1] == pytest.approx(0.6, abs=1e-6)
    assert math.sqrt(moments[2] - moments[1] ** 2) == pytest.approx(0.15, abs=1e-4)
    assert log_prior_mass({"x": prior})["x"] == pytest.approx(0.0, abs=1e-10)

    h = 1e-6
    slope = (float(prior.logpdf(0.55 + h)) - float(prior.logpdf(0.55 - h))) / (2 * h)
    assert grad_log_prior({"x": 0.55}, {"x": prior})[0] == pytest.approx(slope, rel=1e-6)

    again = ensure_prior(prior.to_dict())
    assert float(again.logpdf(0.55)) == float(prior.logpdf(0.55))
    assert ensure_prior({"dist": "invgamma", "mean": 0.6, "std": 0.15, "shift": 0.3,
                         "kind": kind}).lb == 0.3

    draws = _sample_prior(prior, 40_000, np.random.default_rng(0))
    assert draws.min() > 0.3
    assert draws.mean() == pytest.approx(0.6, abs=5 * 0.15 / 200)
    cut = InvGammaPrior(0.6, 0.15, shift=0.3, kind=kind, lb=0.5, ub=0.7)
    inside = [quad(lambda x, k=k: x ** k * pdf(x), 0.5, 0.7)[0] for k in range(2)]
    cut_draws = _sample_prior(cut, 40_000, np.random.default_rng(1))
    assert 0.5 <= cut_draws.min() and cut_draws.max() <= 0.7
    assert cut_draws.mean() == pytest.approx(inside[1] / inside[0], abs=2e-3)
    assert log_prior_mass({"x": cut})["x"] == pytest.approx(math.log(inside[0]), abs=1e-8)
    _, _, mean, std, status, _ = _compute_prior_moments(cut, "x")
    assert status == "truncated_numerical"
    assert mean == pytest.approx(inside[1] / inside[0], abs=1e-6)


@pytest.mark.parametrize("shape", ["gamma_pdf", "inv_gamma_pdf", "inv_gamma2_pdf", "weibull_pdf"])
def test_a_fourth_parameter_without_a_meaning_is_reported(shape):
    with pytest.warns(UserWarning, match="fourth prior parameter.*is ignored.*LB and UB"):
        parse_estimated_params(f"estimated_params; g, {shape}, 0.5, 0.2, 0.1, 0.6; end;",
                               shocks=["e"], params=["g"])


def test_declared_bounds_still_truncate():
    """LB and UB are the way to cut a prior; they do not move it."""
    prior = _prior("0.3, 0.2, 0.9, inv_gamma_pdf, 0.6, 0.2")
    plain = _prior("inv_gamma_pdf, 0.6, 0.2")
    assert (prior.lb, prior.ub) == (0.2, 0.9)
    assert float(prior.logpdf(0.5)) == float(plain.logpdf(0.5))
    assert float(prior.logpdf(0.95)) == -math.inf

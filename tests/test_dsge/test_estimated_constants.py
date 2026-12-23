"""The mode search must respond to parameters that only move a steady state.

Reference: the exact Gaussian likelihood of a stationary AR(1) with a mean, plus
the prior densities, maximised here without any part of the DSGE code.
"""
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

from puremacro.dsge import load_mod, load_sw07_data
from puremacro.dsge.build import _make_observation_eq

SOURCE = """var infl; varexo e; parameters rho mu; rho = 0.55; mu = 0.7;
model{linear}; infl = (1-rho)*mu + rho*infl(-1) + e; end;
initval; infl = 0.7; end;
shocks; var e; stderr 0.4; end;
varobs infl;
estimated_params; rho, beta_pdf, 0.8, 0.1; mu, normal_pdf, 0.8, 0.3; stderr e, normal_pdf, 0.4, 0.1; end;
"""


def _data():
    return load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")[["infl"]]


def _exact_mode(y):
    a, b = (0.8 * (0.8 * 0.2 / 0.01 - 1), 0.2 * (0.8 * 0.2 / 0.01 - 1))

    def negative(v):
        rho, mu, s = v
        if not (0 < rho < 1 and s > 0):
            return 1e10
        x = y - mu
        ll = stats.norm.logpdf(x[0], scale=s / np.sqrt(1 - rho**2)) + stats.norm.logpdf(
            x[1:] - rho * x[:-1], scale=s).sum()
        return -(ll + stats.beta.logpdf(rho, a, b) + stats.norm.logpdf(mu, 0.8, 0.3)
                 + stats.norm.logpdf(s, 0.4, 0.1))

    fit = minimize(negative, [0.8, 0.8, 0.4], method="Nelder-Mead",
                   options=dict(xatol=1e-10, fatol=1e-12, maxiter=20_000, maxfev=20_000))
    return fit.x


@pytest.mark.parametrize("linear", ["(linear)", ""])
def test_the_default_search_finds_the_mode_of_a_constant(linear):
    data = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # A short chain: only the mode is of interest.
        fit = load_mod(SOURCE.format(linear=linear)).estimate(data, n_draws=20, burn_in=5, n_chains=1)
    exact = _exact_mode(data["infl"].to_numpy())
    assert abs(exact[1] - 0.8) > 0.05  # The data move the mean away from its prior.
    np.testing.assert_allclose([fit.mode[k] for k in ("rho", "mu", "SE_e")], exact, atol=2e-4)


def test_the_observation_constant_follows_the_smallest_step():
    model = load_mod(SOURCE.format(linear=""))
    equation = _make_observation_eq(model, model._estimated_params.specs, ["infl"])
    point = {"rho": 0.87, "mu": 0.8, "SE_e": 0.3}
    base = equation(point).d[0]
    for step in (1e-6, 1e-8, 1e-10):
        moved = equation({**point, "mu": 0.8 + step}).d[0]
        assert abs((moved - base) / step - 1) < 1e-4

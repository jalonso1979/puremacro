"""The mode search moves parameters that enter only the steady state.

The steady-state solver leaves an equation alone whose residual is within 1e-8, and L-BFGS-B
takes differences over 1e-8: up to 7.2 the derivative with respect to an intercept was zero, or
half of it, and the search could report the starting value as the mode. References: Dynare 7.2
on observed inflation, and closed forms for independent observations.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import load_mod
from puremacro.dsge.build import _make_observation_eq
from puremacro.dsge.dynare import _resolve_dynare_model
from puremacro.dsge.sw07_data import load_sw07_data

_INFLATION = """
var infl core;
varexo e_core e_temp;
parameters rho mu;
rho = 0.8; mu = 1;
model(linear); infl = mu + core + e_temp; core = rho * core(-1) + e_core; end;
steady_state_model; core = 0; infl = mu; end;
shocks; var e_core; stderr 0.1; var e_temp; stderr 0.1; end;
varobs infl;
estimated_params;
rho, 0.8, beta_pdf, 0.7, 0.15;
mu, 1, normal_pdf, 1, 1;
stderr e_core, 0.1, gamma_pdf, 0.1, 0.05;
stderr e_temp, 0.1, gamma_pdf, 0.1, 0.05;
end;
"""
# Dynare 7.2 on this file: estimation(mode_compute=4, mh_replic=0).
_DYNARE = {"rho": 0.87334338997611, "mu": 0.63900355650959,
           "SE_e_core": 0.096499718059895, "SE_e_temp": 0.079297796977526}
_DYNARE_LAPLACE = 40.248408054827


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def test_the_default_search_finds_the_mode_of_an_intercept():
    """Started at 1, ``mu`` was returned as 1."""
    data = load_sw07_data(first_obs="1984Q1")[["infl"]]
    res = _quiet(load_mod(_INFLATION).estimate, data, n_draws=10, n_chains=1, burn_in=5, seed=0)
    for name, value in _DYNARE.items():
        assert res.mode[name] == pytest.approx(value, abs=2e-4)
    assert res.log_mdd("laplace") == pytest.approx(_DYNARE_LAPLACE, abs=1e-3)


_LEVEL = """
var y z;
varexo e;
parameters m k;
m = 1; k = 0.3;
{model}
{steady}
shocks; var e; stderr 1; end;
varobs y;
estimated_params; m, 1, uniform_pdf, , , 0.1, 9; end;
"""
_LINEAR = "model(linear); y = m + e; z = k * z(-1) + y; end;"
_CASES = {
    "block": (_LINEAR, "steady_state_model; y = m; z = m / (1 - k); end;", lambda y: y.mean()),
    "no block": (_LINEAR, "initval; y = 1; z = 1.4; end; steady;", lambda y: y.mean()),
    "nonlinear": ("model; y = log(m) + e; z = exp(y) * z(-1)^k; end;",
                  "initval; y = 0; z = 1; end; steady;", lambda y: math.exp(y.mean())),
}


def _level_model(case):
    model, steady, _ = _CASES[case]
    return load_mod(_LEVEL.format(model=model, steady=steady))


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("step", [1e-9, 1e-8, 3e-8, 1e-5])
def test_the_steady_state_follows_a_small_change_of_a_parameter(case, step):
    """dy/dm = 1 and dz/dm = 1 / (1 - k) at m = 1, in both re-solves. The nonlinear model has
    y = log(m) and z = m ** (1 / (1 - k))."""
    model = _level_model(case)
    equation = _make_observation_eq(model, model._estimated_params.specs, ["y"])
    def drawn(m):
        equation({"m": m})
        return equation._last_solved

    for solve in (drawn, lambda m: _resolve_dynare_model(model, {"m": m})):
        up, down = solve(1.0 + step).steady_state, solve(1.0 - step).steady_state
        np.testing.assert_allclose((up - down)[["y", "z"]] / (2.0 * step), [1.0, 1.0 / 0.7], rtol=1e-5)


@pytest.mark.parametrize("case", _CASES)
def test_the_mode_of_a_level_is_the_sample_mean(case):
    """Independent observations around a level under a flat prior."""
    data = pd.DataFrame({"y": 1.7 + np.random.default_rng(4).standard_normal(80)})
    res = _quiet(_level_model(case).estimate, data, n_draws=5, n_chains=1, burn_in=2, seed=0)
    assert res.mode["m"] == pytest.approx(_CASES[case][2](data["y"]), rel=1e-6)


def test_the_search_reaches_the_mode_of_data_in_units_of_a_million():
    """A difference over 1e-8 is lost in rounding there: the search reported convergence at the
    starting values, 38 log points below the mode, with a warning. Under flat priors the mode
    is the sample mean and standard deviation, and the curvature has a closed form."""
    model = load_mod("""
    var y z; varexo e; parameters m; m = 1.1e6;
    model(linear); y = m + e; z = 0.3*z(-1) + y; end; steady_state_model; y = m; z = m/0.7; end;
    shocks; var e; stderr 1; end; varobs y;
    estimated_params; m, 1.1e6, uniform_pdf, , , 0, 1e8;
    stderr e, 7e5, uniform_pdf, , , 1e3, 1e8; end;""")
    data = pd.DataFrame({"y": 1e6 * (1.7 + np.random.default_rng(4).standard_normal(80))})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*accept_rate.*")
        res = model.estimate(data, n_draws=5, n_chains=1, burn_in=2, seed=0)
    n, mean, sd = len(data), float(data["y"].mean()), float(data["y"].std(ddof=0))
    assert res.mode["m"] == pytest.approx(mean, rel=1e-6)
    assert res.mode["SE_e"] == pytest.approx(sd, rel=1e-6)
    np.testing.assert_allclose(np.sqrt(np.diag(res.mode_hessian_inv)),
                               [sd / math.sqrt(n), sd / math.sqrt(2 * n)], rtol=1e-4)

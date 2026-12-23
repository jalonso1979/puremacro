"""A model that declares no shock variance: what each route uses, and says."""
from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import build_dynare, extended_path, load_mod, parse_mod, read_mod
from puremacro.dsge._mod_execution import ModExecutionError

LINEAR = """
var a b; varexo u v;
model; a = .6*a(-1) + u; b = .4*b(-1) + .5*a + v; end;
initval; a = 0; b = 0; end;
"""

# Brock-Mirman growth: deterministic steady state k = (alpha beta)^(1/(1-alpha)).
GROWTH = """
var c k a; varexo e; parameters alpha beta rho; alpha = .36; beta = .95; rho = .9;
model;
  1/c = beta/c(+1)*alpha*exp(a(+1))*k^(alpha-1);
  c + k = exp(a)*k(-1)^alpha;
  a = rho*a(-1) + e;
end;
steady_state_model; a = 0; k = (alpha*beta)^(1/(1-alpha)); c = k^alpha - k; end;
"""


def _run(text, how, **kwargs):
    if how == "read_mod":
        return read_mod(text).execute_mod_commands(**kwargs)
    return load_mod(text, order=1).execute_mod_commands(ordered=how == "ordered", **kwargs)


@pytest.mark.parametrize("how", ["read_mod", "ordered", "legacy"])
@pytest.mark.filterwarnings("ignore:forecast-error variance is zero")
def test_commands_of_a_file_without_shocks_use_zero_variance(how):
    # Dynare 7.2 prints a zero covariance of the shocks, zero variances and NaN
    # shares for this file, and stores no responses.
    with pytest.warns(UserWarning, match="declares no shock variance before this command"):
        result = _run(LINEAR + "stoch_simul(order=1, irf=5);", how).stoch_simul
    moments = result.theoretical_moments
    np.testing.assert_array_equal(moments.moments[["Std.Dev.", "Variance"]], 0.0)
    assert moments.fevd.isna().all().all()
    assert all(not np.any(path) for path in result.irfs.values())


@pytest.mark.parametrize("how", ["read_mod", "ordered", "legacy"])
@pytest.mark.filterwarnings("ignore:forecast-error variance is zero")
def test_second_order_mean_without_shocks_is_the_steady_state(how):
    with pytest.warns(UserWarning, match="declares no shock variance"):
        result = _run(GROWTH + "stoch_simul(order=2, irf=0);", how).stoch_simul
    capital = (.36 * .95) ** (1 / .64)
    np.testing.assert_allclose(result.theoretical_moments.moments.loc["k", "Mean"], capital, rtol=1e-12)
    np.testing.assert_array_equal(result.dr.ghs2, 0.0)


@pytest.mark.parametrize("how", ["read_mod", "ordered", "legacy"])
def test_sigma_argument_replaces_the_missing_declaration(how):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _run(LINEAR + "stoch_simul(order=1, irf=5);", how, sigma={"u": .5, "v": .1})
    np.testing.assert_allclose(
        result.stoch_simul.theoretical_moments.moments.loc["a", "Variance"], .25 / (1 - .36), rtol=1e-12)


def test_smoother_command_needs_variances():
    data = pd.DataFrame({"b": [0.1, 0.2, -0.1]})
    text = LINEAR.replace("model;", "varobs b; model;") + "calib_smoother;"
    with pytest.raises(ModExecutionError, match="needs shock variances"):
        read_mod(text).execute_mod_commands(data=data)
    with pytest.raises(ValueError, match="needs shock variances"):
        load_mod(text).execute_mod_commands(data=data)


def test_first_order_responses_keep_the_unit_innovation_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = load_mod(LINEAR)
        np.testing.assert_allclose(model.irf("u", 2)["a"], [1, .6, .36], atol=1e-14)
        assert read_mod(LINEAR).solve().states == ("a", "b")
    parsed = parse_mod(LINEAR)
    assert not parsed["shock_cov_declared"]
    np.testing.assert_array_equal(parsed["shock_cov"], np.eye(2))
    assert read_mod(LINEAR).shock_cov is None


@pytest.mark.parametrize("use", [
    lambda m: m.theoretical_moments(),
    lambda m: m.stoch_simul(order=1, irf=0),
    lambda m: m.stoch_simul(order=2, irf=0),
    lambda m: m.stoch_simul(order=3, irf=0),
    lambda m: m.solve(order=2),
    lambda m: m.solve(order=3),
    lambda m: m.fevd(),
    lambda m: m.fevd_result(),
    lambda m: m.simulate(10),
    lambda m: m.smoother(pd.DataFrame({"b": [0.1, 0.2, -0.1]}), varobs=["b"]),
    lambda m: m.forecast(4, varobs=["b"]),
    lambda m: m.shock_decomposition(pd.DataFrame({"b": [0.1, 0.2, -0.1]})),
    lambda m: m.particle_filter(pd.DataFrame({"b": [0.1, 0.2, -0.1]}), ["b"], n_particles=50),
    lambda m: m.conditional_forecast({"b": [0.1, 0.2]}, horizon=3),
], ids=["moments", "stoch1", "stoch2", "stoch3", "solve2", "solve3", "fevd", "fevd_result",
        "simulate", "smoother", "forecast", "decomposition", "particle", "conditional"])
def test_moments_on_undeclared_variances_are_announced(use):
    with pytest.warns(UserWarning, match="declares no variance for its shocks"):
        use(load_mod(LINEAR))


def test_a_partial_mapping_announces_the_shocks_left_at_one():
    # Var(a) = .25/.64 with sigma_u = .5; v has no declared size.
    model = load_mod(LINEAR)
    with pytest.warns(UserWarning, match=r"declares no variance for its shocks \['v'\]"):
        moments = model.stoch_simul(order=1, irf=0, sigma={"u": .5}).theoretical_moments.moments
    np.testing.assert_allclose(moments.loc["a", "Variance"], .25 / .64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.simulate(5, sigma={"u": .5})


def test_higher_order_loading_announces_undeclared_variances():
    def equations(lead, curr, lag, e, p):
        return [curr.x - .5 * lag.x - e.e, curr.q - curr.x**2]

    kwargs = dict(variables=["x", "q"], shocks=["e"], steady_state={"x": 0.0, "q": 0.0})
    for solve in (lambda: load_mod(GROWTH, order=2), lambda: build_dynare(equations, order=2, **kwargs),
                  lambda: build_dynare(equations, order=3, **kwargs)):
        with pytest.warns(UserWarning, match="declares no variance for its shocks"):
            solve()
    # An explicit identity is a declaration: same numbers, no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        declared = build_dynare(equations, order=2, shock_cov=np.eye(1), **kwargs)
        # E[x^2] = 1/(1 - .25).
        np.testing.assert_allclose(declared.ergodic_mean()["controls"]["q"], 4 / 3, rtol=1e-6)


def test_covariance_given_in_python_reaches_the_commands():
    cov = np.diag([.04, .01])
    text = LINEAR + "stoch_simul(order=1, irf=0); simul(periods=3);"
    for run in (lambda: load_mod(text, shock_cov=cov).execute_mod_commands(ordered=True),
                lambda: replace(read_mod(text), shock_cov=cov).execute_mod_commands()):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            moments = run().stoch_simul.theoretical_moments
        np.testing.assert_allclose(moments.moments.loc["a", "Variance"], .04 / .64, rtol=1e-12)


def test_extended_path_announces_the_unit_variances_it_draws_with():
    for load in (read_mod, load_mod):
        model = load(LINEAR)
        with pytest.warns(UserWarning, match="declares no variance for its shocks"):
            drawn = extended_path(model, periods=5, seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stated = extended_path(model, periods=5, seed=1, sigma=1.0)
            given = extended_path(model, periods=5, shocks=np.zeros((5, len(model.shocks))))
        np.testing.assert_array_equal(drawn.to_frame(), stated.to_frame())
        assert given.converged

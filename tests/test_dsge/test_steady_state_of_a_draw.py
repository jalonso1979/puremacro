"""The steady state at a draw depends on the draw alone, not on units or on earlier draws.

A growth model with closed-form steady state is solved with output of order 1, 1e6 and 1e12, and
a model with a unit root is evaluated at the same parameters between distant draws.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import build, load_mod
from puremacro.dsge._gradients import _steady_state_derivative
from puremacro.dsge.build import _make_observation_eq, _resolve_build_model
from puremacro.dsge.dynare import _resolve_dynare_model

_GROWTH = """
var c k a;
varexo e;
parameters alp bet del A rho;
alp = 0.33; bet = 0.99; del = 0.025; rho = 0.9; A = {A!r};
model;
1/c = bet*(1/c(+1))*(alp*A*exp(a(+1))*k^(alp-1) + 1 - del);
c + k = A*exp(a)*k(-1)^alp + (1-del)*k(-1);
a = rho*a(-1) + e;
end;
{steady}
shocks; var e; stderr 0.01; end;
varobs k;
estimated_params;
bet, 0.99, uniform_pdf, , , 0.95, 0.999;
stderr e, 0.01, uniform_pdf, , , 0.001, 0.1;
end;
"""
_BLOCK = """steady_state_model;
k = ((1/bet - 1 + del)/(alp*A))^(1/(alp-1)); c = A*k^alp - del*k; a = 0;
end;"""
_UNITS = [1.0, 1e6, 1e12]


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def _capital(unit, bet, alp=0.33, delta=0.025):
    """Steady-state consumption and capital when one unit of output is written as ``unit``."""
    k = ((1.0 / bet - 1.0 + delta) / alp) ** (1.0 / (alp - 1.0))
    return unit * (k**alp - delta * k), unit * k


def _growth_model(unit, block, **kwargs):
    c, k = _capital(unit, 0.99)
    steady = _BLOCK if block else f"initval; c = {c!r}; k = {k!r}; a = 0; end; steady;"
    return load_mod(_GROWTH.format(A=unit ** (1.0 - 0.33), steady=steady), **kwargs)


@pytest.mark.parametrize("block", [False, True], ids=["initval", "steady_state_model"])
@pytest.mark.parametrize("unit", _UNITS)
def test_the_steady_state_of_a_draw_is_exact_in_any_units(unit, block):
    """An absolute tolerance refused the draws of a model whose output is in millions."""
    model = _growth_model(unit, block)
    equation = _make_observation_eq(model, model._estimated_params.specs, ["k"])
    for bet in (0.99 + 1e-9, 0.99 + 1e-6, 0.9899, 0.985, 0.95):
        levels = pd.Series(dict(zip("ck", _capital(unit, bet))))
        assert float(equation({"bet": bet, "SE_e": 0.01}).d[0]) == pytest.approx(levels["k"], rel=1e-12)
        for solved in (_resolve_dynare_model(model, {"bet": bet}), model.solve(params={"bet": bet}),
                       _growth_model(unit, block, params={"bet": bet})):
            np.testing.assert_allclose(solved.steady_state[["c", "k"]], levels, rtol=1e-12)
            assert solved.steady_state["a"] == 0.0


@pytest.mark.parametrize("unit", _UNITS)
def test_the_derivative_of_the_steady_state_does_not_depend_on_units(unit):
    """dk/dbet = k / (1 - alp) / (1/bet - 1 + del) / bet**2."""
    model = _growth_model(unit, block=False)
    found = _steady_state_derivative(model, model._params, "bet", 1e-6)
    capital = _capital(unit, 0.99)[1] / (1.0 - 0.33) / (1.0 / 0.99 - 1.0 + 0.025) / 0.99**2
    assert found[list(model.variables).index("k")] == pytest.approx(capital, rel=1e-7)


@pytest.mark.parametrize("unit", _UNITS)
def test_a_model_written_as_a_function_is_solved_again_in_any_units(unit):
    """``build``: a change of 1e-10 in bet moves k by dk/dbet times that, and one of 0.04 is found."""
    def equations(xp, x, e, p):
        output = p.A * np.exp(x.a) * x.k**0.33
        return [1/x.c - p.bet/xp.c * (0.33*p.A*np.exp(xp.a)*xp.k**(0.33 - 1.0) + 0.975),
                x.c + xp.k - output - 0.975*x.k, xp.a - 0.9*x.a - e.e]

    c, k = _capital(unit, 0.99)
    model = build(equations, variables=["c", "k", "a"], states=["k", "a"], shocks=["e"],
                  params={"bet": 0.99, "A": unit ** (1.0 - 0.33)},
                  steady_state={"c": c, "k": k, "a": 0.0})
    for bet in (0.99 + 1e-10, 0.985, 0.95):
        solved = _resolve_build_model(model, {"bet": bet})
        np.testing.assert_allclose(solved.steady_state[["c", "k"]], _capital(unit, bet), rtol=1e-12)


def test_the_steady_state_follows_through_steady_state_terms():
    """r = 0.3*STEADY_STATE(y) + 0.2*y with y = m/(1 - b): dy/dm = 2 and dr/dm = 1. The levels
    that enter through ``STEADY_STATE()`` were left out, and dr/dm was 0.4."""
    model = load_mod("""
    var y r; varexo e; parameters m b; m = 2; b = 0.5;
    model; y = m + b*y(-1) + e; r = 0.3*STEADY_STATE(y) + 0.2*y; end;
    initval; y = 4; r = 2; end; steady; shocks; var e; stderr 1; end;""")
    np.testing.assert_allclose(_steady_state_derivative(model, model._params, "m", 1e-6), [2.0, 1.0])
    np.testing.assert_allclose(_resolve_dynare_model(model, {"m": 3.0}).steady_state, [6.0, 3.0], rtol=1e-14)


@pytest.mark.parametrize("block", [False, True], ids=["initval", "steady_state_model"])
def test_the_estimate_does_not_depend_on_units(block):
    """The density of data written in other units differs by the Jacobian, ``-T log(unit)``."""
    truth = load_mod(_GROWTH.format(A=1.0, steady=_BLOCK), params={"bet": 0.985})
    sample = truth.simulate(periods=120, seed=3)[["k"]] + truth.steady_state["k"]
    fits = {unit: _quiet(_growth_model(unit, block).estimate, unit * sample,
                         n_draws=4, n_chains=1, burn_in=2, seed=0) for unit in _UNITS}
    for unit, fit in fits.items():
        assert fit.log_post_mode + len(sample) * np.log(unit) == pytest.approx(
            fits[1.0].log_post_mode, abs=1e-3)
        assert fit.mode["bet"] == pytest.approx(fits[1.0].mode["bet"], abs=1e-5)
        assert fit.mode["SE_e"] == pytest.approx(fits[1.0].mode["SE_e"], rel=1e-3)
    assert abs(fits[1.0].mode["bet"] - 0.985) < 0.002


_TREND = """
var lz x y dy pi;
varexo ez ex ep;
parameters g rho pistar rp;
g = 0.5; rho = 0.8; pistar = 0.6; rp = 0.5;
model(linear);
lz = lz(-1) + ez; x = rho*x(-1) + ex; y = lz + x; dy = y - y(-1) + g;
pi = (1-rp)*pistar + rp*pi(-1) + 0.1*x + ep;
end;
{steady}
shocks; var ez; stderr 0.5; var ex; stderr 0.7; var ep; stderr 0.2; end;
varobs y pi;
estimated_params;
g, normal_pdf, 0.5, 0.2; rho, beta_pdf, 0.7, 0.1; pistar, normal_pdf, 0.6, 0.2;
stderr ez, inv_gamma_pdf, 0.5, 0.3; stderr ex, inv_gamma_pdf, 0.5, 0.3;
end;
"""
_TREND_STEADY = {
    "steady_state_model": "steady_state_model; lz = 3; x = 0; y = 3; dy = g; pi = pistar; end;",
    "initval": "initval; lz = 3; x = 0; y = 3; dy = g; pi = pistar; end; steady;",
}
_AT = {"g": 0.5, "rho": 0.8, "pistar": 0.7, "SE_ez": 0.5, "SE_ex": 0.7}


def _distant_draws(n):
    rng = np.random.default_rng(0)
    for _ in range(n):
        yield {**_AT, "g": rng.normal(0.5, 0.2), "rho": rng.beta(14, 6), "pistar": rng.normal(0.6, 0.2)}


@pytest.mark.parametrize("case", _TREND_STEADY)
def test_a_unit_root_keeps_its_level_whatever_was_evaluated_before(case):
    """The level a unit root leaves free wandered from draw to draw, thousands of units away."""
    model = _quiet(load_mod, _TREND.format(steady=_TREND_STEADY[case]))
    equation = _make_observation_eq(model, model._estimated_params.specs, ["y", "pi"])
    first = _quiet(equation, _AT).d.copy()
    np.testing.assert_allclose(first, [3.0, 0.7], rtol=1e-12)
    for draw in _distant_draws(12):
        np.testing.assert_allclose(_quiet(equation, draw).d, [3.0, draw["pistar"]], rtol=1e-12)
    np.testing.assert_array_equal(_quiet(equation, _AT).d, first)


def test_the_level_of_a_nonlinear_unit_root_stays_where_it_was_calibrated():
    """y = z*n with n = m**2 solved for: z stays at its calibrated 2, and y = 2*m**2."""
    source = """
    var y n z; varexo e; parameters m; m = 1.5;
    model; log(z) = log(z(-1)) + e; sqrt(n) = m; y = z*n; end;
    initval; z = 2; n = 2.25; y = 4.5; end; steady;
    shocks; var e; stderr 0.1; end; varobs y; estimated_params; m, normal_pdf, 1.5, 0.3; end;
    """
    model = _quiet(load_mod, source)
    equation = _make_observation_eq(model, model._estimated_params.specs, ["y"])
    for m in (1.5, 3.0, 0.4, 1.500001, 1.5):
        assert float(_quiet(equation, {"m": m}).d[0]) == pytest.approx(2.0 * m**2, rel=1e-10)
        assert _resolve_dynare_model(model, {"m": m}).steady_state["z"] == pytest.approx(2.0, rel=1e-12)


_TWO_UNITS = """
var y n a b; varexo e u; parameters rho th U; rho = 0.8; th = 0.5; U = {unit};
model; a = rho*a(-1) + e; b = th*b(-1) + u; y = U*exp(a); n = 0.33*exp(b + 0.3*a); end;
initval; a = 0; b = 0; y = {unit}; n = 0.33; end;
shocks; var e; stderr 0.01; var u; stderr 0.01; end;
varobs y n;
estimated_params; rho, beta_pdf, 0.7, 0.1; th, beta_pdf, 0.5, 0.1; end;
"""


def test_observables_in_very_different_units_are_not_singular():
    """Output in currency next to hours in fractions: two shocks, two series."""
    results = []
    for unit in (1.0, 1e8, 1e12):
        model = load_mod(_TWO_UNITS.format(unit=repr(unit)))
        data = model.simulate(periods=60, seed=1)[["y", "n"]] + model.steady_state[["y", "n"]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = model.estimate(data, n_draws=20, n_chains=1, burn_in=10, seed=0)
        results.append([fit.log_post_mode + 60 * np.log(unit), fit.mode["rho"], fit.mode["th"]])
    for log_post, *mode in results[1:]:
        assert log_post == pytest.approx(results[0][0], abs=1e-6)
        assert mode == pytest.approx(results[0][1:], abs=1e-4)


def test_redundant_observables_are_singular_in_any_units():
    text = _TWO_UNITS.replace("var y n a b", "var y n z a b").replace(
        "varobs y n", "varobs y n z").replace("n = 0.33; end;", "n = 0.33; z = 1.33; end;")
    text = text.replace("n = 0.33*exp(b + 0.3*a);", "n = 0.33*exp(b + 0.3*a); z = y/U + n;")
    for unit in (1.0, 1e10):
        model = load_mod(text.format(unit=repr(unit)))
        data = model.simulate(periods=60, seed=1)[["y", "n", "z"]] + model.steady_state[["y", "n", "z"]]
        with pytest.raises(ValueError, match="covariance of rank 2"):
            model.estimate(data, n_draws=20, n_chains=1, burn_in=10, seed=0)

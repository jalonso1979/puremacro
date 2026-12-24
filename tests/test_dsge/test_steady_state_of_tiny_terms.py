"""A steady state is judged by the size of the terms of each equation, on every route.

With high risk aversion marginal utility is 1e-9 or less, and an absolute tolerance of 1e-8
accepted any capital stock. The growth model used here has a closed form.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

from puremacro.dsge import (
    build, build_dynare, extended_path, find_steady_state, load_mod, model_diagnostics, read_mod,
    simulate_surprise_shocks,
)
from puremacro.dsge.build import SteadyStateError
from puremacro.dsge.markov_switching import _extract_from_mod_or_dag
from puremacro.dsge.steady import _steady_violation, steady

_ALPHA, _DELTA, _BETA = 0.36, 0.02, 0.985
_ORDERS = ("c k y r lam z", "z lam r y k c", "lam k z c r y")
_MODEL = """
var {order};
varexo e;
parameters alp bet del gam B;
alp = 0.36; bet = 0.985; del = 0.02; gam = {gam}; B = {B};
model;
lam = c^(-gam);
lam = bet*lam(+1)*(1 + r(+1) - del);
r = alp*y/k(-1);
y = B*exp(z)*k(-1)^alp;
k = y - c + (1 - del)*k(-1);
z = 0.9*z(-1) + e;
end;
{steady}
shocks; var e; stderr 0.01; end;
"""


def _exact(gam, B):
    r = 1.0 / _BETA - 1.0 + _DELTA
    k = (_ALPHA * B / r) ** (1.0 / (1.0 - _ALPHA))
    y = B * k**_ALPHA
    c = y - _DELTA * k
    return {"c": c, "k": k, "y": y, "r": r, "lam": c**-gam, "z": 0.0}


def _file(order, gam, B, factors):
    """The model with an ``initval`` whose levels are off by ``factors``."""
    exact = _exact(gam, B)
    start = {**exact, **{v: exact[v] * f for v, f in zip("cky", factors)}}
    start["lam"] = start["c"] ** -gam
    return _MODEL.format(order=order, gam=gam, B=B, steady="initval;\n" + "\n".join(
        f"{name} = {value!r};" for name, value in start.items()) + "\nend;")


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def _assert_exact(levels, gam, B):
    for name, value in _exact(gam, B).items():
        assert levels[name] == pytest.approx(value, rel=1e-6, abs=1e-9), name


@pytest.mark.parametrize("order", _ORDERS)
@pytest.mark.parametrize("gam, B", [(2.0, 3.0), (7.0, 6.0), (10.0, 3.0), (10.0, 6.0)])
def test_read_mod_steady_finds_the_capital_stock_when_marginal_utility_is_tiny(order, gam, B):
    # Marginal utility is 2e-3 in the first case and 1e-12, 1e-12 and 1e-17 in the others.
    rng = np.random.default_rng(11)
    for _ in range(8):
        text = _file(order, gam, B, 1.0 + rng.uniform(-0.3, 0.3, 3))
        _assert_exact(_quiet(read_mod(text).steady), gam, B)
        found = _quiet(find_steady_state, read_mod(text))
        _assert_exact(dict(zip(order.split(), found)), gam, B)


@pytest.mark.parametrize("order", _ORDERS)
@pytest.mark.parametrize("gam, B", [(7.0, 6.0), (10.0, 3.0)])
def test_the_solved_model_agrees_on_every_route(order, gam, B):
    text = _file(order, gam, B, (1.2, 0.8, 0.9))
    solved = _quiet(load_mod, text)
    _assert_exact(solved.steady_state, gam, B)
    _assert_exact(_quiet(read_mod(text).solve).steady_state, gam, B)
    _assert_exact(_quiet(solved.steady, {"gam": gam + 0.5}), gam + 0.5, B)
    _assert_exact(_quiet(solved.solve, params={"gam": gam + 0.5}).steady_state, gam + 0.5, B)
    moved = _quiet(solved.solve, params={"bet": 0.98}).steady_state
    r = 1.0 / 0.98 - 1.0 + _DELTA
    assert moved["k"] == pytest.approx((_ALPHA * B / r) ** (1.0 / (1.0 - _ALPHA)), rel=1e-6)


@pytest.mark.parametrize("algo", ["block", "hybr", "lm"])
@pytest.mark.parametrize("factors", [(1.13, 1.18, 1.16), (0.86, 1.17, 0.85), (0.79, 1.23, 1.11)])
def test_steady_does_not_stop_at_a_wrong_capital_stock(algo, factors):
    # From these guesses "hybr" and "lm" stopped with capital 8% to 150% off.
    order = _ORDERS[0]
    names = order.split()
    equations = read_mod(_file(order, 10.0, 6.0, (1.0, 1.0, 1.0)))
    exact = _exact(10.0, 6.0)
    start = {**exact, **{v: exact[v] * f for v, f in zip("cky", factors)}}
    start["lam"] = start["c"] ** -10.0
    levels, info = _quiet(
        steady, equations.compile_equations(), variables=names, guess=start, shocks=["e"],
        params=equations.parameter_values, solve_algo=algo)
    _assert_exact(dict(zip(names, levels)), 10.0, 6.0)
    assert info["converged"]


def _wrong_levels(gam, B):
    """Every equation holds but the Euler equation, which is off by 1e-13 or less."""
    exact = _exact(gam, B)
    k = 1.2 * exact["k"]
    y = B * k**_ALPHA
    c = y - _DELTA * k
    return {"c": c, "k": k, "y": y, "r": _ALPHA * y / k, "lam": c**-gam, "z": 0.0}


def test_a_wrong_steady_state_is_refused_when_its_euler_equation_has_tiny_terms():
    order = _ORDERS[0]
    wrong = _wrong_levels(10.0, 3.0)
    model = read_mod(_file(order, 10.0, 3.0, (1.0, 1.0, 1.0)))
    left = model.residuals(*[list(wrong.values())] * 3, [0.0])
    assert np.max(np.abs(left)) < 1e-12
    with pytest.raises(SteadyStateError, match="of the size of its terms"):
        build_dynare(model.compile_equations(), variables=order.split(), shocks=["e"],
                     params=model.parameter_values, steady_state=wrong)
    block = "steady_state_model;\n" + "\n".join(f"{k} = {v!r};" for k, v in wrong.items()) + "\nend;"
    text = _MODEL.format(order=order, gam=10.0, B=3.0, steady=block)
    with pytest.warns(UserWarning, match="of the size of its terms, which are tiny") as caught:
        solved = load_mod(text)
    # Dynare looks at the absolute residual and would go on.
    assert not any("Dynare stops here" in str(w.message) for w in caught)
    _assert_exact(solved.steady_state, 10.0, 3.0)


def _wrong_block(gam, B):
    """The model with a ``steady_state_model`` block that is wrong at the Euler equation only."""
    block = "steady_state_model;\n" + "\n".join(
        f"{k} = {v!r};" for k, v in _wrong_levels(gam, B).items()) + "\nend;"
    return _MODEL.format(order=_ORDERS[0], gam=gam, B=B, steady=block)


def test_the_other_checks_refuse_it_too():
    wrong = _wrong_levels(10.0, 3.0)
    model = read_mod(_file(_ORDERS[0], 10.0, 3.0, (1.0, 1.0, 1.0)))
    unchecked = _quiet(
        build_dynare, model.compile_equations(), variables=_ORDERS[0].split(), shocks=["e"],
        params=model.parameter_values, steady_state=wrong, check_steady_state=False)
    said = [str(finding) for finding in _quiet(model_diagnostics, unchecked).findings]
    assert any("does not solve" in text and "of the size of its terms" in text for text in said)

    def equations(xp, x, e, p):
        return [x.lam - x.c ** -p.gam,
                x.lam - p.bet * xp.lam * (1 + p.alp * xp.y / xp.k - p.dlt),
                x.y - p.B * np.exp(x.z) * x.k ** p.alp,
                xp.k - x.y + x.c - (1 - p.dlt) * x.k,
                xp.z - 0.9 * x.z - e.e]

    levels = {name: wrong[name] for name in ("lam", "c", "y", "k", "z")}
    setup = dict(variables=list(levels), states=["k", "z"], shocks=["e"],
                 params=dict(gam=10.0, bet=_BETA, alp=_ALPHA, dlt=_DELTA, B=3.0))
    with pytest.raises(SteadyStateError, match="of the size of its terms"):
        build(equations, steady_state=levels, **setup)
    exact = _exact(10.0, 3.0)
    solved = _quiet(build, equations, steady_state={name: exact[name] for name in levels}, **setup)
    assert solved.steady_state["k"] == pytest.approx(exact["k"], rel=1e-12)

    # A path that starts at rest does not take the block for its rest point.
    with pytest.warns(UserWarning, match="declared steady state does not satisfy the equations"):
        extended_path(read_mod(_wrong_block(10.0, 3.0)), periods=2, shocks=np.zeros((2, 1)), horizon=10)


def test_regime_switching_is_linearised_at_the_right_capital_stock():
    # The same file with the exact block gives the system to compare with.
    switching = "\nmarkov_switching; num_regimes=2; P=[[0.9,0.1],[0.1,0.9]]; param bet=[0.985,0.985]; end;\n"
    exact = "steady_state_model;\n" + "\n".join(
        f"{k} = {v!r};" for k, v in _exact(10.0, 3.0).items()) + "\nend;"
    found = _quiet(_extract_from_mod_or_dag, _wrong_block(10.0, 3.0) + switching)
    expected = _quiet(
        _extract_from_mod_or_dag, _MODEL.format(order=_ORDERS[0], gam=10.0, B=3.0, steady=exact) + switching)
    # Each equation is compared in its own units: those of the Euler equation are 1e-12.
    size = sum(np.abs(block[0]) for block in expected[:3]).max(axis=1)
    for matrices, reference in zip(found[:4], expected[:4]):
        assert np.all(np.abs(matrices[0] - reference[0]) <= 1e-5 * size[:, None])
    capital = _exact(10.0, 3.0)["k"]
    assert np.all(np.abs(found[4][0] - expected[4][0]) <= 1e-5 * size * capital)


@pytest.mark.parametrize("order", _ORDERS)
def test_paths_that_start_at_rest_use_the_right_capital_stock(order):
    # Both paths started with capital 3% too high.
    model = read_mod(_file(order, 10.0, 6.0, (1.1, 0.9, 1.0)))
    exact = _exact(10.0, 6.0)
    ahead = _quiet(extended_path, model, periods=3, shocks=np.zeros((3, 1)), horizon=10)
    np.testing.assert_allclose(np.asarray(ahead["k"], dtype=float), exact["k"], rtol=1e-6)
    surprise = _quiet(simulate_surprise_shocks, model, {"e": [0.0, 0.0]}, horizon=10)
    np.testing.assert_allclose(np.asarray(surprise["k"], dtype=float), exact["k"], rtol=1e-6)


def test_the_check_draws_no_random_numbers(monkeypatch):
    # Analytical routes use the check, and their results must not depend on a generator.
    def forbidden(*args, **kwargs):
        raise AssertionError("the check of a steady state drew random numbers")

    monkeypatch.setattr(np.random, "default_rng", forbidden)

    def static(y):
        return np.array([y[0] - 2.0, y[1] - y[0] ** 2])

    at = np.array([2.0, 4.0])
    assert np.max(_steady_violation(static, at, static(at), 1e-8)) == 0.0


def test_a_zero_with_rounding_and_a_typed_level_are_accepted():
    # z = 0.9*z holds at z = 1e-17, although its residual is a tenth of its terms.
    def persistence(y):
        return np.array([y[0] - 0.9 * y[0], y[1] - 3.0])

    at = np.array([1e-17, 3.0])
    assert np.max(_steady_violation(persistence, at, persistence(at), 1e-8)) < 1e-8

    # A price of 1.2346e-6 typed with five digits is within the tolerance and is not refused.
    def price(y):
        return np.array([y[0] - 1.23456789e-6, y[1] - 1.0])

    typed = np.array([1.2346e-6, 1.0])
    assert np.max(_steady_violation(price, typed, price(typed), 1e-8)) < 1e-8
    # One that is 5% away is not a rounding of it, whatever the tolerance on its residual.
    away = np.array([1.3e-6, 1.0])
    assert np.max(_steady_violation(price, away, price(away), 1e-6)) == pytest.approx(0.05, abs=0.001)


# ---------------------------------------------------------------------------
# The boundary of a perfect-foresight path
# ---------------------------------------------------------------------------
_EULER = {
    # Consumption in the Euler equation.
    "c": ("c k y z", "c^(-gam) = bet*c(+1)^(-gam)*(1 + alp*y(+1)/k - del);"),
    # Marginal utility as a variable; output also has a lead.
    "lam": ("c k y z lam", "lam = c^(-gam);\nlam = bet*lam(+1)*(1 + alp*y(+1)/k - del);"),
    # Marginal utility is the only variable with a lead, in an equation with tiny terms...
    "known": ("c k y z lam R", "lam = c^(-gam);\nlam = bet*lam(+1)*R;\nR = 1 + alp*B*exp(0.9*z)*k^(alp-1) - del;"),
    # ...and in one whose terms are of order one.
    "ratio": ("c k y z lam R", "lam = c^(-gam);\n1 = bet*lam(+1)/lam*R;\nR = 1 + alp*B*exp(0.9*z)*k^(alp-1) - del;"),
    # Consumption as a power of marginal utility, which has no value below zero.
    "power": ("c k y z lam", "c = lam^(-1/gam);\nlam = bet*lam(+1)*(1 + alp*y(+1)/k - del);"),
}
_PATH_MODEL = """
var {names};
varexo e;
parameters alp bet del gam B;
alp = 0.36; bet = 0.985; del = 0.02; gam = {gam}; B = {B};
model;
{euler}
y = B*exp(z)*k(-1)^alp;
k = y - c + (1 - del)*k(-1);
z = 0.9*z(-1) + e;
end;
"""
# Marginal utility is 4e-3, 4e-9, 2e-12 and 1e-17, and 2e-12 with output of a million.
_SIZES = [(2.0, 3.0), (5.0, 6.0), (7.0, 6.0), (10.0, 6.0), (2.0, 3000.0)]


def _point(gam, B, capital=1.0):
    """The levels that hold every equation but the Euler equation with capital at ``capital`` times its value."""
    k = capital * _exact(gam, B)["k"]
    y = B * k**_ALPHA
    c = y - _DELTA * k
    return {"c": c, "k": k, "y": y, "z": 0.0, "lam": c**-gam, "R": 1.0 + _ALPHA * y / k - _DELTA}


def _path_model(form, gam, B):
    names, euler = _EULER[form]
    return read_mod(_PATH_MODEL.format(names=names, euler=euler, gam=gam, B=B)), names.split()


def _rest_warnings(call, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(*args, **kwargs)
    return [str(w.message) for w in caught if "is not a rest point" in str(w.message)]


@pytest.mark.parametrize("form", list(_EULER))
@pytest.mark.parametrize("gam, B", _SIZES)
def test_perfect_foresight_warns_when_the_boundary_is_not_the_steady_state(form, gam, B):
    # The absolute residual of the Euler equation is below 1e-9 at any capital stock when
    # marginal utility is tiny, and the path then ended 20% away from the steady state in silence.
    from puremacro.dsge import solve_perfect_foresight

    model, names = _path_model(form, gam, B)
    exact = _point(gam, B)
    for boundary in (_point(gam, B, 1.2), {name: 1.2 * value for name, value in exact.items()}):
        end = {name: boundary[name] for name in names}
        told = _rest_warnings(solve_perfect_foresight, model, shocks={"e": [0.01]}, periods=40,
                              y_init=end, y_end=end)
        assert len(told) == 1, (form, gam, B)
        # The distance in the message is the true one.
        name, distance = re.search(r"'(\w+)' is about (\S+) away from rest", told[0]).groups()
        assert float(distance) == pytest.approx(abs(boundary[name] - exact[name]), rel=1e-2)


@pytest.mark.parametrize("form", list(_EULER))
@pytest.mark.parametrize("gam, B", _SIZES)
def test_perfect_foresight_is_silent_at_the_steady_state(form, gam, B):
    from puremacro.dsge import solve_perfect_foresight

    model, names = _path_model(form, gam, B)
    exact = _point(gam, B)
    for digits in (17, 6):
        end = {name: float(f"{exact[name]:.{digits - 1}e}") for name in names}
        assert not _rest_warnings(solve_perfect_foresight, model, shocks={"e": [0.01]}, periods=40,
                                  y_init=end, y_end=end), (form, gam, B, digits)


def test_a_file_whose_starting_values_or_block_are_wrong_is_reported_by_the_path_solver():
    from puremacro.dsge import solve_perfect_foresight

    wrong = _point(8.0, 6.0, 1.2)
    for block in ("initval", "steady_state_model"):
        text = _MODEL.format(order=_ORDERS[0], gam=8.0, B=6.0, steady=f"{block};\n" + "\n".join(
            f"{name} = {wrong.get(name, _ALPHA * wrong['y'] / wrong['k'])!r};"
            for name in _ORDERS[0].split()) + "\nend;")
        told = _rest_warnings(solve_perfect_foresight, read_mod(text), shocks={"e": [0.02]}, periods=40)
        assert len(told) == 1, block


def test_the_rolling_and_the_transition_solvers_report_the_same_boundary():
    from puremacro.dsge import solve_transition

    model, names = _path_model("c", 8.0, 6.0)
    wrong = {name: _point(8.0, 6.0, 1.2)[name] for name in names}
    right = {name: _point(8.0, 6.0)[name] for name in names}
    zeros = np.zeros((3, 1))
    assert _rest_warnings(extended_path, model, periods=3, horizon=20, shocks=zeros, y_init=right, y_ss=wrong)
    assert not _rest_warnings(extended_path, model, periods=3, horizon=20, shocks=zeros, y_init=right, y_ss=right)
    shocks = np.r_[0.01, np.zeros(39)][:, None]
    assert _rest_warnings(solve_transition, model, y_init=right, y_end=wrong, shocks=shocks)
    assert not _rest_warnings(solve_transition, model, y_init=right, y_end=right, shocks=shocks)


def test_a_boundary_next_to_zero_is_still_a_rest_point():
    # In deviations every term is tiny next to zero, and 1e-6 from rest is rest.
    from puremacro.dsge import solve_perfect_foresight

    model = read_mod("""
        var x p i; varexo e;
        model;
        x = x(+1) - (i - p(+1)) + e;
        p = 0.99*p(+1) + 0.1*x;
        i = 1.5*p + 0.5*x;
        end;
    """)
    for end in ([0.0, 0.0, 0.0], [1e-6, -2e-6, 1e-6], [1e-12, 1e-12, -1e-12]):
        assert not _rest_warnings(solve_perfect_foresight, model, shocks={"e": [0.01]}, periods=30,
                                  y_init=end, y_end=end), end
    assert _rest_warnings(solve_perfect_foresight, model, shocks={"e": [0.01]}, periods=30,
                          y_init=[0.0, 0.0, 0.0], y_end=[0.01, 0.0, 0.0])

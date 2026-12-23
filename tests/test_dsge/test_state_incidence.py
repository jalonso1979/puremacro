"""States are the variables the equations contain with a lag, in any units."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import build_dynare, load_mod, read_mod
from puremacro.dsge.steady import StructuralSingularityError, StructuralSingularityWarning

# w(-1) enters only in the product z*w(-1), whose derivative with respect to
# w(-1) is z = 0 at the steady state.
PRODUCT = """
var z w q; varexo e;
model; z = .8*z(-1) + e; w = z(+1); q = z*w(-1); end;
initval; z = 0; w = 0; q = 0; end;
shocks; var e; stderr .1; end;
"""


@pytest.mark.parametrize("command,variance", [
    ("stoch_simul(order=2, irf=3);", 0.0),
    ("stoch_simul(order=2, pruning, irf=3);", None),
    ("stoch_simul(order=3, irf=3);", None),
])
def test_command_route_keeps_a_lag_that_enters_only_nonlinearly(command, variance):
    # w(-1) = .8 z(-1), so q = w(-1)^2 + w(-1) e with Var(w) = .64 * .01/.36.
    # E[q] = Var(w); Var(q) = 2 Var(w)^2 + Var(w) Var(e). Dynare 7.2 prints
    # 0.01777778 and 0.00080988 for this file. At order 2 without pruning
    # Dynare reports first-order second moments, zero here.
    var_w = 0.64 * 0.01 / 0.36
    expected = 2 * var_w**2 + var_w * 0.01 if variance is None else variance
    result = read_mod(PRODUCT + command).execute_mod_commands().stoch_simul
    moments = result.theoretical_moments.moments.loc["q"]
    np.testing.assert_allclose(moments["Mean"], var_w, rtol=1e-10)
    np.testing.assert_allclose(moments["Variance"], expected, rtol=1e-10, atol=1e-18)
    # After an impulse of .1, q_t = z_t * .8 z_{t-1} = z_t^2 from t = 1 on.
    np.testing.assert_allclose(result.irfs["q_e"], [0, 0.08**2, 0.064**2, 0.0512**2], atol=1e-14)


@pytest.mark.parametrize("order", [2, 3])
def test_every_route_agrees_on_a_curvature_only_lag(order):
    spec = read_mod(PRODUCT)
    direct = spec.solve(order=order)
    through_first_order = load_mod(PRODUCT, order=1).solve(order=order)
    assert direct.state_names == through_first_order.state_names == ("z", "w")
    np.testing.assert_allclose(direct.ghxx, through_first_order.ghxx, atol=1e-14)


def _quadratic_lag(lead, curr, lag, shocks, p):
    return [curr.w - 0.5 * lag.w - shocks.e, curr.v - shocks.e, curr.y - lag.v**2 - lag.w]


QUADRATIC = dict(variables=["w", "v", "y"], shocks=["e"], steady_state=dict(w=0.0, v=0.0, y=0.0),
                 shock_cov=np.array([[0.09]]))


@pytest.mark.parametrize("order", [2, 3])
def test_stoch_simul_of_a_callable_keeps_a_curvature_only_lag(order):
    # y = e(-1)^2 + w(-1), so E[y] = Var(e) = 0.09.
    model = build_dynare(_quadratic_lag, **QUADRATIC)
    moments = model.stoch_simul(order=order, irf=0).theoretical_moments.moments
    np.testing.assert_allclose(moments.loc["y", "Mean"], 0.09, atol=1e-6)


def test_third_order_solution_reports_an_incomplete_explicit_list():
    with pytest.warns(UserWarning, match="through a second-order term"):
        build_dynare(_quadratic_lag, states=["w"], order=3, **QUADRATIC)


CHAIN = """
var a k; varexo e;
model; a = .8*a(-1) + e; k = .9*k(-1) + a(-1); end;
initval; a = 0; k = 0; end;
shocks; var e; stderr 1; end;
"""


@pytest.mark.parametrize("solve", [
    lambda states: load_mod(CHAIN, states=states),
    lambda states: read_mod(CHAIN).solve(states=states),
    lambda states: load_mod(CHAIN, order=2, states=states).first_order,
])
def test_explicit_states_must_list_every_lagged_variable(solve):
    with pytest.warns(UserWarning, match=r"leaves out \['a'\]"):
        solve(["k"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        complete = solve(["k", "a"])
    assert complete.states == ("k", "a")
    # k_t = .9 k_{t-1} + a_{t-1}, a_t = .8^t.
    np.testing.assert_allclose(complete.irf("e", 3)["k"], [0, 1, 1.7, 2.17], atol=1e-12)


def test_a_lag_with_a_zero_coefficient_is_a_state():
    # Dynare's M_.state_var is read from the equations, so it does not change
    # when a coefficient happens to be zero.
    source = """
    var x y; varexo e; parameters rho; rho = 0;
    model; x = rho*x(-1) + e; y = .5*y(-1) + x; end;
    shocks; var e; stderr 1; end;
    """
    model = load_mod(source)
    assert model.states == ("x", "y")
    np.testing.assert_allclose(model.irf("e", 2)["x"], [1, 0, 0], atol=1e-14)
    np.testing.assert_allclose(model.irf("e", 2)["y"], [1, 0.5, 0.25], atol=1e-14)


GROWTH = """
var Y g a; varexo e; parameters Ybar rho; Ybar = {unit}; rho = .9;
model; Y = Ybar*exp(a); g = Y/Y(-1) - 1; a = rho*a(-1) + e; end;
steady_state_model; a = 0; Y = Ybar; g = 0; end;
shocks; var e; stderr .01; end;
"""


@pytest.mark.filterwarnings("ignore::scipy.linalg.LinAlgWarning")
@pytest.mark.filterwarnings("ignore:Input .a. has an eigenvalue pair:RuntimeWarning")
@pytest.mark.parametrize("unit", [1.0, 1e11, 1e13])
def test_growth_rate_does_not_depend_on_the_unit_of_the_level(unit):
    # g = exp(d) - 1 with d = a - a(-1), Var(d) = v = 2 s^2/(1 + rho).
    model = load_mod(GROWTH.format(unit=unit))
    v = 2e-4 / 1.9
    np.testing.assert_allclose(model.irf("e", 3, 0.01)["g"], [0.01, -1e-3, -9e-4, -8.1e-4], rtol=1e-9)
    np.testing.assert_allclose(model.theoretical_moments().moments.loc["g", "Std.Dev."], v**0.5, rtol=1e-9)
    for order in (2, 3):
        moments = model.stoch_simul(order=order, irf=0).theoretical_moments.moments.loc["g"]
        # Second-order mean: E[d^2]/2.
        np.testing.assert_allclose(moments["Mean"], v / 2, rtol=1e-9)
        # Third order: Var(d + d^2/2 + d^3/6) = v + v^2/2 + v^2 + 15 v^3/36.
        expected = v if order == 2 else v + 1.5 * v**2 + 15 * v**3 / 36
        np.testing.assert_allclose(moments["Variance"], expected, rtol=1e-6 if order == 3 else 1e-9)


# Brock-Mirman capital measured in units of 1/s: k/s = alpha*beta*exp(a)*(k(-1)/s)^alpha.
BROCK_MIRMAN = """
var c k a; varexo e; parameters alpha beta rho s; alpha = .36; beta = .95; rho = .9; s = {unit};
model;
  1/c = beta/c(+1)*alpha*exp(a(+1))*(k/s)^(alpha-1);
  c + k/s = exp(a)*(k(-1)/s)^alpha;
  a = rho*a(-1) + e;
  {extra}
end;
initval; a = 0; k = {guess}; c = .4; {extra_guess} end;
shocks; var e; stderr .01; end;
"""


def _brock_mirman(unit, extra="", extra_guess="", names=""):
    level = (0.36 * 0.95) ** (1 / 0.64)
    text = BROCK_MIRMAN.format(unit=repr(unit), guess=repr(1.05 * unit * level),
                               extra=extra, extra_guess=extra_guess)
    return text.replace("var c k a;", f"var c k a {names};")


@pytest.mark.parametrize("unit", [1e-9, 1e-6, 1.0, 1e6, 1e8, 1e12])
def test_model_is_solved_and_diagnosed_alike_in_any_unit(unit, tmp_path):
    source = _brock_mirman(unit)
    model = load_mod(source)
    # Closed form (log utility, full depreciation): c = (1-alpha beta) exp(a) (k(-1)/s)^alpha,
    # so dc on impact is c * e.
    level = (0.36 * 0.95) ** (1 / 0.64)
    consumption = (1 - 0.36 * 0.95) * level**0.36
    np.testing.assert_allclose(model.irf("e", 1)["c"].iloc[0], consumption, rtol=1e-7)
    np.testing.assert_allclose(model.irf("e", 1)["k"].iloc[0], unit * level, rtol=1e-7)
    report = model.model_diagnostics()
    assert report.passed, report.findings
    path = tmp_path / "bm.mod"
    path.write_text(source)
    assert pm.load(path).diagnose().passed


@pytest.mark.parametrize("unit", [1.0, 1e8])
def test_singular_model_is_still_reported_in_large_units(unit):
    # p and q enter one equation, and the second repeats it.
    source = _brock_mirman(unit, extra="p + q = k; 2*p + 2*q = 2*k;", names="p q",
                           extra_guess="p = 1; q = 1;")
    with pytest.raises((StructuralSingularityError, np.linalg.LinAlgError, ValueError)):
        load_mod(source)


@pytest.mark.filterwarnings("ignore:Klein solution:RuntimeWarning")
@pytest.mark.parametrize("law", ["Y = Y(-1) + s*e;", "Y = .7*Y(-1) + .3*Y + s*e;", "log(Y) = log(Y(-1)) + e;"])
@pytest.mark.parametrize("unit", [1.0, 1e8, 1e12])
def test_unit_root_law_is_recognised_in_any_unit(law, unit):
    # The level cancels in the steady state, up to rounding in the unit of Y;
    # that rounding must not be taken for an equation that determines Y.
    source = f"""
    var Y c; varexo e; parameters s; s = {unit!r};
    model; {law} c = Y/s; end;
    initval; Y = {2.3 * unit!r}; c = 2.3; end;
    shocks; var e; stderr .01; end;
    """
    with pytest.warns(StructuralSingularityWarning):
        model = load_mod(source)
    impact = {"Y =": 1.0, "log": 2.3}[law[:3]] / (.7 if ".7*" in law else 1.0)
    np.testing.assert_allclose(model.irf("e", 2)["c"], impact, rtol=1e-8)


# A currency variable feeds a rate and nothing feeds back.
RECURSIVE = """
var G r; varexo eg er; parameters s; s = {unit!r};
model; G = {a}*G(-1) + eg; r = .5*r(-1) + .01*G/s + er; end;
initval; G = 0; r = 0; end;
shocks; var eg; stderr {size!r}; end;
"""


@pytest.mark.filterwarnings("ignore:parse_mod. the shocks; block declares no variance")
@pytest.mark.parametrize("a", [.8, .5])
@pytest.mark.parametrize("unit", [1.0, 1e9, 1e11, 1e13])
def test_large_variable_can_feed_a_small_one_without_feedback(unit, a):
    model = load_mod(RECURSIVE.format(unit=unit, a=a, size=.01 * unit))
    # r_h = .01 * .01 * sum_i a^i .5^(h-i) after an impulse of .01 units of G.
    expected = [1e-4 * sum(a**i * .5 ** (h - i) for i in range(h + 1)) for h in range(5)]
    np.testing.assert_allclose(model.irf("eg", 4, .01 * unit)["r"], expected, rtol=1e-12)
    # Var(r) of an AR(2) with roots a and .5 (Hamilton 1994, eq. 3.4.30) and
    # innovation standard deviation 1e-4.
    p1, p2 = a + .5, -a * .5
    variance = 1e-8 * (1 - p2) / ((1 + p2) * ((1 - p2) ** 2 - p1**2))
    moments = model.theoretical_moments().moments
    np.testing.assert_allclose(moments.loc["r", "Variance"], variance, rtol=1e-10)


def test_every_equation_can_be_written_in_large_units():
    # Every coefficient is tiny next to the identities that carry the states,
    # although the units differ by no more than 1e5. The reference is the same
    # recursion in units of 1: x_h = A0^-1 (A x_{h-1} + e).
    unit = np.array([1e11, 1e6, 1e8, 1e6, 1e6])
    current = np.eye(5)
    current[4] = [.25, -.125, 0, -.375, 1]
    lagged = np.diag([.3, .1, .5, .6, .6])
    lagged[0, 3:], lagged[1, 2], lagged[2, 3], lagged[4, 0] = [.1, -.2], -.2, -.2, .1
    rows = [
        " + ".join([*(f"({current[i, j]:.17g})*x{j}/{unit[j]:.17g}" for j in range(5)),
                    *(f"({-lagged[i, j]:.17g})*x{j}(-1)/{unit[j]:.17g}" for j in range(5))]) + f" = e{i};"
        for i in range(5)
    ]
    model = load_mod(
        "var x0 x1 x2 x3 x4; varexo e0 e1 e2 e3 e4; model; " + " ".join(rows)
        + " end; steady_state_model; " + " ".join(f"x{i} = 0;" for i in range(5)) + " end; shocks; "
        + " ".join(f"var e{i}; stderr 1;" for i in range(5)) + " end;")
    response = np.linalg.inv(current)
    for h in range(4):
        got = np.column_stack([model.irf(f"e{j}", 3)[[f"x{i}" for i in range(5)]].iloc[h] for j in range(5)])
        np.testing.assert_allclose(got / unit[:, None], response, atol=1e-10)
        response = np.linalg.solve(current, lagged @ response)


# The textbook growth model with every quantity in levels: nothing in the
# equations is normalised by the unit, so rounding in c + k = y + (1-delta) k(-1)
# grows with it.
LEVELS = """
var y c k a; varexo e; parameters alpha beta delta rho Z;
alpha = .33; beta = .99; delta = .025; rho = .95; Z = {scale!r};
model; 1/c = beta/c(+1)*(alpha*y(+1)/k + 1 - delta); y = Z*exp(a)*k(-1)^alpha;
  c + k = y + (1-delta)*k(-1); a = rho*a(-1) + e; end;
{start}
shocks; var e; stderr .01; end;
stoch_simul(order=1, irf=0);
"""
ANALYTIC = """steady_state_model; a = 0; k = (alpha*beta*Z/(1-beta*(1-delta)))^(1/(1-alpha));
y = {factor}*Z*k^alpha; c = Z*k^alpha - delta*k; end;"""


def _levels(unit):
    """Z that puts output in units of 1/``unit``, and the exact steady state."""
    scale = float(unit ** (1 - .33))
    k = (.33 * .99 * scale / (1 - .99 * .975)) ** (1 / (1 - .33))
    y = scale * k**.33
    return scale, {"y": y, "c": y - .025 * k, "k": k, "a": 0.0}


@pytest.mark.filterwarnings("ignore::scipy.linalg.LinAlgWarning")
@pytest.mark.parametrize("unit", [1.0, 1e9, 3e10, 2e11, 1e12, 7e12])
def test_growth_model_in_levels_is_accepted_in_any_unit(unit, tmp_path):
    scale, exact = _levels(unit)
    text = LEVELS.format(scale=scale, start=ANALYTIC.format(factor=1))
    path = tmp_path / "levels.mod"
    path.write_text(text)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = read_mod(text)
        solved = [load_mod(text, order=1), spec.solve()]
        levels = [m.steady_state for m in solved] + [solved[0].steady(), spec.steady()]
        run = spec.execute_mod_commands().stoch_simul.theoretical_moments.moments
        assert solved[0].model_diagnostics().passed
        assert pm.load(path).diagnose().passed
    # Rounding in the levels is not a block that fails to solve the model.
    assert not [str(w.message) for w in caught if "steady_state_model" in str(w.message)]
    for values in levels:
        np.testing.assert_allclose([values[v] for v in exact], list(exact.values()), rtol=1e-11, atol=1e-12)
    # Responses in percent do not depend on the unit; dy/y = e on impact.
    reference = load_mod(LEVELS.format(scale=1.0, start=ANALYTIC.format(factor=1)), order=1)
    for model in solved:
        percent = model.irf("e", 8, .01) / model.steady_state
        np.testing.assert_allclose(percent["y"].iloc[0], .01, rtol=1e-9)
        np.testing.assert_allclose(
            percent[["y", "c", "k"]],
            (reference.irf("e", 8, .01) / reference.steady_state)[["y", "c", "k"]], rtol=1e-7)
    np.testing.assert_allclose(run.loc["y", "Mean"], exact["y"], rtol=1e-11)


@pytest.mark.parametrize("unit", [1.0, 1e9, 1e12])
@pytest.mark.parametrize("old,new", [
    ("y = 1*Z", "y = (1 + 1e-5)*Z"),   # output is one part in 100,000 too high
    ("1/(1-alpha));", "1/(1-alpha))*1.01;"),   # only the Euler equation fails, whose terms are 1/c
])
def test_wrong_analytical_block_is_reported_in_any_unit(unit, old, new):
    scale, exact = _levels(unit)
    text = LEVELS.format(scale=scale, start=ANALYTIC.format(factor=1).replace(old, new))
    with pytest.warns(UserWarning, match="steady_state_model block does not solve the model"):
        model = load_mod(text, order=1)
    with pytest.warns(UserWarning, match="does not solve the model: equation 'equation "):
        again = model.steady()
    for values in (model.steady_state, again):
        np.testing.assert_allclose([values[v] for v in "yck"], [exact[v] for v in "yck"], rtol=1e-7)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("unit", [1.0, 1e6, 1e9, 1e12])
def test_numerical_steady_state_in_levels(unit):
    # 1/c is far below any absolute tolerance once c is large, so an Euler
    # equation can look solved at the wrong capital stock.
    scale, exact = _levels(unit)
    for factors in ((1.1, 1.1, 1.1), (.99, .75, 1.14), (1.04, 1.07, .7), (.98, .69, 1.43)):
        guess = "".join(f"{v} = {f * exact[v]!r}; " for v, f in zip("yck", factors))
        text = LEVELS.format(scale=scale, start=f"initval; a = 0; {guess} end;")
        for levels in (load_mod(text, order=1).steady_state, read_mod(text).steady()):
            np.testing.assert_allclose(
                [levels[v] for v in "yck"], [exact[v] for v in "yck"], rtol=1e-7)


@pytest.mark.filterwarnings("ignore:Klein solution:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:klein_solve. 1 generalised:RuntimeWarning")
def test_a_unit_root_law_holds_at_a_level_where_it_rounds():
    # .7*Y + .3*Y differs from Y in the last place at some levels. The level
    # then cancels from the derivative of the equation, not from its rounding.
    level = next(x for x in np.linspace(2e12, 3e12, 200) if abs(x - (.7 * x + .3 * x)) > 1e-4)
    text = f"""var Y c; varexo e; parameters s; s = {float(level)!r};
    model; Y = .7*Y(-1) + .3*Y + s*e; c = Y/s; end;
    steady_state_model; Y = s; c = 1; end; shocks; var e; stderr .01; end;"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        models = [load_mod(text), read_mod(text).solve()]
    assert not [w for w in caught if "steady_state_model" in str(w.message)]
    for model in models:
        assert model.steady_state["Y"] == level
        np.testing.assert_allclose(model.irf("e", 2)["c"], 1 / .7, rtol=1e-8)


def test_rounding_in_a_coefficient_does_not_decide_the_scales():
    """Zero inflation leaves derivatives of 1e-14 where the exact value is zero.

    They say nothing about units. Read as coefficients they moved whole
    equations by factors of 1e4 and an ordinary model could not be solved.
    """
    from puremacro.dsge.dynare import _equilibration

    rng = np.random.default_rng(3)
    exact = np.where(rng.random((8, 8)) < 0.4, rng.uniform(0.3, 3.0, (8, 8)), 0.0) + np.eye(8)
    noisy = np.where((exact == 0.0) & (rng.random((8, 8)) < 0.3), 2e-14, exact)
    assert _equilibration(exact) == _equilibration(noisy) == (None, None)

    # The same system with some variables and equations in other units: the
    # scales undo them with and without the rounding, up to a factor of a few.
    units, sizes = 10.0 ** rng.integers(-9, 10, 8), 10.0 ** rng.integers(-6, 7, 8)
    for system in (exact, noisy):
        distorted = sizes[:, None] * system * units
        rows, cols = _equilibration(distorted)
        size = np.abs(rows[:, None] * distorted * cols)[exact != 0.0]
        assert 0.01 < size.min() and size.max() < 100.0


def test_new_keynesian_model_with_habits_and_zero_inflation_solves():
    # The price equation loads on c with terms in (pi - 1), which is rounding at
    # pi = 1. In deviations the model is linear in the habit stock, and the root
    # of a(-1) is rho.
    model = load_mod("""
    var c n pi i w a; varexo e_a;
    parameters bet h chi eta phi eps rho;
    bet = 0.98; h = 0.6; chi = 1.2; eta = 1.5; phi = 20; eps = 5; rho = 0.7;
    model;
      1/(c - h*c(-1)) = bet/(c(+1) - h*c)*i/pi(+1);
      phi*pi*(pi - 1) = bet*phi*(c - h*c(-1))/(c(+1) - h*c)*pi(+1)*(pi(+1) - 1) + n*a*(1 - eps + eps*w/a);
      chi*n^eta*(c - h*c(-1)) = w;
      a*n = c + phi/2*(pi - 1)^2;
      log(a) = rho*log(a(-1)) + e_a;
      i = 1/bet*pi^1.5;
    end;
    initval; a = 1; pi = 1; i = 1/bet; n = 0.9; c = 0.9; w = 0.8; end;
    shocks; var e_a; stderr 0.01; end;
    """)
    # Steady state by hand: w = (eps-1)/eps and chi*(1-h)*n^(1+eta) = w with c = n.
    n = (0.8 / (1.2 * 0.4)) ** (1 / 2.5)
    assert model.steady_state["n"] == pytest.approx(n, rel=1e-10)
    # Every linearised equation holds along the response, with a numerical derivative-free check.
    path = model.irf("e_a", size=1e-5, horizon=12)
    ss = model.steady_state
    x = {v: np.concatenate([[ss[v]], ss[v] + path[v].to_numpy()]) for v in model.variables}
    c, y, pi, i, a = (x[v] for v in ("c", "n", "pi", "i", "a"))
    euler = 0.98 * (c[1:-1] - 0.6 * c[:-2]) / (c[2:] - 0.6 * c[1:-1]) * i[1:-1] / pi[2:] - 1.0
    goods = a[1:] * y[1:] - c[1:] - 10.0 * (pi[1:] - 1.0) ** 2
    assert np.max(np.abs(euler)) < 1e-8 and np.max(np.abs(goods)) < 1e-8

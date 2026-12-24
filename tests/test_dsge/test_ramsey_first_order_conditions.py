"""ramsey_model solves the planner's own steady state and linearises there.

References: closed forms (Brock and Mirman 1972, a static problem), Dynare 7.2 for a
New Keynesian economy with habit, and the linear-quadratic commitment solver for
problems that both can state.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

from puremacro.dsge.build import SteadyStateError
from puremacro.dsge.dynare import build_dynare, load_mod
from puremacro.dsge.policy import lq_commitment
from puremacro.dsge.ramsey import ramsey_model

# ---------------------------------------------------------------------------
# Nonlinear planner problems
# ---------------------------------------------------------------------------

ALPHA, BET, RHO = 0.36, 0.95, 0.8
BROCK_MIRMAN = f"""
var c k z; varexo e; parameters alpha bet rho;
alpha = {ALPHA}; bet = {BET}; rho = {RHO};
model;
  k = exp(z)*k(-1)^alpha - c;
  z = rho*z(-1) + e;
end;
{{steady}}
shocks; var e; stderr 0.02; end;
"""


@pytest.mark.parametrize("steady", [
    "",
    "initval; k = 0.3; c = 0.2; end;",
    "steady_state_model; z = 0; k = (alpha*bet)^(1/(1-alpha)); c = (1-alpha*bet)*k^alpha; end;",
], ids=["no_steady_state", "initval", "exact"])
def test_brock_mirman_planner_matches_its_closed_form(steady):
    # Log utility and full depreciation: k = alpha*bet*exp(z)*k(-1)^alpha, c = (1-alpha*bet)*exp(z)*k(-1)^alpha.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ramsey_model(BROCK_MIRMAN.format(steady=steady), "log(c)", BET)
        irf = res.irf("e", horizon=8)
    k_ss = (ALPHA * BET) ** (1 / (1 - ALPHA))
    c_ss = (1 - ALPHA * BET) * k_ss**ALPHA
    assert res.steady_state["k"] == pytest.approx(k_ss, rel=1e-10)
    assert res.steady_state["c"] == pytest.approx(c_ss, rel=1e-10)
    # The shadow value of the resource constraint k - exp(z)k(-1)^alpha + c is -u'(c).
    assert res.steady_state["mult_0"] == pytest.approx(-1 / c_ss, rel=1e-10)
    log_dev, z = [], RHO ** np.arange(9)
    for t in range(9):
        log_dev.append(z[t] + (ALPHA * log_dev[-1] if t else 0.0))
    np.testing.assert_allclose(irf["c"], c_ss * np.array(log_dev), rtol=1e-8)
    np.testing.assert_allclose(irf["k"], k_ss * np.array(log_dev), rtol=1e-8)


@pytest.mark.parametrize("one_line", [False, True])
def test_model_text_of_any_length_is_read_as_text(one_line, tmp_path):
    # File systems reject a path component of more than 255 characters, and a long text looks like one.
    text = BROCK_MIRMAN.format(steady="") + "/* " + "a long description of the model " * 40 + "*/\n"
    if one_line:
        text = " ".join(text.split())
    assert len(text) > 1024 and max(map(len, text.split("/"))) > 255
    k_ss = (ALPHA * BET) ** (1 / (1 - ALPHA))
    assert ramsey_model(text, "log(c)", BET).steady_state["k"] == pytest.approx(k_ss, rel=1e-10)
    path = tmp_path / "growth.mod"
    path.write_text(text, encoding="utf-8")
    assert ramsey_model(str(path), "log(c)", BET).steady_state["k"] == pytest.approx(k_ss, rel=1e-10)


def test_static_problem_is_solved_at_its_optimum_not_at_zero():
    text = "var x i; varexo u;\nmodel; x = exp(i) + u; end;\nshocks; var u; stderr 0.2; end;"
    res = ramsey_model(text, "-(x - 2)^2/2 - i^2/2", 0.9)
    i_star = brentq(lambda i: (np.exp(i) - 2) * np.exp(i) + i, 0, 2, xtol=1e-14)
    assert res.steady_state["i"] == pytest.approx(i_star, rel=1e-10)
    assert res.steady_state["x"] == pytest.approx(np.exp(i_star), rel=1e-10)
    # Implicit differentiation of (exp(i) + u - 2)*exp(i) + i = 0 with respect to u.
    s = np.exp(i_star)
    di_du = -s / (s**2 + (s - 2) * s + 1)
    assert res.irf("u", horizon=1)["i"].iloc[0] == pytest.approx(di_du, rel=1e-9)


HABIT_NK = """
var c n pi i w a cc;
varexo e_a e_g;
parameters bet h chi eta phi eps rho gshare;
bet = 0.98; h = 0.6; chi = 1.2; eta = 1.5; phi = 20; eps = 5; rho = 0.7; gshare = 0.1;
model;
  1/(c - h*c(-1)) = bet/(c(+1) - h*c)*i/pi(+1);
  phi*pi*(pi - 1) = bet*phi*(c - h*c(-1))/(c(+1) - h*c)*pi(+1)*(pi(+1) - 1)
                    + n*a*(1 - eps + eps*w/a*exp(e_g*pi(+1)));
  chi*n^eta*(c - h*c(-1)) = w;
  a*n*(1 - gshare) = c + phi/2*(pi - 1)^2;
  log(a) = rho*log(a(-1)) + e_a;
  cc = c - h*c(-1);
  {rule}
end;
initval; a = 1; pi = 1; i = 1/bet; n = 0.9; c = 0.81; cc = 0.324; w = 0.8; end;
shocks; var e_a; stderr 0.01; var e_g; stderr 0.02; end;
"""
# Dynare 7.2 (Octave 11) on this file without a rule, followed by
#   planner_objective log(cc) - chi*n^(1+eta)/(1+eta);
#   ramsey_model(planner_discount=0.97, instruments=(i));  stoch_simul(order=1);
# oo_.dr.ys for the steady state (MULT_1.. are the multipliers in equation order), and responses
# iterated from oo_.dr.ghx and oo_.dr.ghu.
DYNARE_STEADY = {
    "c": 1.15157820962, "n": 1.27953683591, "pi": 1.000703043, "i": 1.02112555408, "w": 0.800043986996,
    "a": 1.0, "cc": 0.460631283849, "mult_0": 0.0, "mult_1": -0.0903827707308, "mult_2": 0.578240422407,
    "mult_3": 1.3272179688, "mult_4": -3.32027886105, "mult_5": -2.1709337491,
}
DYNARE_IRF = {
    ("e_a", "pi"): [-0.0713869450651, 0.027558011763, 0.0266758568815, 0.0137563931933],
    ("e_a", "i"): [-0.505847585883, -0.340196396145, -0.186523032395, -0.0976260005119],
    ("e_a", "n"): [-0.604143526076, -0.0804690092695, 0.0870225108527, 0.113668571913],
    ("e_g", "pi"): [0.0888070977207, -0.0587750723744, -0.0132440701962, -0.00140792700434],
    ("e_g", "i"): [0.161752118427, 0.0576296086723, -0.00106465356755, -0.00808757784628],
    ("e_g", "n"): [-0.135796998181, -0.109278655618, -0.0556138331858, -0.0234703663021],
}
HABIT_OBJECTIVE = "log(cc) - chi*n^(1+eta)/(1+eta)"


def _assert_matches_dynare(res):
    for name, value in DYNARE_STEADY.items():
        assert res.steady_state[name] == pytest.approx(value, rel=1e-10, abs=1e-10), name
    for (shock, name), path in DYNARE_IRF.items():
        np.testing.assert_allclose(res.irf(shock, horizon=3)[name], path, atol=1e-10, err_msg=f"{shock}->{name}")


def test_nonlinear_new_keynesian_planner_matches_dynare():
    # The Euler equation mixes c(+1), c and c(-1), so the conditions reach two
    # leads and two lags and the previous period's shock.
    _assert_matches_dynare(ramsey_model(HABIT_NK.format(rule=""), HABIT_OBJECTIVE, 0.97, ["i"]))


def test_model_with_a_policy_rule_gives_the_same_plan():
    # The rule's own steady state (pi = 1) is only the starting point.
    text = HABIT_NK.format(rule="i = 1/bet*pi^1.5;")
    _assert_matches_dynare(ramsey_model(text, HABIT_OBJECTIVE, 0.97, "i"))
    model = load_mod(text)
    _assert_matches_dynare(ramsey_model(model, HABIT_OBJECTIVE, 0.97, "i"))
    # The method takes a starting point too, which is what a failed search asks for.
    method = dict(planner_discount=0.97, instruments="i")
    _assert_matches_dynare(model.ramsey_policy(HABIT_OBJECTIVE, guess={"pi": 1.001, "c": 0.8}, **method))
    with pytest.raises(ValueError, match="guess names"):
        model.ramsey_policy(HABIT_OBJECTIVE, guess={"inflation": 1.0}, **method)


def test_load_mod_solves_a_file_that_declares_the_planner():
    text = HABIT_NK.format(rule="") + (
        "planner_objective log(cc) - chi*n^(1+eta)/(1+eta);\n"
        "ramsey_model(planner_discount=0.97, instruments=(i));\nstoch_simul(order=1);\n"
    )
    _assert_matches_dynare(load_mod(text).ramsey_policy())


def test_objective_with_a_lag_equals_the_same_objective_on_an_auxiliary_variable():
    direct = ramsey_model(HABIT_NK.format(rule=""), "log(c - h*c(-1)) - chi*n^(1+eta)/(1+eta)", 0.97, ["i"])
    for name in ("c", "n", "pi", "i", "w", "cc"):
        assert direct.steady_state[name] == pytest.approx(DYNARE_STEADY[name], rel=1e-10)
    for (shock, name), path in DYNARE_IRF.items():
        np.testing.assert_allclose(direct.irf(shock, horizon=3)[name], path, atol=1e-10)


def test_printed_conditions_are_the_ones_that_are_solved():
    res = ramsey_model(HABIT_NK.format(rule=""), HABIT_OBJECTIVE, 0.97, ["i"])
    params = {"bet": 0.98, "h": 0.6, "chi": 1.2, "eta": 1.5, "phi": 20.0, "eps": 5.0, "rho": 0.7, "gshare": 0.1}
    point = {**{v: float(x) for v, x in res.steady_state.items()}, "e_a": 0.0, "e_g": 0.0}
    for node in res.foc_nodes:
        assert float(node.eval(point, params)) == pytest.approx(0.0, abs=1e-10)


def test_failure_to_find_the_steady_state_is_an_error_that_says_what_to_supply():
    text = "var x i; varexo u;\nmodel; x^2 = u - 1 - i^2; end;\nshocks; var u; stderr 0.2; end;"
    with pytest.raises(SteadyStateError, match=r"guess=\{\.\.\.\}, an initval block"):
        ramsey_model(text, "x^2 + i^2", 0.9)


def test_detected_instrument_is_named_when_the_plan_has_no_solution():
    # r is the after-tax return to capital, not an instrument, but its name says otherwise.
    text = """
    var c k r z; varexo e; parameters alp bet tk rho; alp = 0.3; bet = 0.96; tk = 0.4; rho = 0.8;
    model;
      1/c = bet/c(+1)*r(+1);
      r = (1 - tk)*alp*exp(z)*k(-1)^(alp - 1);
      c + k = exp(z)*k(-1)^alp;
      z = rho*z(-1) + e;
    end;
    initval; z = 0; k = 0.09; c = 0.4; r = 1.04; end;
    shocks; var e; stderr 0.01; end;
    """
    with pytest.warns(RuntimeWarning, match=r"no unique stable solution.*'r' was taken as the policy instrument.*row 1"):
        res = ramsey_model(text, "log(c)", 0.96)
    assert res.instruments == ("r",)


# ---------------------------------------------------------------------------
# Linear models: which equation goes, and what the objective says
# ---------------------------------------------------------------------------

NK = """
var pi x u i {extra}; varexo e; parameters bet kappa rho;
bet = 0.99; kappa = 0.15; rho = 0.5;
model(linear);
  pi = bet*pi(+1) + kappa*x + u;
  x = x(+1) - (i - pi(+1));
  u = rho*u(-1) + e;
  {equation}
  i = 1.5*pi + 0.5*x;
end;
shocks; var e; stderr 0.1; end;
"""


def _assert_same_irf(res, reference, atol=1e-10):
    left = getattr(res, "augmented_model").irf("e", horizon=10)
    right = reference.linear_model.irf("e", horizon=10)
    for name in ("pi", "x", "i"):
        np.testing.assert_allclose(left[name], right[name], atol=atol, err_msg=name)


@pytest.mark.parametrize("source", ["text", "model"])
@pytest.mark.parametrize("instruments", ["i", None])
@pytest.mark.parametrize("i_weight", [0.0, 0.1])
def test_policy_rule_in_the_file_is_replaced_for_every_input(source, instruments, i_weight):
    text = NK.format(extra="", equation="")
    model = load_mod(text)
    reference = lq_commitment(model, ["pi", "x", "i"], {"pi": 1.0, "x": 0.25, "i": i_weight}, "i", beta=0.99)
    objective = "pi^2 + 0.25*x^2" + (f" + {i_weight}*i^2" if i_weight else "")
    res = ramsey_model(text if source == "text" else model, objective, 0.99, instruments)
    assert res.instruments == ("i",)
    _assert_same_irf(res, reference)


def test_smoothing_term_in_the_objective_is_solved():
    model = load_mod(NK.format(extra="di", equation="di = i - i(-1);"))
    reference = lq_commitment(model, ["pi", "x", "di"], {"pi": 1.0, "x": 0.25, "di": 0.5}, "i", beta=0.99)
    for source in (model, NK.format(extra="", equation="")):
        res = ramsey_model(source, "pi^2 + 0.25*x^2 + 0.5*(i - i(-1))^2", 0.99, "i")
        _assert_same_irf(res, reference)


def _python_nk(quadratic):
    def equations(lead, curr, lag, shocks, p):
        return [
            curr.pi - 0.99 * lead.pi - 0.15 * curr.x - curr.u - quadratic * curr.x**2,
            curr.x - lead.x + curr.i - lead.pi,
            curr.u - 0.5 * lag.u - shocks.e,
            curr.i - 1.5 * curr.pi - 0.5 * curr.x - 0.1 * lag.i,
        ]

    names = ["pi", "x", "u", "i"]
    return build_dynare(equations, variables=names, shocks=["e"], params={"unused": 0.0},
                        steady_state={n: 0.0 for n in names})


def test_output_target_moves_the_multiplier_but_not_the_responses():
    # Commitment removes the average inflation bias: pi = x = 0 in the long run whatever the
    # target (Woodford 2003, Interest and Prices, ch. 7), and a linear problem is certainty equivalent.
    model = _python_nk(0.0)
    reference = lq_commitment(model, ["pi", "x"], {"pi": 1.0, "x": 0.25}, "i", beta=0.99)
    res = ramsey_model(model, "pi^2 + 0.25*(x - 0.05)^2", 0.99, "i")
    np.testing.assert_allclose(res.steady_state[["pi", "x", "i"]], 0.0, atol=1e-12)
    # d L / d x at pi = x = 0 with no IS multiplier: 2*0.25*(0 - 0.05) - 0.15*mult_0 = 0.
    assert res.steady_state["mult_0"] == pytest.approx(-0.025 / 0.15, rel=1e-10)
    _assert_same_irf(res, reference)


def test_nonlinear_python_model_with_nonzero_multipliers_is_refused():
    model = _python_nk(0.3)
    # Zero multipliers: the linearised constraints are enough.
    ramsey_model(model, "pi^2 + 0.25*x^2", 0.99, "i")
    with pytest.raises(ValueError, match=r"curvature of the constraints matters.*\.mod text"):
        ramsey_model(model, "pi^2 + 0.25*(x - 0.05)^2", 0.99, "i")


@pytest.mark.parametrize("objective, name", [("pi^2 + lam*x^2", "lam"), ("pi^2 + 0.25*y^2", "y"),
                                             ("pi^2 + 0.25*y(-1)^2", "y")])
def test_unknown_names_in_the_objective_raise(objective, name):
    for source in (NK.format(extra="", equation=""), load_mod(NK.format(extra="", equation=""))):
        with pytest.raises(ValueError, match=rf"\['{name}'\].*neither a variable nor a parameter"):
            ramsey_model(source, objective, 0.99, "i")


def test_complete_model_without_an_instrument_warns_or_raises():
    text = """
    var c k; varexo e; parameters bet;
    bet = 0.96;
    model; c + k = exp(e)*k(-1)^0.3; 1/c = bet/c(+1)*0.3*k^(-0.7); end;
    initval; k = 0.17; c = 0.4; end;
    shocks; var e; stderr 0.1; end;
    """
    with pytest.warns(RuntimeWarning, match="no policy instrument was found"):
        res = ramsey_model(text, "log(c)", 0.96)
    # Nothing is replaced, so this is the Brock-Mirman equilibrium itself: k = 0.3*bet*k(-1)^0.3.
    assert res.steady_state["k"] == pytest.approx((0.3 * 0.96) ** (1 / 0.7), rel=1e-9)
    with pytest.raises(ValueError, match="found no policy instrument"):
        ramsey_model(load_mod(text), "log(c)", 0.96)


def test_policy_eq_without_a_rule_to_replace_raises():
    text = NK.format(extra="", equation="").replace("i = 1.5*pi + 0.5*x;", "")
    with pytest.raises(ValueError, match="no policy rule to replace"):
        ramsey_model(text, "pi^2 + x^2", 0.99, "i", policy_eq=1)
    with pytest.raises(ValueError, match=r"instruments \['r'\] not found"):
        ramsey_model(text, "pi^2 + x^2", 0.99, "r")


def test_a_ramsey_model_without_shocks_has_moments():
    # The covariance of no shocks was a 1 x 1 matrix, and theoretical_moments, stoch_simul and
    # fevd stopped with NumPy's message about the dimensions of a matrix product.
    model = load_mod("""
    var x pi; parameters b k lam; b = 0.99; k = 0.1; lam = 0.05;
    model; pi = b*pi(+1) + k*x; end; initval; x = 0; pi = 0; end;
    planner_objective pi^2 + lam*(x - 0.2)^2; ramsey_model(planner_discount=0.99, instruments=(x));
    """)
    assert list(model.shocks) == [] and model._shock_covariance(None).shape == (0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # no shock: every variance share is undefined
        moments = model.theoretical_moments()
        tables = model.stoch_simul(irf=0)
        shares = model.fevd()
    assert (moments.moments["Variance"] == 0.0).all()
    assert (tables.theoretical_moments.moments["Std.Dev."] == 0.0).all()
    assert shares.shape[1] == 0

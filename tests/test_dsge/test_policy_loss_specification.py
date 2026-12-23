"""A loss written as text must be the loss that is solved, or an error.

The reference is the same loss given as explicit weights; both forms are also
checked against the discretion closed form of the New Keynesian model with an
AR(1) cost-push shock (Clarida, Gali and Gertler 1999, JEL 37(4), section 3):
x = -kappa*q*u, pi = w*q*u with q = 1/(kappa^2 + w*(1 - beta*rho)), where w is the
weight on x^2 relative to pi^2.
"""
from __future__ import annotations

import warnings

import pytest

from puremacro.dsge.dynare import load_mod
from puremacro.dsge.policy import discretionary_policy, lq_commitment, optimal_policy
from puremacro.dsge.ramsey import ramsey_model

BETA, KAPPA, RHO, SD = 0.99, 0.15, 0.5, 0.1


@pytest.fixture(scope="module")
def model():
    return load_mod(f"""
    var pi x u i; varexo e; parameters bet kappa rho lam;
    bet = {BETA}; kappa = {KAPPA}; rho = {RHO}; lam = 0.25;
    model(linear);
      pi = bet*pi(+1) + kappa*x + u;
      x = x(+1) - (i - pi(+1));
      u = rho*u(-1) + e;
      i = 1.5*pi + 0.5*x;
    end;
    shocks; var e; stderr {SD}; end;
    """)


def _discretion_loss(w_pi, w_x):
    w = w_x / w_pi
    q = 1.0 / (KAPPA**2 + w * (1 - BETA * RHO))
    return w_pi * (w**2 + w * KAPPA**2) * q**2 * SD**2 / (1 - RHO**2)


@pytest.mark.parametrize("text, w_pi, w_x, targets", [
    ("pi^2 + 0.25*x^2", 1.0, 0.25, {}),
    ("pi^2 + 0.25 * (x - 0.05)^2", 1.0, 0.25, {"x": 0.05}),
    ("pi^2 + lam*x^2", 1.0, 0.25, {}),
    ("pi^2 + 2.5e-1*x^2", 1.0, 0.25, {}),
    ("0.5*(pi^2 + 0.25*x^2)", 0.5, 0.125, {}),
    ("pi^2 + 0.25*x**2", 1.0, 0.25, {}),
    ("pi^2 + x^2/4;", 1.0, 0.25, {}),
    ("pi*pi + lam*x*x", 1.0, 0.25, {}),
    ("lam*x^2 + 2*(pi - 0.01)^2 + 3", 2.0, 0.25, {"pi": 0.01}),
    ("pi^2 + (1 - 3*lam)*(0.04 - x)^2", 1.0, 0.25, {"x": 0.04}),
    # A number in front of a name or a bracket multiplies it.
    ("pi^2 + 0.25x^2", 1.0, 0.25, {}),
    ("pi^2 + 0.25 x^2", 1.0, 0.25, {}),
    ("2pi^2 + 2.5e-1x^2", 2.0, 0.25, {}),
    ("0.5(pi^2 + .5(x - 0.05)^2)", 0.5, 0.25, {"x": 0.05}),
])
def test_loss_text_gives_the_weights_it_states(model, text, w_pi, w_x, targets):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        disc = optimal_policy(model, text, "discretion", instruments="i", beta=BETA)
        comm = optimal_policy(model, text, "commitment", instruments="i", beta=BETA)
        reference = lq_commitment(model, ["pi", "x"], {"pi": w_pi, "x": w_x}, "i", beta=BETA)
    assert dict(comm.weights) == pytest.approx({"pi": w_pi, "x": w_x}, rel=1e-14)
    assert comm.loss == pytest.approx(reference.loss, rel=1e-12)
    assert disc.loss == pytest.approx(_discretion_loss(w_pi, w_x), rel=1e-7)
    # Only a target for the output gap enters the closed-form inflation bias
    # kappa*w/(w*(1 - beta) + kappa^2) * x_star (Barro and Gordon 1983 with a forward-looking curve).
    w = w_x / w_pi
    bias = KAPPA * w / (w * (1 - BETA) + KAPPA**2) * targets.get("x", 0.0)
    assert disc.inflation_bias == pytest.approx(bias, rel=1e-12, abs=1e-15)


def test_digits_inside_names_and_exponents_are_not_factors():
    names = load_mod("""
    var x2 e i; varexo v; parameters a1b; a1b = 0.5;
    model(linear); x2 = 0.5*x2(-1) + i + v; e = 0.2*e(-1) + i; i = -0.1*x2; end;
    shocks; var v; stderr 0.1; end;
    """)
    res = optimal_policy(names, "x2^2 + 2e^2 + 1e-1*i^2 + a1b*x2^2", "commitment", instruments="i", beta=BETA)
    assert dict(res.weights) == pytest.approx({"x2": 1.5, "e": 2.0, "i": 0.1}, rel=1e-14)


def test_target_variables_keep_the_order_of_the_text(model):
    res = optimal_policy(model, "0.1*i^2 + x^2 + pi^2", "commitment", instruments="i", beta=BETA)
    assert res.target_vars == ("i", "x", "pi")


@pytest.mark.parametrize("text, message", [
    ("pi^2 + 0.25*y^2", r"\['y'\].*neither a variable nor a parameter"),
    ("pi^2 + weight*x^2", r"\['weight'\].*neither a variable nor a parameter"),
    ("pi^2 + 0.25*x^2 + 0.5*(i - i(-1))^2", r"i\(-1\).*dated t.*di = i - i\(-1\)"),
    ("pi^2 + x*pi + x^2", "cross term in pi and x"),
    ("pi^2 + abs(x)", "not a weighted sum of squares"),
    ("pi^2 + x^4", "not a weighted sum of squares"),
    ("pi^2 + 0.1*x", "linear in x"),
    ("-(pi^2 + 0.25*x^2)", "cannot be negative"),
    ("pi^2 + 0.25*x^", "Could not parse"),
    ("pi^2 0.25*x^2", "Could not parse"),
    ("lam", "no model variable"),
])
def test_loss_text_that_cannot_be_honoured_raises(model, text, message):
    for rule in ("discretion", "commitment"):
        with pytest.raises(ValueError, match=message):
            optimal_policy(model, text, rule, instruments="i", beta=BETA)


@pytest.mark.parametrize("solve", [discretionary_policy, lq_commitment])
def test_weights_on_unknown_variables_raise(model, solve):
    with pytest.raises(ValueError, match=r"\['y'\] are not in the model"):
        solve(model, ["pi", "y"], {"pi": 1.0, "y": 0.25}, "i", beta=BETA)
    with pytest.raises(ValueError, match="1 entries for 2 target variable"):
        solve(model, ["pi", "x"], [1.0], "i", beta=BETA)


def test_loss_that_leaves_the_economy_undetermined_has_no_value(model):
    # Weighting only the instrument asks for a constant interest rate, which is indeterminate in the
    # New Keynesian model (Sargent and Wallace 1975; Woodford 2003, ch. 2); it used to report a loss of zero.
    with pytest.warns(RuntimeWarning, match="no unique stable solution.*losses are NaN"):
        res = lq_commitment(model, ["i"], {"i": 1.0}, "i", beta=BETA)
    assert res.loss != res.loss and res.conditional_loss != res.conditional_loss
    with pytest.warns(RuntimeWarning, match="ramsey_model.*no unique stable solution"):
        ramsey_model(model, "i^2", BETA, "i")


COMMANDS = f"""
var pi x u i; varexo e; parameters bet kappa rho fpi fx;
bet = {BETA}; kappa = {KAPPA}; rho = {RHO}; fpi = 1.5; fx = 0.5;
model(linear);
  pi = bet*pi(+1) + kappa*x + u;
  x = x(+1) - (i - pi(+1));
  u = rho*u(-1) + e;
  {{rule}}
end;
shocks; var e; stderr {SD}; end;
"""


def test_model_file_discount_that_names_no_parameter_raises():
    planner = "planner_objective pi^2 + 0.25*x^2;\nramsey_model(planner_discount={}, instruments=(i));\n"
    complete = COMMANDS.format(rule="i = fpi*pi + fx*x;")
    assert load_mod(complete + planner.format("bet")).ramsey_policy().planner_discount == BETA
    with pytest.raises(ValueError, match="planner_discount=betta .* is not a parameter"):
        load_mod(complete + planner.format("betta")).ramsey_policy()
    with pytest.raises(ValueError, match="planner_discount=betta .* is not a parameter"):
        load_mod(COMMANDS.format(rule="") + planner.format("betta"))


def test_model_file_weight_on_a_covariance_raises():
    text = COMMANDS.format(rule="i = fpi*pi + fx*x;") + (
        "optim_weights; pi 1; x 0.25; pi, x 0.4; end;\nosr_params fpi;\n"
        "osr_params_bounds; fpi, 1.01, 20; end;\nosr;\n"
    )
    with pytest.raises(ValueError, match=r"weight to the covariance \('pi', 'x'\)"):
        load_mod(text).execute_mod_commands()

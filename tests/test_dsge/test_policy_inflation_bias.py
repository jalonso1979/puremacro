"""The inflation bias is the average inflation that the solved discretionary policy delivers.

References: with pi = beta*E pi(+1) + kappa*x and period loss w_pi*pi^2 + w_x*(x - x*)^2, the
discretionary condition w_pi*kappa*pi + w_x*(x - x*) = 0 and the steady-state curve
(1 - beta)*pi = kappa*x give pi = kappa*w_x*x*/(w_x*(1 - beta) + kappa^2*w_pi) (Barro and
Gordon 1983, with a forward-looking Phillips curve as in Clarida, Gali and Gertler 1999, 2.2).
For a curve with lagged inflation the average comes from a scalar value iteration written here.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro.dsge.dynare import load_mod
from puremacro.dsge.policy import discretionary_policy, optimal_policy

BETA, KAPPA = 0.99, 0.15


def _bias(w_pi, w_x, target, kappa=KAPPA, discount=BETA):
    # Solve the two steady-state conditions directly instead of using the formula above.
    # ``discount`` is that of the Phillips curve; the planner's drops out without states.
    system = np.array([[w_pi * kappa, w_x], [1 - discount, -kappa]])
    return np.linalg.solve(system, [w_x * target, 0.0])[0]


def _model(inflation="pi", gap="x", slope="kappa", extra=""):
    names = [inflation, gap, "u", "i"] + (["other"] if extra else [])
    return load_mod(f"""
    var {' '.join(names)}; varexo e; parameters bet {slope};
    bet = {BETA}; {slope} = {KAPPA};
    model(linear);
      {inflation} = bet*{inflation}(+1) + {slope}*{gap} + u;
      {gap} = {gap}(+1) - (i - {inflation}(+1));
      u = 0.5*u(-1) + e;
      i = 1.5*{inflation} + 0.5*{gap};
      {extra}
    end;
    shocks; var e; stderr 0.1; end;
    """)


@pytest.mark.parametrize("inflation, gap", [("pi", "x"), ("dp", "ytilde")])
@pytest.mark.parametrize("slope", ["kappa", "slope"])
@pytest.mark.parametrize("w_pi, w_x", [(2.0, 0.5), (1.0, 1.0), (1.0, 0.02)])
@pytest.mark.parametrize("target", [0.05, -0.05])
def test_bias_does_not_depend_on_the_names(inflation, gap, slope, w_pi, w_x, target):
    model = _model(inflation, gap, slope)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = discretionary_policy(model, [inflation, gap], {inflation: w_pi, gap: w_x}, "i", beta=BETA,
                                   y_star=target)
        by_target = optimal_policy(model, {inflation: w_pi, gap: w_x}, "discretion", instruments="i", beta=BETA,
                                   targets={inflation: 0.01, gap: target})
    assert res.inflation_bias == pytest.approx(_bias(w_pi, w_x, target), rel=1e-12)
    assert by_target.inflation_bias == pytest.approx(_bias(w_pi, w_x, target), rel=1e-12)


def test_zero_weights_are_weights():
    model = _model()
    only_inflation = discretionary_policy(model, ["pi"], {"pi": 1.0}, "i", beta=BETA, y_star=0.05)
    assert only_inflation.inflation_bias == 0.0  # nothing is gained from output, so no bias


def test_ambiguous_model_reports_nan_and_names_the_argument():
    # Either loss variable could be inflation: each one is related to its own expected value and to
    # the current value of the other.
    model = _model("dp", "ytilde", "slope", extra="other = 0.5*ytilde(+1) + ytilde + 0.3*dp;")
    weights = {"dp": 1.0, "ytilde": 0.25}
    with pytest.warns(RuntimeWarning, match=r"inflation_bias is NaN.*inflation_var=.*output_var="):
        res = discretionary_policy(model, ["dp", "ytilde"], weights, "i", beta=BETA, y_star=0.05)
    assert np.isnan(res.inflation_bias)
    assert np.isfinite(res.loss)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        told = discretionary_policy(model, ["dp", "ytilde"], weights, "i", beta=BETA, y_star=0.05,
                                    inflation_var="dp", output_var="ytilde")
    assert told.inflation_bias == pytest.approx(_bias(1.0, 0.25, 0.05), rel=1e-12)
    with pytest.raises(ValueError, match="output_var='gap' is not a model variable"):
        discretionary_policy(model, ["dp", "ytilde"], weights, "i", beta=BETA, output_var="gap")


def _curve(phillips, parameters="", extra_vars="", extra="", rule="i = 1.5*pi + 0.5*x;"):
    names = f"pi x u i {extra_vars}".split()
    declared = " ".join(p.split("=")[0] for p in parameters.split(";") if p.strip())
    return load_mod(f"""
    var {' '.join(names)}; varexo e; parameters bet {declared};
    bet = {BETA}; {parameters}
    model(linear);
      {phillips}
      x = x(+1) - (i - pi(+1));
      u = 0.5*u(-1) + e;
      {rule}
      {extra}
    end;
    shocks; var e; stderr 0.1; end;
    """, steady_state=dict.fromkeys(names, 0.0))


@pytest.mark.parametrize("model, expected", [
    # The textbook composite slope: kappa is only one factor of it (Gali 2015, eq. 3.22).
    (("pi = bet*pi(+1) + kappa*(sig + phi)*x + u;", "kappa = 0.15; sig = 1; phi = 2;"),
     dict(kappa=0.15 * 3)),
    # kappa is another parameter, an adjustment cost.
    (("pi = bet*pi(+1) + slope*x + u;", "kappa = 5; slope = 0.15;", "q k", "q = kappa*(k - k(-1)); k = 0.9*k(-1) + 0.1*x;"),
     dict(kappa=0.15)),
    # Firms discount more than the planner.
    (("pi = 0.90*pi(+1) + kappa*x + u;", "kappa = 0.15;"), dict(discount=0.90)),
    (("0 = -2*pi + 2*bet*pi(+1) + 2*kappa*x + u;", "kappa = 0.15;"), {}),
    # A price level, which has no average itself.
    (("pi = bet*pi(+1) + kappa*x + u;", "kappa = 0.15;", "p", "p = p(-1) + pi;"), {}),
])
def test_bias_uses_the_equations_and_not_the_parameter_names(model, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the price level's unit root
        solved = _curve(*model)
        res = discretionary_policy(solved, ["pi", "x"], {"pi": 1.0, "x": 0.25}, "i", beta=BETA, y_star=0.05)
    assert res.inflation_bias == pytest.approx(_bias(1.0, 0.25, 0.05, **expected), rel=1e-8)


def _hybrid_average_inflation(lag, lead, kappa, w_x, target, beta):
    """Average pi under discretion for pi = lag*pi(-1) + lead*E pi(+1) + kappa*x, by value iteration.

    The policy maker picks x given pi(-1) and expects pi(+1) = c0 + c1*pi; the value of
    inheriting pi is v1*pi + v2*pi^2 (constants omitted).
    """
    c0 = c1 = v1 = v2 = 0.0
    for _ in range(5000):
        # x = a0 + a1*pi - (lag/kappa)*pi(-1), and dpi/dx = s given expectations.
        s, a0, a1 = kappa / (1 - lead * c1), -lead * c0 / kappa, (1 - lead * c1) / kappa
        # pi*s + w_x*(x - target) + beta*(v1/2 + v2*pi)*s = 0
        slope = s + w_x * a1 + beta * v2 * s
        n0, n1 = (w_x * (target - a0) - beta * v1 * s / 2) / slope, (w_x * lag / kappa) / slope
        d0, d1 = a0 + a1 * n0, a1 * n1 - lag / kappa
        v1, v2 = (2 * n0 * n1 + 2 * w_x * d1 * (d0 - target) + beta * (v1 * n1 + 2 * v2 * n0 * n1),
                  n1**2 + w_x * d1**2 + beta * v2 * n1**2)
        change = abs(n0 - c0) + abs(n1 - c1)
        c0, c1 = n0, n1
        if change < 1e-15:
            break
    return c0 / (1 - c1)


def test_bias_of_a_hybrid_phillips_curve():
    assert _hybrid_average_inflation(0.0, BETA, KAPPA, 0.25, 0.05, BETA) == pytest.approx(
        _bias(1.0, 0.25, 0.05), rel=1e-10)  # the check itself reduces to the closed form
    for indexation in (0.5, 0.9):
        lag, lead = indexation / (1 + indexation * BETA), BETA / (1 + indexation * BETA)
        model = _curve(f"pi = {lag!r}*pi(-1) + {lead!r}*pi(+1) + kappa*x + u;", "kappa = 0.15;")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = discretionary_policy(model, ["pi", "x"], {"pi": 1.0, "x": 0.25}, "i", beta=BETA,
                                       y_star=0.05, tol=1e-12)
        expected = _hybrid_average_inflation(lag, lead, KAPPA, 0.25, 0.05, BETA)
        assert res.inflation_bias == pytest.approx(expected, rel=1e-8)


def test_bias_with_a_cost_channel():
    # pi = beta*E pi(+1) + kappa*x + g*i + u. Raising i by one lowers x by one and changes pi by
    # g - kappa, and i = pi on average, so (g - kappa)*pi - w_x*(x - x*) = 0 and (1 - beta - g)*pi = kappa*x.
    g, w_x, target = 0.03, 0.25, 0.05
    expected = np.linalg.solve([[g - KAPPA, -w_x], [1 - BETA - g, -KAPPA]], [-w_x * target, 0.0])[0]
    model = _curve("pi = bet*pi(+1) + kappa*x + g*i + u;", f"kappa = {KAPPA}; g = {g};")
    res = discretionary_policy(model, ["pi", "x"], {"pi": 1.0, "x": w_x}, "i", beta=BETA, y_star=target)
    assert res.inflation_bias == pytest.approx(expected, rel=1e-8)


def test_bias_is_nan_when_average_inflation_diverges_with_the_horizon():
    # With g = 0.05 the curve reacts to expected inflation one for one or more (beta + g > 1). Repeating
    # the policy maker's problem backwards from a last period, average inflation grows without limit.
    g, kappa, w_x, target = 0.05, 0.02, 0.25, 0.05
    pi = x = 0.0
    path = []
    for _ in range(4000):
        # x = x' - (i - pi') and (g - kappa)*pi - w_x*(x - x*) = 0, with x' and pi' the values one period later.
        i_constant = pi + x
        pi, x = np.linalg.solve([[1.0, g - kappa], [g - kappa, -w_x]], [BETA * pi + g * i_constant, -w_x * target])
        path.append(pi)
    assert path[-1] > 1e6 > path[100] > 0
    # The rule, which discretion replaces, is steeper so that the model itself is determinate.
    model = _curve("pi = bet*pi(+1) + kappa*x + g*i + u;", f"kappa = {kappa}; g = {g};", rule="i = 3*pi + 0.5*x;")
    with pytest.warns(RuntimeWarning, match="inflation_bias is NaN.*no finite average"):
        res = discretionary_policy(model, ["pi", "x"], {"pi": 1.0, "x": w_x}, "i", beta=BETA, y_star=target)
    assert np.isnan(res.inflation_bias) and res.converged


def test_explicit_slope_selects_the_closed_form():
    # kappa= evaluates the formula at that slope, which is also the way back to a parameter's value.
    model = _curve("pi = bet*pi(+1) + kappa*(sig + phi)*x + u;", "kappa = 0.15; sig = 1; phi = 2;")
    for argument in ("kappa", "slope_pc"):
        res = discretionary_policy(model, ["pi", "x"], {"pi": 1.0, "x": 0.25}, "i", beta=BETA, y_star=0.05,
                                   **{argument: 0.15})
        assert res.inflation_bias == pytest.approx(_bias(1.0, 0.25, 0.05), rel=1e-12)


def test_bias_does_not_exist_when_inflation_has_no_average():
    # The loss puts no weight on inflation and an accelerationist curve lets it drift.
    model = _curve("pi = pi(-1) + kappa*x + u;", "kappa = 0.15;")
    with pytest.warns(RuntimeWarning, match="inflation_bias is NaN.*average"):
        res = discretionary_policy(model, ["pi", "x"], {"pi": 0.0, "x": 0.25}, "i", beta=BETA, y_star=0.05)
    assert np.isnan(res.inflation_bias)


def test_no_target_means_no_bias_and_no_warning():
    model = _model("dp", "ytilde", "slope", extra="other = 0.5*ytilde(+1) + ytilde + 0.3*dp;")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = discretionary_policy(model, ["dp", "ytilde"], {"dp": 1.0, "ytilde": 0.25}, "i", beta=BETA)
    assert res.inflation_bias == 0.0

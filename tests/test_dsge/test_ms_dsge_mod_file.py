"""Markov-switching model files: constants, nonlinear models and declared shock variances.

References are closed forms: a Fisher economy with a switching inflation target,
and the Brock and Mirman (1972) growth model with switching productivity.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro.dsge._parser import parse_mod_to_dag
from puremacro.dsge.build import SteadyStateError
from puremacro.dsge.dynare import load_mod
from puremacro.dsge.markov_switching import solve_ms_dsge

P = np.array([[0.95, 0.05], [0.10, 0.90]])
PI = np.array([2 / 3, 1 / 3])  # stationary distribution of P


def _switching_part(values, rho):
    """Variance of x_t = rho x_{t-1} + v(s_t) for the two-state chain P (Hamilton 1994, section 22.2)."""
    lam = P[0, 0] + P[1, 1] - 1
    variance = PI @ np.square(values) - (PI @ np.array(values)) ** 2
    return variance * (1 + rho * lam) / ((1 - rho**2) * (1 - rho * lam))


FISHER = """
var pi i; varexo e;
parameters phi rstar pistar;
phi = 1.5; rstar = 0.01; pistar = 0.02;
model;
  i = rstar + pi(+1);
  i = rstar + pistar + phi*(pi - pistar) + e;
end;
shocks; var e; stderr 0.003; end;
markov_switching;
  num_regimes = 2;
  P = [[0.95, 0.05], [0.10, 0.90]];
  {switch}
end;
"""
TARGETS = np.array([0.02, 0.06])


@pytest.mark.parametrize("switch", [
    "param pistar = [0.02, 0.06];",
    "regime 1; pistar = 0.02; regime 2; pistar = 0.06;",
    "regime 0; pistar = 0.02; regime 1; pistar = 0.06;",
    "regime Low; pistar = 0.02; regime High; pistar = 0.06;",
], ids=["list", "from_one", "from_zero", "named"])
@pytest.mark.parametrize("as_dag", [False, True])
def test_switching_inflation_target_reaches_the_solution(switch, as_dag):
    # phi*pi_t - (phi - 1)*pistar(s_t) + e_t = E_t pi_{t+1} gives pi_t = m(s_t) - e_t/phi with
    # phi*m = (phi - 1)*pistar + P m.
    text = FISHER.format(switch=switch)
    res = solve_ms_dsge(parse_mod_to_dag(text) if as_dag else text)
    m = np.linalg.solve(1.5 * np.eye(2) - P, 0.5 * TARGETS)
    np.testing.assert_allclose([res.c[0][0], res.c[1][0]], m, rtol=1e-10)
    np.testing.assert_allclose([res.c[0][1], res.c[1][1]], 0.01 + P @ m, rtol=1e-10)
    np.testing.assert_allclose([res.R[0][0, 0], res.R[1][0, 0]], -1 / 1.5, rtol=1e-10)
    # Averaging the recursion over PI: mean inflation is the mean target.
    assert res.ergodic_mean["pi"] == pytest.approx(PI @ TARGETS, rel=1e-10)
    assert res.ergodic_mean["i"] == pytest.approx(0.01 + PI @ TARGETS, rel=1e-10)
    # The file declares stderr 0.003, which the ergodic variance uses.
    expected = _switching_part(m, 0.0) + (0.003 / 1.5) ** 2
    assert res.ergodic_cov.loc["pi", "pi"] == pytest.approx(expected, rel=1e-9)
    if "Low" in switch:
        assert res.regime_names == ("Low", "High")


def test_explicit_shock_covariance_and_constants_override_the_file():
    text = FISHER.format(switch="param pistar = [0.02, 0.06];")
    res = solve_ms_dsge(text, shock_cov=np.eye(1), K=[np.zeros(2), np.zeros(2)])
    np.testing.assert_allclose(res.ergodic_mean, 0.0, atol=1e-15)
    assert res.ergodic_cov.loc["pi", "pi"] == pytest.approx(1 / 1.5**2, rel=1e-10)


def test_simulation_uses_the_covariance_the_model_was_solved_with():
    text = FISHER.format(switch="param pistar = [0.02, 0.02];")
    res = solve_ms_dsge(text)
    sample, _ = res.simulate(4000, seed=3)
    # iid with standard deviation 0.003/phi = 0.002; the sample one has relative error 1/sqrt(2*4000) = 1.1%.
    assert sample["pi"].std() == pytest.approx(0.002, rel=0.05)
    unit, _ = res.simulate(4000, seed=3, shock_cov=np.eye(1))
    assert unit["pi"].std() == pytest.approx(1 / 1.5, rel=0.05)


ALPHA, BET = 0.36, 0.95
GROWTH = f"""
var c k a; varexo e;
parameters alpha bet abar;
alpha = {ALPHA}; bet = {BET}; abar = 1;
model;
  1/c = bet/c(+1)*alpha*a(+1)*k^(alpha-1);
  c + k = a*k(-1)^alpha;
  a = abar + e;
end;
{{steady}}
shocks; var e; stderr 0.01; end;
markov_switching;
  num_regimes = 2;
  P = [[0.95, 0.05], [0.10, 0.90]];
  param abar = [{{high}}, {{low}}];
end;
"""
STEADY = {
    "steady_state_model": "steady_state_model; a = abar; k = (alpha*bet*a)^(1/(1-alpha)); c = (1-alpha*bet)*a*k^alpha; end;",
    "initval": "initval; a = 1; k = 0.2; c = 0.35; end;",
    "rough_steady_state_model": "steady_state_model; a = abar; k = 0.2; c = 0.35; end;",
}


@pytest.mark.parametrize("steady", STEADY)
def test_nonlinear_growth_model_with_switching_productivity(steady):
    # Exact policy: k_t = alpha*bet*a_t*k_{t-1}^alpha and c_t = (1/(alpha*bet) - 1)*k_t, whatever the
    # process of a. Linearised at a = 1 (the ergodic mean of 1.02 and 0.96):
    # k_t = k* + alpha*(k_{t-1} - k*) + k*(a_t - 1).
    high, low = 1.02, 0.96
    res = solve_ms_dsge(GROWTH.format(steady=STEADY[steady], high=high, low=low))
    k_ss = (ALPHA * BET) ** (1 / (1 - ALPHA))
    ratio = 1 / (ALPHA * BET) - 1
    assert res.converged and res.determinacy == "determinate"
    for regime, level in enumerate((high, low)):
        c, k, a = res.c[regime]
        assert (k, c) == pytest.approx((k_ss * (1 - ALPHA) + k_ss * (level - 1), ratio * k), rel=1e-7)
        assert a == pytest.approx(level, rel=1e-10)
        np.testing.assert_allclose(res.T[regime][:2, 1], [ALPHA * ratio, ALPHA], rtol=1e-7)
    assert res.ergodic_mean["k"] == pytest.approx(k_ss, rel=1e-7)
    expected = k_ss**2 * (_switching_part([high - 1, low - 1], ALPHA) + 0.01**2 / (1 - ALPHA**2))
    assert res.ergodic_cov.loc["k", "k"] == pytest.approx(expected, rel=1e-6)


def test_identical_regimes_of_a_nonlinear_file_give_the_constant_parameter_solution():
    text = GROWTH.format(steady=STEADY["initval"], high=1.0, low=1.0)
    res = solve_ms_dsge(text)
    single = load_mod(text.split("markov_switching;")[0])
    irf = single.irf("e", horizon=6, size=1.0)
    for regime in range(2):
        np.testing.assert_allclose(res.irf(regime, "e", horizon=6)[["c", "k", "a"]], irf[["c", "k", "a"]], atol=1e-8)
    np.testing.assert_allclose(res.ergodic_mean, single.steady_state[["c", "k", "a"]], rtol=1e-8)
    np.testing.assert_allclose(
        res.ergodic_cov, single.theoretical_moments().covariance.loc[["c", "k", "a"], ["c", "k", "a"]], rtol=1e-7,
        atol=1e-16)


@pytest.mark.parametrize("switch, message", [
    ("param pistr = [0.02, 0.06];", "'pistr', which is not a parameter"),
    ("param pistar = [0.02, 0.06, 0.04];", r"3 value\(s\).*2 regimes"),
    ("param pistar = 0.02;", r"1 value\(s\).*2 regimes"),
    ("regime 1; pistar = 0.02; regime 3; pistar = 0.06;", "declares regime '3'.*only 2"),
    ("regime 1; target = 0.02;", "'target', which is not a parameter"),
])
def test_switching_declarations_that_would_be_ignored_raise(switch, message):
    with pytest.raises(ValueError, match=message):
        solve_ms_dsge(FISHER.format(switch=switch))


def test_switching_parameter_that_enters_no_equation_warns():
    # kap = 1 - th is computed once when the file is read, so switching th changes nothing.
    text = """
    var x; varexo e; parameters th kap; th = 0.5; kap = 1 - th;
    model; x = kap*x(-1) + e; end;
    markov_switching; P = [[0.95, 0.05], [0.10, 0.90]]; param {switch}; end;
    """
    with pytest.warns(RuntimeWarning, match=r"'th' is in no equation.*\['kap'\]"):
        same = solve_ms_dsge(text.format(switch="th = [0.5, 0.2]"))
    np.testing.assert_allclose([same.T[0][0, 0], same.T[1][0, 0]], 0.5, atol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        listed = solve_ms_dsge(text.format(switch="kap = [0.5, 0.8]"))
        solve_ms_dsge(text.format(switch="th = [0.5, 0.5]"))  # no switch was asked for
    np.testing.assert_allclose([listed.T[0][0, 0], listed.T[1][0, 0]], [0.5, 0.8], atol=1e-10)


def test_one_line_model_text_longer_than_a_file_name_is_read_as_text():
    text = FISHER.format(switch="param pistar = [0.02, 0.06];")
    one_line = " ".join(text.split()) + " /* " + "a long description of the model " * 40 + "*/"
    assert max(map(len, one_line.split("/"))) > 255
    np.testing.assert_allclose(solve_ms_dsge(one_line).c[1], solve_ms_dsge(text).c[1], rtol=1e-12)


def test_nonlinear_file_without_a_reachable_steady_state_says_what_to_add():
    text = """
    var x; varexo e; parameters a; a = 1;
    model; x^2 + a = 0.1*x(-1)^2 + e; end;
    markov_switching; P = [[0.9, 0.1], [0.2, 0.8]]; param a = [1, 2]; end;
    """
    with pytest.raises(SteadyStateError, match="steady_state_model block, or an initval block"):
        solve_ms_dsge(text)


def test_matrices_with_nan_are_refused_by_name():
    one = np.eye(1)
    with pytest.raises(ValueError, match="B of regime 1 contains NaN"):
        solve_ms_dsge([one] * 2, [-2 * one, np.nan * one], [0.5 * one] * 2, [one] * 2, P)

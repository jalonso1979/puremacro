"""Decision rules whose coefficients are large and offset each other.

Two states can move together: the debt of a constrained farmer is the price of land times
the land he holds. The rule then has coefficients in the thousands or millions on both, and
their effects cancel in every state the model visits. Working precision keeps the rule to its
last digit, but not the residual of the equations nor a covariance solved from the squares of
the coefficients.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

from puremacro.dsge import klein, load_mod
from puremacro.dsge._moments import _lyapunov_series, _state_covariance
from puremacro.dsge.klein import klein_solve

# Kiyotaki and Moore (1997), section 2, with the gatherers' production function (z + k')^alpha.
CREDIT_CYCLE = """
var x xp b k kp q mu phi C Y; varexo ed;
parameters alpha m Kbar beta betap a c z;
alpha = 1/3; m = 0.5; Kbar = 1; betap = 0.99; beta = 0.98; a = 0.7; c = 0.3; z = 0.01;
model;
  1 + phi = (beta*(1 + phi(+1)) + mu)/betap;
  q*(1 + phi) + beta*c*phi(+1) = beta*(1 + phi(+1))*((1 + ed(+1))*(a + c) + q(+1)) + mu*q(+1);
  q*(k - k(-1)) + b(-1)/betap + x = (1 + ed)*(a + c)*k(-1) + b;
  b = betap*q(+1)*k;
  q = betap*((1 + ed(+1))*alpha*(z + kp)^(alpha - 1) + q(+1));
  x + m*xp = (1 + ed)*(a + c)*k(-1) + m*(1 + ed)*(z + kp(-1))^alpha;
  k + m*kp = Kbar;
  x = c*k(-1);
  C = x + m*xp;
  Y = C;
end;
steady_state_model;
  q = a/(1 - betap); kp = (betap*alpha/a)^(1/(1 - alpha)) - z; k = Kbar - m*kp; b = betap*q*k;
  xp = (a*k + m*(z + kp)^alpha)/m; phi = (a*(beta - 1) + beta*c)/(a*(1 - beta));
  mu = (betap - beta)*beta*c/(a*(1 - beta)); x = c*k; C = x + m*xp; Y = C;
end;
shocks; var ed = 0.0011^2; end;
"""

# The linearised model solved in arithmetic of 60 digits: coefficients on b(-1) and k(-1),
# variance, and response of kp to a unit shock. Dynare 7.2 prints 81.70778518 for the variance
# of mu and -0.01031252717/0.0011 for the third response.
RULES = {
    "b": (-7864.4381674262, 550455.62065266), "k": (-112.36354669195, 7864.6617236095),
    "kp": (224.7270933839, -15729.323447219), "q": (-416.08273186662, 29122.87865154),
    "mu": (9595.3838148796, -671609.69935487), "phi": (12446.747769351, -871185.21662017),
}
VARIANCES = {
    "x": 0.0010083983358913, "xp": 9.0538667489943e-6, "b": 54.887586851219, "k": 0.011204425954347,
    "kp": 0.04481770381739, "q": 0.15363781329636, "mu": 81.707784577934, "phi": 137.48347805117,
    "C": 0.00096312787428735,
}
# Correlations and autocorrelations of the same solution. Dynare 7.2 prints 0.2643 for k and Y.
CORRELATIONS = {
    ("k", "Y"): 0.264347752371, ("k", "xp"): 0.734310326137, ("x", "C"): 0.999115353039,
    ("x", "xp"): -0.497474240096, ("k", "b"): 1.0, ("kp", "q"): -1.0, ("mu", "q"): -1.0,
}
AUTOCORRELATIONS = {
    "x": (0.2235561833, 0.04997736707, 0.01117274943), "xp": (-0.3653004715, -0.08166517915, -0.01825675576),
    "k": (0.2235561833, 0.04997736707, 0.01117274943), "mu": (0.2235561833, 0.04997736707, 0.01117274943),
    "Y": (0.2641138979, 0.05904429497, 0.01319971723),
}
# Other parameter values, also in 60 digits: (alpha, m, betap, beta, z), coefficients of k on
# b(-1) and k(-1), variances of k and q, and correlation of k with C.
OTHER_VALUES = [
    (("1/3", "1", "0.9975", "0.99", "0.5"), (-404.196732186, 113174.3776678),
     (0.2962814836, 1.209343686), 0.3071910463),
    (("0.8", "0.5", "0.999", "0.99", "0.5"), (-79.41373951786, 55589.56207288),
     (0.005623555583, 0.03798694361), 0.9619794848),
    (("1/3", "0.1", "0.99", "0.98", "0.01"), (-137.4811956256, 9622.721325425),
     (0.02107900366, 4.826839649), 0.0745043374),
    (("1/3", "0.1", "0.995", "0.985", "0.01"), (-273.4103490297, 38276.49192793),
     (0.08417125718, 19.00876357), 0.06133240991),
    (("1/3", "0.1", "0.9975", "0.99", "0.01"), (-545.2793863242, 152677.2739318),
     (0.3363944951, 75.44692558), 0.05485398793),
    (("1/3", "1", "0.99", "0.98", "0.01"), (-85.1102386306, 5957.120932471),
     (0.004884961389, 0.02918750095), 0.4801594587),
]
RESPONSE_KP = np.array([
    -0.206343967642, -0.0461294698443, -0.0103125282141, -0.00230542944727, -0.000515393008001,
    -0.000115219293746,
]) / 0.0011


def test_kiyotaki_and_moore_is_solved_to_the_digits_of_its_coefficients():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="klein_solve")       # nothing is lost
        model = load_mod(CREDIT_CYCLE)
    rule = model.decision_rules().ghx.loc[list(RULES), ["b", "k"]]
    np.testing.assert_allclose(rule, np.array(list(RULES.values())), rtol=1e-11)
    np.testing.assert_allclose(model.irf("ed", horizon=6)["kp"].iloc[:6], RESPONSE_KP, rtol=2e-6)
    moments = model.theoretical_moments().moments
    np.testing.assert_allclose(moments.loc[list(VARIANCES), "Variance"], list(VARIANCES.values()), rtol=5e-6)


def test_kiyotaki_and_moore_has_correlations_for_every_variable():
    result = load_mod(CREDIT_CYCLE).theoretical_moments()
    for (one, other), value in CORRELATIONS.items():
        assert result.correlation.loc[one, other] == pytest.approx(value, rel=1e-5), (one, other)
    lags = ["Lag 1", "Lag 2", "Lag 3"]
    np.testing.assert_allclose(
        result.autocorr.loc[list(AUTOCORRELATIONS), lags], list(AUTOCORRELATIONS.values()), rtol=1e-5)
    assert not result.correlation.isna().any(axis=None)
    assert not result.autocorr.isna().any(axis=None)


@pytest.mark.parametrize("options", [{}, {"hp_filter": 1600}, {"bandpass_filter": (6, 32)}],
                         ids=["unfiltered", "HP", "band-pass"])
def test_a_switched_off_process_next_to_offsetting_coefficients(options):
    # Both ends of one rule: s never moves, and the variables of the credit cycle move by much
    # less than the terms of their rules, which offset each other. Only s has no correlations.
    text = (CREDIT_CYCLE.replace("C Y; varexo ed;", "C Y s; varexo ed es;")
            .replace("  Y = C;\nend;", "  Y = C + s;\n  s = 0.5*s(-1) + es;\nend;")
            .replace("Y = C;\nend;\nshocks;", "Y = C; s = 0;\nend;\nshocks; var es; stderr 0;"))
    assert "Y = C + s;" in text and "s = 0;" in text and "var es; stderr 0;" in text
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = load_mod(text).theoretical_moments(**options)
        reference = load_mod(CREDIT_CYCLE).theoretical_moments(**options)
    others = [v for v in result.moments.index if v != "s"]
    assert result.moments.loc["s", "Std.Dev."] == 0.0
    assert result.correlation.loc["s", others].isna().all() and result.autocorr.loc["s"].isna().all()
    assert result.fevd.loc["s"].isna().all(axis=None)
    assert not result.correlation.loc[others, others].isna().any(axis=None)
    assert not result.autocorr.loc[others].isna().any(axis=None)
    np.testing.assert_allclose(result.moments.loc[others], reference.moments, rtol=1e-6)
    np.testing.assert_allclose(result.correlation.loc[others, others], reference.correlation, atol=1e-6)
    if not options:
        for (one, other), value in CORRELATIONS.items():
            assert result.correlation.loc[one, other] == pytest.approx(value, rel=1e-5), (one, other)


@pytest.mark.parametrize("values, rule, variances, correlation", OTHER_VALUES)
def test_kiyotaki_and_moore_with_other_parameter_values(values, rule, variances, correlation):
    alpha, m, betap, beta, z = values
    text = (CREDIT_CYCLE.replace("alpha = 1/3;", f"alpha = {alpha};").replace("m = 0.5;", f"m = {m};")
            .replace("betap = 0.99; beta = 0.98;", f"betap = {betap}; beta = {beta};")
            .replace("z = 0.01;", f"z = {z};"))
    with warnings.catch_warnings():
        # An exact rule is neither refused nor reported as accurate to only a few digits.
        warnings.filterwarnings("error", message="klein_solve: the returned solution")
        warnings.filterwarnings("error", message="the variances carry")
        model = load_mod(text)
        result = model.theoretical_moments()
    # The last digits depend on the processor: 3.6e-9 is the largest error of six of them.
    np.testing.assert_allclose(model.decision_rules().ghx.loc["k", ["b", "k"]], rule, rtol=1e-8)
    np.testing.assert_allclose(result.moments.loc[["k", "q"], "Variance"], variances, rtol=1e-4)
    assert result.correlation.loc["k", "C"] == pytest.approx(correlation, rel=1e-4)
    # The same variance, period by period.
    path = 0.0011 * model.irf("ed", horizon=2000)["k"]
    assert (path**2).sum() == pytest.approx(result.moments.loc["k", "Variance"], rel=1e-4)


@pytest.mark.parametrize("values", [case[0] for case in OTHER_VALUES])
def test_a_corrected_rule_is_kept_over_the_rule_of_the_decomposition(values, monkeypatch):
    # The error over the first two periods is rounding for every candidate here, so its order is
    # chance: on some processors it favoured the rule of the decomposition, the only one that is not
    # exact, and the model was refused. The order given here always favours that one.
    from puremacro.dsge import klein

    order = iter(range(1, 1000))
    monkeypatch.setattr(klein, "_path_violation", lambda *args: 1e-9 * next(order))
    alpha, m, betap, beta, z = values
    text = (CREDIT_CYCLE.replace("alpha = 1/3;", f"alpha = {alpha};").replace("m = 0.5;", f"m = {m};")
            .replace("betap = 0.99; beta = 0.98;", f"betap = {betap}; beta = {beta};")
            .replace("z = 0.01;", f"z = {z};"))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="klein_solve: the returned solution")
        load_mod(text)


def _persistent(size: float, ratio: float, root: float, redundant: bool) -> str:
    """One model, written with the value ``b = ratio * k`` of the stock ``k`` or without it."""
    law = f"-{size!r}*b(-1) + {ratio * size + root!r}*k(-1)" if redundant else f"{root!r}*k(-1)"
    return f"""
        var k {'b' if redundant else ''} a q y; varexo e u; model(linear);
        k = {law} + e + 0.3*a;
        {f'b = {ratio!r}*k;' if redundant else ''}
        a = 0.8*a(-1) + u;
        q = 0.95*q(+1) + k + 0.2*a;
        y = 0.5*y(-1) + 0.2*y(+1) + 0.1*q - k(-1);
        end; shocks; var e; stderr 1; var u; stderr 0.5; end;"""


@pytest.mark.parametrize("root", [-0.7, 0.25, 0.9, 0.99, 0.999])
@pytest.mark.parametrize("size, ratio", [(5.0, 70.0), (100.0, 5.0), (300.0, 70.0), (1000.0, 5.0)])
def test_a_redundant_state_does_not_change_the_moments(size, ratio, root):
    # Before, at size 300 and root 0.999 the variance of k was 1111.5 instead of 780.4 with no
    # warning, and most correlations were NaN from size 5.
    names = ["k", "a", "q", "y"]
    wanted = load_mod(_persistent(1.0, ratio, root, False)).theoretical_moments()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = load_mod(_persistent(size, ratio, root, True)).theoretical_moments()
    # The coefficients squared, with errors that add up over 1 / (1 - root) periods.
    tol = 50 * np.finfo(float).eps * (2 * size * ratio) ** 2 / (1 - abs(root)) ** 0.5
    np.testing.assert_allclose(
        found.moments.loc[names, "Variance"], wanted.moments.loc[names, "Variance"], rtol=tol)
    np.testing.assert_allclose(
        found.correlation.loc[names, names], wanted.correlation.loc[names, names], atol=tol)
    np.testing.assert_allclose(found.autocorr.loc[names], wanted.autocorr.loc[names], atol=tol)
    assert found.correlation.loc["b", "k"] == pytest.approx(1.0)
    np.testing.assert_allclose(
        found.fevd.xs("Infinity", level="Horizon").loc[names],
        wanted.fevd.xs("Infinity", level="Horizon").loc[names], atol=100 * tol)


def test_the_filtered_moments_of_proportional_states():
    names = ["k", "a", "q", "y"]
    wanted, found = (
        load_mod(_persistent(300.0, 70.0, 0.99, redundant)).theoretical_moments(hp_filter=1600)
        for redundant in (False, True))
    np.testing.assert_allclose(
        found.moments.loc[names, "Variance"], wanted.moments.loc[names, "Variance"], rtol=1e-5)
    np.testing.assert_allclose(
        found.correlation.loc[names, names], wanted.correlation.loc[names, names], atol=1e-5)


@pytest.mark.parametrize("root", [0.25, -0.7, 0.99, 0.9999])
@pytest.mark.parametrize("size", [1.0, 100.0, 3000.0])
@pytest.mark.parametrize("solve", [
    lambda a, b: _state_covariance(a, b, np.eye(1)), lambda a, b: _lyapunov_series(a, b @ b.T),
])
def test_proportional_states_with_a_persistent_root(solve, size, root):
    # b = 64 k and k = -size b(-1) + (64 size + root) k(-1) + e. The powers of the transition,
    # squared in working precision, lost what is left after the coefficients offset each other.
    law = np.array([-size, 64.0 * size + root])
    left = law[1] - 64.0 * size                     # the root of the rounded coefficients
    x = solve(np.array([64.0 * law, law]), np.array([[64.0], [1.0]]))
    tol = 1e-12 + 10 * np.finfo(float).eps * (128 * size) ** 2
    np.testing.assert_allclose(x * (1 - left**2), [[4096.0, 64.0], [64.0, 1.0]], rtol=tol)


def test_variances_that_rounding_reaches_are_reported_or_refused():
    def variance(size: float) -> float:
        law = np.array([-size, 70.0 * size + 0.5])
        return _state_covariance(np.array([70.0 * law, law]), np.array([[70.0], [1.0]]), np.eye(1))[1, 1]

    with pytest.warns(RuntimeWarning, match="the variances carry a relative rounding error of about"):
        assert variance(2.0**14) == pytest.approx(4 / 3, rel=1e-2)
    with pytest.raises(np.linalg.LinAlgError, match="no accurate solution"):
        variance(2.0**20)


def test_a_difference_between_equal_countries_is_not_a_failure():
    # The gap between two countries hit by one shock is zero up to rounding, and so is what
    # depends on it. Neither is an error of the variances of the countries.
    text = """
        var x1 x2 gap d y; varexo e; model(linear);
        x1 = 0.9*x1(-1) - 0.3*gap(-1) + 0.1*e; x2 = 0.9*x2(-1) + 0.3*gap(-1) + 0.1*e;
        gap = 0.7*x1(-1) - 0.7*x2(-1) + 0.2*gap(-1); d = 0.5*d(-1) + gap(-1);
        y = 0.95*y(+1) + x1 + d;
        end; shocks; var e; stderr 1; end;"""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="the variances carry")
        result = load_mod(text).theoretical_moments()
    np.testing.assert_allclose(result.moments.loc[["x1", "x2"], "Variance"], 0.01 / 0.19, rtol=1e-12)
    assert result.moments.loc["y", "Variance"] == pytest.approx(0.01 / 0.19 / (1 - 0.95 * 0.9)**2, rel=1e-12)
    assert result.correlation.loc["x1", ["gap", "d"]].isna().all()


def _nonlinear(size: float, ratio: float, root: float, redundant: bool) -> str:
    law = f"-{size!r}*b(-1) + {ratio * size + root!r}*k(-1)" if redundant else f"{root!r}*k(-1)"
    return f"""
        var k {'b' if redundant else ''} a y; varexo e u; model;
        k = {law} + e + 0.3*a;
        {f'b = {ratio!r}*k;' if redundant else ''}
        a = 0.8*a(-1) + u;
        y = exp(0.5*k) + 0.2*a*k(-1) - 1 + 0.3*y(+1);
        end; initval; k = 0; {'b = 0;' if redundant else ''} a = 0; y = 0; end;
        shocks; var e; stderr 0.1; var u; stderr 0.05; end;"""


@pytest.mark.parametrize("order, size, ratio, tol", [
    (2, 10.0, 70.0, 1e-5), (2, 100.0, 5.0, 1e-5), (3, 3.0, 5.0, 1e-5), (3, 1.0, 70.0, 1e-3),
])
def test_pruned_moments_with_a_redundant_persistent_state(order, size, ratio, tol):
    # At order 3 with b = 70 k the variance of y was 9 percent too low, with no message.
    names, option = ["k", "a", "y"], {"pruning": True} if order == 2 else {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="the variances carry a relative rounding error")
        wanted, found = (
            load_mod(_nonlinear(size, ratio, 0.95, redundant), order=order).theoretical_moments(**option)
            for redundant in (False, True))
    np.testing.assert_allclose(found.moments.loc[names], wanted.moments.loc[names], rtol=tol, atol=1e-12)
    np.testing.assert_allclose(found.autocorr.loc[names], wanted.autocorr.loc[names], atol=tol)


def test_second_order_means_that_rounding_reaches_are_reported():
    # In 60 digits the mean of mu is 0.27584532, 0.0046 standard deviations below the result. The
    # terms of the two states are of size 2e4 and offset each other. 7.1.1 returned -150.5.
    credit = load_mod(CREDIT_CYCLE, order=2)
    message = "the second-order means carry a rounding error of about .* standard deviations"
    with pytest.warns(RuntimeWarning, match=message):
        moments = credit.theoretical_moments().moments
    assert moments.loc["mu", "Mean"] == pytest.approx(0.27584532, abs=0.02 * moments.loc["mu", "Variance"] ** 0.5)
    for method in (credit.ergodic_mean, credit.risk_decomposition, credit.risky_steady_state):
        with pytest.warns(RuntimeWarning, match=message):
            method()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="the second-order means carry")
        redundant = load_mod(_nonlinear(3000.0, 70.0, 0.95, True), order=2)
        plain = load_mod(_nonlinear(1.0, 70.0, 0.95, False), order=2)
        np.testing.assert_allclose(redundant.theoretical_moments().moments.loc[["k", "a", "y"], "Mean"],
                                   plain.theoretical_moments().moments.loc[["k", "a", "y"], "Mean"],
                                   atol=1e-5)  # 4e-5 standard deviations; the warning starts at 1e-3


def _offsetting(seed: int, power: int | None = None):
    """Klein form of ``M (I - F L^-1)(I - T L) y_t = M R e_t`` with a ``T`` of offsetting columns.

    Every number is a short binary fraction, so the matrices are exact and the unique stable
    solution of the rounded model is ``y_t = T y_{t-1} + R e_t``. ``T`` has one root, 1/4.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 6))
    ratio = float(rng.integers(3, 200))
    size = 2.0 ** int(rng.integers(3, 9) if power is None else power)
    up = np.concatenate([[ratio, 1.0], rng.integers(-3, 4, n - 2).astype(float)])
    across = np.concatenate([[-size, ratio * size + 0.25], np.zeros(n - 2)])
    back = np.outer(up, across)
    forward = np.triu(rng.integers(-3, 4, (n, n)) / 4.0, 1) + np.diag(rng.integers(-3, 4, n) / 4.0)
    mix = np.eye(n) + np.triu(rng.integers(-2, 3, (n, n)) / 2.0, 1)
    impact = rng.integers(-4, 5, (n, 2)) / 4.0
    a, b = np.zeros((n + 2, n + 2)), np.zeros((n + 2, n + 2))
    a[:n, 2:], b[:n, :2], b[:n, 2:] = -mix @ forward, (mix @ back)[:, :2], -(mix + mix @ forward @ back)
    a[n:, :2], b[n:, 2:] = np.eye(2), np.eye(n)[:2]
    return a, b, np.vstack([mix @ impact, np.zeros((2, 2))]), back[:, :2], impact


def test_random_rules_with_offsetting_coefficients():
    # Before, one step of refinement with a residual in working precision could leave the
    # rule with three digits. An error of eps times the squared coefficients cannot be avoided.
    eps = np.finfo(float).eps
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="klein_solve: some decision rules have very large")
        warnings.filterwarnings("error", message="klein_solve: the returned solution")
        for seed in range(200):
            a, b, c, rule, impact = _offsetting(seed)
            sol = klein_solve(a, b, n_pre=2, C=c)
            size = np.abs(rule).max()
            assert sol.eu == (1, 1), seed
            np.testing.assert_allclose(sol.F, rule, rtol=0, atol=1e-10 * size, err_msg=str(seed))
            np.testing.assert_allclose(sol.G, rule[:2], rtol=0, atol=1e-10 * size, err_msg=str(seed))
            np.testing.assert_allclose(sol.L, impact, atol=10 * eps * size**2 + 1e-12, err_msg=str(seed))


def test_a_refinement_step_that_does_harm_is_not_taken(monkeypatch):
    a, b, c, rule, _ = _offsetting(1)
    step = klein._newton_step
    before = klein_solve(a, b, n_pre=2, C=c).F
    monkeypatch.setattr(klein, "_newton_step", lambda *args: tuple(1.001 * x for x in step(*args)))
    after = klein_solve(a, b, n_pre=2, C=c).F
    np.testing.assert_allclose(before, rule, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(after, rule, rtol=0, atol=1e-9 * np.abs(rule).max())


def test_coefficients_too_large_for_working_precision_are_reported():
    # The rule is right to ten digits, but its coefficients of 4e8 leave fewer than three in
    # what is left after they offset each other.
    a, b, c, *_ = _offsetting(5, power=14)
    with pytest.warns(RuntimeWarning, match="very large coefficients that offset each other"):
        klein_solve(a, b, n_pre=2, C=c)
    a, b, c, *_ = _offsetting(5, power=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        klein_solve(a, b, n_pre=2, C=c)


def test_the_residual_is_computed_in_twice_the_working_precision():
    from fractions import Fraction

    rng = np.random.default_rng(4)
    exact = np.vectorize(Fraction)
    for _ in range(20):
        n, n_x = 5, 2
        scale = 10.0 ** rng.integers(-8, 9, (n, 1))
        a, b = rng.normal(size=(n, n)) * scale, rng.normal(size=(n, n)) * scale
        f, x = 1e5 * rng.normal(size=(n - n_x, n_x)), 1e3 * rng.normal(size=(n, 3))
        target = (a[:, :n_x] + a[:, n_x:] @ f) @ x[:n_x] - b[:, n_x:] @ x[n_x:]
        rest = (exact(a[:, :n_x]) + exact(a[:, n_x:]).dot(exact(f))).dot(exact(x[:n_x]))
        rest = rest - exact(b[:, n_x:]).dot(exact(x[n_x:])) - exact(target)
        gap = klein._violation(a, b, f, x, target)
        np.testing.assert_allclose(gap, rest.astype(float), rtol=1e-8, atol=1e-20 * np.abs(target).max())


# Derivatives of land with respect to the shock in the nonlinear model. With perfect foresight
# land follows betap k u(k) = a k(-1) after the period of the shock, with
# u(k) = alpha (z + (Kbar - k)/m)^(alpha - 1), and one more equation holds on impact; the
# derivatives follow from the series of both. In arithmetic of 80 digits: betap, the discount
# factor of the farmer used with it, and the first, second and third derivative.
LAND_ON_THE_SHOCK = {
    "0.99": ("0.98", 93.792712564671271, -5932663.9208598955, 1117689857468.4837),
    "0.96": ("0.95", 24.12795856029465, -104065.25291813118, 1307936186.0649339),
    "0.90": ("0.85", 10.177150686354075, -8357.660310928535, 19127970.068078258),
}
THIRD_ORDER_WARNING = "the third-order terms of the rule carry a relative rounding error of about"


def _credit_cycle(betap: str, deviations: bool = False) -> str:
    text = CREDIT_CYCLE.replace("betap = 0.99; beta = 0.98;", f"betap = {betap}; beta = {LAND_ON_THE_SHOCK[betap][0]};")
    return _in_deviations(text) if deviations else text


def _in_deviations(text: str) -> str:
    """The same model with every variable measured from its steady state, which becomes zero."""
    names = "x xp b k kp q mu phi C Y".split()
    variable = re.compile(rf"\b({'|'.join(names)})\b(\([+-]1\))?")
    head, rest = text.split("\nmodel;", 1)
    equations, rest = rest.split("end;\nsteady_state_model;")
    levels, tail = rest.split("end;", 1)
    values = [variable.sub(r"\1_ss", line.strip()) for line in levels.split(";") if line.strip()]
    assert len(values) == len(names)
    declared = " ".join(name + "_ss" for name in names)
    equations = variable.sub(r"(\1_ss + \1\2)", equations)
    zeros = " ".join(name + " = 0;" for name in names)
    return (
        f"{head}\nparameters {declared};\n{'; '.join(values)};\n"
        f"model;{equations}end;\nsteady_state_model;\n  {zeros}\nend;{tail}"
    )


def _land_on_the_shock(solution) -> list[float]:
    row = list(solution.variable_names).index("k")
    return [float(np.asarray(getattr(solution, name))[row].ravel()[0]) for name in ("ghu", "ghuu", "ghuuu")]


FORMS = pytest.mark.parametrize("deviations", [False, True], ids=["levels", "deviations"])


@FORMS
@pytest.mark.parametrize("betap", ["0.99", "0.96"])
def test_third_order_terms_that_rounding_reaches_are_reported(betap, deviations):
    # The coefficients of the rule are of 9e5 and 2e4. The third derivative of land was
    # -4.4e15 instead of 1.1e12 in the first case and 0.15 percent off in the second, and
    # load_mod, irf, girf and simulate returned it without a message. The derivatives are the
    # same with the variables in deviations from the steady state, whose levels are all zero.
    _, first, second, third = LAND_ON_THE_SHOCK[betap]
    with pytest.warns(RuntimeWarning, match=THIRD_ORDER_WARNING) as caught:
        solution = load_mod(_credit_cycle(betap, deviations), order=3)
    computed = _land_on_the_shock(solution)
    assert computed[0] == pytest.approx(first, rel=1e-9)
    assert computed[1] == pytest.approx(second, rel=1e-6)
    message = next(str(w.message) for w in caught if THIRD_ORDER_WARNING in str(w.message))
    estimate = float(message.split(THIRD_ORDER_WARNING)[1].split()[0].rstrip(",:;"))
    error = abs(computed[2] / third - 1.0)
    # The estimate is of the size of the error, as far as an error of 100 percent or more goes.
    assert estimate > 1e-4 and estimate > min(error, 1.0) / 100.0
    assert "irf, girf and simulate" in message


@FORMS
def test_third_order_terms_that_rounding_does_not_reach_are_right_and_quiet(deviations):
    # Coefficients of 1,250: the terms are solved twice, and a millionth of them changes.
    _, first, second, third = LAND_ON_THE_SHOCK["0.90"]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="the third-order terms")
        solution = load_mod(_credit_cycle("0.90", deviations), order=3)
    computed = _land_on_the_shock(solution)
    assert computed[0] == pytest.approx(first, rel=1e-10)
    assert computed[1] == pytest.approx(second, rel=1e-8)
    assert computed[2] == pytest.approx(third, rel=1e-4)


def test_every_way_to_a_third_order_rule_reports_its_rounding():
    model = load_mod(CREDIT_CYCLE)
    with pytest.warns(RuntimeWarning, match=THIRD_ORDER_WARNING):
        solution = model.solve_third_order()
    with pytest.warns(RuntimeWarning, match=THIRD_ORDER_WARNING):
        model.solve(order=3)
    # The first- and second-order terms are right, so the rule is returned and can be used.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(solution.irf("ed", horizon=4).to_numpy()).all()
        assert np.isfinite(solution.girf("ed", horizon=4).to_numpy()).all()
        assert np.isfinite(solution.simulate(periods=20).controls.to_numpy()).all()


def test_ordinary_models_are_solved_once_at_third_order(monkeypatch):
    from puremacro.dsge import dynare
    from puremacro.dsge.pruning import canonical_growth_3rd_order

    calls = []
    first_order = dynare.build_dynare
    monkeypatch.setattr(dynare, "build_dynare", lambda *args, **options: calls.append(1) or first_order(*args, **options))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="the third-order terms")
        canonical_growth_3rd_order()
    assert len(calls) == 1


def test_a_third_order_rule_that_is_not_solved_again_is_reported():
    from puremacro.dsge.dynare import _warn_third_order_rounding

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solution = load_mod(_credit_cycle("0.96"), order=3)
    moved = {}

    def fails(levels):
        moved.update(levels)
        raise np.linalg.LinAlgError("no stable solution")

    with pytest.warns(RuntimeWarning, match="cannot be trusted.*LinAlgError: no stable solution"):
        _warn_third_order_rounding(solution, fails)
    # Every level moved by one unit in its last digit, away from zero; a zero stays.
    for name, level in solution.steady_state.items():
        assert moved[name] == (np.nextafter(level, np.copysign(np.inf, level)) if level else 0.0), name


def test_the_second_solve_moves_the_first_derivatives_in_their_last_digit(monkeypatch):
    # A level of zero cannot move, and one next to a large constant moves nothing. The rounding
    # of the derivatives is there in every model, so they are moved as well.
    from puremacro.dsge import dynare

    solved = []
    solve = dynare._solve_lead_lag_system

    def recorded(*blocks, **options):
        solved.append([np.array(block) for block in blocks[:4]])
        return solve(*blocks, **options)

    monkeypatch.setattr(dynare, "_solve_lead_lag_system", recorded)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        load_mod(_credit_cycle("0.96", deviations=True), order=3)
    assert len(solved) == 2
    for first, second in zip(*solved):
        assert np.count_nonzero(first)
        np.testing.assert_array_equal(
            second, np.where(first != 0.0, np.nextafter(first, np.copysign(np.inf, first)), 0.0))

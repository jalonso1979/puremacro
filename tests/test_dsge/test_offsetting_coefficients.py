"""Decision rules whose coefficients are large and offset each other.

Two states can move together: the debt of a constrained farmer is the price of land times
the land he holds. The rule then has coefficients in the thousands or millions on both, and
their effects cancel in every state the model visits. Working precision keeps the rule to its
last digit, but not the residual of the equations nor a covariance solved from the squares of
the coefficients.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro.dsge import klein, load_mod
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

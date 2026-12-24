"""The curvature at the mode of a model with a unit root.

The Kalman filter starts a unit root from a variance of 1e6, which leaves the likelihood good
to 1e-6 instead of 1e-12. The references are the joint normal density of all the
observations, taken without the filter in ``_joint_density``.
"""
from __future__ import annotations

import math
import warnings
import zlib

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import load_mod
from puremacro.dsge.priors import log_prior
from puremacro.numerics import _curvature_steps, numerical_hessian

from ._joint_density import log_density


def _fit(model, data, **kwargs):
    options = dict(n_draws=2, n_chains=1, burn_in=2, seed=1) | kwargs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.estimate(data, **options)


_LEVEL = """
var {order};
varexo e u;
parameters rho;
rho = 0.8;
model(linear); tau = tau(-1) + e; c = rho*c(-1) + u; y = tau + c; end;
shocks; var e; stderr {e}; var u; stderr {u}; end;
varobs y;
estimated_params;
rho, 0.8, normal_pdf, 0.7, 0.2;
stderr e, {e}, normal_pdf, {e}, {e};
stderr u, {u}, normal_pdf, {u}, {u};
end;
"""
_PRIOR = np.array([[0.7, 0.2], [0.5, 0.5], [1.0, 1.0]])


def _level_data(T=160):
    rng = np.random.default_rng(4)
    c, tau = np.zeros(T), np.cumsum(0.5 * rng.normal(size=T))
    for t in range(1, T):
        c[t] = 0.8 * c[t - 1] + rng.normal()
    return tau + c


@pytest.mark.parametrize("units", [1.0, 0.01])
@pytest.mark.parametrize("order", ["y tau c", "c tau y", "tau y c"])
def test_the_curvature_of_a_unit_root_model_is_not_rounding(order, units):
    """A random walk plus an autoregression. With the data in decimals the standard deviation
    of ``rho`` at the mode was 11 to 15% too small, depending on the order of the ``var`` line."""
    y = _level_data()
    model = load_mod(_LEVEL.format(order=order, e=0.5 * units, u=units))
    fit = _fit(model, pd.DataFrame({"y": units * y}), mode_compute="csminwel")
    scale = np.array([1.0, units, units])
    mode = np.array([fit.mode[k] for k in ("rho", "SE_e", "SE_u")]) / scale

    def minus(theta):
        prior = 0.5 * (((theta - _PRIOR[:, 0]) / _PRIOR[:, 1]) ** 2).sum()
        return prior - log_density(units * y[:, None], np.ones((1, 2)), np.diag([1.0, theta[0]]),
                                   np.eye(2), units * theta[1:])

    exact = np.linalg.inv(numerical_hessian(minus, mode, h=1e-3))
    sd = np.sqrt(np.diag(exact))
    got = fit.mode_hessian_inv / np.outer(scale, scale)
    np.testing.assert_allclose(np.sqrt(np.diag(got)), sd, rtol=0.01)
    np.testing.assert_allclose(got / np.outer(sd, sd), exact / np.outer(sd, sd), atol=0.02)


_GROWTH = """
var {order};
varexo e u;
parameters al be de rho;
al = 0.33; be = 0.99; de = 0.025; rho = 0.8;
model;
1/c = be/c(+1)*(al*y(+1)/k + 1 - de);
c + k = y + (1 - de)*k(-1);
y = z*k(-1)^al;
log(z) = log(z(-1)) + e;
g = rho*g(-1) + u;
ly = log(y) + g;
end;
initval; z = 1; k = {k!r}; y = {y!r}; c = {c!r}; g = 0; ly = {ly!r}; end;
steady;
shocks; var e; stderr 0.01; var u; stderr 0.01; end;
varobs ly;
estimated_params;
rho, 0.8, normal_pdf, 0.7, 0.2;
stderr e, 0.01, normal_pdf, 0.01, 0.005;
end;
"""


def _growth_model(rho, al=0.33, be=0.99, de=0.025):
    """The growth model with random-walk technology, solved by hand to first order.

    ``Z, T, R`` for the states ``k``, ``z``, ``g`` and ``k(-1)`` in deviations, and the steady
    state of ``k``, ``y`` and ``c``. Observed is ``log y`` plus the autoregression ``g``.
    """
    k = (al / (1.0 / be - 1.0 + de)) ** (1.0 / (1.0 - al))
    y = k ** al
    c = y - de * k
    slope = al * y / k
    weight = c * be * al / k
    G = 1.0 + 1.0 / be - weight * (slope - y / k)
    a = 0.5 * (G - math.sqrt(G * G - 4.0 / be))
    b = -weight * y / (a + 1.0 - G)
    Z = np.array([[0.0, 1.0, 1.0, slope / y]])
    T = np.array([[a, b, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, rho, 0.0], [1.0, 0.0, 0.0, 0.0]])
    R = np.array([[b, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    return Z, T, R, (k, y, c)


def _growth_data(seed, periods=150):
    """A sample from the hand solution with ``rho = 0.8`` and shocks of 0.01."""
    Z, T, R, (_, y, _) = _growth_model(0.8)
    shocks = 0.01 * np.random.default_rng(seed).normal(size=(periods, 2))
    state, out = np.zeros(4), []
    for e in shocks:
        state = T @ state + R @ e
        out.append(float(Z[0] @ state) + math.log(y))
    return pd.DataFrame({"ly": out})


@pytest.mark.parametrize("order", ["c k y z g ly", "z y ly g k c", "g z k ly c y"])
def test_the_curvature_of_a_growth_model_with_a_unit_root_is_not_rounding(order):
    """Log output in decimals. The standard deviation of ``rho`` at the mode was 0.10 with one
    order of the ``var`` line and 0.13 with another, against 0.17."""
    Z, T, R, (k, y, c) = _growth_model(0.8)
    model = load_mod(_GROWTH.format(order=order, k=k, y=y, c=c, ly=math.log(y)))
    data = _growth_data(27)
    fit = _fit(model, data, mode_compute="csminwel")
    assert fit.mode_hessian_kind == "hessian"
    mode = np.array([fit.mode["rho"], fit.mode["SE_e"]])

    def minus(theta):
        Z, T, R, _ = _growth_model(theta[0])
        prior = log_prior({"rho": theta[0], "SE_e": theta[1]}, fit.priors)
        return -prior - log_density(data[["ly"]].to_numpy() - math.log(y), Z, T, R,
                                    np.array([theta[1], 0.01]))

    assert fit.log_post_mode == pytest.approx(-minus(mode), abs=1e-4)
    exact = np.sqrt(np.diag(np.linalg.inv(numerical_hessian(minus, mode, h=1e-3 * mode))))
    np.testing.assert_allclose(np.sqrt(np.diag(fit.mode_hessian_inv)), exact, rtol=0.02)


@pytest.mark.parametrize("noise", [0.0, 1e-12, 1e-9, 1e-7, 1e-6, 1e-5])
def test_the_steps_stand_above_the_rounding_error_of_the_function(noise):
    """A quadratic with standard deviations of 0.05 and 0.001 given the other parameter, plus an
    error that changes with the last digit of the point."""
    H = np.diag([20.0, 1000.0]) @ np.array([[1.0, 0.4], [0.4, 1.0]]) @ np.diag([20.0, 1000.0])
    x = np.array([0.6, 0.01])

    def f(point):
        error = np.random.default_rng(zlib.crc32(point.tobytes())).standard_normal() if noise else 0.0
        return -393.0 + 0.5 * (point - x) @ H @ (point - x) + noise * error

    steps, gradient, curvature = _curvature_steps(f, x)
    close = max(5e-3, 5e3 * noise) if noise else 1e-8
    np.testing.assert_allclose(curvature, np.diag(H), rtol=close)
    np.testing.assert_allclose(np.linalg.inv(numerical_hessian(f, x, h=steps)), np.linalg.inv(H),
                               rtol=max(1e-6, 2.0 * close))
    if noise < 1e-9:                      # a step that was long enough stays
        assert steps[0] == 1e-4


def test_a_step_that_was_long_enough_is_the_one_of_before():
    """A parameter in units of a million: 1e-4 is lost in rounding and 0.1 is not. A longer step
    would add the fourth derivative of ``n log(sd) + n s^2 / (2 sd^2)`` to the second."""
    n, s = 60, 1.1e4

    def f(point):
        return n * math.log(point[0]) + 0.5 * n * s ** 2 / point[0] ** 2

    steps, _, curvature = _curvature_steps(f, np.array([s]))
    assert steps[0] == pytest.approx(0.1, rel=1e-12)
    assert curvature[0] == pytest.approx(2.0 * n / s ** 2, rel=1e-4)


@pytest.mark.parametrize("value", [4e5, 1.5e7])
@pytest.mark.parametrize("lower", [-math.inf, 0.0])
def test_a_parameter_that_runs_off_to_infinity_has_no_curvature(value, lower):
    """``60 / x`` falls by 0.0002 log points at most from 4e5 to infinity, and its second
    difference over any step that rounding does not blur says nothing of the one at the point."""
    def f(point):
        return 60.0 / point[0] + 0.5 * (point[1] - 1.0) ** 2 if point[0] > lower else math.inf

    _, _, curvature = _curvature_steps(f, np.array([value, 1.0]))
    assert curvature[0] == 0.0
    assert curvature[1] == pytest.approx(1.0, rel=1e-6)
    # Where the second derivative can be measured, it is reported.
    _, _, curvature = _curvature_steps(f, np.array([1e3, 1.0]))
    assert curvature[0] == pytest.approx(120.0 / 1e3 ** 3, rel=1e-2)


def test_flat_at_a_bound_and_steep_are_told_apart():
    def curvature(f, x):
        return float(_curvature_steps(f, np.array([x]))[2][0])

    assert curvature(lambda p: 3.0, 0.3) == 0.0
    assert curvature(lambda p: 3.0 if 0.0 <= p[0] <= 1.0 else math.inf, 0.3) == 0.0
    assert math.isnan(curvature(lambda p: 3.0 + p[0] if p[0] >= 0.0 else math.inf, 0.0))
    assert curvature(lambda p: 0.5 * (p[0] - 3e6) ** 2 / 1e12, 3e6) == pytest.approx(1e-12, rel=1e-3)
    assert curvature(lambda p: 0.5 * (p[0] - 3e-9) ** 2 / 1e-18, 3e-9) == pytest.approx(1e18, rel=1e-6)
    assert curvature(lambda p: -0.5 * (p[0] - 3.0) ** 2, 3.0) == pytest.approx(-1.0, rel=1e-6)

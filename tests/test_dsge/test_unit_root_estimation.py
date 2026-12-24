"""The mode search, the curvature at the mode and the warnings of a model with a unit root.

The Kalman filter starts a unit root from a variance of 1e6, which leaves the likelihood good
to 1e-6 instead of 1e-12, and the data can be at any level. The references are the joint
normal density of all the observations, taken without the filter in ``_joint_density``.
"""
from __future__ import annotations

import math
import warnings
import zlib

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult, minimize

from puremacro.dsge import load_mod
from puremacro.dsge.priors import log_prior
from puremacro.dsge.sw07_data import load_sw07_data
from puremacro.numerics import _curvature_steps, numerical_hessian

from ._joint_density import log_density

_TREND_CYCLE = """
var lgdp tau c infl;
varexo e_tau e_c e_pi;
parameters phi1 phi2 kap rpi pibar;
phi1 = 1.3; phi2 = -0.4; kap = 0.05; rpi = 0.7; pibar = {pibar};
model(linear);
lgdp = tau + c;
tau = tau(-1) + e_tau;
c = phi1*c(-1) + phi2*c(-2) + e_c;
infl = (1-rpi)*pibar + rpi*infl(-1) + kap*c + e_pi;
end;
steady_state_model; tau = 0; c = 0; lgdp = 0; infl = pibar; end;
shocks; var e_tau; stderr {tau}; var e_c; stderr {c}; var e_pi; stderr {pi}; end;
varobs lgdp infl;
estimated_params;
phi1, 1.3, normal_pdf, 1.3, 0.2;
phi2, -0.4, normal_pdf, -0.4, 0.2;
kap, 0.05, gamma_pdf, 0.05, 0.03;
rpi, 0.7, beta_pdf, 0.6, 0.15;
pibar, {pibar}, normal_pdf, {pibar}, {pibar_sd};
stderr e_tau, {tau}, inv_gamma_pdf, {tau}, {wide};
stderr e_c, {c}, inv_gamma_pdf, {c}, {wide};
stderr e_pi, {pi}, inv_gamma_pdf, {pi}, {wide};
end;
"""


def _trend_cycle(units):
    sizes = dict(pibar=0.6, pibar_sd=0.15, tau=0.4, c=0.4, pi=0.2, wide=2.0)
    return load_mod(_TREND_CYCLE.format(**{k: repr(v * units) for k, v in sizes.items()}))


def _gdp_and_inflation(level, units, first="1984Q1"):
    us = load_sw07_data(first_obs=first, last_obs="2004Q4")
    return pd.DataFrame({"lgdp": units * (us["gdp_growth"].cumsum() + level), "infl": units * us["infl"]})


def _trend_cycle_log_likelihood(p, data, growth):
    """The trend-cycle model solved by hand: the states are ``tau``, ``c``, ``c(-1)`` and
    inflation less its mean."""
    phi1, phi2, kap, rpi = p["phi1"], p["phi2"], p["kap"], p["rpi"]
    T = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, phi1, phi2, 0.0], [0.0, 1.0, 0.0, 0.0],
                  [0.0, kap * phi1, kap * phi2, rpi]])
    R = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, kap, 1.0]])
    Z = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    y = np.column_stack([data["lgdp"] - growth * np.arange(len(data)), data["infl"] - p["pibar"]])
    return log_density(y, Z, T, R, np.array([p["SE_e_tau"], p["SE_e_c"], p["SE_e_pi"]]))


def _fit(model, data, **kwargs):
    options = dict(n_draws=2, n_chains=1, burn_in=2, seed=1) | kwargs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.estimate(data, **options)


def _warnings_of(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in caught]


_ABOUT_THE_MODE = ("NOT a local maximum", "stopped before", "Newton step", "NOT one", "proposal failed")
_OTHER_START = {"phi1": 1.1, "phi2": -0.2, "rpi": 0.4, "SE_e_c": 0.8, "SE_e_pi": 0.1}


@pytest.mark.parametrize("level, units, start", [
    (0.0, 1.0, None), (300.0, 1.0, None), (400.0, 1.0, None), (900.0, 1.0, None), (1200.0, 1.0, None),
    (900.0, 1.0, _OTHER_START), (900.0, 0.01, None), (500.0, 0.01, _OTHER_START),
])
def test_the_default_search_finds_the_mode_at_any_level_of_the_data(level, units, start):
    """100 log GDP and inflation, in percent and in decimals. The search stayed at the starting
    values, 14 log points below the mode, at levels 300, 900 and 1200, and 2.7 below it at 400."""
    model, data = _trend_cycle(units), _gdp_and_inflation(level, units)
    if start:
        start = {k: v * (units if k.startswith("SE") else 1.0) for k, v in start.items()}
    _is_the_mode(_fit(model, data, observation_trends={"lgdp": 0.5 * units}, initial_params=start), data, units)


def _is_the_mode(fit, data, units):
    """The reported mode against the joint density of the data and a search of its own."""
    assert fit.mode_hessian_kind == "hessian"
    names = list(fit.param_names)
    mode, sd = np.array([fit.mode[k] for k in names]), np.sqrt(np.diag(fit.mode_hessian_inv))

    def minus(z):
        p = dict(zip(names, mode + sd * z))
        prior = log_prior(p, fit.priors)
        if not math.isfinite(prior):
            return 1e6
        return -prior - _trend_cycle_log_likelihood(p, data, 0.5 * units)

    here = minus(np.zeros(len(names)))
    assert fit.log_post_mode == pytest.approx(-here, abs=1e-4)
    # No higher point nearby, by a search of its own from the reported mode.
    best = minimize(minus, np.zeros(len(names)), method="BFGS", options=dict(eps=1e-5, maxiter=50))
    assert here - best.fun < 1e-3
    assert np.abs(best.x).max() < 0.05


_THIRD_START = {"phi1": 1.4, "phi2": -0.5, "kap": 0.03, "rpi": 0.8, "pibar": 0.5,
                "SE_e_tau": 0.25, "SE_e_c": 0.25, "SE_e_pi": 0.12}


@pytest.mark.parametrize("start", [None, _THIRD_START])
def test_the_default_search_goes_on_along_a_ridge(start):
    """The same model on 1966 to 2004. Where the first round ends, ``phi1`` and ``phi2`` have a
    correlation of -0.999: no step along one of them gains 0.001 log points, and the Newton step
    in all the parameters gains 0.015 from one start and 0.005 from the other. The search
    stopped there, 0.39 and 0.37 below the mode, the second time without a warning."""
    model, data = _trend_cycle(1.0), _gdp_and_inflation(900.0, 1.0, first="1966Q1")
    fit, texts = _warnings_of(lambda: model.estimate(
        data, observation_trends={"lgdp": 0.5}, initial_params=start, n_draws=2, n_chains=1, burn_in=2, seed=1))
    assert not [t for t in texts if any(phrase in t for phrase in _ABOUT_THE_MODE)]
    assert fit.log_post_mode == pytest.approx(-221.661, abs=2e-3)       # csminwel: -221.6613
    _is_the_mode(fit, data, 1.0)


# -- the curvature at the mode ----------------------------------------------------------------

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


@pytest.mark.parametrize("power, value, upper", [(1, 4e5, 6e5), (1, 1.5e7, 2e7), (2, 99.96, 100.0)])
def test_a_parameter_that_runs_off_to_where_the_model_has_no_solution_has_no_curvature(power, value, upper):
    """``60 / x`` and ``80 / x^2`` have a value between 0 and ``upper`` only, which is nearer
    than the standard deviation their second derivative gives. They stayed curved, and one
    of them 9% too much, though they change by less than 0.04 as far as half of it."""
    def f(point):
        if not 0.0 < point[0] < upper:
            return math.inf
        return (60.0, 80.0)[power - 1] / point[0] ** power + 0.5 * (point[1] - 1.0) ** 2

    _, _, curvature = _curvature_steps(f, np.array([value, 1.0]))
    assert curvature[0] == 0.0
    assert curvature[1] == pytest.approx(1.0, rel=1e-6)


def test_a_parameter_next_to_where_the_model_has_no_solution_keeps_its_curvature():
    """A standard deviation of 1.5 at 0.99, with a value between 0 and 1 only: at 0.24, half a
    standard deviation away, the function is 0.125 higher."""
    def f(point):
        return 0.5 * ((point[0] - 0.99) / 1.5) ** 2 if 0.0 < point[0] < 1.0 else math.inf

    _, _, curvature = _curvature_steps(f, np.array([0.99]))
    assert curvature[0] == pytest.approx(1.0 / 1.5 ** 2, rel=1e-6)


def test_flat_at_a_bound_and_steep_are_told_apart():
    def curvature(f, x):
        return float(_curvature_steps(f, np.array([x]))[2][0])

    assert curvature(lambda p: 3.0, 0.3) == 0.0
    assert curvature(lambda p: 3.0 if 0.0 <= p[0] <= 1.0 else math.inf, 0.3) == 0.0
    assert math.isnan(curvature(lambda p: 3.0 + p[0] if p[0] >= 0.0 else math.inf, 0.0))
    assert curvature(lambda p: 0.5 * (p[0] - 3e6) ** 2 / 1e12, 3e6) == pytest.approx(1e-12, rel=1e-3)
    assert curvature(lambda p: 0.5 * (p[0] - 3e-9) ** 2 / 1e-18, 3e-9) == pytest.approx(1e18, rel=1e-6)
    assert curvature(lambda p: -0.5 * (p[0] - 3.0) ** 2, 3.0) == pytest.approx(-1.0, rel=1e-6)


# -- the warnings -----------------------------------------------------------------------------

def test_the_warning_about_the_unit_root_comes_once_per_estimation():
    """A short run showed hundreds of copies, and the other warnings were lost among them."""
    model = _trend_cycle(1.0)
    data = _gdp_and_inflation(900.0, 1.0)

    def run():
        return model.estimate(data, observation_trends={"lgdp": 0.5}, n_draws=30, n_chains=2, burn_in=5, seed=1)

    for _ in range(2):                    # once in each of them
        _, texts = _warnings_of(run)
        assert sum("klein_solve" in t for t in texts) == 1
        assert any("diffuse P0 = 1e6*I" in t for t in texts)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message="klein_solve")
        run()
    assert not any("klein_solve" in str(w.message) for w in caught)
    assert any("diffuse P0 = 1e6*I" in str(w.message) for w in caught)
    with warnings.catch_warnings():       # a filter that raises still does
        warnings.filterwarnings("error", message="klein_solve")
        with pytest.raises(RuntimeWarning, match="klein_solve"):
            run()


def test_a_mode_that_is_not_one_is_reported_in_one_warning(monkeypatch):
    """The only round ends next to the starting values, as it did at this level on some processors."""
    def one_short_step(f, start, *args):
        steps = 1e-7 * np.vstack((np.eye(len(start)), -np.eye(len(start))))
        x = min(start + steps, key=f)
        return OptimizeResult(x=x, fun=float(f(x)), success=True, message="converged")

    monkeypatch.setattr("puremacro.dsge.estimate._search_mode", one_short_step)
    monkeypatch.setattr("puremacro.dsge.estimate._MODE_SEARCH_ROUNDS", 1)
    model, data = _trend_cycle(1.0), _gdp_and_inflation(900.0, 1.0)
    fit, texts = _warnings_of(lambda: model.estimate(
        data, observation_trends={"lgdp": 0.5}, n_draws=2, n_chains=1, burn_in=2, seed=1))
    assert fit.mode["SE_e_pi"] == pytest.approx(0.2, abs=1e-6)          # the start
    about = [t for t in texts if any(phrase in t for phrase in _ABOUT_THE_MODE)]
    assert len(about) == 1
    assert "NOT a local maximum" in about[0] and "mode_compute='csminwel'" in about[0]
    # More rounds were to come: starting again from this point is worth it.
    assert "initial_params=result.mode" in about[0]


def test_a_search_that_ended_by_itself_does_not_offer_to_start_again(monkeypatch):
    """The first round ends on the ridge of 1966 to 2004. With a later round that gains nothing
    the search is over, and it would end at the same point from there."""
    def nothing(f, start, *args):
        return OptimizeResult(x=start, fun=float(f(start)), success=True, message="no gain")

    monkeypatch.setattr("puremacro.dsge.estimate._renew_search", nothing)
    model, data = _trend_cycle(1.0), _gdp_and_inflation(900.0, 1.0, first="1966Q1")
    _, texts = _warnings_of(lambda: model.estimate(
        data, observation_trends={"lgdp": 0.5}, n_draws=2, n_chains=1, burn_in=2, seed=1))
    about = [t for t in texts if any(phrase in t for phrase in _ABOUT_THE_MODE)]
    assert len(about) == 1
    # Where on the ridge the round ends depends on the processor, and with it the reason given:
    # the gain of a Newton step, or a non-positive eigenvalue of the Hessian.
    assert "NOT a local maximum" in about[0] and "mode_compute='csminwel'" in about[0]
    assert "Newton step" in about[0] or "non-positive eigenvalues" in about[0]
    assert "initial_params" not in about[0]

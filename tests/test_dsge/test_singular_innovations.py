"""A model with more observables than shocks has no likelihood, and must say so.

An AR(1) state observed twice without measurement error, and a two-shock model with three
observables. The references are the shocks and states the data were simulated from.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import load_mod
from puremacro.state_space import StateSpaceModel, kalman_filter, kalman_smoother

_MOD = """
var x z w;
varexo ex ez;
parameters rx rz;
rx = 0.8; rz = 0.5;
model;
  x = rx * x(-1) + ex;
  z = rz * z(-1) + ez;
  w = x + 0.5 * z(-1) + 0.3 * ez;
end;
steady_state_model; x = 0; z = 0; w = 0; end;
shocks; var ex; stderr 1; var ez; stderr 0.5; end;
varobs x z w;
"""
_T = 80


def _ar1(seed=4):
    rng = np.random.default_rng(seed)
    a = np.zeros(_T)
    for t in range(1, _T):
        a[t] = 0.8 * a[t - 1] + rng.standard_normal()
    return a, rng


def _duplicated(scale=1.0, h=0.0):
    return StateSpaceModel(T=np.array([[0.8]]), Z=np.array([[1.0], [scale]]), Q=np.eye(1),
                           H=h * np.eye(2))


@pytest.mark.parametrize("scale", [1.0, 1e-4])
@pytest.mark.parametrize("options", [dict(P0=np.array([[1.0 / 0.36]])), dict(diffuse_states=[0])])
@pytest.mark.parametrize("run", [kalman_filter, kalman_smoother])
def test_an_observable_repeated_without_noise_is_reported(run, scale, options):
    """The detection must not depend on the units of the second series."""
    a, _ = _ar1()
    with pytest.warns(UserWarning, match="singular in 80 of 80 periods.*measurement error"):
        run(np.column_stack([a, scale * a]), _duplicated(scale), **options)


@pytest.mark.parametrize("options", [dict(P0=np.array([[1.0 / 0.36]])), dict()])
def test_a_little_measurement_error_is_enough(options):
    """Well-specified models stay silent, the approximately diffuse default included."""
    a, rng = _ar1()
    y = np.column_stack([a, a]) + 1e-4 * rng.standard_normal((_T, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(kalman_filter(y, _duplicated(h=1e-8), **options)["loglik"])


def _model(units=1.0):
    """The model with its shocks in other units, 0.01 being percent turned into decimals."""
    return load_mod(_MOD.replace("stderr 1;", f"stderr {units};")
                    .replace("stderr 0.5;", f"stderr {0.5 * units};"))


def _simulated(units=1.0):
    rng = np.random.default_rng(8)
    ex, ez = units * rng.standard_normal(_T), 0.5 * units * rng.standard_normal(_T)
    x, z, w = np.zeros(_T), np.zeros(_T), np.zeros(_T)
    for t in range(_T):
        x_lag, z_lag = (x[t - 1], z[t - 1]) if t else (0.0, 0.0)
        x[t] = 0.8 * x_lag + ex[t]
        z[t] = 0.5 * z_lag + ez[t]
        w[t] = x[t] + 0.5 * z_lag + 0.3 * ez[t]
    return pd.DataFrame({"x": x, "z": z, "w": w}), pd.DataFrame({"ex": ex, "ez": ez})


@pytest.mark.parametrize("units", [1.0, 1e-4])
def test_the_smoother_refuses_data_a_singular_model_cannot_generate(units):
    model = _model(units)
    data, _ = _simulated(units)
    noise = np.random.default_rng(1).standard_normal(data.shape)
    noisy = data + 1e-3 * units * noise
    with pytest.raises(ValueError, match="smoother: .*stochastically singular.*rank 2.*cannot generate"):
        model.smoother(noisy)
    with pytest.raises(ValueError, match="forecast: .*stochastically singular"):
        model.forecast(4, data=noisy)
    # Either remedy named in the message works.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(model.smoother(noisy[["x", "z"]], varobs=["x", "z"]).loglik)
        assert np.isfinite(model.smoother(noisy, measurement_error={"w": 1e-3 * units}).loglik)


@pytest.mark.parametrize("units", [1e4, 1.0, 1e-2, 1e-3, 1e-4])
def test_the_smoother_still_recovers_the_shocks_of_model_generated_data(units):
    """Data on the exact relation have well-defined shocks: the simulated ones. Only the
    log-likelihood is undefined, and that is what the warning says. The variance the filter
    gives a singular direction must therefore follow the units: an absolute 1e-10 is
    measurement error for shocks of 0.001, and below rounding for shocks of 1000."""
    model = _model(units)
    data, shocks = _simulated(units)
    with pytest.warns(UserWarning, match="log-likelihood is not defined"):
        res = model.smoother(data)
    np.testing.assert_allclose(res.shocks.to_numpy()[1:], shocks[list(res.shocks)].to_numpy()[1:],
                               atol=1e-9 * units)
    with pytest.warns(UserWarning, match="log-likelihood is not defined"):
        fc = model.forecast(2, data=data)
    assert fc.mean["x"].iloc[0] == pytest.approx(0.8 * data["x"].iloc[-1], abs=1e-9 * units)


def test_missing_observations_and_constant_series_are_not_taken_for_a_violation():
    model = _model(1e-3)
    data, _ = _simulated(1e-3)
    holes = data.copy()
    holes.iloc[10, 0] = np.nan
    holes.iloc[20] = np.nan
    with pytest.warns(UserWarning, match="log-likelihood is not defined"):
        res = model.smoother(holes)
    # Two of the three series are enough: the exact relation fills in the third.
    assert res.smoothed_obs["x"].iloc[10] == pytest.approx(data["x"].iloc[10], abs=1e-11)
    with pytest.warns(UserWarning, match="log-likelihood is not defined"):
        still = model.smoother(data * 0.0)
    np.testing.assert_array_equal(still.shocks.to_numpy(), 0.0)


@pytest.mark.parametrize("units", [1e3, 1.0, 1e-4])
@pytest.mark.parametrize("diffuse", [False, True])
def test_the_state_of_a_repeated_observable_is_the_observable(units, diffuse):
    a, _ = _ar1()
    model = StateSpaceModel(T=np.array([[0.8]]), Z=np.array([[1.0], [1e-3]]),
                            Q=np.eye(1) * units ** 2, H=np.zeros((2, 2)))
    y = units * np.column_stack([a, 1e-3 * a])
    options = dict(diffuse_states=[0]) if diffuse else dict(P0=np.array([[units ** 2 / 0.36]]))
    with pytest.warns(UserWarning, match="singular in 80 of 80"):
        out = kalman_smoother(y, model, **options)
    np.testing.assert_allclose(out["a_smooth"][:, 0], units * a, atol=1e-9 * units)


def test_the_gradient_filter_reports_the_same_value_on_a_singular_model():
    """NUTS reads its log-likelihood from the gradient filter and everything else from
    kalman_filter, so the two must treat a singular innovation covariance alike."""
    from puremacro.dsge._gradients import kalman_score

    a, _ = _ar1()
    y, P0 = np.column_stack([a, a]), np.array([[1.0 / 0.36]])
    model = _duplicated()
    with pytest.warns(UserWarning, match="singular in 80 of 80"):
        loglik = kalman_filter(y, model, P0=P0)["loglik"]
    # Equal up to rounding in the singular direction, whose variance is itself 1e-12.
    assert kalman_score(y, model, {}, a0=np.zeros(1), P0=P0)[0] == pytest.approx(loglik, abs=0.1)


@pytest.mark.parametrize("units", [1e4, 1.0, 1e-4])
@pytest.mark.parametrize("columns", [["x", "z"], ["x", "z", "w"]])
def test_the_shock_decomposition_is_exact_and_silent_in_any_units(units, columns):
    """It reports no likelihood, so a third observable on the exact relation is no reason
    for a warning; the residual column says whether the data are on it."""
    model = _model(units)
    data, shocks = _simulated(units)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.shock_decomposition(data[columns])
    for column in columns:
        assert np.abs(res.to_frame(column)["residual"]).max() < 1e-11 * units
    np.testing.assert_allclose(res.smoothed_shocks[["ex", "ez"]].to_numpy()[1:],
                               shocks.to_numpy()[1:], atol=1e-9 * units)


def test_the_shock_decomposition_reports_data_off_the_exact_relation():
    data, _ = _simulated()
    noisy = data + 1e-3 * np.random.default_rng(1).standard_normal(data.shape)
    with pytest.warns(UserWarning, match="does not reproduce the observed data"):
        res = _model().shock_decomposition(noisy)
    assert np.abs(res.to_frame("w")["residual"]).max() > 1e-4

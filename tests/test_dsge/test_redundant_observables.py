"""Smoother, forecast and decomposition when an observable is an identity of others.

Given the past, the redundant series adds nothing, so the innovation covariance
is singular in every period. The results must be those of the model, whatever
the units of the data, and the likelihood is not defined. The references do not use a filter: the
shocks that generated the data, the path the model follows without further
shocks, and the variance of its moving-average form.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from puremacro.dsge import compute_shock_decomposition, load_mod, shock_groups_decomposition

SD = np.array([0.5, 0.2, 0.25])
SCALES = (1.0, 1e-4, 1e4)


def _load(text):
    with warnings.catch_warnings():
        # Some of the models have a unit root on purpose.
        warnings.simplefilter("ignore")
        return load_mod(text)


def _nk(scale):
    """Three shocks and four series: r is the real rate, i - pi by definition."""
    sd = scale * SD
    return _load(f"""
    var y pi i g u r; varexo eg eu em;
    model(linear);
    y = y(+1) - (1/1.5)*(i - pi(+1)) + g;
    pi = 0.99*pi(+1) + 0.1*y + u;
    i = 0.7*i(-1) + 0.3*(1.5*pi + 0.125*y) + em;
    g = 0.8*g(-1) + eg;
    u = 0.5*u(-1) + eu;
    r = i - pi;
    end;
    shocks; var eg; stderr {sd[0]:.17g}; var eu; stderr {sd[1]:.17g};
    var em; stderr {sd[2]:.17g}; end;
    varobs y pi i r;
    """)


def _sample(model, scale, n=80, ahead=0, seed=4):
    """``(shocks, path)``; the last ``ahead`` rows of the path have no shocks."""
    e = scale * SD * np.random.default_rng(seed).standard_normal((n, 3))
    path = model.simulate(
        periods=n + ahead, shocks=np.vstack([e, np.zeros((ahead, 3))]), burn=0)
    return e, path


@pytest.mark.parametrize("scale", SCALES)
def test_shocks_are_recovered_in_any_unit(scale):
    model = _nk(scale)
    e, path = _sample(model, scale)
    data = path[["y", "pi", "i", "r"]]
    with warnings.catch_warnings():
        # The data come from the model, so nothing is left unexplained and only
        # the likelihood is lost.
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*the log-likelihood is not defined")
        sm = model.smoother(data)
        runs = {
            "smoother": sm.shocks,
            "method": sm.shock_decomposition().smoothed_shocks,
            "method, sigma=": sm.shock_decomposition(
                sigma=dict(zip(model.shocks, scale * SD))).smoothed_shocks,
            "function": compute_shock_decomposition(model, data).smoothed_shocks,
        }
    # The first period also has to fit the unknown initial state.
    for name, got in runs.items():
        np.testing.assert_allclose(
            got.iloc[1:] / scale, e[1:] / scale, rtol=0, atol=1e-9, err_msg=name)


@pytest.mark.parametrize("scale", SCALES)
def test_forecast_continues_the_path_in_any_unit(scale):
    model = _nk(scale)
    _, path = _sample(model, scale, ahead=6)
    fc = model.forecast(6, data=path[["y", "pi", "i", "r"]].iloc[:80], ci=0.90)
    psi = np.stack([
        sd * model.irf(s, horizon=5)[list(fc.mean.columns)].to_numpy()
        for s, sd in zip(model.shocks, scale * SD)
    ])
    half = norm.ppf(0.95) * np.sqrt(np.cumsum((psi ** 2).sum(axis=0), axis=0))
    want = path[list(fc.mean.columns)].iloc[80:].to_numpy()
    np.testing.assert_allclose(fc.mean / scale, want / scale, rtol=0, atol=1e-9)
    np.testing.assert_allclose((fc.upper - fc.mean) / scale, half / scale, rtol=0, atol=1e-9)


@pytest.mark.parametrize("scale", SCALES)
def test_very_persistent_state_does_not_hide_the_shocks(scale):
    """Rounding in a state variance of 5e5 is large next to an innovation of
    variance 1, so what replaces the zero variance has to survive it."""
    model = _load(f"""
    var x w v; varexo e f;
    model(linear); x = 0.999999*x(-1) + e; w = 2*x + 0.5*f; v = x + w; end;
    shocks; var e; stderr {scale:g}; var f; stderr {scale:g}; end;
    varobs x w v;
    """)
    e = scale * np.random.default_rng(1).standard_normal((100, 2))
    data = model.simulate(periods=100, shocks=e, burn=0)[["x", "w", "v"]]
    sm = model.smoother(data)
    np.testing.assert_allclose(sm.shocks.iloc[1:] / scale, e[1:] / scale, rtol=0, atol=1e-6)


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("unit_root", [False, True])
def test_contradictory_series_are_averaged_in_any_unit(scale, unit_root):
    """x and w / 2 both measure the same variable and disagree.

    Each series counts in proportion to its variance (1 and 4), so the
    least-squares value is the plain average (x + w/2) / 2. ``k`` is
    a second shock that no observable sees: there are as many shocks as series
    and only the covariance shows that one series is redundant. With
    ``unit_root`` the level is never observed, so the diffuse phase of the
    filter lasts for the whole sample.
    """
    rho, law = (0.0, "a = a(-1) + e; x = a - a(-1);") if unit_root else (
        0.5, "a = 0; x = 0.5*x(-1) + e;")
    model = _load(f"""
    var a x w z; varexo e k;
    model(linear); {law} w = 2*x; z = 0.3*z(-1) + k; end;
    steady_state_model; a = 0; x = 0; w = 0; z = 0; end;
    shocks; var e; stderr {scale:g}; var k; stderr {scale:g}; end;
    varobs x w;
    """)
    rng = np.random.default_rng(6)
    x = scale * rng.standard_normal(40)
    data = pd.DataFrame({"x": x, "w": 2 * x + 0.4 * scale * rng.standard_normal(40)})
    middle = (data["x"] + data["w"] / 2) / 2
    want = middle - rho * middle.shift(1)
    with pytest.warns(UserWarning, match="does not reproduce the observed data"):
        dec = compute_shock_decomposition(model, data)
    np.testing.assert_allclose(
        dec.smoothed_shocks["e"].iloc[1:] / scale, want.iloc[1:] / scale, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        dec.components["x"]["residual"].iloc[1:] / scale,
        (data["x"] - middle).iloc[1:] / scale, rtol=0, atol=1e-6)
    with pytest.warns(UserWarning, match="does not reproduce the observed data"):
        swapped = compute_shock_decomposition(model, data, varobs=["w", "x"])
    np.testing.assert_allclose(
        swapped.smoothed_shocks / scale, dec.smoothed_shocks / scale, rtol=0, atol=1e-6)


@pytest.mark.parametrize("scale", SCALES)
def test_groups_add_up_without_a_residual_in_any_unit(scale):
    """The model generated the data, so there is no residual to report."""
    model = _nk(scale)
    _, path = _sample(model, scale)
    data = path[["y", "pi", "i", "r"]]
    grouped = shock_groups_decomposition(model, data, {"demand": ["eg"], "other": ["eu", "em"]})
    assert "residual" not in grouped.components
    total = sum(c["r"] for c in grouped.components.values())
    np.testing.assert_allclose(total / scale, data["r"] / scale, rtol=0, atol=1e-14)


@pytest.mark.parametrize("scale", SCALES)
def test_contradictory_series_are_refused_and_a_stated_error_averages_them(scale):
    """The model says w = 2 x. Data that break it have no smoothed shocks; with a
    small error on each series, in proportion to its size, the shocks follow the
    average (x + w/2) / 2."""
    model = _load(f"""
    var x w; varexo e;
    model(linear); x = 0.5*x(-1) + e; w = 2*x; end;
    shocks; var e; stderr {scale:g}; end;
    varobs x w;
    """)
    rng = np.random.default_rng(6)
    x = scale * rng.standard_normal(40)
    data = pd.DataFrame({"x": x, "w": 2 * x + 0.4 * scale * rng.standard_normal(40)})
    for call in (model.smoother, lambda d: model.forecast(4, data=d)):
        with pytest.raises(ValueError, match="not on the exact relation.*measurement_error"):
            call(data)
    sm = model.smoother(data, measurement_error={"x": 1e-4 * scale, "w": 2e-4 * scale})
    middle = (data["x"] + data["w"] / 2) / 2
    want = middle - 0.5 * middle.shift(1)
    np.testing.assert_allclose(
        sm.shocks["e"].iloc[1:] / scale, want.iloc[1:] / scale, rtol=0, atol=1e-6)


def test_only_redundant_series_count_as_singular():
    """Independent series, or one with an error of its own, are left alone."""
    from puremacro.dsge.observation import make_state_space_from_varobs
    from puremacro.dsge.smoother import _run_filter, _run_smoother

    model = _nk(1.0)
    _, path = _sample(model, 1.0)
    names = ["y", "pi", "i", "r"]
    y = path[names].to_numpy()
    three = make_state_space_from_varobs(model, names[:3])
    noisy = make_state_space_from_varobs(model, names, measurement_error={"r": 1e-4})
    four = make_state_space_from_varobs(model, names)
    # Growth rates of levels whose variance is 5e5 times that of their changes.
    levels = _load("""
    var a y c dy dc; varexo e f h;
    model(linear); a = 0.999999*a(-1) + e; y = a + f; c = a + h; dy = y - y(-1); dc = c - c(-1); end;
    shocks; var e; stderr 1; var f; stderr 0.5; var h; stderr 0.7; end;
    """)
    growth = levels.simulate(periods=60, seed=1, burn=0)[["dy", "dc"]].to_numpy()
    rates = make_state_space_from_varobs(levels, ["dy", "dc"])
    for run in (_run_filter, _run_smoother):
        assert run(y[:, :3], three)["singular_periods"].size == 0
        assert run(y, noisy)["singular_periods"].size == 0
        assert run(growth, rates)["singular_periods"].size == 0
        assert run(y, four)["singular_periods"].size == len(y)

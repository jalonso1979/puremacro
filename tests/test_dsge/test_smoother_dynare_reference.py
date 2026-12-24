"""Smoother and forecast against Dynare 7.2 and dense Gaussian conditioning.

The references are described in ``_smoother_reference.py``.
"""
from __future__ import annotations

import json
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from puremacro.dsge import load_mod

from ._smoother_reference import (
    CASES, FIXTURES, ME, TOL, dense_posterior, growth_log_path, growth_model, levels, load,
    model_text,
)


@pytest.mark.parametrize("name, kwargs", CASES)
def test_smoothed_shocks_and_variables_match_dynare(name, kwargs):
    model, data, ref = load(name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sm = model.smoother(data, **kwargs)
    for s in model.shocks:
        np.testing.assert_allclose(sm.shocks[s], ref["SmoothedShocks"][s], **TOL)
    for v in model.variables:
        # Row t of both tables is the variable dated t.
        np.testing.assert_allclose(
            sm.smoothed_variables[v], ref["SmoothedVariables"][v], **TOL)
        np.testing.assert_allclose(
            sm.updated_variables[v], ref["UpdatedVariables"][v], **TOL)
    np.testing.assert_allclose(
        sm.smoothed_variables[list(sm.varobs)], sm.smoothed_obs, **TOL)
    assert sm.n_diffuse == (1 if name == "nk_unit_root" else 0)


@pytest.mark.parametrize("name, kwargs", CASES)
def test_forecast_mean_matches_dynare(name, kwargs):
    model, data, ref = load(name)
    fc = model.forecast(8, data=data, variables=list(model.variables), **kwargs)
    for v in model.variables:
        np.testing.assert_allclose(fc.mean[v], ref["forecast"]["Mean"][v], **TOL)


def test_unit_root_results_do_not_depend_on_the_units_of_the_data():
    """Dynare's answers above are for data in percent; times 100 is a relabelling.

    A finite "large" initial variance is not scale free.
    """
    model, data, _ = load("nk_unit_root")
    text = model_text("nk_unit_root")
    for sd in ("0.5", "0.2", "0.25", "0.3"):
        text = text.replace(f"stderr {sd};", f"stderr {float(sd) * 100:g};")
    text = text.replace("pibar=0.5; ibar=1.0;", "pibar=50; ibar=100;")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        big = load_mod(text)
    one, hundred = model.smoother(data), big.smoother(100.0 * data)
    np.testing.assert_allclose(hundred.shocks / 100.0, one.shocks, **TOL)
    f1 = model.forecast(6, data=data, variables=["a", "ylev"])
    f100 = big.forecast(6, data=100.0 * data, variables=["a", "ylev"])
    np.testing.assert_allclose(f100.upper / 100.0, f1.upper, **TOL)


def test_local_level_forecast_band_matches_the_scalar_recursion():
    """y_t = a_t + n_t, a_t = a_{t-1} + e_t: Durbin & Koopman (2012, ch. 2).

    With a diffuse a_1, P_{2|1} = sn^2 + sa^2 and
    P_{t+1|t} = P sn^2 / (P + sn^2) + sa^2; the h-step variance of y is
    P_{T+1|T} + (h - 1) sa^2 + sn^2. The diffuse log-likelihood (their eq.
    7.4) is -T/2 log(2 pi) - 1/2 sum_{t>=2} (log F_t + v_t^2 / F_t).
    """
    sa, sn, T = 0.3, 0.7, 25
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = load_mod(f"""
        var a y; varexo e n;
        model(linear); a = a(-1) + e; y = a + n; end;
        steady_state_model; a = 0; y = 0; end;
        shocks; var e; stderr {sa}; var n; stderr {sn}; end;
        varobs y;
        """)
    rng = np.random.default_rng(4)
    y = 12.0 + np.cumsum(sa * rng.standard_normal(T)) + sn * rng.standard_normal(T)
    level, P = y[0], sn ** 2 + sa ** 2
    loglik = -0.5 * T * np.log(2.0 * np.pi)
    for t in range(1, T):
        gain = P / (P + sn ** 2)
        loglik -= 0.5 * (np.log(P + sn ** 2) + (y[t] - level) ** 2 / (P + sn ** 2))
        level += gain * (y[t] - level)
        P = P * (1.0 - gain) + sa ** 2
    fc = model.forecast(5, data=pd.DataFrame({"y": y}), ci=0.90)
    sd = np.sqrt(P + np.arange(5) * sa ** 2 + sn ** 2)
    np.testing.assert_allclose(fc.mean["y"], level, **TOL)
    np.testing.assert_allclose(fc.upper["y"], level + norm.ppf(0.95) * sd, **TOL)
    assert model.smoother(pd.DataFrame({"y": y})).loglik == pytest.approx(loglik, abs=1e-9)


def test_two_unit_roots_match_the_exact_diffuse_filter_of_statsmodels():
    """The local linear trend is I(2): a repeated, defective unit root."""
    sm_api = pytest.importorskip("statsmodels.api")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = load_mod("""
        var mu b y; varexo e1 e2 n;
        model(linear); mu = mu(-1) + b(-1) + e1; b = b(-1) + e2; y = mu + n; end;
        steady_state_model; mu = 0; b = 0; y = 0; end;
        shocks; var e1; stderr 0.3; var e2; stderr 0.1; var n; stderr 0.5; end;
        varobs y;
        """)
    rng = np.random.default_rng(0)
    slope = np.cumsum(0.1 * rng.standard_normal(80))
    y = 10 + np.cumsum(slope + 0.3 * rng.standard_normal(80)) + 0.5 * rng.standard_normal(80)
    data = pd.DataFrame({"y": y})
    ref = sm_api.tsa.UnobservedComponents(y, "lltrend", use_exact_diffuse=True).smooth(
        [0.5 ** 2, 0.3 ** 2, 0.1 ** 2])
    sm = model.smoother(data)
    assert sm.n_diffuse == 2
    assert sm.loglik == pytest.approx(ref.llf, abs=1e-7)
    np.testing.assert_allclose(sm.smoothed_variables["mu"], ref.smoothed_state[0], atol=1e-7)
    np.testing.assert_allclose(sm.smoothed_variables["b"], ref.smoothed_state[1], atol=1e-7)
    band = ref.get_forecast(5).conf_int(alpha=0.10)[:, 1]
    np.testing.assert_allclose(model.forecast(5, data=data).upper["y"], band, atol=1e-7)


def test_unobserved_level_with_a_unit_root_is_reported_not_invented():
    """Adding the price level to a model changes nothing the data can see."""
    text = model_text("nk_measurement_error")
    plain = load_mod(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        levels = load_mod(
            text.replace("var y pi", "var p y pi")
            .replace("dy = gam + y - y(-1);", "dy = gam + y - y(-1);\np = p(-1) + pi;")
            .replace("steady_state_model;", "steady_state_model;\np=0;"))
    data = pd.read_csv(FIXTURES / "nk_measurement_error_data.csv")
    want = plain.smoother(data)
    with pytest.warns(UserWarning, match=r"no information on the level of \['p'\]"):
        sm = levels.smoother(data)
    np.testing.assert_allclose(sm.shocks, want.shocks, **TOL)
    v = sm.smoothed_variables
    np.testing.assert_allclose(v[list(plain.variables)], want.smoothed_variables, **TOL)
    np.testing.assert_allclose(v["p"].diff()[1:], v["pi"][1:], **TOL)

    with pytest.warns(UserWarning, match=r"forecast variance"):
        fc = levels.forecast(4, data=data, variables=["p", "pi", "dy"])
    base = plain.forecast(4, data=data, variables=["pi", "dy"])
    assert np.isposinf(fc.upper["p"]).all() and np.isneginf(fc.lower["p"]).all()
    np.testing.assert_allclose(fc.upper[["pi", "dy"]], base.upper, **TOL)


def test_forecast_band_of_an_observable_does_not_depend_on_the_request():
    """The predictive standard deviation, measurement error included."""
    model, data, _ = load("nk_measurement_error")
    _, _, mean, sd = dense_posterior(
        model, data, intercept=levels(model), me={"dy": 0.3}, horizon=6)
    z = norm.ppf(0.95)
    alone = model.forecast(6, data=data, **ME)
    wide = model.forecast(6, data=data, variables=["y", "dy", "iobs"], **ME)
    for fc in (alone, wide):
        np.testing.assert_allclose(fc.mean["dy"], mean["dy"], **TOL)
        np.testing.assert_allclose(
            fc.upper["dy"] - fc.mean["dy"], z * np.sqrt(sd["dy"] ** 2 + 0.3 ** 2), **TOL)
        np.testing.assert_allclose(fc.upper["iobs"] - fc.mean["iobs"], z * sd["iobs"], **TOL)
    np.testing.assert_allclose(wide.upper["y"] - wide.mean["y"], z * sd["y"], **TOL)
    assert "state at the forecast origin" in wide.summary()
    assert "shock uncertainty only" not in wide.summary()


def test_states_enter_the_date_and_terminal_state_leaves_the_sample():
    model, data, ref = load("nk_measurement_error")
    sm = model.smoother(data, **ME)
    ss = model.steady_state
    y = np.asarray(ref["SmoothedVariables"]["y"])
    np.testing.assert_allclose(sm.states["y"].iloc[1:], y[:-1], **TOL)
    for s in model.states:
        assert sm.terminal_state[s] == pytest.approx(
            ref["SmoothedVariables"][s][-1] - ss[s], abs=1e-10)
    # Continuing the sample from it is Dynare's forecast.
    cf = model.conditional_forecast(horizon=8, x0=sm.terminal_state.to_numpy())
    for v in model.variables:
        np.testing.assert_allclose(cf.forecast[v], ref["forecast"]["Mean"][v], **TOL)


def test_level_data_for_a_log_linear_model_is_flagged():
    growth = growth_model()
    path = growth_log_path(0.01 * np.random.default_rng(3).standard_normal(40))
    with pytest.warns(UserWarning, match=r"log-linear in \['c'\]"):
        growth.smoother(np.exp(path[["c"]]), varobs=["c"])
    with pytest.warns(UserWarning, match=r"log-linear in \['c'\]"):
        growth.forecast(2, data=np.exp(path[["c"]]), varobs=["c"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        growth.smoother(path[["c"]], varobs=["c"])


def test_prefilter_with_a_trend_follows_the_advice_of_the_warning_to_dynare():
    """Dynare's ``prefilter`` removes the mean of the data and that of the trend.

    puremacro removes neither, so the series must have mean zero around its
    trend; ``data - data.mean()`` leaves the mean of the trend in.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = load_mod(model_text("nk_prefilter_trend"))
    data = pd.read_csv(FIXTURES / "nk_prefilter_trend_data.csv")
    ref = json.loads((FIXTURES / "nk_prefilter_trend.json").read_text())["SmoothedShocks"]
    kwargs = dict(prefilter=True, observation_trends={"dy": 0.05}, **ME)

    with pytest.warns(UserWarning, match="prefilter=True") as record:
        wrong = model.smoother(data - data.mean(), **kwargs)
    assert np.abs(wrong.shocks["eg"] - ref["eg"]).max() > 0.1

    # What the message tells the user to pass, run as written.
    recipe = re.search(r"`(.*?)`", str(record[0].message)).group(1)
    trend = pd.DataFrame({"dy": 0.05 * np.arange(len(data)), "piobs": 0.0, "iobs": 0.0})
    advised = eval(recipe, {"data": data, "trend": trend})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sm = model.smoother(advised, **kwargs)
        model.forecast(4, data=advised, **kwargs)
        dec = sm.shock_decomposition()
    for s in model.shocks:
        np.testing.assert_allclose(sm.shocks[s], ref[s], **TOL)
        np.testing.assert_allclose(dec.smoothed_shocks[s], ref[s], **TOL)


def test_the_loader_gives_the_trend_argument_that_reproduces_dynare():
    """The file states the trend in a block that is not applied; the test above passes what the warning says."""
    with pytest.warns(UserWarning, match=r"\(line 26: observation_trends; dy \(0\.05\); end;\)\. "
                                         r"Pass observation_trends=\{'dy': 0\.05\} to estimate\(\), smoother\(\)"):
        load_mod(FIXTURES / "nk_prefilter_trend.mod")


def test_warnings_point_at_the_line_of_the_user():
    """Not at the method in the library that forwards the call."""
    model, data, _ = load("nk_measurement_error")
    raw = dict(prefilter=True, **ME)
    calls = [
        lambda: model.smoother(data, **raw),
        lambda: model.forecast(2, data=data, **raw),
        lambda: model.shock_decomposition(data, **raw),
        lambda: model.conditional_forecast({"y": [0.0]}, horizon=2, x0={"nothing": 1.0}),
    ]
    for call in calls:
        with pytest.warns(UserWarning) as record:
            call()
        assert [w.filename for w in record] == [__file__] * len(record)

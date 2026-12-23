"""Historical decomposition against Dynare 7.2 and dense Gaussian conditioning.

The references are described in ``_smoother_reference.py``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import compute_shock_decomposition, load_mod, shock_groups_decomposition

from ._smoother_reference import (
    CASES, ME, TOL, dense_posterior, growth_log_path, growth_model, levels, load, model_text,
)


@pytest.mark.parametrize("name, kwargs", CASES)
def test_decomposition_of_a_smoother_run_matches_dynare(name, kwargs):
    model, data, ref = load(name)
    sm = model.smoother(data, **kwargs)
    with warnings.catch_warnings():
        # Measurement error is declared: its residual is not a misfit.
        warnings.simplefilter("error")
        by_method = sm.shock_decomposition()
        by_function = compute_shock_decomposition(model, data, **kwargs)
    for dec in (by_method, by_function):
        np.testing.assert_allclose(dec.smoothed_shocks, sm.shocks, **TOL)
        for v, want in ref["shock_decomposition"].items():
            got = dec.components[v]
            for part in [*model.shocks, "initial_condition"]:
                np.testing.assert_allclose(got[part], want[part], **TOL)
        for v in model.variables:
            got = dec.components[v]
            total = got[list(model.shocks)].sum(axis=1) + got["initial_condition"] + got["steady_state"]
            np.testing.assert_allclose(total, sm.smoothed_variables[v], **TOL)
    if kwargs:
        resid = by_method.components["dy"]["residual"]
        np.testing.assert_allclose(resid, ref["SmoothedMeasurementErrors"]["dy"], **TOL)
        assert resid.abs().max() > 0.1


def test_unit_root_decomposition_does_not_depend_on_the_units_of_the_data():
    """10 * I as the initial variance moved most of the trend between ``ea`` and
    the initial condition when the data were multiplied by 100."""
    model, data, _ = load("nk_unit_root")
    text = model_text("nk_unit_root")
    for sd in ("0.5", "0.2", "0.25", "0.3"):
        text = text.replace(f"stderr {sd};", f"stderr {float(sd) * 100:g};")
    text = text.replace("pibar=0.5; ibar=1.0;", "pibar=50; ibar=100;")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        big = load_mod(text)
    d1 = compute_shock_decomposition(model, data)
    d100 = compute_shock_decomposition(big, 100.0 * data)
    for v in ("ylev", "a", "y"):
        np.testing.assert_allclose(d100.components[v] / 100.0, d1.components[v], **TOL)


def test_shock_covariance_and_measurement_error_reach_the_decomposition():
    model, data, _ = load("nk_measurement_error")
    data = data[["dy", "iobs"]]                  # fewer series than shocks: Q matters
    Q = np.array([[0.25, 0.0, 0.05], [0.0, 0.16, 0.0], [0.05, 0.0, 0.0625]])
    kwargs = dict(varobs=["dy", "iobs"], shock_cov=Q, measurement_error={"dy": 0.3})
    x0, u, _, _ = dense_posterior(model, data, intercept=levels(model), Q=Q, me={"dy": 0.3})
    sm = model.smoother(data, **kwargs)
    np.testing.assert_allclose(sm.shocks, u, **TOL)
    for dec in (sm.shock_decomposition(), compute_shock_decomposition(model, data, **kwargs)):
        np.testing.assert_allclose(dec.smoothed_shocks, u, **TOL)
        # At t = 0 the initial condition of a state is its own transition of x_0.
        g = dec.components["g"]["initial_condition"].iloc[0]
        assert g == pytest.approx(0.8 * x0[list(model.states).index("g")], abs=1e-10)


def test_decomposition_keeps_the_settings_of_the_smoother_when_overriding_sigma():
    model, data, _ = load("nk_measurement_error")
    sigma = {"eg": 1.0, "eu": 0.1, "em": 0.25}
    Q = np.diag([1.0, 0.01, 0.0625])
    _, u, _, _ = dense_posterior(model, data, intercept=levels(model), Q=Q, me={"dy": 0.3})
    dec = model.smoother(data, **ME).shock_decomposition(sigma=sigma)
    np.testing.assert_allclose(dec.smoothed_shocks, u, **TOL)


def test_trend_and_prefilter_reach_the_decomposition():
    """A known trend or mean moves the constant, never the shocks."""
    model, data, ref = load("nk_measurement_error")
    t = np.arange(len(data))
    trended = data.assign(dy=data["dy"] + 0.05 * t)
    sm = model.smoother(trended, observation_trends={"dy": 0.05}, **ME)
    dec = sm.shock_decomposition()
    want = ref["shock_decomposition"]["dy"]
    for part in [*model.shocks, "initial_condition"]:
        np.testing.assert_allclose(dec.components["dy"][part], want[part], **TOL)
    np.testing.assert_allclose(dec.components["dy"]["steady_state"], 0.4 + 0.05 * t, **TOL)

    # Demeaned data without a constant are the raw data around their own mean.
    mean = data.mean()
    _, u, _, _ = dense_posterior(
        model, data, intercept={**levels(model), **mean}, me={"dy": 0.3})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dec = model.smoother(data - mean, prefilter=True, **ME).shock_decomposition()
        direct = compute_shock_decomposition(model, data - mean, prefilter=True, **ME)
    for d in (dec, direct):
        np.testing.assert_allclose(d.smoothed_shocks, u, **TOL)
        assert (d.components["dy"]["steady_state"] == 0.0).all()
    with pytest.warns(UserWarning, match="expects demeaned data"):
        model.smoother(data, prefilter=True)


def test_narrowed_smoother_result_still_decomposes_the_whole_run():
    """Selecting columns for display must not change the decomposition."""
    from dataclasses import replace

    model, data, ref = load("nk_measurement_error")
    sm = model.smoother(data, **ME)
    narrow = replace(sm, states=sm.states[["g"]], shocks=sm.shocks[["eu"]], varobs=("iobs",),
                     smoothed_obs=sm.smoothed_obs[["iobs"]])
    dec = narrow.shock_decomposition()
    for part, want in ref["shock_decomposition"]["y"].items():
        if part != "smoothed_deviation":
            np.testing.assert_allclose(dec.components["y"][part], want, **TOL)


def test_log_linear_model_is_decomposed_in_logs():
    """The model is exactly log-linear, so its own path is the reference."""
    growth = growth_model()
    eps = 0.01 * np.random.default_rng(3).standard_normal(120)
    path = growth_log_path(eps)
    sm = growth.smoother(path[["c"]], varobs=["c"], shock_cov=np.array([[1e-4]]))
    for dec in (sm.shock_decomposition(),
                compute_shock_decomposition(growth, path[["c"]], sigma=0.01)):
        # z reacts to eps one period later, so the last one is not observed.
        np.testing.assert_allclose(
            dec.smoothed_shocks["eps"].iloc[5:-1], eps[5:-1], rtol=0, atol=1e-6)
        c = dec.components["c"]
        np.testing.assert_allclose(c["steady_state"], path["c"].iloc[0], **TOL)
        np.testing.assert_allclose(
            c["eps"].iloc[20:] + c["initial_condition"].iloc[20:],
            path["c"].iloc[20:] - path["c"].iloc[0], rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        sm.smoothed_variables["k"].iloc[20:], path["k"].iloc[20:], rtol=0, atol=1e-6)


def test_decision_rules_of_a_log_linear_model_keep_its_units():
    """A DynareDR is a documented input; its constant is log(c*) as well."""
    growth = growth_model()
    rules = growth.decision_rules()
    assert rules.units == dict(growth.units)
    eps = 0.01 * np.random.default_rng(3).standard_normal(120)
    path = growth_log_path(eps)
    dec = compute_shock_decomposition(rules, path[["c"]], sigma=0.01)
    np.testing.assert_allclose(
        dec.smoothed_shocks["eps"].iloc[5:-1], eps[5:-1], rtol=0, atol=1e-6)
    np.testing.assert_allclose(dec.components["c"]["steady_state"], path["c"].iloc[0], **TOL)
    with pytest.warns(UserWarning, match=r"log-linear in \['c'\]"):
        compute_shock_decomposition(rules, np.exp(path[["c"]]), sigma=0.01)


def test_level_data_for_a_log_linear_model_is_flagged():
    path = growth_log_path(0.01 * np.random.default_rng(3).standard_normal(40))
    with pytest.warns(UserWarning, match=r"log-linear in \['c'\]"):
        compute_shock_decomposition(growth_model(), np.exp(path[["c"]]))


def test_redundant_observables_do_not_make_the_result_depend_on_units():
    """Observing every variable of a one-shock model determines the shock.

    The innovation covariance is singular, so the decomposition adds a small
    measurement variance; an absolute one swamps data measured in small units.
    """
    def model(scale):
        return load_mod(f"""
        var x w; varexo e; model(linear); x = 0.8*x(-1) + e; w = 2*x; end;
        shocks; var e; stderr {scale:g}; end;
        """)
    u = np.random.default_rng(8).standard_normal(50)
    x = np.zeros(50)
    for t in range(50):
        x[t] = 0.8 * (x[t - 1] if t else 0.0) + u[t]
    for scale in (1.0, 1e-7, 1e6):
        data = scale * pd.DataFrame({"x": x, "w": 2 * x})
        dec = compute_shock_decomposition(model(scale), data, initial_state=np.zeros(1))
        np.testing.assert_allclose(dec.smoothed_shocks["e"] / scale, u, rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------

def test_grouped_decomposition_is_finite_at_a_missing_observation():
    """The data gap at a missing date used to be added to 'initial' as NaN."""
    model = load_mod(model_text("nk_measurement_error"))
    _, data, ref = load("nk_measurement_error")
    groups = {"demand": ["eg"], "supply": ["eu"]}
    missing = data["piobs"].isna()
    assert missing.sum() == 1

    # Without measurement error the model reproduces the data exactly.
    exact = shock_groups_decomposition(model, data, groups)
    assert "residual" not in exact.components
    sm = model.smoother(data)
    single = sm.shock_decomposition().components["piobs"]
    np.testing.assert_allclose(
        exact.components["initial"]["piobs"],
        single["initial_condition"] + single["steady_state"], **TOL)
    total = sum(c["piobs"] for c in exact.components.values())
    np.testing.assert_allclose(total, sm.smoothed_variables["piobs"], **TOL)
    np.testing.assert_allclose(total[~missing], data["piobs"][~missing], **TOL)

    # With it, the settings of the smoother reach the groups (Dynare's numbers).
    noisy = shock_groups_decomposition(model, data, groups, **ME)
    want = ref["shock_decomposition"]["dy"]
    for name, shock in (("demand", "eg"), ("supply", "eu"), ("Others", "em")):
        np.testing.assert_allclose(noisy.components[name]["dy"], want[shock], **TOL)
    np.testing.assert_allclose(
        noisy.components["initial"]["dy"], np.add(want["initial_condition"], 0.4), **TOL)
    np.testing.assert_allclose(
        noisy.components["residual"]["dy"], ref["SmoothedMeasurementErrors"]["dy"], **TOL)
    assert (noisy.components["residual"]["y"] == 0.0).all()
    assert noisy.components["initial"].notna().all().all()

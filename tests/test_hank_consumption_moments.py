"""Measured consumption responses and dispersion in one-asset HANK."""
from copy import deepcopy
from dataclasses import replace
from math import fsum, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from puremacro.models.hank_moments import hank_consumption_moments
from puremacro.models.one_asset_hank import calibrate_one_asset_hank, solve_one_asset_hank


@pytest.fixture(scope="module")
def steady():
    return calibrate_one_asset_hank(n_a=100, n_e=3)


@pytest.fixture(scope="module")
def linear(steady):
    return solve_one_asset_hank(steady, horizon=40)


@pytest.fixture(scope="module")
def nonlinear(steady):
    return solve_one_asset_hank(steady, horizon=40, nonlinear=True)


def dispersion(c, d):
    """Scalar cross-check via E(log(c)^2) - E(log(c))^2."""
    cells = [(float(w), log(x)) for w, x in zip(d.flat, c.flat)]
    return sqrt(fsum(w*x*x for w, x in cells) - fsum(w*x for w, x in cells)**2)


def test_reference_and_population_weighting(linear, nonlinear):
    source = Path(__file__).parent / "fixtures/hank_equilibrium/hank_equilibrium_100_3_40.npz"
    with np.load(source) as author:
        for key, result in [("linear", linear), ("nonlinear", nonlinear)]:
            m = hank_consumption_moments(result)
            assert list(m.index) == ["C_0", "C_1", "C_4", "C_8", "sd_log_c"]
            np.testing.assert_allclose(m.iloc[:-1], author[key + "_C"][[0, 1, 4, 8]],
                                       rtol=0, atol=2.5e-9 if key == "linear" else 1e-7)
            assert m["sd_log_c"] == pytest.approx(dispersion(author["c"], author["D"]), abs=1e-7)
            ss = result.steady_state
            assert m["sd_log_c"] == pytest.approx(dispersion(ss.policy_c, ss.distribution), abs=1e-14)
            assert not np.isclose(m["sd_log_c"], np.log(ss.policy_c).std())
            assert m.attrs["grid"] == {"n_a": 100, "n_e": 3, "a_max": 150.}
            assert m.attrs["nonlinear"] == result.nonlinear
            assert m.attrs["horizon"] == 40
            assert m.attrs["calibration"] == ss.calibration
            assert m.attrs["diagnostics"]["euler_kkt_max"] == result.diagnostics["euler_kkt_max"]
            assert m.attrs["diagnostics"]["measured_euler_kkt_max"] == pytest.approx(
                result.diagnostics["euler_kkt_max"], abs=1e-13
            )
            assert m.attrs["diagnostics"]["stationarity_error"] <= 1e-11
            assert m.attrs["diagnostics"]["steady_budget_error"] < 1e-9
            assert "stationary" in m.attrs["units"]["sd_log_c"]
            assert "level deviation" in m.attrs["units"]["C_0"]


def test_dispersion_is_baseline_only(steady, linear, nonlinear):
    zero = solve_one_asset_hank(steady, horizon=12, magnitude=0)
    baseline = hank_consumption_moments(zero)
    np.testing.assert_allclose(baseline.iloc[:-1], 0., atol=1e-14)
    for other in (linear, nonlinear):
        shock = hank_consumption_moments(other)
        assert shock["C_0"] > .001
        assert shock["sd_log_c"] == baseline["sd_log_c"]


def test_custom_period_order_native_units_and_no_mutation(linear):
    original = linear.paths.copy()
    m = hank_consumption_moments(linear, periods=np.array([39, 0, 2]), include_dispersion=False)
    assert list(m.index) == ["C_39", "C_0", "C_2"]
    np.testing.assert_array_equal(m, linear.paths.loc[[39, 0, 2], "C"])
    assert list(m.attrs["units"]) == list(m.index)
    m.iloc[0] = 2.
    m.attrs["calibration"]["beta"] = 0.
    assert linear.steady_state.calibration["beta"] > 0
    pd.testing.assert_frame_equal(linear.paths, original)


@pytest.mark.parametrize("dates", [(), (-1,), (40,), (True,), (1.,), (1, 1), (0, np.nan),
                                   None, {0, 2}, 0, "1", np.array([[1, 2]])])
def test_invalid_periods(linear, dates):
    with pytest.raises((TypeError, ValueError), match="period"):
        hank_consumption_moments(linear, periods=dates)


def test_invalid_arguments(linear):
    with pytest.raises(TypeError, match="one-asset"):
        hank_consumption_moments(linear.paths)
    with pytest.raises(TypeError, match="include_dispersion"):
        hank_consumption_moments(linear, include_dispersion=1)


def test_unfinished_nonlinear_path_rejected(steady):
    failed = solve_one_asset_hank(steady, horizon=40, magnitude=-.02,
                                  nonlinear=True, max_iterations=1)
    assert not failed.converged
    with pytest.raises(ValueError, match="converged"):
        hank_consumption_moments(failed)


@pytest.mark.parametrize("column", ["C", "pi", "Y", "Tax", "Div", "NE", "r", "w", "A",
                                    "nkpc_res", "labor_mkt", "asset_mkt", "goods_mkt"])
def test_finite_but_inconsistent_path_rejected_at_unselected_date(nonlinear, column):
    result = deepcopy(nonlinear)
    result.paths.loc[18, column] += 1e-4
    with pytest.raises(ValueError):
        hank_consumption_moments(result, periods=(0,))


@pytest.mark.parametrize("bad", ["index", "duplicate", "missing", "nan", "inf", "level"])
def test_malformed_paths(linear, bad):
    result = deepcopy(linear)
    if bad == "index":
        result.paths.index = result.paths.index + 1
    elif bad == "duplicate":
        result.paths = pd.concat([result.paths, result.paths[["C"]]], axis=1)
    elif bad == "missing":
        del result.paths["asset_mkt"]
    else:
        result.paths.loc[3, "C"] = {"nan": np.nan, "inf": np.inf, "level": -2.}[bad]
    with pytest.raises(ValueError):
        hank_consumption_moments(result)


@pytest.mark.parametrize("bad", ["converged", "negative_mass", "not_stationary", "shape", "transition",
                                 "budget", "hours", "value", "calibration", "grid", "aggregate", "audit"])
def test_bad_stationary_inputs_rejected_even_for_path_only(linear, bad):
    result = deepcopy(linear)
    ss = result.steady_state
    if bad == "converged":
        ss.converged = False
    elif bad == "negative_mass":
        ss.distribution[0, 1] = -1e-5
    elif bad == "not_stationary":
        ss.distribution[:] = np.roll(ss.distribution, 1, axis=0)
    elif bad == "shape":
        ss.policy_c = ss.policy_c.T
    elif bad == "transition":
        ss.transition[:] = ss.transition[:, ::-1]
    elif bad == "budget":
        ss.policy_c[-2, 0] += 1e-4
    elif bad == "hours":
        ss.policy_n[0, 0] = 0
    elif bad == "value":
        ss.marginal_value[4, 1] *= .8
    elif bad == "calibration":
        ss.calibration["vphi"] *= .9
    elif bad == "grid":
        ss.asset_grid[5] = ss.asset_grid[4]
    elif bad == "aggregate":
        ss.aggregates["C"] += .01
    else:
        ss.diagnostics["distribution_error"] = np.nan
    with pytest.raises(ValueError):
        hank_consumption_moments(result, include_dispersion=False)


@pytest.mark.parametrize("field,value", [
    ("euler_kkt_max", 0.), ("euler_kkt_max", .02), ("euler_kkt_max", np.nan),
    ("market_residual_max_abs", np.nan), ("minimum_mass", -1e-6),
    ("household_budget_error", 1.), ("upper_grid_mass", 1e-6), ("mass_error", np.nan),
    ("minimum_saving", -1.), ("minimum_consumption", 0.), ("tolerance", np.inf),
    ("minimum_mass", 1.), ("minimum_consumption", 2.), ("minimum_saving", 100.),
    ("iterations", 1.5),
])
def test_invalid_audit_cannot_be_overridden_by_pass(nonlinear, field, value):
    # Rebuild even the audit record from the modified payload.
    result = replace(nonlinear, diagnostics={**nonlinear.diagnostics, field: value},
                     solver_diagnostics=None)
    with pytest.raises(ValueError):
        hank_consumption_moments(result)


def test_missing_or_mismatched_audit(linear, nonlinear):
    for record in (None, nonlinear.solver_diagnostics):
        result = deepcopy(linear)
        result.solver_diagnostics = record
        with pytest.raises(ValueError):
            hank_consumption_moments(result)
    for missing in ("euler_kkt_max", "market_residual_max_abs", "minimum_consumption"):
        result = deepcopy(nonlinear)
        del result.diagnostics[missing]
        with pytest.raises(ValueError, match=missing):
            hank_consumption_moments(result)


def test_grid_support_diagnostics(steady, linear, nonlinear):
    base = hank_consumption_moments(linear).attrs["diagnostics"]
    path = hank_consumption_moments(nonlinear).attrs["diagnostics"]
    assert base["steady_max_saving"] == path["steady_max_saving"] == steady.policy_a.max()
    assert "path_max_saving" not in base
    assert 0 < path["path_max_saving"] < steady.asset_grid[-1]


def test_stationary_extrapolation_rejected_at_negligible_mass(linear):
    bad = deepcopy(linear)
    ss = bad.steady_state
    assert ss.distribution[-1, -1] < 1e-12
    ss.policy_a[-1, -1] = np.nextafter(ss.asset_grid[-1], np.inf)
    with pytest.raises(ValueError, match="stationary saving .* exceeds asset cap"):
        hank_consumption_moments(bad)


def test_transition_extrapolation_on_unselected_date(monkeypatch, nonlinear):
    from puremacro.models import hank_moments as module

    original = module._backward
    ss = nonlinear.steady_state
    date = 17
    rate = ss.calibration["r"] + nonlinear.paths.loc[date, "r"]
    assert ss.distribution[-1, -1] < 1e-12

    def off_grid(v, a, e, transition, p, r, w, transfer):
        out = original(v, a, e, transition, p, r, w, transfer)
        if r == rate:
            out[1][-1, -1] = np.nextafter(a[-1], np.inf)
        return out

    monkeypatch.setattr(module, "_backward", off_grid)
    with pytest.raises(ValueError, match="period 17 saving .* outside asset grid"):
        hank_consumption_moments(nonlinear, periods=(0,))


def test_nonlinear_replay_rejects_plausible_but_stale_diagnostic(nonlinear):
    info = dict(nonlinear.diagnostics)
    info["minimum_consumption"] *= .99
    stale = replace(nonlinear, diagnostics=info, solver_diagnostics=None)
    assert stale.solver_diagnostics.is_pass
    with pytest.raises(ValueError, match="replayed minimum_consumption"):
        hank_consumption_moments(stale)

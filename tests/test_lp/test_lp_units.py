"""Local projections and tests of instruments do not depend on the unit of a variable.

GDP in millions of pesos next to a rate used to change the effective first-stage F and the
Anderson-Rubin bounds without a warning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from puremacro.climate.monthly_dl import monthly_dl
from puremacro.inference import anderson_rubin_test, olea_pflueger_f, quandt_andrews_supF
from puremacro.inference.weak_iv import instrument_influence
from puremacro.lp import (
    cce_panel_lp,
    la_lp,
    la_lp_iv,
    lp_iv,
    lp_state_dep_iv,
    mean_group_panel_lp,
    smooth_lp,
)
from puremacro.lp.iv_helpers import romer_romer_clean
from puremacro.regress import ols
from puremacro.structural.lp import lp_moment_targets
from puremacro.tests.breaks import bai_perron_regression
from puremacro.uncertainty.lp_long import lp_state_dependent

UNITS = [1e6, 1e9, 1e13]
RESPONSE = ("beta", "se", "lo", "hi", "ar_lo", "ar_hi", "diff", "se_diff")


def _sample(seed: int, periods: int = 160) -> pd.DataFrame:
    """An outcome, a policy rate with two instruments, a state and GDP in trillions."""
    rng = np.random.default_rng(seed)
    z, z2 = rng.standard_normal((2, periods))
    growth = np.cumsum(0.005 + 0.01 * rng.standard_normal(periods))
    x, y, state = np.zeros((3, periods))
    for t in range(1, periods):
        state[t] = 0.8 * state[t - 1] + rng.standard_normal()
        x[t] = 0.5 * x[t - 1] + 0.5 * z[t] + 0.4 * z2[t] + rng.standard_normal()
        y[t] = 0.95 * y[t - 1] + 0.3 * x[t] + 10.0 * (growth[t] - growth[t - 1]) + rng.standard_normal()
    return pd.DataFrame({"y": 100.0 + y, "x": 5.0 + x, "z": z, "z2": z2,
                         "state": state, "gdp": 25.0 * np.exp(growth)})


@pytest.fixture(scope="module")
def sample():
    return _sample(4)


def _assert_same(got: pd.DataFrame, reference: pd.DataFrame, factor: float, rtol: float = 1e-7):
    for column in reference.columns:
        if reference[column].dtype.kind != "f":
            assert list(got[column]) == list(reference[column]), column
            continue
        scale = factor if column.startswith(RESPONSE) else 1.0
        np.testing.assert_allclose(got[column] / scale, reference[column], rtol=rtol, err_msg=column)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("instruments", ["z", ["z", "z2"]])
@pytest.mark.parametrize("estimator", [lp_iv, la_lp_iv])
def test_lp_iv_with_gdp_as_control_and_as_outcome(sample, estimator, instruments, unit):
    options = dict(x="x", z=instruments, horizons=[0, 4], n_lags=2, anderson_rubin=True)
    large = sample.assign(gdp=sample["gdp"] * unit)
    _assert_same(estimator(large, y="y", controls=["gdp"], **options),
                 estimator(sample, y="y", controls=["gdp"], **options), 1.0)
    _assert_same(estimator(large, y="gdp", **options), estimator(sample, y="gdp", **options), unit)


@pytest.mark.parametrize("unit", UNITS)
def test_state_dependent_iv_and_lag_augmented_projections(sample, unit):
    large = sample.assign(gdp=sample["gdp"] * unit)
    for transition in ("threshold", "logistic"):
        options = dict(y="y", x="x", z="z", state="state", horizons=[0, 4], controls=["gdp"],
                       transition=transition)
        _assert_same(lp_state_dep_iv(large, **options), lp_state_dep_iv(sample, **options), 1.0)
    options = dict(y="gdp", x="x", horizons=[0, 4])
    _assert_same(la_lp(large, **options), la_lp(sample, **options), unit)


@pytest.mark.parametrize("level", [1.0, 100.0, 1e4])
def test_conditional_f_is_the_first_stage_f_of_each_regime(level):
    """With a threshold every coefficient is regime-specific, so the two statistics are the same."""
    for seed in range(12):
        data = _sample(seed).drop(columns="gdp")
        data["y"] *= level / 100.0
        table = lp_state_dep_iv(data, y="y", x="x", z="z", state="state", horizons=[0, 4, 8],
                                transition="threshold")
        np.testing.assert_allclose(table["cond_f_H"], table["first_stage_f_H"], rtol=1e-8)
        np.testing.assert_allclose(table["cond_f_L"], table["first_stage_f_L"], rtol=1e-8)


@pytest.mark.parametrize("unit", UNITS)
def test_instrument_tests_with_gdp_as_control(sample, unit):
    y, x, gdp = (sample[c].to_numpy() for c in ("y", "x", "gdp"))
    Z = sample[["z", "z2"]].to_numpy()
    for f in (lambda u: anderson_rubin_test(0.3, y, x, Z, gdp * u).stat,
              lambda u: anderson_rubin_test(0.3, y, x, Z, gdp * u, lags=4).stat,
              lambda u: anderson_rubin_test(0.3, y, x, Z * [u, 1.0], gdp, lags=4).stat,
              lambda u: olea_pflueger_f(x, Z, controls=gdp * u),
              lambda u: olea_pflueger_f(x, Z, controls=gdp * u, lags=4),
              lambda u: instrument_influence(Z[:, 0], gdp * u)["share"].max(),
              lambda u: romer_romer_clean(sample["z"], pd.DataFrame({"gdp": gdp * u})).iloc[7]):
        assert f(unit) == pytest.approx(f(1.0), rel=1e-7)


@pytest.mark.parametrize("cov_type, options", [("nonrobust", {}), ("HC1", {}), ("HAC", {"maxlags": 4})])
@pytest.mark.parametrize("unit", [1.0, *UNITS])
def test_joint_test_of_coefficients_in_different_units(sample, cov_type, options, unit, recwarn):
    api = pytest.importorskip("statsmodels.api")
    X = np.column_stack([np.ones(len(sample)), sample["gdp"], sample["x"], sample["z"]])
    R = np.eye(4)[1:]
    expected = api.OLS(sample["y"].to_numpy(), X).fit(cov_type=cov_type, cov_kwds=options or None).f_test(R)
    fit = ols(sample["y"].to_numpy(), X * [1.0, unit, 1.0, 1.0], cov_type=cov_type, cov_kwds=options)
    recwarn.clear()
    test = fit.f_test(R)
    assert not recwarn.list
    assert test.df_num == 3
    assert test.fvalue == pytest.approx(float(expected.fvalue), rel=1e-7)
    assert test.pvalue == pytest.approx(float(expected.pvalue), rel=1e-6)


@pytest.mark.parametrize("unit", UNITS)
def test_panel_projections_keep_every_country(unit):
    blocks = [_sample(seed, 60).assign(code=f"c{seed}", date=pd.date_range("2000", periods=60, freq="QS"))
              for seed in range(8)]
    panel = pd.concat(blocks).set_index(["code", "date"])
    for estimator in (mean_group_panel_lp, cce_panel_lp):
        small = estimator(panel, y="gdp", x="x", horizons=[0, 4])
        large = estimator(panel.assign(gdp=panel["gdp"] * unit), y="gdp", x="x", horizons=[0, 4])
        np.testing.assert_allclose(large["beta"] / unit, small["beta"], rtol=1e-6)
        np.testing.assert_allclose(large["se"] / unit, small["se"], rtol=1e-6)


@pytest.mark.parametrize("unit", UNITS)
def test_other_regressions_with_gdp(sample, unit):
    large = sample.assign(gdp=sample["gdp"] * unit)
    one = np.ones(len(sample))

    def smooth(data):
        return np.asarray(smooth_lp(data, "y", "x", horizons=8, controls=["gdp"], lam=10.0)["beta"])

    def breaks(data):
        X = np.column_stack([one, data["x"], data["gdp"]])
        result = bai_perron_regression(data["y"], X, max_breaks=1, force_m=1)
        return [result["ssrs"][0], result["ssrs"][1], quandt_andrews_supF(data["y"], X)["supF"]]

    def targets(data):
        result = lp_moment_targets(data, responses=["y"], shock="x", horizons=[0, 4], lags=2, controls=["gdp"],
                                   frequency="Q", shock_unit="pp", response_units={"y": "index"})
        return [*result.values, *np.diag(result.covariance)]

    def by_state(data):
        data = data.assign(code="a", date=pd.date_range("1980", periods=len(data), freq="QS"),
                           state=(data["state"] > 0).astype(float))
        table = lp_state_dependent(data, outcome="y", shock="x", state="state", horizons=[0, 4], controls=["gdp"])
        return table[["beta_L", "se_L", "beta_H", "se_H"]].to_numpy().ravel()

    for f in (smooth, breaks, targets, by_state):
        np.testing.assert_allclose(f(large), f(sample), rtol=1e-6)


def test_monthly_distributed_lag_of_emissions_in_tonnes():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"year": np.repeat(np.arange(2000, 2020), 12), "month": np.tile(np.arange(1, 13), 20),
                         "shock": rng.standard_normal(240)})
    data["y"] = data["shock"] + rng.standard_normal(240)
    options = dict(response_col="y", shock_cols=["shock"], n_lags=2, month_col="month", year_col="year")
    small, large = monthly_dl(data, **options), monthly_dl(data.assign(shock=data["shock"] * 1e10), **options)
    np.testing.assert_allclose(np.array(large["shock_betas"]) * 1e10, small["shock_betas"], rtol=1e-8)
    np.testing.assert_allclose(np.array(large["shock_ses"]) * 1e10, small["shock_ses"], rtol=1e-8)

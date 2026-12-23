"""Results of the VAR, cointegration and Newey-West tools do not depend on the unit of a
variable, such as GDP in pesos."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from puremacro.cointegration_modern import dols, fm_ols
from puremacro.inference._ols_helpers import ols_hac, tsls_hac
from puremacro.inference.hac import newey_west_se
from puremacro.inference.hac_fixed_b import hac_fixed_b
from puremacro.lp import lp_hac
from puremacro.var.diagnostics import granger_causality
from puremacro.var.regime.threshold import _ols_segment
from puremacro.var.regime.tvecm import _engle_granger_beta
from puremacro.var.vecm import engle_granger

PESOS = 1e15


@pytest.fixture(scope="module")
def data():
    """Growth-like series around a mean of 20, and an interest rate it depends on."""
    rng = np.random.default_rng(5)
    y = np.zeros((240, 2))
    y[0] = 20.0, 4.0
    for t in range(1, len(y)):
        y[t, 0] = 4.0 + 0.8 * y[t - 1, 0] + 0.15 * (y[t - 1, 1] - 4.0) + 0.2 * rng.normal()
        y[t, 1] = 0.8 + 0.8 * y[t - 1, 1] + 0.5 * rng.normal()
    return y


@pytest.mark.parametrize("target", ["gdp", "rate"])
def test_granger_causality(data, target):
    source = "rate" if target == "gdp" else "gdp"
    small = granger_causality(pd.DataFrame(data, columns=["gdp", "rate"]), source, target, p=2)
    large = granger_causality(pd.DataFrame(data * [PESOS, 1.0], columns=["gdp", "rate"]), source, target, p=2)
    assert large["stat"] == pytest.approx(small["stat"], rel=1e-6)
    assert large["p_value"] == pytest.approx(small["p_value"], rel=1e-6)


def test_threshold_segment_and_cointegrating_vector(data):
    unit = np.array([PESOS, 1.0])
    small, large = _ols_segment(data[1:], data[:-1]), _ols_segment(data[1:] * unit, data[:-1] * unit)
    np.testing.assert_allclose(large[0] / unit, small[0], rtol=1e-6)
    np.testing.assert_allclose(large[1] / unit[:, None] * unit, small[1], rtol=1e-6)
    swapped = data[:, ::-1]
    np.testing.assert_allclose(_engle_granger_beta(swapped * unit[::-1])[1] * PESOS,
                               _engle_granger_beta(swapped)[1], rtol=1e-6)


@pytest.fixture(scope="module")
def cointegrated():
    """GDP in trillions, a policy rate in percent and a long rate that follows both."""
    rng = np.random.default_rng(0)
    gdp = 30.0 * np.exp(0.005 * np.arange(120) + 0.01 * np.cumsum(rng.standard_normal(120)))
    rate = 5.0 + np.cumsum(0.2 * rng.standard_normal(120))
    long_rate = 0.05 * gdp + rate + 0.3 * rng.standard_normal(120)
    return gdp, rate, long_rate


UNITS = [1.0, 1e6, 1e13]  # trillions, millions and less than one peso


@pytest.mark.parametrize("unit", UNITS)
def test_engle_granger_with_gdp_on_either_side(cointegrated, unit):
    gdp, rate, _ = cointegrated
    for forward in (True, False):
        def run(u):
            return engle_granger(gdp * u, rate) if forward else engle_granger(rate, gdp * u)
        got, reference = run(unit), run(1.0)
        assert got["adf_t"] == pytest.approx(reference["adf_t"], rel=1e-9)
        assert got["adf_p"] == pytest.approx(reference["adf_p"], rel=1e-9)
        factor = unit if forward else 1.0 / unit
        assert got["cointegrating_beta"] == pytest.approx(reference["cointegrating_beta"] * factor, rel=1e-9)


@pytest.mark.parametrize("unit", UNITS)
def test_engle_granger_statistic_is_the_one_of_statsmodels(cointegrated, unit):
    adfuller = pytest.importorskip("statsmodels.tsa.stattools").adfuller
    gdp, rate, _ = cointegrated
    X = np.column_stack([np.ones(120), rate])
    residuals = gdp - X @ np.linalg.lstsq(X, gdp, rcond=None)[0]
    expected = adfuller(residuals, maxlag=4, autolag=None, regression="c")[0]
    assert engle_granger(gdp * unit, rate)["adf_t"] == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("estimator", [fm_ols, dols])
def test_cointegrating_vector_and_its_standard_errors(cointegrated, estimator, unit):
    gdp, rate, long_rate = cointegrated
    reference = estimator(long_rate, np.column_stack([gdp, rate]))
    got = estimator(long_rate, np.column_stack([gdp * unit, rate]))
    scale = np.array([unit, 1.0])
    np.testing.assert_allclose(got.beta * scale, reference.beta, rtol=1e-8)
    np.testing.assert_allclose(got.se * scale, reference.se, rtol=1e-8)
    assert got.alpha == pytest.approx(reference.alpha, rel=1e-8)
    # GDP as the dependent variable: everything is measured in its unit.
    reference = estimator(gdp, np.column_stack([rate, long_rate]))
    got = estimator(gdp * unit, np.column_stack([rate, long_rate]))
    np.testing.assert_allclose(got.beta / unit, reference.beta, rtol=1e-8)
    np.testing.assert_allclose(got.se / unit, reference.se, rtol=1e-8)


@pytest.mark.parametrize("unit", UNITS)
def test_newey_west_regressions(cointegrated, unit):
    gdp, rate, long_rate = cointegrated
    one, scale = np.ones(120), np.array([1.0, unit, 1.0])
    X = np.column_stack([one, gdp, rate])
    instrument = np.column_stack([one, gdp, 5.0 + 0.9 * (rate - 5.0) + 0.02 * gdp])
    for fit in (lambda u: ols_hac(long_rate, X * u, lags=4),
                lambda u: tsls_hac(long_rate, X * u, instrument * u, lags=4),
                lambda u: hac_fixed_b(long_rate, X * u, b=0.1)):
        reference, got = fit(1.0), fit(scale)
        np.testing.assert_allclose(got["beta"] * scale, reference["beta"], rtol=1e-8)
        np.testing.assert_allclose(got["se"] * scale, reference["se"], rtol=1e-8)
    resid = ols_hac(long_rate, X, lags=4)["residuals"]
    np.testing.assert_allclose(newey_west_se(X * scale, resid, 4) * scale,
                               newey_west_se(X, resid, 4), rtol=1e-8)


@pytest.mark.parametrize("unit", UNITS)
def test_local_projection_of_gdp_and_of_a_rate(cointegrated, unit):
    gdp, rate, _ = cointegrated
    small = pd.DataFrame({"gdp": gdp, "rate": rate})
    large = small.assign(gdp=gdp * unit)
    for y, x, factor in (("gdp", "rate", unit), ("rate", "gdp", 1.0 / unit)):
        reference = lp_hac(small, y=y, x=x, horizons=[0, 4], n_lags=2)
        got = lp_hac(large, y=y, x=x, horizons=[0, 4], n_lags=2)
        np.testing.assert_allclose(got["beta"], reference["beta"] * factor, rtol=1e-8)
        np.testing.assert_allclose(got["se"], reference["se"] * factor, rtol=1e-8)


@pytest.mark.parametrize("unit", UNITS)
def test_an_identity_and_a_constant_regressor_are_refused_in_any_unit(cointegrated, unit):
    gdp, rate, long_rate = cointegrated
    with pytest.raises(np.linalg.LinAlgError, match="exact combination of a constant and x"):
        engle_granger((0.1 + gdp / 3.0) * unit, gdp)
    with pytest.raises(np.linalg.LinAlgError, match="column 1 of X is constant"):
        fm_ols(long_rate, np.column_stack([gdp * unit, np.full(120, 0.1)]))
    for estimator in (fm_ols, dols):
        with pytest.raises(np.linalg.LinAlgError, match="singular"):
            estimator(long_rate, np.column_stack([gdp * unit, gdp / 3.0 + 0.1]))

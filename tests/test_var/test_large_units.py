"""Results of the VAR tools do not depend on the unit of a variable, such as GDP in pesos."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from puremacro.var.diagnostics import granger_causality
from puremacro.var.regime.threshold import _ols_segment
from puremacro.var.regime.tvecm import _engle_granger_beta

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

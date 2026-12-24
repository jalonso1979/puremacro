"""Phillips-Perron statistic against the textbook formula and ``arch``."""
import math

import numpy as np
import pytest

from puremacro.tests.unit_root import pp_test


def _ma_random_walk(seed: int, T: int = 300, theta: float = -0.5) -> np.ndarray:
    """Random walk with MA(1) increments, the case Phillips-Perron corrects for."""
    e = np.random.default_rng(seed).standard_normal(T + 1)
    return np.cumsum(e[1:] + theta * e[:-1])


def _hamilton_z_t(y: np.ndarray, regression: str, q: int) -> float:
    """Phillips-Perron Z_t from Hamilton (1994), Time Series Analysis, eq. 17.6.12:

    Z_t = (g0/lam2)^{1/2} t - (1/2)(lam2 - g0)/lam * (T * se_rho / s)
    """
    T = len(y) - 1
    cols = [y[:-1]]
    if regression in ("c", "ct"):
        cols.append(np.ones(T))
    if regression == "ct":
        cols.append(np.arange(1.0, T + 1))
    X = np.column_stack(cols)
    b = np.linalg.solve(X.T @ X, X.T @ y[1:])
    u = y[1:] - X @ b
    s2 = u @ u / (T - X.shape[1])
    se_rho = math.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
    g = [u[j:] @ u[: T - j] / T for j in range(q + 1)]
    lam2 = g[0] + 2 * sum((1 - j / (q + 1)) * g[j] for j in range(1, q + 1))
    t = (b[0] - 1) / se_rho
    return (
        math.sqrt(g[0] / lam2) * t
        - 0.5 * (lam2 - g[0]) / math.sqrt(lam2) * T * se_rho / math.sqrt(s2)
    )


@pytest.mark.parametrize("regression", ["n", "c", "ct"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_phillips_perron_matches_hamilton_formula(regression, seed):
    y = _ma_random_walk(seed)
    out = pp_test(y, regression=regression, lags=6)
    assert out["stat"] == pytest.approx(_hamilton_z_t(y, regression, 6), rel=1e-8)


@pytest.mark.parametrize("regression", ["n", "c", "ct"])
def test_phillips_perron_matches_arch(regression):
    unitroot = pytest.importorskip("arch.unitroot")
    y = _ma_random_walk(7)
    ref = unitroot.PhillipsPerron(y, lags=6, trend=regression)
    out = pp_test(y, regression=regression, lags=6)
    assert out["stat"] == pytest.approx(ref.stat, rel=1e-8)
    # arch 9 simulated the law again: its p-values differ from those of MacKinnon (1994)
    # by up to 0.005, and by up to 1e-4 where they are below 0.12.
    assert out["p_value"] == pytest.approx(ref.pvalue, abs=0.006 if ref.pvalue > 0.12 else 2e-4)


@pytest.mark.parametrize("regression", ["n", "c", "ct"])
def test_phillips_perron_pvalue_is_that_of_mackinnon(regression):
    adfvalues = pytest.importorskip("statsmodels.tsa.adfvalues")
    for seed in range(7, 12):
        out = pp_test(_ma_random_walk(seed), regression=regression, lags=6)
        assert out["p_value"] == pytest.approx(adfvalues.mackinnonp(out["stat"], regression), abs=1e-6)


@pytest.mark.parametrize("scale", [1e-3, 1e-2, 1e2])
def test_phillips_perron_does_not_depend_on_units(scale):
    y = 5.0 + _ma_random_walk(11)
    assert pp_test(scale * y)["stat"] == pytest.approx(pp_test(y)["stat"], rel=1e-7)

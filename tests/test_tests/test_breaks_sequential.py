"""Sequential Bai-Perron test: statistic, critical values, level and size."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from puremacro.tests._bp_tables import LEVELS, SEQUENTIAL_CV, TRIMMINGS
from puremacro.tests.breaks import bai_perron, bai_perron_regression
from puremacro.uncertainty.regimes import bai_perron_breaks


def _step(T: int, sizes: dict[int, float], seed: int) -> np.ndarray:
    y = np.random.default_rng(seed).standard_normal(T)
    for t0, size in sizes.items():
        y[t0:] += size
    return y


def _ar1(rho: float, T: int, seed: int) -> np.ndarray:
    e = np.random.default_rng(seed).standard_normal(T + 100)
    u = np.zeros(T + 100)
    for t in range(1, T + 100):
        u[t] = rho * u[t - 1] + e[t]
    return u[100:]


# --------------------------------------------------------------------------- #
# Critical values                                                              #
# --------------------------------------------------------------------------- #

def test_published_critical_values() -> None:
    """Bai and Perron (2003), Econometrics Journal 6, 72-78, sup F(l+1|l), q = 1."""
    first = {k: SEQUENTIAL_CV[k][0][:3] for k in ((0.15, 0.05), (0.15, 0.01), (0.15, 0.10))}
    assert first[0.15, 0.05] == (8.58, 10.13, 11.14)
    assert first[0.15, 0.01] == (12.29, 13.89, 14.80)
    assert first[0.15, 0.10] == (7.04, 8.51, 9.41)
    for table in SEQUENTIAL_CV.values():
        a = np.array(table)
        assert a.shape == (10, 10)
        assert np.all(np.diff(a, axis=0) > 0)  # more changing coefficients
        assert np.all(np.diff(a, axis=1) >= 0)  # more segments to search


@pytest.mark.parametrize("trim", TRIMMINGS)
def test_critical_values_agree_with_the_limiting_law(trim: float) -> None:
    """Bai and Perron (1998), Proposition 8: the limit law of sup F(l+1|l) is G^{l+1},
    with G the law of sup (W(s) - s W(1))^2 / (s (1 - s)) over [trim, 1 - trim]."""
    n, reps = 1000, 20_000
    rng = np.random.default_rng(1)
    s = np.arange(1, n) / n
    lo = int(round(trim * n)) - 1
    sup = []
    for _ in range(reps // 2000):
        W = np.cumsum(rng.standard_normal((2000, n)), axis=1) / np.sqrt(n)
        bridge = W[:, :-1] - s * W[:, -1:]
        sup.append((bridge ** 2 / (s * (1 - s)))[:, lo : n - 1 - lo].max(axis=1))
    sup = np.concatenate(sup)
    for level in (0.10, 0.05):
        for ell in range(3):
            simulated = np.quantile(sup, (1 - level) ** (1 / (ell + 1)))
            # Monte Carlo error of both simulations and the discrete grid.
            assert SEQUENTIAL_CV[trim, level][0][ell] == pytest.approx(simulated, abs=0.40)


# --------------------------------------------------------------------------- #
# Statistic                                                                    #
# --------------------------------------------------------------------------- #

def _ssr(y: np.ndarray, cuts: list[int]) -> float:
    edges = [0, *cuts, len(y)]
    return sum(((y[a:b] - y[a:b].mean()) ** 2).sum() for a, b in zip(edges[:-1], edges[1:]))


def test_statistics_match_brute_force() -> None:
    y = _step(100, {40: 2.0, 70: 2.0}, seed=3)
    out = bai_perron(y, max_breaks=4, trim=0.15)
    h = 15
    for ell, stat in enumerate(out["f_stats"]):
        kept = out["breaks"][ell]
        edges = [0, *kept, 100]
        candidates = [
            t for a, b in zip(edges[:-1], edges[1:]) for t in range(a + h, b - h + 1)
        ]
        best = min(_ssr(y, sorted([*kept, t])) for t in candidates)
        expected = (_ssr(y, kept) - best) / (best / (100 - ell - 2))
        assert stat == pytest.approx(expected, rel=1e-9)
    assert out["critical_values"] == [8.58, 10.13, 11.14]
    assert out["selected_m"] == 2


def test_first_step_is_the_largest_chow_f() -> None:
    sm = pytest.importorskip("statsmodels.api")
    y = _step(80, {}, seed=5)
    out = bai_perron(y, max_breaks=1)
    chow = []
    for t in range(12, 69):
        D = np.column_stack([np.ones(80), np.arange(80) >= t])
        chow.append(sm.OLS(y, D).fit().tvalues[1] ** 2)
    assert out["f_stats"][0] == pytest.approx(max(chow), rel=1e-9)


# --------------------------------------------------------------------------- #
# Level and size                                                               #
# --------------------------------------------------------------------------- #

def test_alpha_changes_the_decision() -> None:
    """A statistic between the 10% and the 1% critical value."""
    for seed in range(200):
        y = _step(120, {60: 0.55}, seed)
        out = bai_perron(y, max_breaks=1, alpha=0.05)
        if 8.6 < out["f_stats"][0] < 12.2:
            break
    assert bai_perron(y, max_breaks=1, alpha=0.10)["selected_m"] == 1
    assert out["selected_m"] == 1
    strict = bai_perron(y, max_breaks=1, alpha=0.01)
    assert strict["selected_m"] == 0 and strict["critical_values"] == [12.29]


def test_no_spurious_second_break_after_one_true_break() -> None:
    """With values that fall as breaks are added, 11-13% of these samples got two."""
    found = [
        bai_perron(_step(120, {60: 2.0}, 1000 + s), max_breaks=2)["selected_m"] for s in range(300)
    ]
    assert np.mean(np.array(found) >= 1) == 1.0
    assert np.mean(np.array(found) >= 2) < 0.06


def test_critical_values_depend_on_the_regressors() -> None:
    """Two changing coefficients: 11.47 at 5% and trimming 0.15 (Bai-Perron 2003)."""
    rng = np.random.default_rng(2)
    X = np.column_stack([np.ones(60), rng.standard_normal(60)])
    y = X @ [1.0, 0.5] + rng.standard_normal(60)
    out = bai_perron_regression(y, X, max_breaks=1)
    assert out["critical_values"] == [11.47]
    assert bai_perron_regression(y, X, max_breaks=1, alpha=0.01)["critical_values"] == [15.37]


def test_trimming_between_tabulated_values_uses_the_smaller_one() -> None:
    y = _step(150, {}, seed=1)
    assert bai_perron(y, max_breaks=1, trim=0.12)["critical_values"] == [9.10]
    with pytest.raises(ValueError, match="trim"):
        bai_perron(y, max_breaks=1, trim=0.02)
    assert bai_perron(y, max_breaks=1, trim=0.02, force_m=1)["selected_m"] == 1


# --------------------------------------------------------------------------- #
# Autocorrelation and input checks                                             #
# --------------------------------------------------------------------------- #

def test_autocorrelated_residuals_are_reported() -> None:
    y = _ar1(0.7, 150, seed=4)
    with pytest.warns(UserWarning, match="hac_lags='auto'"):
        bai_perron(y, max_breaks=2)
    series = pd.Series(y, index=pd.date_range("2000-01-01", periods=150, freq="MS"))
    with pytest.warns(UserWarning, match="spurious breaks"):
        bai_perron_breaks(series)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bai_perron(_step(150, {}, seed=8), max_breaks=2)  # white noise
        bai_perron(y, max_breaks=2, hac_lags="auto")


def test_long_run_variance_statistic() -> None:
    """For a mean shift, (SSR_0 - SSR_1) / omega^2 is the HAC Wald statistic."""
    y = _ar1(0.5, 120, seed=6)
    out = bai_perron(y, max_breaks=1, hac_lags=4)
    b = out["breaks"][1][0]
    u = np.concatenate([y[:b] - y[:b].mean(), y[b:] - y[b:].mean()])
    omega = (u @ u + 2 * sum((1 - j / 5) * (u[j:] @ u[:-j]) for j in range(1, 5))) / 118
    wald = (y[b:].mean() - y[:b].mean()) ** 2 / (omega * (1 / b + 1 / (120 - b)))
    assert out["f_stats"][0] == pytest.approx(wald, rel=1e-9)


def test_long_run_variance_reduces_spurious_breaks() -> None:
    plain, hac = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for s in range(150):
            y = _ar1(0.5, 120, seed=2000 + s)
            plain.append(bai_perron(y, max_breaks=1)["selected_m"])
            hac.append(bai_perron(y, max_breaks=1, hac_lags="auto")["selected_m"])
    assert np.mean(hac) < 0.5 * np.mean(plain)


def test_input_checks() -> None:
    y = _step(100, {}, seed=0)
    with pytest.raises(ValueError, match="alpha must be one of"):
        bai_perron(y, alpha=0.07)
    with pytest.raises(ValueError, match="hac_lags"):
        bai_perron(y, hac_lags=-1)
    y[10] = np.nan
    with pytest.raises(ValueError, match="1 missing"):
        bai_perron(y)
    with pytest.raises(ValueError, match="1 missing"):
        bai_perron_regression(y, np.ones((100, 1)))
    assert set(LEVELS) == {0.10, 0.05, 0.025, 0.01}

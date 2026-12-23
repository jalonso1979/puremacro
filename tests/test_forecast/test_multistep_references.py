"""Multi-step forecast tests against the published formulas."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.stats import chi2, t as student_t

from puremacro.forecast import diebold_mariano, giacomini_white, klic_amisano_giacomini


def _ma_errors(T: int, h: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two equally accurate h-step forecasts: MA(h-1) errors with unit weights."""
    e = np.random.default_rng(seed).standard_normal((T + h - 1, 2))
    out = sum(e[j : T + j] for j in range(h))
    return out[:, 0], out[:, 1]


def _autocov(d: np.ndarray, k: int) -> float:
    m = d - d.mean()
    return float(m[k:] @ m[: len(d) - k] / len(d))


def _dm_reference(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float]:
    """Diebold and Mariano (1995, JBES 13, 253-263), section 1.1, with equal weights on
    h-1 autocovariances, and the factor of Harvey, Leybourne and Newbold (1997,
    IJF 13, 281-291), eq. (9), referred to t(T-1). R's forecast::dm.test default."""
    d = e1 ** 2 - e2 ** 2
    T = len(d)
    V = (_autocov(d, 0) + 2 * sum(_autocov(d, k) for k in range(1, h))) / T
    s = d.mean() / np.sqrt(V) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return s, 2 * student_t.sf(abs(s), T - 1)


@pytest.mark.parametrize("h", [1, 2, 4, 8])
def test_diebold_mariano_matches_the_published_formula(h: int) -> None:
    e1, e2 = _ma_errors(200, h, seed=h)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = diebold_mariano(e1, e2, h=h)
    stat, p = _dm_reference(e1, e2, h)
    assert out["stat"] == pytest.approx(stat, rel=1e-10)
    assert out["p_value"] == pytest.approx(p, rel=1e-10)
    assert out["kernel"] == "rectangular" and out["lag_used"] == h - 1


def test_giacomini_white_matches_the_unit_weight_quadratic_form() -> None:
    e1, e2 = _ma_errors(300, 3, seed=5)
    z = np.random.default_rng(1).standard_normal(300)
    d = e1 ** 2 - e2 ** 2
    m = np.column_stack([d, z * d])
    omega = m.T @ m / 300
    for k in (1, 2):
        g = m[k:].T @ m[:-k] / 300
        omega += g + g.T
    stat = 300 * m.mean(axis=0) @ np.linalg.solve(omega, m.mean(axis=0))
    out = giacomini_white(e1, e2, h=3, conditioning_vars=z)
    assert out["stat"] == pytest.approx(stat, rel=1e-10)
    assert out["p_value"] == pytest.approx(chi2.sf(stat, 2), rel=1e-10)


def test_klic_test_uses_equal_weights() -> None:
    a, b = _ma_errors(250, 4, seed=9)
    d = a - b
    V = (_autocov(d, 0) + 2 * sum(_autocov(d, k) for k in range(1, 4))) / 250
    out = klic_amisano_giacomini(a, b, h=4)
    assert out["stat"] == pytest.approx(d.mean() / np.sqrt(V), rel=1e-10)


def test_non_positive_variance_falls_back_to_bartlett_with_a_warning() -> None:
    """d_t alternates in sign, so g0 + 2 g1 < 0."""
    e2 = np.full(60, np.sqrt(1.5))
    e1 = np.sqrt(1.5 + (-1.0) ** np.arange(60) + 0.05 * np.random.default_rng(3).random(60))
    d = e1 ** 2 - e2 ** 2
    assert _autocov(d, 0) + 2 * _autocov(d, 1) < 0
    with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
        out = diebold_mariano(e1, e2, h=2, small_sample=False)
    V = (_autocov(d, 0) + 2 * 0.5 * _autocov(d, 1)) / 60
    assert out["kernel"] == "bartlett"
    assert out["stat"] == pytest.approx(d.mean() / np.sqrt(V), rel=1e-8)
    with pytest.warns(UserWarning, match="Bartlett"):
        assert giacomini_white(e1, e2, h=2)["kernel"] == "bartlett"
    with pytest.warns(UserWarning, match="Bartlett"):
        assert klic_amisano_giacomini(e1 ** 2, e2 ** 2, h=2)["kernel"] == "bartlett"


def test_bartlett_weights_remain_available() -> None:
    e1, e2 = _ma_errors(120, 4, seed=2)
    d = e1 ** 2 - e2 ** 2
    V = (_autocov(d, 0) + 2 * sum((1 - k / 4) * _autocov(d, k) for k in range(1, 4))) / 120
    out = diebold_mariano(e1, e2, h=4, small_sample=False, kernel="bartlett")
    assert out["stat"] == pytest.approx(d.mean() / np.sqrt(V), rel=1e-10)
    with pytest.raises(ValueError, match="kernel"):
        diebold_mariano(e1, e2, h=2, kernel="parzen")


@pytest.mark.parametrize("h,T", [(4, 100), (8, 400)])
def test_size_under_equal_accuracy(h: int, T: int) -> None:
    """Nominal 5% with overlapping errors. Bartlett weights reject 8-9%."""
    reps = 2000
    rejected = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for r in range(reps):
            rejected += diebold_mariano(*_ma_errors(T, h, seed=10_000 + r), h=h)["p_value"] < 0.05
    # Standard error 0.005. The published test is itself slightly oversized here.
    assert rejected / reps < 0.075

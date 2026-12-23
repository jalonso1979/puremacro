"""VECM estimation and the Johansen test against independent computations.

Two references: statsmodels (``VECM`` and ``coint_johansen``) when installed,
and, always, a direct evaluation of the definition: the residuals of a VECM with
cointegrating rank ``r`` are what is left of ``dY`` after ``alpha beta' Y_{-1}``
and the short-run terms, whose coefficients are the least-squares ones given
``alpha beta'`` (Johansen 1995, *Likelihood-Based Inference in Cointegrated
Vector Autoregressive Models*, chapter 6).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro.var.estimate import estimate_var
from puremacro.var.vecm import fit_vecm, johansen


@pytest.fixture(scope="module")
def data() -> np.ndarray:
    """Three I(1) series, one common trend pair, 250 observations."""
    rng = np.random.default_rng(3)
    trend = np.cumsum(rng.standard_normal((250, 2)), axis=0)
    e = rng.standard_normal((250, 3))
    return np.column_stack([
        trend[:, 0] + 0.4 * e[:, 0],
        0.5 * trend[:, 0] + trend[:, 1] + 0.3 * e[:, 1],
        trend[:, 1] + 0.5 * e[:, 2],
    ])


@pytest.mark.parametrize("p", [1, 2, 4])
@pytest.mark.parametrize("r", [1, 2])
def test_fit_vecm_equals_statsmodels(data, p, r):
    VECM = pytest.importorskip("statsmodels.tsa.vector_ar.vecm").VECM
    ref = VECM(data, k_ar_diff=p - 1, coint_rank=r, deterministic="co").fit()
    out = fit_vecm(data, p=p, r=r)
    np.testing.assert_allclose(out["Pi"], ref.alpha @ ref.beta.T, atol=1e-9)
    np.testing.assert_allclose(out["residuals"], ref.resid, atol=1e-8)
    np.testing.assert_allclose(out["Sigma"], ref.sigma_u, atol=1e-8)
    np.testing.assert_allclose(out["const"], ref.det_coef[:, 0], atol=1e-7)
    assert out["Gamma"].shape == (p - 1, 3, 3)
    if p > 1:
        np.testing.assert_allclose(np.hstack(list(out["Gamma"])), ref.gamma, atol=1e-8)
    # beta is reported at unit length; statsmodels sets its leading block to I.
    b = out["beta"]
    np.testing.assert_allclose(b @ np.linalg.inv(b[:r]), ref.beta, atol=1e-7)


def test_residuals_obey_the_rank_restriction(data):
    p, k = 2, 1
    dY = np.diff(data, axis=0)
    target, level = dY[k:], data[k:-1]
    Z = np.column_stack([np.ones(len(target)), dY[:-1]])
    logdet = []
    for r in range(4):
        out = fit_vecm(data, p=p, r=r)
        assert np.linalg.matrix_rank(out["Pi"], tol=1e-8) == r
        rest = target - level @ out["Pi"].T
        by_hand = rest - Z @ np.linalg.solve(Z.T @ Z, Z.T @ rest)
        np.testing.assert_allclose(out["residuals"], by_hand, atol=1e-9)
        logdet.append(np.linalg.slogdet(by_hand.T @ by_hand / len(by_hand))[1])
    # A tighter rank fits strictly worse, and full rank is the unrestricted VAR.
    assert np.all(np.diff(logdet) < 0)
    np.testing.assert_allclose(
        fit_vecm(data, p=p, r=3)["residuals"], estimate_var(data, p).resid, atol=1e-9)
    # Johansen's likelihood ratio links the two outputs: trace(r) is
    # T (log|S_r| - log|S_n|).
    trace = johansen(data, p=p)["trace_stats"]
    np.testing.assert_allclose(len(target) * (np.array(logdet[:3]) - logdet[3]), trace, rtol=1e-8)


@pytest.mark.parametrize("p", [2, 3, 5])
def test_johansen_equals_statsmodels(data, p):
    """Orders with lagged differences only: ``coint_johansen`` uses the level
    dated ``t - k_ar_diff``, an equivalent form for ``k_ar_diff >= 1`` but the
    current level ``Y_t`` for ``k_ar_diff = 0``, where it is no reference."""
    coint_johansen = pytest.importorskip("statsmodels.tsa.vector_ar.vecm").coint_johansen
    out = johansen(data, p=p)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = coint_johansen(data, det_order=0, k_ar_diff=p - 1)
    np.testing.assert_allclose(out["trace_stats"], ref.lr1, rtol=1e-8)
    np.testing.assert_allclose(out["eigenvalues"], ref.eig, atol=1e-10)


@pytest.mark.parametrize("r", [1, 2])
def test_one_lag_trace_statistic_is_the_vecm_likelihood_ratio(data, r):
    """trace(r) = 2 (llf of rank n - llf of rank r), with statsmodels' VECM fits."""
    VECM = pytest.importorskip("statsmodels.tsa.vector_ar.vecm").VECM
    llf = [VECM(data, k_ar_diff=0, coint_rank=k, deterministic="co").fit().llf for k in (r, 3)]
    np.testing.assert_allclose(johansen(data, p=1)["trace_stats"][r], 2 * (llf[1] - llf[0]), rtol=1e-7)


def test_one_lag_in_levels_by_direct_reduced_rank_regression(data):
    """p = 1 has no lagged differences: the eigenvalues are the squared
    canonical correlations of the demeaned dY and Y_{-1}."""
    R0 = np.diff(data, axis=0)
    R1 = data[:-1]
    R0, R1 = R0 - R0.mean(axis=0), R1 - R1.mean(axis=0)
    q0, q1 = np.linalg.qr(R0)[0], np.linalg.qr(R1)[0]
    lam = np.linalg.svd(q0.T @ q1, compute_uv=False) ** 2
    trace = np.array([-len(R0) * np.log(1 - lam[r:]).sum() for r in range(3)])
    out = johansen(data, p=1)
    np.testing.assert_allclose(out["trace_stats"], trace, rtol=1e-9)
    assert not np.allclose(out["trace_stats"], johansen(data, p=2)["trace_stats"], rtol=0.05)


def test_invalid_orders_and_ranks_raise(data):
    for fn in (johansen, fit_vecm):
        with pytest.raises(ValueError, match="p must be"):
            fn(data, p=0)
    for r in (-1, 4):
        with pytest.raises(ValueError, match="r must be"):
            fit_vecm(data, p=2, r=r)
    bad = data.copy()
    bad[4, 1] = np.nan
    with pytest.raises(np.linalg.LinAlgError, match="non-finite"):
        fit_vecm(bad, p=2, r=1)

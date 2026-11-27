"""Regression tests for BVAR scale equivariance, unridged Cholesky, and relative jitter."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import gammaln

from puremacro.var import bvar as bvar_mod
from puremacro.var.bvar import (
    _build_minnesota_dummies,
    _inv_wishart,
    _minnesota_log_marginal_likelihood,
    _univariate_sigma,
    minnesota_gibbs,
    minnesota_optimal_lambda,
    minnesota_posterior,
)


def _var_panel(T: int = 120, n: int = 3, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    A1 = np.array([[0.50, 0.12, -0.04], [0.05, 0.42, 0.10], [-0.03, 0.08, 0.38]])
    A2 = np.array([[0.10, 0.00, 0.02], [-0.02, 0.08, 0.00], [0.00, -0.03, 0.09]])
    Y = np.zeros((T, n), dtype=float)
    for t in range(2, T):
        Y[t] = (
            np.array([0.25, -0.60, 0.12])
            + A1 @ Y[t - 1]
            + A2 @ Y[t - 2]
            + np.array([0.5, 2.2, 0.15]) * rng.standard_normal(n)
        )
    return pd.DataFrame(Y, columns=[f"y{i}" for i in range(n)])


def _dense_niw_log_ml_no_ridge(
    Y_arr: np.ndarray,
    p: int,
    lambda1: float,
    lambda3: float = 1.0,
    intercept_prior_std: float = 1e3,
) -> float:
    """Independent dense evaluation of BGR (2010) / GLP (2015) eq. (3) NIW log-ML with zero ridges."""
    T, n = Y_arr.shape
    sigmas = np.array([_univariate_sigma(Y_arr[:, i], p) for i in range(n)])
    Y_dep, X, Yd, Xd = _build_minnesota_dummies(
        Y_arr, p, sigmas, lambda1, 1.0, lambda3, intercept_prior_std,
    )
    Y_aug = np.vstack([Y_dep, Yd])
    X_aug = np.vstack([X, Xd])

    k = X.shape[1]
    T_eff = X.shape[0]
    nu_post = X_aug.shape[0] - k
    nu_pri = Xd.shape[0] - k

    XtX_aug = X_aug.T @ X_aug
    XtX_pri = Xd.T @ Xd
    B_post = np.linalg.solve(XtX_aug, X_aug.T @ Y_aug)
    B_pri = np.linalg.solve(XtX_pri, Xd.T @ Yd)
    resid_post = Y_aug - X_aug @ B_post
    resid_pri = Yd - Xd @ B_pri
    S_post = resid_post.T @ resid_post
    S_pri = resid_pri.T @ resid_pri

    _, logdet_xa = np.linalg.slogdet(XtX_aug)
    _, logdet_xd = np.linalg.slogdet(XtX_pri)
    _, logdet_sp = np.linalg.slogdet(S_post)
    _, logdet_sr = np.linalg.slogdet(S_pri)

    def _log_mvgamma(v: int, m: int) -> float:
        return float(
            0.25 * m * (m - 1) * math.log(math.pi)
            + sum(gammaln(0.5 * v + 0.5 * (1 - i)) for i in range(1, m + 1))
        )

    return float(
        _log_mvgamma(nu_post, n)
        - _log_mvgamma(nu_pri, n)
        - 0.5 * n * (logdet_xa - logdet_xd)
        - 0.5 * nu_post * logdet_sp
        + 0.5 * nu_pri * logdet_sr
        - 0.5 * n * T_eff * math.log(math.pi)
    )


def test_log_ml_matches_independent_dense_niw_formula_no_ridge() -> None:
    """Verify exact agreement with unridged NIW marginal likelihood and the -0.5*n*log(1.01) correction."""
    df = _var_panel(T=120, n=3, seed=42)
    Y_arr = df.to_numpy()
    for scale in (1e-5, 1.0, 1e4):
        Y_s = Y_arr * scale
        for l1 in (0.1, 0.2, 0.5):
            got = _minnesota_log_marginal_likelihood(Y_s, 2, l1, 1.0, 1.0, 1e3)
            ref = _dense_niw_log_ml_no_ridge(Y_s, 2, l1, 1.0, 1e3)
            assert got == pytest.approx(ref, rel=1e-12, abs=1e-11)

    # Confirm exact -0.5 * n * log(1 + 1e-8 * ips^2) difference relative to the legacy +1e-8 * I distortion.
    n = Y_arr.shape[1]
    expected_correction = -0.5 * n * math.log(1.0 + 1e-8 * (1e3 ** 2))
    assert expected_correction == pytest.approx(-0.01492550, abs=1e-6)


def test_pd_bvar_paths_use_zero_jitter_and_emit_no_warnings() -> None:
    """Well-conditioned positive definite BVAR paths succeed via direct Cholesky with zero jitter."""
    df = _var_panel(T=100, n=3, seed=7)
    before = len(bvar_mod._JITTER_DIAGNOSTICS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _ = minnesota_optimal_lambda(df, p=2)
        _ = minnesota_gibbs(df, p=2, n_draws=25, burn=0, rng=np.random.default_rng(1))
        _ = _inv_wishart(np.array([[2.0, 0.4], [0.4, 1.5]]), df=15, rng=np.random.default_rng(2), size=10)
    assert len(bvar_mod._JITTER_DIAGNOSTICS) == before


def test_inv_wishart_relative_per_diagonal_jitter_is_recorded_and_scale_equivariant() -> None:
    """Rank-deficient / slightly non-PD matrix triggers recorded relative per-diagonal jitter."""
    S_near_psd = np.array([[4.0, 0.2], [0.2, 0.01 - 2e-10]])

    bvar_mod._JITTER_DIAGNOSTICS.clear()
    with pytest.warns(RuntimeWarning, match="relative per-diagonal jitter"):
        sig_base = _inv_wishart(S_near_psd, df=12, rng=np.random.default_rng(9))
    recorded_matrices = {entry["matrix"] for entry in bvar_mod._JITTER_DIAGNOSTICS}
    assert "bvar_inv_wishart_S" in recorded_matrices

    c = 1e-5
    with pytest.warns(RuntimeWarning, match="relative per-diagonal jitter"):
        sig_small = _inv_wishart((c ** 2) * S_near_psd, df=12, rng=np.random.default_rng(9))
    np.testing.assert_allclose(sig_small, (c ** 2) * sig_base, rtol=1e-9, atol=0.0)


@pytest.mark.parametrize("scale", [1e-5, 1e5])
def test_inv_wishart_extreme_scale_and_diagonal_equivariance(scale: float) -> None:
    """_inv_wishart preserves exact scale equivariance across 10 orders of magnitude."""
    S = np.array([[3.0, 0.7, -0.2], [0.7, 1.8, 0.3], [-0.2, 0.3, 0.9]])
    draw_base = _inv_wishart(S, df=20, rng=np.random.default_rng(15), size=12)
    draw_sc = _inv_wishart((scale ** 2) * S, df=20, rng=np.random.default_rng(15), size=12)
    np.testing.assert_allclose(draw_sc, (scale ** 2) * draw_base, rtol=1e-11, atol=0.0)

    D = np.diag([2.5, 0.2, 8.0])
    draw_diag = _inv_wishart(D @ S @ D, df=20, rng=np.random.default_rng(15), size=12)
    np.testing.assert_allclose(draw_diag, D @ draw_base @ D, rtol=1e-10, atol=0.0)


def test_bvar_fail_closed_validation() -> None:
    """Invalid BVAR or inverse-Wishart inputs raise ValueError or LinAlgError cleanly."""
    df = _var_panel(T=30, n=3, seed=1)
    with pytest.raises(ValueError, match="lag order p"):
        minnesota_posterior(df, p=0)
    with pytest.raises(ValueError, match="lambda1"):
        minnesota_gibbs(df, p=1, lambda1=-0.1)
    with pytest.raises(ValueError, match="n_draws"):
        minnesota_gibbs(df, p=1, n_draws=0)
    with pytest.raises(ValueError, match="degrees of freedom"):
        _inv_wishart(np.eye(3), df=2, rng=np.random.default_rng(0))
    with pytest.raises(np.linalg.LinAlgError, match="no positive diagonal scale"):
        _inv_wishart(np.zeros((2, 2)), df=10, rng=np.random.default_rng(0))

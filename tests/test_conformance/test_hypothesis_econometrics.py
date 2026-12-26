"""Hypothesis property-based conformance suite for core econometrics (Q7).

Exercises algebraic equivariance, invariance, and projection identities with
deterministic counterexample shrinking across:
- Cross-sectional & time-series OLS (``puremacro.regress.ols.ols``):
  shift equivariance, outcome/regressor scale equivariance, row-permutation
  invariance under HC1, and exact Frisch-Waugh-Lovell (FWL) partialing-out.
- Local projections (``puremacro.lp.jorda.lp_hac``):
  horizon-wide outcome/shock scale equivariance and constant location invariance.
- Vector autoregressions (``puremacro.var.estimate.estimate_var``, ``compute_irf``):
  diagonal unit-similarity transformation of companion/lag matrices, residual
  covariances, and Cholesky impulse responses, plus location-shift invariance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings, strategies as st

from puremacro.lp.jorda import lp_hac
from puremacro.regress.ols import add_constant, ols
from puremacro.var.estimate import estimate_var, is_stable
from puremacro.var.irf import irf as compute_irf

_CI_SETTINGS = settings(max_examples=40, deadline=None, derandomize=True)


@st.composite
def _full_rank_ols_design(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Generate a well-conditioned (n, k1 + k2) design X (with intercept in X1) and outcome y."""
    k1_extra = draw(st.integers(min_value=1, max_value=2))
    k2 = draw(st.integers(min_value=1, max_value=3))
    k_total = 1 + k1_extra + k2
    n = draw(st.integers(min_value=k_total + 12, max_value=48))
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    rng = np.random.default_rng(seed)

    # Orthonormal base + moderate singular values guarantees full column rank
    raw_x = rng.normal(size=(n, k1_extra + k2))
    raw_x = raw_x - raw_x.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(raw_x, full_matrices=False)
    scales = rng.uniform(0.6, 2.5, size=k1_extra + k2)
    X_slopes = (u * scales) @ vt * np.sqrt(n)
    X = add_constant(X_slopes, prepend=True)

    beta_true = rng.uniform(-2.5, 2.5, size=k_total)
    noise = rng.normal(scale=0.5, size=n)
    y = X @ beta_true + noise
    return y, X, 1 + k1_extra, k2


@given(
    design=_full_rank_ols_design(),
    delta_scale=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    cov_type=st.sampled_from(["nonrobust", "HC1", "HAC"]),
)
@_CI_SETTINGS
def test_ols_linear_shift_equivariance(
    design: tuple[np.ndarray, np.ndarray, int, int],
    delta_scale: float,
    cov_type: str,
) -> None:
    """Shifting y -> y + X @ delta shifts beta -> beta + delta while keeping residuals & SEs invariant."""
    y, X, _, _ = design
    k = X.shape[1]
    delta = np.linspace(-1.0, 1.0, k) * delta_scale
    cov_kwds = {"maxlags": 2} if cov_type == "HAC" else None

    res_base = ols(y, X, cov_type=cov_type, cov_kwds=cov_kwds)
    res_shifted = ols(y + X @ delta, X, cov_type=cov_type, cov_kwds=cov_kwds)

    np.testing.assert_allclose(
        np.asarray(res_shifted.params, dtype=float),
        np.asarray(res_base.params, dtype=float) + delta,
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        np.asarray(res_shifted.resid, dtype=float),
        np.asarray(res_base.resid, dtype=float),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(res_shifted.cov, res_base.cov, rtol=1e-10, atol=1e-10)


@given(
    design=_full_rank_ols_design(),
    y_scale=st.floats(min_value=0.1, max_value=25.0, allow_nan=False, allow_infinity=False),
    sign=st.sampled_from([-1.0, 1.0]),
    col_scale=st.floats(min_value=0.2, max_value=12.0, allow_nan=False, allow_infinity=False),
)
@_CI_SETTINGS
def test_ols_outcome_and_regressor_scale_equivariance(
    design: tuple[np.ndarray, np.ndarray, int, int],
    y_scale: float,
    sign: float,
    col_scale: float,
) -> None:
    """Scaling y by c scales params by c and cov by c^2; scaling X by D maps params to D^{-1} params."""
    y, X, _, _ = design
    c = sign * y_scale
    k = X.shape[1]
    d_vec = np.array([1.0] + [col_scale * (1.0 + 0.25 * j) for j in range(1, k)], dtype=float)

    res0 = ols(y, X, cov_type="HC1")
    res_y = ols(c * y, X, cov_type="HC1")
    res_x = ols(y, X * d_vec[None, :], cov_type="HC1")

    np.testing.assert_allclose(res_y.params, c * np.asarray(res0.params), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_y.cov, (c**2) * res0.cov, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_y.rsquared, res0.rsquared, rtol=1e-11, atol=1e-11)

    np.testing.assert_allclose(
        np.asarray(res_x.params) * d_vec,
        np.asarray(res0.params),
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(res_x.fittedvalues, res0.fittedvalues, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res_x.rsquared, res0.rsquared, rtol=1e-11, atol=1e-11)


@given(design=_full_rank_ols_design())
@_CI_SETTINGS
def test_ols_frisch_waugh_lovell_and_row_permutation(
    design: tuple[np.ndarray, np.ndarray, int, int],
) -> None:
    """Frisch-Waugh-Lovell partialed regression matches joint OLS slopes and residuals exactly."""
    y, X, k1, k2 = design
    assert k2 >= 1
    X1 = X[:, :k1]
    X2 = X[:, k1:]

    joint = ols(y, X, cov_type="HC1")
    # Partial out X1 from y and each column of X2
    y_tilde = np.asarray(ols(y, X1).resid, dtype=float)
    X2_tilde = np.column_stack([np.asarray(ols(X2[:, j], X1).resid, dtype=float) for j in range(k2)])
    partial = ols(y_tilde, X2_tilde, cov_type="nonrobust")

    np.testing.assert_allclose(
        np.asarray(partial.params, dtype=float),
        np.asarray(joint.params, dtype=float)[k1:],
        rtol=1e-10,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        np.asarray(partial.resid, dtype=float),
        np.asarray(joint.resid, dtype=float),
        rtol=1e-10,
        atol=1e-10,
    )
    # Normal-equation orthogonality X' u_hat = 0
    np.testing.assert_allclose(X.T @ np.asarray(joint.resid, dtype=float), 0.0, atol=1e-9)

    # Cross-sectional row permutation invariance for HC1
    perm = np.arange(len(y))[::-1]
    perm_res = ols(y[perm], X[perm], cov_type="HC1")
    np.testing.assert_allclose(perm_res.params, joint.params, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(perm_res.cov, joint.cov, rtol=1e-11, atol=1e-11)


@given(
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    n_obs=st.integers(min_value=45, max_value=80),
    y_scale=st.floats(min_value=0.25, max_value=15.0, allow_nan=False, allow_infinity=False),
    x_scale=st.floats(min_value=0.25, max_value=15.0, allow_nan=False, allow_infinity=False),
    y_shift=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    x_shift=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
@_CI_SETTINGS
def test_lp_hac_shift_invariance_and_scale_equivariance(
    seed: int,
    n_obs: int,
    y_scale: float,
    x_scale: float,
    y_shift: float,
    x_shift: float,
) -> None:
    """Local projections are invariant to additive level shifts and equivariant to outcome/shock scaling."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n_obs)
    y = np.zeros(n_obs, dtype=float)
    for t in range(1, n_obs):
        y[t] = 0.45 * y[t - 1] + 0.8 * x[t] + 0.4 * rng.normal()

    df_base = pd.DataFrame({"y": y, "x": x})
    df_shifted = pd.DataFrame({"y": y + y_shift, "x": x + x_shift})
    df_scaled = pd.DataFrame({"y": y_scale * y, "x": x_scale * x})

    irf_base = lp_hac(df_base, y="y", x="x", horizons=range(0, 5), n_lags=2)
    irf_shifted = lp_hac(df_shifted, y="y", x="x", horizons=range(0, 5), n_lags=2)
    irf_scaled = lp_hac(df_scaled, y="y", x="x", horizons=range(0, 5), n_lags=2)

    np.testing.assert_allclose(irf_shifted["beta"].to_numpy(), irf_base["beta"].to_numpy(), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(irf_shifted["se"].to_numpy(), irf_base["se"].to_numpy(), rtol=1e-9, atol=1e-9)

    ratio = y_scale / x_scale
    np.testing.assert_allclose(
        irf_scaled["beta"].to_numpy(),
        ratio * irf_base["beta"].to_numpy(),
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        irf_scaled["se"].to_numpy(),
        abs(ratio) * irf_base["se"].to_numpy(),
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(irf_scaled["t"].to_numpy(), irf_base["t"].to_numpy(), rtol=1e-9, atol=1e-9)


@given(
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    n_vars=st.integers(min_value=2, max_value=3),
    lags=st.integers(min_value=1, max_value=2),
    d1=st.floats(min_value=0.3, max_value=8.0, allow_nan=False, allow_infinity=False),
    d2=st.floats(min_value=0.3, max_value=8.0, allow_nan=False, allow_infinity=False),
    shift=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
)
@_CI_SETTINGS
def test_var_similarity_scaling_and_location_shift_equivariance(
    seed: int,
    n_vars: int,
    lags: int,
    d1: float,
    d2: float,
    shift: float,
) -> None:
    """VAR(p) satisfies exact diagonal similarity A_l^{(D)} = D A_l D^{-1} and location-shift invariance."""
    rng = np.random.default_rng(seed)
    n_obs = 65
    A_true = 0.25 * rng.normal(size=(n_vars, n_vars)) / n_vars
    Y = np.zeros((n_obs, n_vars), dtype=float)
    for t in range(1, n_obs):
        Y[t] = A_true @ Y[t - 1] + rng.normal(size=n_vars)

    d_diag = np.array([d1, d2] + [1.5] * (n_vars - 2), dtype=float)[:n_vars]
    D = np.diag(d_diag)
    D_inv = np.diag(1.0 / d_diag)
    mu = np.linspace(1.0, float(n_vars), n_vars) * shift

    A_base, c_base, Sigma_base, U_base, _ = estimate_var(Y, lags)
    A_scaled, c_scaled, Sigma_scaled, _, _ = estimate_var(Y @ D, lags)
    A_shift, c_shift, Sigma_shift, U_shift, _ = estimate_var(Y + mu[None, :], lags)

    for ell in range(lags):
        np.testing.assert_allclose(A_scaled[ell], D @ A_base[ell] @ D_inv, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(A_shift[ell], A_base[ell], rtol=1e-9, atol=1e-9)

    np.testing.assert_allclose(c_scaled, D @ c_base, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(Sigma_scaled, D @ Sigma_base @ D, rtol=1e-9, atol=1e-9)
    assert is_stable(A_scaled) == is_stable(A_base)

    # Intercept shift identity: c_shift = c_base + (I - sum_l A_l) mu
    expected_c_shift = c_base + (np.eye(n_vars) - sum(A_base)) @ mu
    np.testing.assert_allclose(c_shift, expected_c_shift, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(U_shift, U_base, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(Sigma_shift, Sigma_base, rtol=1e-9, atol=1e-9)

    # Positive diagonal rescaling commutes with Cholesky factor: chol(D Sigma D) = D chol(Sigma)
    chol_base = np.linalg.cholesky(Sigma_base)
    chol_scaled = np.linalg.cholesky(Sigma_scaled)
    irf_base = compute_irf(A_base, chol_base, horizon=6)
    irf_scaled = compute_irf(A_scaled, chol_scaled, horizon=6)
    for h in range(7):
        np.testing.assert_allclose(irf_scaled[h], D @ irf_base[h], rtol=1e-9, atol=1e-9)

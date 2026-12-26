"""Hypothesis property-based conformance suite for linear Gaussian state-space models (Q7).

Verifies shrinking invariants across ``StateSpaceModel``, ``kalman_filter``, and
``kalman_smoother``:
1. Latent-state similarity basis invariance (``alpha_tilde = S @ alpha`` preserves
   exact Gaussian log-likelihood and innovations while transforming states by ``S``).
2. Observable row-permutation invariance (including ragged-edge ``np.nan`` missingness).
3. Exact diffuse initialization location invariance on non-stationary unit-root trends.
4. Symmetry, positive semi-definiteness (PSD), and Loewner information ordering
   ``P_{t|t-1} >= P_{t|t} >= P_{t|T}`` at every time period.
"""
from __future__ import annotations

import numpy as np
from hypothesis import given, settings, strategies as st

from puremacro.state_space import StateSpaceModel, kalman_filter, kalman_smoother

_CI_SETTINGS = settings(max_examples=40, deadline=None, derandomize=True)


@st.composite
def _stationary_ssm_case(draw: st.DrawFn) -> tuple[StateSpaceModel, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a stationary multi-state, multi-observable StateSpaceModel with ragged NaNs."""
    m = draw(st.integers(min_value=2, max_value=3))
    n = draw(st.integers(min_value=2, max_value=3))
    T_len = draw(st.integers(min_value=14, max_value=28))
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    rng = np.random.default_rng(seed)

    # Strictly stable transition matrix (spectral radius <= 0.85)
    raw_T = rng.normal(size=(m, m))
    eig_max = float(np.max(np.abs(np.linalg.eigvals(raw_T))))
    T_mat = raw_T * (0.75 / max(eig_max, 1.0))

    Z_mat = rng.uniform(-1.2, 1.2, size=(n, m))
    q_root = rng.normal(size=(m, m)) * 0.35
    Q_mat = q_root @ q_root.T + 0.05 * np.eye(m)
    h_root = rng.normal(size=(n, n)) * 0.25
    H_mat = h_root @ h_root.T + 0.05 * np.eye(n)
    c_vec = rng.uniform(-0.4, 0.4, size=m)
    d_vec = rng.uniform(-0.4, 0.4, size=n)

    a0 = rng.uniform(-0.5, 0.5, size=m)
    P0 = 0.4 * np.eye(m) + 0.1 * (q_root @ q_root.T)

    # Simulate observations and inject ragged NaN missing entries
    y = np.zeros((T_len, n), dtype=float)
    alpha = a0.copy()
    for t in range(T_len):
        y[t] = Z_mat @ alpha + d_vec + rng.multivariate_normal(np.zeros(n), H_mat)
        alpha = T_mat @ alpha + c_vec + rng.multivariate_normal(np.zeros(m), Q_mat)

    nan_mask = rng.random(size=(T_len, n)) < 0.18
    # Keep at least one observed period at t=0 for crisp innovations check
    nan_mask[0, :] = False
    y[nan_mask] = np.nan

    model = StateSpaceModel(T=T_mat, Z=Z_mat, Q=Q_mat, H=H_mat, R=np.eye(m), c=c_vec, d=d_vec)
    return model, y, a0, P0


@given(
    case=_stationary_ssm_case(),
    s1=st.floats(min_value=0.35, max_value=4.5, allow_nan=False, allow_infinity=False),
    s2=st.floats(min_value=0.35, max_value=4.5, allow_nan=False, allow_infinity=False),
)
@_CI_SETTINGS
def test_kalman_latent_state_basis_similarity_invariance(
    case: tuple[StateSpaceModel, np.ndarray, np.ndarray, np.ndarray],
    s1: float,
    s2: float,
) -> None:
    """Invertible latent state change-of-basis leaves Gaussian log-likelihood invariant."""
    model, y, a0, P0 = case
    m = model.T.shape[0]
    # Construct invertible non-diagonal change-of-basis S
    diag_scales = np.array([s1, s2] + [1.3] * (m - 2), dtype=float)[:m]
    S = np.diag(diag_scales)
    S[0, 1] = 0.25 * s1
    S_inv = np.linalg.inv(S)

    assert model.R is not None and model.c is not None
    transformed = StateSpaceModel(
        T=S @ model.T @ S_inv,
        Z=model.Z @ S_inv,
        R=S @ model.R,
        Q=model.Q,
        H=model.H,
        c=S @ model.c,
        d=model.d,
    )

    sm_base = kalman_smoother(y, model, a0=a0, P0=P0)
    sm_trans = kalman_smoother(y, transformed, a0=S @ a0, P0=S @ P0 @ S.T)

    assert np.isfinite(sm_base["loglik"])
    np.testing.assert_allclose(sm_trans["loglik"], sm_base["loglik"], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(sm_trans["a_filt"], sm_base["a_filt"] @ S.T, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(sm_trans["a_smooth"], sm_base["a_smooth"] @ S.T, rtol=1e-8, atol=1e-8)


@given(case=_stationary_ssm_case())
@_CI_SETTINGS
def test_kalman_observable_permutation_invariance_with_missing_data(
    case: tuple[StateSpaceModel, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Reordering observable channels (with ragged NaNs) leaves likelihood and state estimates identical."""
    model, y, a0, P0 = case
    n = model.Z.shape[0]
    perm = np.arange(n)[::-1]
    assert model.d is not None

    perm_model = StateSpaceModel(
        T=model.T,
        Z=model.Z[perm, :],
        R=model.R,
        Q=model.Q,
        H=model.H[np.ix_(perm, perm)],
        c=model.c,
        d=model.d[perm],
    )

    sm_base = kalman_smoother(y, model, a0=a0, P0=P0)
    sm_perm = kalman_smoother(y[:, perm], perm_model, a0=a0, P0=P0)

    np.testing.assert_allclose(sm_perm["loglik"], sm_base["loglik"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sm_perm["a_filt"], sm_base["a_filt"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sm_perm["a_smooth"], sm_base["a_smooth"], rtol=1e-10, atol=1e-10)


@given(
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    offset=st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    rho_cycle=st.floats(min_value=0.2, max_value=0.85, allow_nan=False, allow_infinity=False),
    sigma_trend=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    sigma_obs=st.floats(min_value=0.05, max_value=0.8, allow_nan=False, allow_infinity=False),
)
@_CI_SETTINGS
def test_exact_diffuse_kalman_level_shift_invariance(
    seed: int,
    offset: float,
    rho_cycle: float,
    sigma_trend: float,
    sigma_obs: float,
) -> None:
    """Exact diffuse initialization (diffuse_states=[0]) is invariant to arbitrary trend level shifts."""
    rng = np.random.default_rng(seed)
    T_len = 24
    # State 0: unit-root random walk trend; State 1: stationary AR(1) cycle
    model = StateSpaceModel(
        T=np.array([[1.0, 0.0], [0.0, rho_cycle]]),
        Z=np.array([[1.0, 1.0], [1.0, -0.4]]),
        Q=np.diag([sigma_trend**2, 0.16]),
        H=np.diag([sigma_obs**2, (0.8 * sigma_obs) ** 2]),
    )

    y = np.zeros((T_len, 2), dtype=float)
    trend, cycle = 10.0, 0.0
    for t in range(T_len):
        y[t, 0] = trend + cycle + rng.normal(scale=sigma_obs)
        y[t, 1] = trend - 0.4 * cycle + rng.normal(scale=0.8 * sigma_obs)
        trend += rng.normal(scale=sigma_trend)
        cycle = rho_cycle * cycle + rng.normal(scale=0.4)

    a0 = np.array([0.0, 0.0])
    P0 = np.diag([0.0, 0.16 / (1.0 - rho_cycle**2)])

    kf_base = kalman_filter(y, model, a0=a0, P0=P0, diffuse_states=[0])
    kf_shifted = kalman_filter(y + offset, model, a0=a0, P0=P0, diffuse_states=[0])

    np.testing.assert_allclose(kf_shifted["loglik"], kf_base["loglik"], rtol=1e-9, atol=1e-8)
    # After period 0 pins down the diffuse random-walk level, innovations are shift-invariant
    np.testing.assert_allclose(kf_shifted["innov"][1:], kf_base["innov"][1:], rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(kf_shifted["a_filt"][:, 0], kf_base["a_filt"][:, 0] + offset, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(kf_shifted["a_filt"][:, 1], kf_base["a_filt"][:, 1], rtol=1e-8, atol=1e-8)


@given(case=_stationary_ssm_case())
@_CI_SETTINGS
def test_kalman_psd_covariances_and_loewner_information_ordering(
    case: tuple[StateSpaceModel, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Predicted, filtered, and smoothed covariances remain symmetric PSD with P_pred >= P_filt >= P_smooth."""
    model, y, a0, P0 = case
    sm = kalman_smoother(y, model, a0=a0, P0=P0)

    T_len = y.shape[0]
    P_pred = sm["P_pred"][:T_len]
    P_filt = sm["P_filt"]
    P_smooth = sm["P_smooth"]

    for t in range(T_len):
        for mat in (P_pred[t], P_filt[t], P_smooth[t]):
            np.testing.assert_allclose(mat, mat.T, atol=1e-11)
            eig_min = float(np.min(np.linalg.eigvalsh(0.5 * (mat + mat.T))))
            assert eig_min >= -1e-11, f"Non-PSD covariance at t={t}: min_eig={eig_min}"

        diff_filt = 0.5 * ((P_pred[t] - P_filt[t]) + (P_pred[t] - P_filt[t]).T)
        diff_smooth = 0.5 * ((P_filt[t] - P_smooth[t]) + (P_filt[t] - P_smooth[t]).T)
        assert float(np.min(np.linalg.eigvalsh(diff_filt))) >= -1e-10
        assert float(np.min(np.linalg.eigvalsh(diff_smooth))) >= -1e-10

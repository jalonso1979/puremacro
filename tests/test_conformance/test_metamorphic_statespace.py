"""Metamorphic conformance tests for ``puremacro.state_space``.

Covers exact mathematical invariants:
1. State similarity transform invariance:
   Transforming the latent state alpha_t -> M alpha_t via any invertible
   m x m matrix M (including non-orthogonal sheared/scaled transforms,
   non-square shock selection R, correlated Q and H, nonzero intercepts c/d,
   and partial/full missing observations) preserves the Kalman filter marginal
   log-likelihood, innovations, and innovation covariances exactly, while
   filtering and smoothing means/covariances transform equivariantly as
   a -> M a and P -> M P M^T.
   Also covers orthogonal similarity transforms with default diffuse P0 and
   exact-diffuse initialization under state permutations, full-diffuse rotations,
   and state rescaling (exact Jacobian shift -sum log|s_i|).
2. Dense GLS equivalence on small T:
   Verifies ``kalman_smoother`` (a_smooth, P_smooth) and ``kalman_filter``
   (loglik) against TWO independent dense stacked GLS oracles on small T:
   - Information-form dense GLS (block-tridiagonal precision matrix, also
     covering exact-diffuse initial states with zero prior precision);
   - Covariance-form dense GLS (Schur complement, also covering singular
     state transition covariances R Q R^T such as companion/DSGE state spaces).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from puremacro.state_space import StateSpaceModel, kalman_filter, kalman_smoother


# ---------------------------------------------------------------------------
# Independent Dense GLS Oracles
# ---------------------------------------------------------------------------


def _dense_gls_covariance_form(
    model: StateSpaceModel,
    y: np.ndarray,
    a0: np.ndarray,
    P0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact stacked-Gaussian posterior mean, marginal covariances, and loglik.

    Works for arbitrary (including singular) R Q R^T without requiring inversion
    of the transition covariance.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T_obs, n = y.shape
    m = model.T.shape[0]
    Tm, Z, c, d = model.T, model.Z, model.c, model.d
    assert model.R is not None and c is not None and d is not None
    RQR = model.R @ model.Q @ model.R.T

    mu = [a0.copy()]
    V = [P0.copy()]
    for _ in range(1, T_obs):
        mu.append(Tm @ mu[-1] + c)
        V.append(Tm @ V[-1] @ Tm.T + RQR)

    Sig_alpha = np.zeros((T_obs * m, T_obs * m), dtype=float)
    for t in range(T_obs):
        for s in range(t + 1):
            block = np.linalg.matrix_power(Tm, t - s) @ V[s]
            Sig_alpha[t * m : (t + 1) * m, s * m : (s + 1) * m] = block
            if t != s:
                Sig_alpha[s * m : (s + 1) * m, t * m : (t + 1) * m] = block.T

    obs_coords = [
        (t, i) for t in range(T_obs) for i in range(n) if not np.isnan(y[t, i])
    ]
    n_obs_tot = len(obs_coords)
    G = np.zeros((n_obs_tot, T_obs * m), dtype=float)
    H_obs = np.zeros((n_obs_tot, n_obs_tot), dtype=float)
    resid = np.zeros(n_obs_tot, dtype=float)

    # Assemble block-diagonal measurement error covariance on observed slots per period
    obs_by_t: dict[int, list[tuple[int, int]]] = {}
    for q_idx, (t, i) in enumerate(obs_coords):
        G[q_idx, t * m : (t + 1) * m] = Z[i]
        resid[q_idx] = y[t, i] - float(Z[i] @ mu[t]) - d[i]
        obs_by_t.setdefault(t, []).append((q_idx, i))
    for entries in obs_by_t.values():
        q_indices = [q for q, _ in entries]
        i_indices = [i for _, i in entries]
        H_obs[np.ix_(q_indices, q_indices)] = model.H[np.ix_(i_indices, i_indices)]

    Sig_y = G @ Sig_alpha @ G.T + H_obs
    Sig_y = 0.5 * (Sig_y + Sig_y.T)
    L_y = np.linalg.cholesky(Sig_y)
    Sig_y_inv_r = np.linalg.solve(L_y.T, np.linalg.solve(L_y, resid))
    log_det_y = 2.0 * float(np.sum(np.log(np.diag(L_y))))
    loglik = -0.5 * (
        n_obs_tot * math.log(2.0 * math.pi) + log_det_y + float(resid @ Sig_y_inv_r)
    )

    gain = np.linalg.solve(Sig_y, G @ Sig_alpha).T
    a_post = (np.concatenate(mu) + gain @ resid).reshape(T_obs, m)
    cov_post = Sig_alpha - gain @ G @ Sig_alpha
    P_post = np.stack(
        [cov_post[t * m : (t + 1) * m, t * m : (t + 1) * m] for t in range(T_obs)]
    )
    return a_post, P_post, float(loglik)


def _dense_gls_information_form(
    model: StateSpaceModel,
    y: np.ndarray,
    a0: np.ndarray,
    P0: np.ndarray,
    diffuse_states: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact stacked-information (precision) GLS normal equations for alpha_{0..T-1}.

    Requires invertible R Q R^T and H; supports exact-diffuse states by placing
    zero prior precision on the diffuse indices of alpha_0.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    T_obs = y.shape[0]
    m = model.T.shape[0]
    Tm, Z, c, d = model.T, model.Z, model.c, model.d
    assert model.R is not None and c is not None and d is not None

    W = np.linalg.inv(model.R @ model.Q @ model.R.T)
    Lam = np.zeros((T_obs * m, T_obs * m), dtype=float)
    rhs = np.zeros(T_obs * m, dtype=float)

    def _blk(t: int) -> slice:
        return slice(t * m, (t + 1) * m)

    diffuse_set = set(diffuse_states or ())
    finite = [i for i in range(m) if i not in diffuse_set]
    prior_prec = np.zeros((m, m), dtype=float)
    if finite:
        prior_prec[np.ix_(finite, finite)] = np.linalg.inv(P0[np.ix_(finite, finite)])
    Lam[_blk(0), _blk(0)] += prior_prec
    rhs[_blk(0)] += prior_prec @ a0

    for t in range(T_obs - 1):
        Lam[_blk(t), _blk(t)] += Tm.T @ W @ Tm
        Lam[_blk(t), _blk(t + 1)] -= Tm.T @ W
        Lam[_blk(t + 1), _blk(t)] -= W @ Tm
        Lam[_blk(t + 1), _blk(t + 1)] += W
        rhs[_blk(t)] -= Tm.T @ W @ c
        rhs[_blk(t + 1)] += W @ c

    for t in range(T_obs):
        obs = ~np.isnan(y[t])
        if not obs.any():
            continue
        Z_o = Z[obs]
        H_inv = np.linalg.inv(model.H[np.ix_(obs, obs)])
        Lam[_blk(t), _blk(t)] += Z_o.T @ H_inv @ Z_o
        rhs[_blk(t)] += Z_o.T @ H_inv @ (y[t, obs] - d[obs])

    cov = np.linalg.inv(0.5 * (Lam + Lam.T))
    a_post = (cov @ rhs).reshape(T_obs, m)
    P_post = np.stack([cov[_blk(t), _blk(t)] for t in range(T_obs)])
    return a_post, P_post


def _transform_model(model: StateSpaceModel, M: np.ndarray) -> StateSpaceModel:
    """Apply invertible state similarity transform alpha_tilde = M alpha."""
    M_inv = np.linalg.inv(M)
    assert model.R is not None and model.c is not None
    return StateSpaceModel(
        T=M @ model.T @ M_inv,
        Z=model.Z @ M_inv,
        Q=model.Q,
        H=model.H,
        R=M @ model.R,
        c=M @ model.c,
        d=model.d,
    )


# ---------------------------------------------------------------------------
# 1. State Similarity Transform Invariance
# ---------------------------------------------------------------------------


class TestStateSpaceSimilarityInvariance:
    """Kalman filter/smoother log-likelihood invariance and state equivariance."""

    @pytest.mark.parametrize("with_missing", [False, True])
    def test_kalman_loglik_and_moments_invariant_under_general_similarity_transform(
        self, with_missing: bool
    ) -> None:
        """Non-orthogonal invertible transform M (det != +-1) leaves loglik invariant."""
        rng = np.random.default_rng(123)
        Tm = np.array([[0.70, 0.20, -0.10], [0.00, 0.50, 0.15], [0.10, -0.05, 0.60]])
        Z = np.array([[1.0, 0.5, -0.3], [0.2, 1.1, 0.4]])
        R = np.array([[1.0, 0.0], [0.3, 1.0], [-0.2, 0.5]])
        Q = np.array([[0.4, 0.1], [0.1, 0.3]])
        H = np.array([[0.5, 0.15], [0.15, 0.6]])
        c = np.array([0.2, -0.1, 0.05])
        d = np.array([0.5, -0.3])
        a0 = np.array([0.1, -0.2, 0.3])
        P0 = np.array([[1.2, 0.2, -0.1], [0.2, 0.8, 0.15], [-0.1, 0.15, 0.9]])

        model = StateSpaceModel(T=Tm, Z=Z, Q=Q, H=H, R=R, c=c, d=d)
        y = rng.normal(0.0, 1.2, (18, 2))
        if with_missing:
            y[2, 0] = np.nan
            y[7] = np.nan
            y[13, 1] = np.nan

        # General invertible matrix (sheared + differently scaled axes, det != +-1)
        M = np.array([[2.0, 0.5, -0.3], [-0.4, 1.5, 0.8], [0.2, -0.6, 0.7]])
        model_t = _transform_model(model, M)
        a0_t = M @ a0
        P0_t = M @ P0 @ M.T

        kf_base = kalman_filter(y, model, a0=a0, P0=P0)
        kf_t = kalman_filter(y, model_t, a0=a0_t, P0=P0_t)
        assert kf_t["loglik"] == pytest.approx(kf_base["loglik"], rel=1e-12, abs=1e-11)

        ks_base = kalman_smoother(y, model, a0=a0, P0=P0)
        ks_t = kalman_smoother(y, model_t, a0=a0_t, P0=P0_t)
        assert ks_t["loglik"] == pytest.approx(ks_base["loglik"], rel=1e-12, abs=1e-11)

        # Innovations and innovation covariances are state-basis invariant
        valid_innov = ~np.isnan(ks_base["innov"])
        np.testing.assert_array_equal(np.isnan(ks_t["innov"]), ~valid_innov)
        np.testing.assert_allclose(
            ks_t["innov"][valid_innov],
            ks_base["innov"][valid_innov],
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(ks_t["F"], ks_base["F"], rtol=1e-11, atol=1e-11)

        # Predicted, filtered, and smoothed states transform as M a, M P M^T
        for key in ("a_pred", "a_filt", "a_smooth"):
            np.testing.assert_allclose(
                ks_t[key], ks_base[key] @ M.T, rtol=1e-11, atol=1e-11
            )
        for key in ("P_pred", "P_filt", "P_smooth"):
            np.testing.assert_allclose(
                ks_t[key], M @ ks_base[key] @ M.T, rtol=1e-11, atol=1e-11
            )

    def test_kalman_loglik_invariant_under_orthogonal_transform_with_default_p0(
        self,
    ) -> None:
        """An orthogonal similarity transform preserves default P0 = diffuse_scale * I."""
        rng = np.random.default_rng(77)
        Tm = np.array([[0.8, 0.15, 0.0], [-0.1, 0.6, 0.2], [0.05, -0.1, 0.5]])
        Z = np.array([[1.0, 0.4, -0.2], [0.1, 0.9, 0.6]])
        Q = np.diag([0.3, 0.5, 0.2])
        H = np.diag([0.4, 0.7])
        c = np.array([0.1, -0.2, 0.15])
        d = np.array([0.3, -0.4])
        model = StateSpaceModel(T=Tm, Z=Z, Q=Q, H=H, c=c, d=d)

        U, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        model_u = _transform_model(model, U)
        y = rng.normal(0.0, 1.0, (20, 2))

        out_base = kalman_smoother(y, model, diffuse_scale=100.0)
        out_u = kalman_smoother(y, model_u, diffuse_scale=100.0)
        assert out_u["loglik"] == pytest.approx(out_base["loglik"], rel=1e-12, abs=1e-11)
        np.testing.assert_allclose(
            out_u["a_smooth"], out_base["a_smooth"] @ U.T, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            out_u["P_smooth"], U @ out_base["P_smooth"] @ U.T, rtol=1e-11, atol=1e-11
        )

    def test_kalman_exact_diffuse_similarity_invariance_and_scaling_jacobian(
        self,
    ) -> None:
        """Exact-diffuse filter/smoother: orthogonal/permutation invariance and scaling Jacobian."""
        rng = np.random.default_rng(91)
        model = StateSpaceModel(
            T=np.array([[1.0, 0.25], [0.0, 0.80]]),
            Z=np.array([[1.2, 0.5], [-0.4, 1.1]]),
            Q=np.array([[0.3, 0.05], [0.05, 0.4]]),
            H=np.array([[0.5, 0.1], [0.1, 0.6]]),
        )
        y = rng.normal(0.0, 1.0, (12, 2))

        # 1. Permutation of diffuse states leaves loglik invariant
        perm_mat = np.array([[0.0, 1.0], [1.0, 0.0]])
        out_base = kalman_smoother(y, model, diffuse_states=[0, 1])
        out_perm = kalman_smoother(
            y, _transform_model(model, perm_mat), diffuse_states=[0, 1]
        )
        assert out_perm["loglik"] == pytest.approx(
            out_base["loglik"], rel=1e-12, abs=1e-11
        )
        np.testing.assert_allclose(
            out_perm["a_smooth"],
            out_base["a_smooth"] @ perm_mat.T,
            rtol=1e-11,
            atol=1e-11,
        )

        # 2. Orthogonal rotation when all states are diffuse preserves P_inf = I and loglik
        U, _ = np.linalg.qr(np.array([[1.0, 2.0], [-1.0, 3.0]]))
        out_orth = kalman_smoother(y, _transform_model(model, U), diffuse_states=[0, 1])
        assert out_orth["loglik"] == pytest.approx(
            out_base["loglik"], rel=1e-12, abs=1e-11
        )
        np.testing.assert_allclose(
            out_orth["a_smooth"], out_base["a_smooth"] @ U.T, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            out_orth["P_smooth"],
            U @ out_base["P_smooth"] @ U.T,
            rtol=1e-11,
            atol=1e-11,
        )

        # 3. Rescaling diffuse coordinates by S = diag(s_0, s_1) maps Z -> Z S^{-1}
        #    and shifts the exact-diffuse loglik by +log|det S|.
        scales = np.array([3.5, 0.25])
        S = np.diag(scales)
        out_scaled = kalman_smoother(
            y, _transform_model(model, S), diffuse_states=[0, 1]
        )
        expected_ll = out_base["loglik"] + float(np.sum(np.log(scales)))
        assert out_scaled["loglik"] == pytest.approx(expected_ll, rel=1e-12, abs=1e-11)
        np.testing.assert_allclose(
            out_scaled["a_smooth"], out_base["a_smooth"] @ S.T, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            out_scaled["P_smooth"],
            S @ out_base["P_smooth"] @ S.T,
            rtol=1e-11,
            atol=1e-11,
        )


# ---------------------------------------------------------------------------
# 2. Dense GLS Equivalence on Small T
# ---------------------------------------------------------------------------


class TestStateSpaceDenseGLSEquivalence:
    """Verify Kalman smoother and loglik equal independent dense GLS on small T."""

    @pytest.mark.parametrize("T_obs", [1, 4, 9])
    def test_smoother_matches_dense_gls_information_and_covariance_forms(
        self, T_obs: int
    ) -> None:
        rng = np.random.default_rng(400 + T_obs)
        model = StateSpaceModel(
            T=np.array([[0.82, 0.18], [-0.08, 0.55]]),
            Z=np.array([[1.0, 0.45], [-0.3, 1.1]]),
            R=np.array([[1.0, 0.2], [0.0, 0.9]]),
            Q=np.array([[0.35, 0.08], [0.08, 0.40]]),
            H=np.array([[0.45, 0.12], [0.12, 0.65]]),
            c=np.array([0.15, -0.25]),
            d=np.array([0.8, -0.4]),
        )
        a0 = np.array([0.4, -0.2])
        P0 = np.array([[1.1, 0.25], [0.25, 0.8]])

        y = rng.normal(0.0, 1.5, (T_obs, 2))
        if T_obs >= 4:
            y[1, 0] = np.nan
            y[2] = np.nan
        if T_obs >= 9:
            y[6, 1] = np.nan

        ks = kalman_smoother(y, model, a0=a0, P0=P0)
        a_cov, P_cov, ll_cov = _dense_gls_covariance_form(model, y, a0, P0)
        a_info, P_info = _dense_gls_information_form(model, y, a0, P0)

        assert ks["loglik"] == pytest.approx(ll_cov, rel=1e-12, abs=1e-11)
        np.testing.assert_allclose(ks["a_smooth"], a_cov, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(ks["P_smooth"], P_cov, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(ks["a_smooth"], a_info, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(ks["P_smooth"], P_info, rtol=1e-11, atol=1e-11)

    def test_smoother_matches_dense_gls_with_singular_transition_covariance(self) -> None:
        """Companion-form 3-state model with 1 shock (rank-1 R Q R^T) matches covariance GLS."""
        rng = np.random.default_rng(505)
        T_obs = 8
        model = StateSpaceModel(
            T=np.array([[0.75, 0.15, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            Z=np.array([[1.0, 0.5, -0.2], [0.0, 1.0, 0.3]]),
            R=np.array([[1.0], [0.0], [0.0]]),
            Q=np.array([[0.64]]),
            H=np.array([[0.30, 0.05], [0.05, 0.45]]),
            c=np.array([0.05, 0.0, 0.0]),
            d=np.array([0.2, -0.1]),
        )
        a0 = np.array([0.1, -0.2, 0.05])
        P0 = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.3], [0.1, 0.3, 1.0]])
        y = rng.normal(0.0, 1.0, (T_obs, 2))
        y[3, 1] = np.nan

        ks = kalman_smoother(y, model, a0=a0, P0=P0)
        a_cov, P_cov, ll_cov = _dense_gls_covariance_form(model, y, a0, P0)

        assert ks["loglik"] == pytest.approx(ll_cov, rel=1e-12, abs=1e-11)
        np.testing.assert_allclose(ks["a_smooth"], a_cov, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(ks["P_smooth"], P_cov, rtol=1e-11, atol=1e-11)

    def test_smoother_matches_dense_gls_with_exact_diffuse_states(self) -> None:
        """Exact-diffuse smoother matches information-form dense GLS with zero prior precision."""
        rng = np.random.default_rng(606)
        T_obs = 7
        model = StateSpaceModel(
            T=np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.65]]),
            Z=np.array([[1.0, 0.0, 0.8], [1.8, 0.0, -0.4]]),
            Q=np.diag([0.25, 0.12, 0.45]),
            H=np.array([[0.7, 0.3], [0.3, 1.1]]),
            c=np.array([0.1, -0.05, 0.2]),
            d=np.array([0.3, -0.6]),
        )
        a0 = np.array([0.0, 0.0, 0.5])
        P0 = np.diag([1.0, 1.0, 0.85])
        y = rng.normal(0.0, 1.2, (T_obs, 2))
        y[1, 1] = np.nan
        y[3] = np.nan

        ks = kalman_smoother(y, model, a0=a0, P0=P0, diffuse_states=[0, 1])
        a_info, P_info = _dense_gls_information_form(
            model, y, a0, P0, diffuse_states=[0, 1]
        )

        np.testing.assert_allclose(ks["a_smooth"], a_info, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ks["P_smooth"], P_info, rtol=1e-10, atol=1e-10)

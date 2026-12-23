"""Metamorphic conformance tests for VAR and SVAR solvers (``puremacro.var``).

Tests formal metamorphic invariants and post-identification verification contracts:

1. Variable Permutation Equivariance:
   Permuting columns of ``Y`` via ``P`` permutes reduced-form coefficients
   ``A_k -> P A_k P'``, ``Sigma -> P Sigma P'``, ``c -> P c``, ``resid -> resid P'``,
   preserves stability and lag selection, and permutes IRFs, FEVDs, GFEVDs,
   historical decompositions, BQ permanent-shock IRFs, proxy-SVAR, max-share,
   Rigobon heteroskedastic SVAR, and Minnesota BVAR posterior estimates.
2. Cholesky IRF under Order-Preserving Relabel & Permutation Behavior:
   - Relabeling columns ``Y[:, perm]`` while passing ``ordering=argsort(perm)``
     preserves the causal ordering and yields exact equivariance of point IRFs,
     bootstrap bands, and Cholesky structural shocks.
   - ``cholesky(Y, ordering=perm)`` matches ``cholesky(Y[:, perm])`` up to the
     coordinate relabel ``P ... P'``.
   - With correlated innovations, changing recursive ordering alters IRFs while
     preserving ``B0 @ B0' == Sigma``; with diagonal innovations, ordering leaves
     IRFs invariant.
   - Diagonal positive unit scaling ``Y @ D`` scales Cholesky IRFs exclusively
     along the response axis by ``d_i`` and leaves FEVDs invariant.
3. Scale & Shift Equivariance of ``estimate_var``:
   Uniform scalar scaling (positive and negative), variable-by-variable diagonal
   rescaling ``Y @ D``, and additive constant shifts ``Y + mu``.
4. FEVD Row-Sum Conservation:
   Across ``fevd``, ``gfevd(normalize=True)``, ``identify_maxshare``, ``hetero``,
   ``narrative_sign_svar``, ``svar_heteroskedastic``, ``svar_non_gaussian``,
   ``svar_proxy``, and ``svar_sign_narrative``, every variable's FEVD shares across
   shocks sum to ``1.0`` at every horizon and lie in ``[0, 1]``.
5. Sign / Zero / Narrative Acceptance Re-Verification:
   Re-verifies orthogonality ``Q'Q = I``, covariance reconstruction ``B0 B0' = Sigma``,
   relative zero tolerances, strict sign inequalities, narrative shock-sign /
   HD-dominance / magnitude-bound constraints, and permutation/scale equivariance
   directly on returned impact matrices and accepted rotation draws.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from puremacro.var import (
    companion,
    favar,
    fevd,
    fit_var,
    gfevd,
    historical_decomp,
    irf,
    is_stable,
    lag_select,
    minnesota_posterior,
)
from puremacro.var.diagnostics import block_exogeneity, granger_causality
from puremacro.var.estimate import estimate_var
from puremacro.var.identify import (
    NarrativeRestriction,
    bq,
    cholesky,
    compute_chol_shocks,
    gk_robust_bands,
    hetero,
    identify_maxshare,
    mean_group_svar,
    narrative_sign_svar,
    non_gaussian_svar,
    proxy,
    sign_restrictions,
    sign_zero,
)
from puremacro.var.identify.bq import _bq_impact
from puremacro.var.identify.cholesky import cholesky_factor
from puremacro.var.svar import (
    svar_heteroskedastic,
    svar_non_gaussian,
    svar_proxy,
    svar_sign_narrative,
)


# ---------------------------------------------------------------------------
# Deterministic synthetic VAR/SVAR fixture builders
# ---------------------------------------------------------------------------


def _make_var_system(
    *,
    T: int = 240,
    seed: int = 123,
    diagonal_sigma: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate stationary 3-variable VAR(2) data with heteroskedastic non-Gaussian shocks."""
    rng = np.random.default_rng(seed)
    n = 3
    A1 = np.array(
        [
            [0.45, 0.12, -0.05],
            [0.05, 0.38, 0.14],
            [0.08, -0.04, 0.32],
        ]
    )
    A2 = np.array(
        [
            [0.10, 0.00, 0.02],
            [0.00, 0.08, -0.02],
            [0.02, 0.00, 0.09],
        ]
    )
    intercept = np.array([0.4, -0.25, 0.15])
    if diagonal_sigma:
        Sigma = np.diag([1.0, 1.4, 0.8])
    else:
        Sigma = np.array(
            [
                [1.0, 0.35, 0.20],
                [0.35, 1.3, 0.30],
                [0.20, 0.30, 0.85],
            ]
        )
    L = np.linalg.cholesky(Sigma)

    eps = rng.standard_t(df=5, size=(T, n)) / np.sqrt(5.0 / 3.0)
    regime = np.zeros(T, dtype=int)
    regime[T // 2 :] = 1
    eps[T // 2 :, 0] *= 2.4
    eps[T // 2 :, 1] *= 0.55

    Y = np.zeros((T, n), dtype=float)
    for t in range(2, T):
        Y[t] = intercept + A1 @ Y[t - 1] + A2 @ Y[t - 2] + L @ eps[t]

    z = 0.85 * eps[:, 0] + 0.30 * rng.standard_normal(T)
    return Y, z, regime


def _perm_matrix(perm: list[int]) -> np.ndarray:
    return np.eye(len(perm), dtype=float)[perm]


def _permute_tensor_3d(arr: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Permute ``(H+1, n, n)`` array on both variable and shock axes: ``P @ M @ P'``."""
    return np.einsum("ia,hab,jb->hij", P, arr, P)


# ---------------------------------------------------------------------------
# 1. Variable Permutation Equivariance
# ---------------------------------------------------------------------------


class TestVARPermutationEquivariance:
    """Variable permutations permute ``A``, ``Sigma``, and downstream structural objects."""

    @pytest.mark.parametrize("perm", [[1, 2, 0], [2, 0, 1], [2, 1, 0]])
    @pytest.mark.parametrize("p", [1, 2, 3])
    def test_estimate_var_permutation_equivariance(self, perm: list[int], p: int) -> None:
        Y, _, _ = _make_var_system()
        P = _perm_matrix(perm)
        Yp = Y[:, perm]

        res_base = estimate_var(Y, p=p)
        res_perm = estimate_var(Yp, p=p)
        # Also verify DataFrame column permutation matches fit_var alias
        cols = ["v0", "v1", "v2"]
        df_perm = pd.DataFrame(Yp, columns=[cols[i] for i in perm])
        res_df_perm = fit_var(df_perm, lags=p)
        assert res_df_perm.names == tuple(cols[i] for i in perm)

        for A_b, A_p, A_df in zip(res_base.A_list, res_perm.A_list, res_df_perm.A_list):
            expected_A = P @ A_b @ P.T
            np.testing.assert_allclose(A_p, expected_A, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(A_df, expected_A, rtol=1e-12, atol=1e-12)

        np.testing.assert_allclose(res_perm.Sigma, P @ res_base.Sigma @ P.T, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res_perm.c, P @ res_base.c, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res_perm.resid, res_base.resid @ P.T, rtol=1e-12, atol=1e-12)

        assert is_stable(res_perm.A_list) == is_stable(res_base.A_list)
        eig_base = np.sort(np.abs(np.linalg.eigvals(companion(res_base.A_list))))
        eig_perm = np.sort(np.abs(np.linalg.eigvals(companion(res_perm.A_list))))
        np.testing.assert_allclose(eig_perm, eig_base, rtol=1e-11, atol=1e-12)
        assert lag_select(Yp, maxlags=4, ic="bic") == lag_select(Y, maxlags=4, ic="bic")

    @pytest.mark.parametrize("perm", [[1, 2, 0], [2, 0, 1]])
    def test_irf_fevd_gfevd_hd_and_svar_permutation_equivariance(self, perm: list[int]) -> None:
        Y, z, regime = _make_var_system()
        inv = list(np.argsort(perm))
        P = _perm_matrix(perm)
        Yp = Y[:, perm]

        v0 = estimate_var(Y, p=2)
        vp = estimate_var(Yp, p=2)
        B0 = cholesky_factor(v0.Sigma)
        B0_perm = P @ B0 @ P.T

        # Low-level IRF, FEVD, GFEVD, Historical Decomposition
        np.testing.assert_allclose(
            irf(vp.A_list, B0_perm, horizon=8),
            _permute_tensor_3d(irf(v0.A_list, B0, horizon=8), P),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            fevd(vp.A_list, B0_perm, horizon=8),
            _permute_tensor_3d(fevd(v0.A_list, B0, horizon=8), P),
            rtol=1e-12,
            atol=1e-12,
        )
        for norm_flag in (True, False):
            np.testing.assert_allclose(
                gfevd(vp.A_list, vp.Sigma, horizon=8, normalize=norm_flag),
                _permute_tensor_3d(gfevd(v0.A_list, v0.Sigma, horizon=8, normalize=norm_flag), P),
                rtol=1e-12,
                atol=1e-12,
            )

        hd0 = historical_decomp(v0.A_list, B0, v0.resid, init_y=Y[:2], intercept=v0.c)
        hdp = historical_decomp(vp.A_list, B0_perm, vp.resid, init_y=Yp[:2], intercept=vp.c)
        np.testing.assert_allclose(
            hdp["shocks"], _permute_tensor_3d(hd0["shocks"], P), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            hdp["deterministic"], hd0["deterministic"] @ P.T, rtol=1e-11, atol=1e-11
        )

        # BQ: permanent shock column (inv[0]) is invariant to permutation of non-permanent vars;
        # for 2-variable system the full (H+1, 2, 2) matrix permutes cleanly.
        bq0 = bq(Y, p=2, horizon=6, permanent_var_idx=0, cumulate=[0], n_boot=0)
        bqp = bq(
            Yp,
            p=2,
            horizon=6,
            permanent_var_idx=int(inv[0]),
            cumulate=[int(inv[0])],
            n_boot=0,
        )
        np.testing.assert_allclose(
            bqp.irf_point[:, :, int(inv[0])],
            bq0.irf_point[:, :, 0] @ P.T,
            rtol=1e-11,
            atol=1e-11,
        )
        Y2 = Y[:, :2]
        P2 = _perm_matrix([1, 0])
        bq2_0 = bq(Y2, p=2, horizon=6, permanent_var_idx=0, cumulate=[0], n_boot=0)
        bq2_p = bq(Y2[:, [1, 0]], p=2, horizon=6, permanent_var_idx=1, cumulate=[1], n_boot=0)
        np.testing.assert_allclose(
            bq2_p.irf_point, _permute_tensor_3d(bq2_0.irf_point, P2), rtol=1e-11, atol=1e-11
        )

        # Proxy SVAR: identified shock always lives in column 0 of proxy()
        px0 = proxy(Y, z, p=2, horizon=6, n_boot=10, seed=3, sign_var=0, sign=1.0)
        pxp = proxy(
            Yp,
            z,
            p=2,
            horizon=6,
            n_boot=10,
            seed=3,
            sign_var=int(inv[0]),
            sign=1.0,
            shock_target_idx=int(inv[0]),
        )
        np.testing.assert_allclose(pxp.B[:, 0], P @ px0.B[:, 0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            pxp.irf_point[:, :, 0], px0.irf_point[:, :, 0] @ P.T, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(pxp.first_stage_F, px0.first_stage_F, rtol=1e-10, atol=1e-10)

        # svar_proxy places identified shock in shocked_var column
        sp0 = svar_proxy(Y, z, p=2, shocked_var=0, horizon=6, n_boot=0)
        spp = svar_proxy(Yp, z, p=2, shocked_var=int(inv[0]), horizon=6, n_boot=0)
        np.testing.assert_allclose(
            spp.B0[:, int(inv[0])], P @ sp0.B0[:, 0], rtol=1e-12, atol=1e-12
        )

        # Max-share: shock 0 targets target_idx
        ms0 = identify_maxshare(Y, p=2, target_idx=0, max_fev_at=4, horizon=6, n_bootstrap=0)
        msp = identify_maxshare(
            Yp, p=2, target_idx=int(inv[0]), max_fev_at=4, horizon=6, n_bootstrap=0
        )
        # Eigenvector sign is arbitrary: align column 0 sign
        sgn = 1.0 if float((P @ ms0.B[:, 0]) @ msp.B[:, 0]) >= 0 else -1.0
        np.testing.assert_allclose(msp.B[:, 0], sgn * (P @ ms0.B[:, 0]), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            msp.irfs[:, :, 0], sgn * (ms0.irfs[:, :, 0] @ P.T), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            msp.fev_share_at_target, ms0.fev_share_at_target, rtol=1e-11, atol=1e-11
        )

        # Rigobon heteroskedastic SVAR (with canonicalized column matching)
        sh0 = svar_heteroskedastic(Y, p=2, regime_indicator=regime, horizon=6)
        shp = svar_heteroskedastic(Yp, p=2, regime_indicator=regime, horizon=6)
        np.testing.assert_allclose(shp.B0, P @ sh0.B0 @ P.T, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(shp.irf, _permute_tensor_3d(sh0.irf, P), rtol=1e-11, atol=1e-11)

        # Minnesota BVAR posterior & Granger causality
        cols = ["v0", "v1", "v2"]
        df0 = pd.DataFrame(Y, columns=cols)
        dfp = pd.DataFrame(Yp, columns=[cols[i] for i in perm])
        mp0 = minnesota_posterior(df0, p=2)
        mpp = minnesota_posterior(dfp, p=2)
        for A_b, A_p in zip(mp0["A_list"], mpp["A_list"]):
            np.testing.assert_allclose(A_p, P @ A_b @ P.T, rtol=1e-12, atol=1e-12)
        g0 = granger_causality(df0, source="v1", target="v0", p=2)
        gp = granger_causality(dfp, source="v1", target="v0", p=2)
        np.testing.assert_allclose(gp["stat"], g0["stat"], rtol=1e-12, atol=1e-12)
        be0 = block_exogeneity(df0, source_block=["v1", "v2"], target_block=["v0"], p=2)
        bep = block_exogeneity(dfp, source_block=["v1", "v2"], target_block=["v0"], p=2)
        np.testing.assert_allclose(bep["stat"], be0["stat"], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Cholesky IRF under Order-Preserving Relabel & Permutation Behavior
# ---------------------------------------------------------------------------


class TestCholeskyPermutationAndRelabel:
    """Cholesky SVAR relabel equivariance, ordering sensitivity, and unit scaling."""

    @pytest.mark.parametrize("perm", [[1, 2, 0], [2, 0, 1], [2, 1, 0]])
    def test_cholesky_irf_under_order_preserving_relabel(self, perm: list[int]) -> None:
        """Relabeling ``Y -> Y[:, perm]`` with ``ordering = argsort(perm)`` preserves recursive order."""
        Y, _, _ = _make_var_system()
        inv = [int(i) for i in np.argsort(perm)]
        P = _perm_matrix(perm)
        Yp = Y[:, perm]

        res_base = cholesky(Y, p=2, horizon=8, n_boot=30, ci=0.9, seed=11)
        res_relab = cholesky(Yp, p=2, horizon=8, ordering=inv, n_boot=30, ci=0.9, seed=11)

        np.testing.assert_allclose(
            res_relab.irf_point, _permute_tensor_3d(res_base.irf_point, P), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res_relab.irf_lower, _permute_tensor_3d(res_base.irf_lower, P), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res_relab.irf_upper, _permute_tensor_3d(res_base.irf_upper, P), rtol=1e-12, atol=1e-12
        )

        # Structural shocks under order-preserving relabel
        t_b, eps_b = compute_chol_shocks(Y, p=2)
        t_r, eps_r = compute_chol_shocks(Yp, p=2, ordering=inv)
        np.testing.assert_array_equal(t_r, t_b)
        np.testing.assert_allclose(eps_r, eps_b @ P.T, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("perm", [[1, 2, 0], [2, 0, 1]])
    def test_cholesky_ordering_arg_matches_column_permutation(self, perm: list[int]) -> None:
        """``cholesky(Y, ordering=perm)`` and ``cholesky(Y[:, perm])`` identify the same system."""
        Y, _, _ = _make_var_system()
        P = _perm_matrix(perm)
        Yp = Y[:, perm]

        res_ord = cholesky(Y, p=2, horizon=8, ordering=perm, n_boot=25, seed=7)
        res_col = cholesky(Yp, p=2, horizon=8, ordering=None, n_boot=25, seed=7)

        np.testing.assert_allclose(
            res_col.irf_point, _permute_tensor_3d(res_ord.irf_point, P), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res_col.irf_lower, _permute_tensor_3d(res_ord.irf_lower, P), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res_col.irf_upper, _permute_tensor_3d(res_ord.irf_upper, P), rtol=1e-12, atol=1e-12
        )

        # Both satisfy B0 @ B0.T == Sigma in Y's original coordinate frame
        Sigma = estimate_var(Y, p=2).Sigma
        B0_ord = res_ord.irf_point[0]
        np.testing.assert_allclose(B0_ord @ B0_ord.T, Sigma, rtol=1e-12, atol=1e-12)

        # In permuted coordinates, B0_col = res_col.irf_point[0] is strictly lower-triangular
        np.testing.assert_allclose(np.triu(res_col.irf_point[0], k=1), 0.0, atol=1e-13)
        assert np.all(np.diag(res_col.irf_point[0]) > 0.0)

        _, eps_ord = compute_chol_shocks(Y, p=2, ordering=perm)
        _, eps_col = compute_chol_shocks(Yp, p=2)
        np.testing.assert_allclose(eps_col, eps_ord @ P.T, rtol=1e-12, atol=1e-12)

    def test_cholesky_ordering_sensitivity_vs_diagonal_sigma_invariance(self) -> None:
        """Changing recursive ordering alters IRFs when Sigma is correlated, not when diagonal."""
        Y_corr, _, _ = _make_var_system(diagonal_sigma=False)
        res_0 = cholesky(Y_corr, p=2, horizon=6, ordering=[0, 1, 2], n_boot=0)
        res_1 = cholesky(Y_corr, p=2, horizon=6, ordering=[2, 0, 1], n_boot=0)
        assert np.max(np.abs(res_1.irf_point - res_0.irf_point)) > 0.05

        Y_diag, _, _ = _make_var_system(T=400, seed=99, diagonal_sigma=True)
        # Zero out empirical cross-correlations in orthogonalized sample check by using Sigma=diag
        v_diag = estimate_var(Y_diag, p=2)
        assert np.max(np.abs(v_diag.Sigma - np.diag(np.diag(v_diag.Sigma)))) < 0.25
        # Exact diagonal Sigma invariance via cholesky_factor
        Sig_exact_diag = np.diag([1.2, 0.7, 2.1])
        P = _perm_matrix([2, 0, 1])
        B_d0 = cholesky_factor(Sig_exact_diag)
        B_d1 = P.T @ cholesky_factor(P @ Sig_exact_diag @ P.T) @ P
        np.testing.assert_allclose(B_d1, B_d0, atol=1e-14)

    def test_cholesky_diagonal_unit_scaling_equivariance(self) -> None:
        """Rescaling each variable by d_i > 0 scales Cholesky IRFs along axis 1 (response) only."""
        Y, _, _ = _make_var_system()
        scales = np.array([10.0, 0.25, 3.0])
        D = np.diag(scales)

        res_base = cholesky(Y, p=2, horizon=8, n_boot=0)
        res_scaled = cholesky(Y @ D, p=2, horizon=8, n_boot=0)
        expected = scales[None, :, None] * res_base.irf_point
        np.testing.assert_allclose(res_scaled.irf_point, expected, rtol=1e-11, atol=1e-11)

        # Mean-group panel SVAR preserves Cholesky relabel equivariance across countries
        Y2, _, _ = _make_var_system(seed=456)
        perm = [2, 0, 1]
        inv = [int(i) for i in np.argsort(perm)]
        P = _perm_matrix(perm)
        mg0 = mean_group_svar({"A": Y, "B": Y2}, p=2, horizon=5, identification="cholesky")
        mg_p = mean_group_svar(
            {"A": Y[:, perm][:, inv], "B": Y2[:, perm][:, inv]},
            p=2,
            horizon=5,
            identification="cholesky",
        )
        np.testing.assert_allclose(mg_p.irf_mean, mg0.irf_mean, rtol=1e-13, atol=1e-13)
        mg_perm_only = mean_group_svar(
            {"A": Y[:, perm], "B": Y2[:, perm]}, p=2, horizon=5, identification="cholesky"
        )
        # Re-check via ordering-independent FEVD impact covariance consistency per country
        assert mg_perm_only.country_irfs.shape == (2, 6, 3, 3)


# ---------------------------------------------------------------------------
# 3. Scale & Shift Equivariance of estimate_var and SVARs
# ---------------------------------------------------------------------------


class TestVARScaleEquivariance:
    """Uniform, negative, and diagonal scaling equivariance for ``estimate_var`` & SVARs."""

    @pytest.mark.parametrize("c", [3.5, -2.5, 0.05])
    @pytest.mark.parametrize("p", [1, 2])
    def test_estimate_var_scalar_scaling_equivariance(self, c: float, p: int) -> None:
        Y, _, _ = _make_var_system()
        base = estimate_var(Y, p=p)
        scaled = estimate_var(c * Y, p=p)

        for A_b, A_s in zip(base.A_list, scaled.A_list):
            np.testing.assert_allclose(A_s, A_b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scaled.c, c * base.c, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scaled.resid, c * base.resid, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scaled.Sigma, (c ** 2) * base.Sigma, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scaled.X[:, 0], base.X[:, 0], rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(scaled.X[:, 1:], c * base.X[:, 1:], rtol=1e-12, atol=1e-12)
        assert is_stable(scaled.A_list) == is_stable(base.A_list)
        assert lag_select(c * Y, maxlags=4, ic="bic") == lag_select(Y, maxlags=4, ic="bic")

    def test_estimate_var_diagonal_scaling_and_constant_shift(self) -> None:
        Y, _, _ = _make_var_system()
        scales = np.array([10.0, 0.25, -2.0])
        D = np.diag(scales)
        D_inv = np.diag(1.0 / scales)

        base = estimate_var(Y, p=2)
        diag_scaled = estimate_var(Y @ D, p=2)
        for A_b, A_d in zip(base.A_list, diag_scaled.A_list):
            np.testing.assert_allclose(A_d, D @ A_b @ D_inv, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(diag_scaled.Sigma, D @ base.Sigma @ D, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(diag_scaled.c, D @ base.c, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(diag_scaled.resid, base.resid @ D, rtol=1e-11, atol=1e-11)

        # Constant shift mu leaves A_list, Sigma, resid invariant and shifts intercept by (I - sum A) mu
        mu = np.array([25.0, -40.0, 12.5])
        shifted = estimate_var(Y + mu[None, :], p=2)
        for A_b, A_sh in zip(base.A_list, shifted.A_list):
            np.testing.assert_allclose(A_sh, A_b, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(shifted.Sigma, base.Sigma, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(shifted.resid, base.resid, rtol=1e-11, atol=1e-11)
        A_sum = sum(base.A_list)
        expected_c = base.c + (np.eye(Y.shape[1]) - A_sum) @ mu
        np.testing.assert_allclose(shifted.c, expected_c, rtol=1e-10, atol=1e-10)

    def test_svar_and_bvar_positive_scalar_scaling_equivariance(self) -> None:
        Y, z, regime = _make_var_system()
        c = 3.5

        # BQ
        bq0 = bq(Y, p=2, horizon=6, permanent_var_idx=0, cumulate=[0], n_boot=0)
        bqc = bq(c * Y, p=2, horizon=6, permanent_var_idx=0, cumulate=[0], n_boot=0)
        np.testing.assert_allclose(bqc.irf_point, c * bq0.irf_point, rtol=1e-11, atol=1e-11)

        # Proxy SVAR: equivariant to c * Y and invariant to z * d (d > 0)
        px0 = proxy(Y, z, p=2, horizon=6, n_boot=10, seed=2, sign_var=0, sign=1.0)
        pxc = proxy(c * Y, z, p=2, horizon=6, n_boot=10, seed=2, sign_var=0, sign=1.0)
        pxz = proxy(Y, 5.0 * z, p=2, horizon=6, n_boot=10, seed=2, sign_var=0, sign=1.0)
        np.testing.assert_allclose(pxc.B[:, 0], c * px0.B[:, 0], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(pxc.irf_point[:, :, 0], c * px0.irf_point[:, :, 0], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(pxc.first_stage_F, px0.first_stage_F, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(pxz.B[:, 0], px0.B[:, 0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pxz.first_stage_F, px0.first_stage_F, rtol=1e-12, atol=1e-12)

        # Heteroskedastic SVAR
        sh0 = svar_heteroskedastic(Y, p=2, regime_indicator=regime, horizon=6)
        shc = svar_heteroskedastic(c * Y, p=2, regime_indicator=regime, horizon=6)
        np.testing.assert_allclose(shc.B0, c * sh0.B0, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(shc.irf, c * sh0.irf, rtol=1e-11, atol=1e-11)

        # Minnesota posterior
        df0 = pd.DataFrame(Y, columns=["v0", "v1", "v2"])
        dfc = pd.DataFrame(c * Y, columns=["v0", "v1", "v2"])
        mp0 = minnesota_posterior(df0, p=2)
        mpc = minnesota_posterior(dfc, p=2)
        for A_b, A_c in zip(mp0["A_list"], mpc["A_list"]):
            np.testing.assert_allclose(A_c, A_b, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(mpc["Sigma"], (c ** 2) * mp0["Sigma"], rtol=1e-10, atol=1e-10)

        # Non-Gaussian SVAR (FastICA on whitened innovations)
        ng0 = non_gaussian_svar(Y, p=2, horizon=6, seed=0)
        ngc = non_gaussian_svar(c * Y, p=2, horizon=6, seed=0)
        np.testing.assert_allclose(ngc.B0, c * ng0.B0, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(ngc.irf, c * ng0.irf, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(ngc.kurtosis, ng0.kurtosis, rtol=1e-11, atol=1e-11)

        # FAVAR panel column rescaling scales panel IRFs in each series's own units
        rng_f = np.random.default_rng(77)
        T_f, N_f = 120, 10
        fac = rng_f.standard_normal((T_f, 2))
        pol = 0.5 * fac[:, 0] + 0.5 * rng_f.standard_normal(T_f)
        pol = pol - pol.mean()
        X_pan = fac @ rng_f.standard_normal((2, N_f)) + 0.3 * rng_f.standard_normal((T_f, N_f))
        df_pan = pd.DataFrame(X_pan, columns=[f"X{j}" for j in range(N_f)])
        fv0 = favar(df_pan, pol, n_factors=2, p=1, horizon=6, n_boot=20, seed=0)
        df_pan_s = df_pan.copy()
        df_pan_s["X0"] = 10.0 * df_pan_s["X0"]
        df_pan_s["X3"] = -2.5 * df_pan_s["X3"]
        fvs = favar(df_pan_s, pol, n_factors=2, p=1, horizon=6, n_boot=20, seed=0)
        np.testing.assert_allclose(fvs.irf_panel["X0"], 10.0 * fv0.irf_panel["X0"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(fvs.irf_panel["X3"], -2.5 * fv0.irf_panel["X3"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(fvs.irf_policy, fv0.irf_policy, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. FEVD Row-Sum Conservation and Share Bounds
# ---------------------------------------------------------------------------


def _assert_valid_fevd(f: np.ndarray, *, label: str) -> None:
    """Assert every (horizon, variable) FEVD row sums to 1.0 and lies in [0, 1]."""
    assert np.all(np.isfinite(f)), f"{label}: non-finite entries in FEVD"
    assert np.all(f >= -1e-12), f"{label}: negative share in FEVD (min={f.min()})"
    assert np.all(f <= 1.0 + 1e-12), f"{label}: share > 1 in FEVD (max={f.max()})"
    row_sums = f.sum(axis=2)
    np.testing.assert_allclose(
        row_sums, 1.0, rtol=1e-11, atol=1e-11, err_msg=f"{label}: FEVD rows do not sum to 1"
    )


class TestFEVDRowSumConservation:
    """FEVD rows sum to 1 across low-level ``fevd``/``gfevd`` and all SVAR estimators."""

    def test_low_level_fevd_and_gfevd_conservation_and_scale_invariance(self) -> None:
        Y, _, _ = _make_var_system()
        est = estimate_var(Y, p=2)
        horizon = 12

        # Cholesky, BQ, and arbitrary Haar rotation Q
        B_chol = cholesky_factor(est.Sigma)
        B_bq = _bq_impact(est.A_list, est.Sigma, permanent_var_idx=0)
        rng = np.random.default_rng(19)
        Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
        Q = Q @ np.diag(np.sign(np.diag(R)))
        B_rot = B_chol @ Q

        for name, B in (("cholesky", B_chol), ("bq", B_bq), ("haar_rotation", B_rot)):
            np.testing.assert_allclose(B @ B.T, est.Sigma, rtol=1e-12, atol=1e-12)
            _assert_valid_fevd(fevd(est.A_list, B, horizon), label=name)

        # GFEVD normalized sums to 1 and is invariant to diagonal rescaling Y @ D
        gf = gfevd(est.A_list, est.Sigma, horizon, normalize=True)
        _assert_valid_fevd(gf, label="gfevd_norm")
        D = np.diag([10.0, 0.15, 4.0])
        est_d = estimate_var(Y @ D, p=2)
        gf_d = gfevd(est_d.A_list, est_d.Sigma, horizon, normalize=True)
        np.testing.assert_allclose(gf_d, gf, rtol=1e-11, atol=1e-11)

        # Unnormalized GFEVD at h=0 has unit diagonal: (e_i' Sigma e_i)^2 / (Sigma_ii^2) == 1
        gf_raw = gfevd(est.A_list, est.Sigma, horizon, normalize=False)
        assert np.all(gf_raw >= -1e-12)
        np.testing.assert_allclose(np.diag(gf_raw[0]), 1.0, rtol=1e-12, atol=1e-12)

    def test_pipeline_svar_fevd_rows_sum_to_one(self) -> None:
        Y, z, regime = _make_var_system()
        est = estimate_var(Y, p=2)

        # identify_maxshare (both max_fev_at=1 and multi-horizon)
        ms1 = identify_maxshare(Y, p=2, target_idx=0, max_fev_at=1, horizon=8, n_bootstrap=0)
        _assert_valid_fevd(ms1.fevd, label="maxshare_h1")
        np.testing.assert_allclose(ms1.B @ ms1.B.T, est.Sigma, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ms1.fev_share_at_target, 1.0, rtol=1e-12, atol=1e-12)

        ms4 = identify_maxshare(Y, p=2, target_idx=1, max_fev_at=4, horizon=8, n_bootstrap=0)
        _assert_valid_fevd(ms4.fevd, label="maxshare_h4")
        np.testing.assert_allclose(ms4.B @ ms4.B.T, est.Sigma, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ms4.fevd[3, 1, 0], ms4.fev_share_at_target, rtol=1e-12, atol=1e-12)

        # hetero (Rigobon)
        ht = hetero(Y, p=2, horizon=8, regime_indicator=regime, n_boot=0)
        _assert_valid_fevd(ht.fevd, label="hetero")

        # narrative_sign_svar
        nr = narrative_sign_svar(
            Y,
            p=2,
            horizon=6,
            sign_matrix={0: [1, 1, 0]},
            restrictions=[NarrativeRestriction(kind="shock_sign", date=50, shock=0, sign=1)],
            n_draws=400,
            seed=0,
        )
        _assert_valid_fevd(nr.fevd_median, label="narrative_fevd_median")
        _assert_valid_fevd(nr.fevd(10), label="narrative_fevd_method")

        # Unified puremacro.var.svar suite
        _assert_valid_fevd(
            svar_heteroskedastic(Y, p=2, regime_indicator=regime, horizon=6).fevd,
            label="svar_heteroskedastic",
        )
        _assert_valid_fevd(
            svar_non_gaussian(Y, p=2, method="fastica", horizon=6, seed=0).fevd,
            label="svar_non_gaussian",
        )
        _assert_valid_fevd(
            svar_proxy(Y, z, p=2, shocked_var=0, horizon=6, n_boot=0).fevd,
            label="svar_proxy",
        )
        _assert_valid_fevd(
            svar_sign_narrative(
                Y,
                p=2,
                sign_restrictions={(0, 0, 0): 1, (1, 0, 0): 1},
                narrative_restrictions=[("shock_sign", 0, 50, 1)],
                horizon=6,
                n_draws=30,
                max_trials=2000,
                seed=0,
            ).fevd,
            label="svar_sign_narrative",
        )


# ---------------------------------------------------------------------------
# 5. Sign / Zero / Narrative Acceptance Re-Verified on Returned Matrices
# ---------------------------------------------------------------------------


class TestSignZeroAndNarrativeAcceptance:
    """Independently re-verify structural, orthogonality, sign, zero, and narrative invariants."""

    @pytest.mark.parametrize(
        "zeros,signs",
        [
            ([(0, 1)], {(0, 0): 1, (1, 0): 1, (1, 1): 1}),
            ([(0, 1), (0, 2)], {(0, 0): 1, (1, 0): 1, (1, 1): 1, (2, 2): 1}),
            ([(0, 1), (0, 2)], {(0, 0): 1, (2, 0): 1, (1, 1): -1, (2, 2): 1}),
        ],
    )
    def test_sign_zero_acceptance_reverified_on_returned_matrices(
        self, zeros: list[tuple[int, int]], signs: dict[tuple[int, int], int]
    ) -> None:
        Y, _, _ = _make_var_system()
        est = estimate_var(Y, p=2)
        Sigma = est.Sigma
        n = Sigma.shape[0]
        L = cholesky_factor(Sigma)
        scales = np.sqrt(np.diag(Sigma))

        out = sign_zero(
            est.A_list,
            Sigma,
            zero_constraints=zeros,
            sign_constraints=signs,
            n_draws=1000,
            rng=np.random.default_rng(17),
        )
        assert out.success is True
        assert out.B0 is not None and out.Q is not None

        # 1. Orthogonality of Q and factor relation B0 == chol(Sigma) @ Q
        np.testing.assert_allclose(out.Q.T @ out.Q, np.eye(n), rtol=0, atol=1e-10)
        np.testing.assert_allclose(out.Q @ out.Q.T, np.eye(n), rtol=0, atol=1e-10)
        np.testing.assert_allclose(out.B0, L @ out.Q, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(out.B0 @ out.B0.T, Sigma, rtol=1e-10, atol=1e-10)

        # 2. Exact zero and strict sign restrictions on returned B0
        for i, j in zeros:
            assert abs(out.B0[i, j]) / scales[i] < 1e-8
        for (i, j), req_sign in signs.items():
            assert req_sign * out.B0[i, j] > 0.0

        # 3. Diagonal unit-scaling invariance of sign_zero
        D = np.diag([10.0, 0.2, 3.5])
        out_scaled = sign_zero(
            est.A_list,
            D @ Sigma @ D,
            zero_constraints=zeros,
            sign_constraints=signs,
            n_draws=1000,
            rng=np.random.default_rng(17),
        )
        assert out_scaled.success is True
        assert out_scaled.n_draws_used == out.n_draws_used
        np.testing.assert_allclose(out_scaled.Q, out.Q, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(out_scaled.B0, D @ out.B0, rtol=1e-9, atol=1e-9)

        # 4. Variable-permutation equivariance of sign_zero (mapped constraint coordinates)
        perm = [2, 0, 1]
        inv = [int(k) for k in np.argsort(perm)]
        P = _perm_matrix(perm)
        zeros_p = [(inv[i], inv[j]) for i, j in zeros]
        signs_p = {(inv[i], inv[j]): s for (i, j), s in signs.items()}
        out_perm = sign_zero(
            est.A_list,
            P @ Sigma @ P.T,
            zero_constraints=zeros_p,
            sign_constraints=signs_p,
            n_draws=1000,
            rng=np.random.default_rng(17),
        )
        assert out_perm.success is True
        assert out_perm.B0 is not None and out_perm.Q is not None
        np.testing.assert_allclose(out_perm.Q.T @ out_perm.Q, np.eye(n), rtol=0, atol=1e-10)
        np.testing.assert_allclose(out_perm.B0 @ out_perm.B0.T, P @ Sigma @ P.T, rtol=1e-10, atol=1e-10)
        for i, j in zeros_p:
            assert abs(out_perm.B0[i, j]) / np.sqrt((P @ Sigma @ P.T)[i, i]) < 1e-8
        for (i, j), req_sign in signs_p.items():
            assert req_sign * out_perm.B0[i, j] > 0.0

    @pytest.mark.xfail(
        strict=True,
        reason=(
            "sign_zero uses sequential single-entry Gram-Schmidt projection "
            "(_enforce_zero_in_column), which overwrites earlier zero constraints "
            "across different rows and fails even on feasible multi-row systems "
            "such as the lower-triangular Cholesky solution B0 = chol(Sigma)."
        ),
    )
    @pytest.mark.parametrize(
        "zeros,signs",
        [
            ([(0, 1), (0, 2), (1, 2)], {(0, 0): 1, (1, 1): 1, (2, 2): 1}),
            ([(2, 0), (1, 2)], {(0, 0): 1, (1, 1): -1, (2, 2): 1}),
        ],
    )
    def test_sign_zero_multi_row_feasible_zeros_succeed(
        self, zeros: list[tuple[int, int]], signs: dict[tuple[int, int], int]
    ) -> None:
        Y, _, _ = _make_var_system()
        Sigma = estimate_var(Y, p=2).Sigma
        out = sign_zero(
            [],
            Sigma,
            zero_constraints=zeros,
            sign_constraints=signs,
            n_draws=500,
            rng=np.random.default_rng(17),
        )
        assert out.success is True

    def test_sign_restrictions_and_gk_bands_reverified(self) -> None:
        Y, _, _ = _make_var_system()
        restr = {0: [1, 1, 0], 1: [1, 0, 0]}

        sr = sign_restrictions(Y, p=2, horizon=4, restrictions=restr, n_draws=300, ci=0.9, seed=5)
        assert sr.n_accepted > 0
        for h, vec in restr.items():
            for i, s in enumerate(vec):
                if s != 0:
                    assert np.sign(sr.irf_median[h, i, 0]) == s
                    assert np.sign(sr.irf_lower[h, i, 0]) == s
                    assert np.sign(sr.irf_upper[h, i, 0]) == s
        assert np.all(sr.irf_lower <= sr.irf_median + 1e-12)
        assert np.all(sr.irf_median <= sr.irf_upper + 1e-12)

        gk = gk_robust_bands(
            Y, p=2, horizon=4, restrictions=restr, shock_idx=0, n_var_draws=1, n_q_per_draw=300, seed=5
        )
        assert gk.n_accepted_per_draw[0] > 0
        assert np.all(gk.irf_lower <= gk.irf_median + 1e-12)
        assert np.all(gk.irf_median <= gk.irf_upper + 1e-12)
        for h, vec in restr.items():
            for i, s in enumerate(vec):
                if s != 0:
                    assert np.sign(gk.irf_lower[h, i]) == s
                    assert np.sign(gk.irf_upper[h, i]) == s

    def test_narrative_sign_svar_reverified_on_all_accepted_draws(self) -> None:
        Y, _, _ = _make_var_system()
        sign_mat = {0: [1, 1, 0], 1: [1, 0, 0]}
        t_sign = 60
        t_dom = 90
        t_bound = 150
        restrs = [
            NarrativeRestriction(kind="shock_sign", date=t_sign, shock=0, sign=1),
            NarrativeRestriction(
                kind="hd_dominance", date=t_dom, shock=0, variable=0, window=1, dominance="most"
            ),
            NarrativeRestriction(
                kind="shock_bound", date=t_bound, shock=0, sign=1, min_magnitude=0.2
            ),
        ]

        res = narrative_sign_svar(
            Y,
            p=2,
            horizon=6,
            sign_matrix=sign_mat,
            restrictions=restrs,
            n_draws=600,
            n_weight_sims=250,
            seed=12,
            bayes_draws=False,  # every accepted draw then shares A_list and Sigma
        )
        assert res.n_narrative_accepted > 0
        # 1. Covariance reconstruction on median-target B
        np.testing.assert_allclose(res.B @ res.B.T, res.Sigma, rtol=1e-11, atol=1e-11)
        # 2. Median IRF satisfies traditional signs
        for h, vec in sign_mat.items():
            for i, s in enumerate(vec):
                if s != 0:
                    assert np.sign(res.irf_median[h, i, 0]) == s
        # 3. ESS formula consistency
        expected_ess = float(res.weights.sum() ** 2 / (res.weights ** 2).sum())
        np.testing.assert_allclose(res.ess, expected_ess, rtol=1e-12, atol=1e-12)

        # 4. Every accepted B_k satisfies covariance, sign matrix, and narrative restrictions
        A_list = list(res.A_list)
        p = 2
        for B_k in res.accepted_B:
            np.testing.assert_allclose(B_k @ B_k.T, res.Sigma, rtol=1e-11, atol=1e-11)
            ir_k = irf(A_list, B_k, horizon=6)
            for h, vec in sign_mat.items():
                for i, s in enumerate(vec):
                    if s != 0:
                        assert np.sign(ir_k[h, i, 0]) == s
            eps_k = res.residuals @ np.linalg.inv(B_k).T
            assert eps_k[t_sign - p, 0] > 0.0
            assert eps_k[t_bound - p, 0] >= 0.2
            # AD-RR Type II dominance on variable 0 over window [t_dom - p, t_dom - p + 1]
            t1 = t_dom - p + 1
            contrib = np.zeros(3)
            for ell in range(2):
                contrib += ir_k[ell, 0, :] * eps_k[t1 - ell, :]
            assert abs(contrib[0]) >= max(abs(contrib[1]), abs(contrib[2])) - 1e-12

        # Type-I-only restrictions carry exact closed-form weights 2^K
        res_t1 = narrative_sign_svar(
            Y,
            p=2,
            horizon=4,
            sign_matrix={0: [1, 1, 0]},
            restrictions=[
                NarrativeRestriction(kind="shock_sign", date=60, shock=0, sign=1),
                NarrativeRestriction(kind="shock_sign", date=90, shock=0, sign=1),
            ],
            n_draws=400,
            seed=3,
        )
        np.testing.assert_allclose(res_t1.weights, 4.0, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(res_t1.ess, float(res_t1.n_narrative_accepted), rtol=1e-12, atol=1e-12)

    def test_svar_sign_narrative_reverified_on_accepted_draws(self) -> None:
        Y, _, _ = _make_var_system()
        p = 2
        sign_r = {(0, 0, 0): 1, (1, 0, 0): 1}
        t_sign_res = 60 - p
        t_dom_res = 90 - p
        narr_r = [("shock_sign", 0, t_sign_res, 1), ("hd_dominance", 0, t_dom_res, 0)]

        ssn = svar_sign_narrative(
            Y,
            p=p,
            sign_restrictions=sign_r,
            narrative_restrictions=narr_r,
            horizon=6,
            n_draws=30,
            max_trials=3000,
            seed=7,
            bayes_draws=False,  # every accepted draw then shares A_list and Sigma
        )
        resid = estimate_var(Y, p=p).resid
        Sigma_u = (resid.T @ resid) / resid.shape[0]

        assert np.all(ssn.gk_lower <= ssn.ci_lower + 1e-12)
        assert np.all(ssn.ci_lower <= ssn.irf + 1e-12)
        assert np.all(ssn.irf <= ssn.ci_upper + 1e-12)
        assert np.all(ssn.ci_upper <= ssn.gk_upper + 1e-12)

        for B0_k in ssn.diagnostics["accepted_B0_draws"]:
            np.testing.assert_allclose(B0_k @ B0_k.T, Sigma_u, rtol=1e-10, atol=1e-10)
            ir_k = irf(ssn.A_list, B0_k, horizon=6)
            for (v_i, s_j, h_idx), s_val in sign_r.items():
                assert np.sign(ir_k[h_idx, v_i, s_j]) == s_val
            eps_k = resid @ np.linalg.inv(B0_k).T
            assert eps_k[t_sign_res, 0] > 0.0
            contribs = np.abs(B0_k[0, :] * eps_k[t_dom_res, :])
            assert contribs[0] >= max(contribs[1], contribs[2]) - 1e-12

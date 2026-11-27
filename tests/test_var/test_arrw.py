"""Tests for ARRW (2018) uniform sign + zero SVAR sampler."""
from __future__ import annotations

import dataclasses
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kstest

from puremacro.var import fit_var
from puremacro.var.identify.arrw import (
    ARRWResult,
    _draw_q_conditional,
    arrw_volume_element,
    log_arrw_volume_element,
    sign_zero_arrw,
)
from puremacro.var.identify.sign_zero import sign_zero


def _simulate_var1(
    *,
    T: int = 240,
    A: np.ndarray,
    B0: np.ndarray,
    seed: int = 0,
    as_frame: bool = False,
) -> np.ndarray | pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = B0.shape[0]
    Y = np.zeros((T, n), dtype=float)
    eps = rng.standard_normal((T, n))
    for t in range(1, T):
        Y[t] = A @ Y[t - 1] + B0 @ eps[t]
    if as_frame:
        return pd.DataFrame(Y, columns=[f"y{i}" for i in range(n)])
    return Y


def _irf_from_matrices(A_list: list[np.ndarray], B0: np.ndarray, H: int) -> np.ndarray:
    """Independent MA recursion oracle for impulse responses."""
    n = B0.shape[0]
    p = len(A_list)
    Phi = [np.eye(n)]
    for h in range(1, H + 1):
        Ph = np.zeros((n, n))
        for l in range(1, min(h, p) + 1):
            Ph += Phi[h - l] @ A_list[l - 1]
        Phi.append(Ph)
    return np.stack([Ph @ B0 for Ph in Phi], axis=0)


def _independent_volume_element_fd(
    A0: np.ndarray,
    A_plus: np.ndarray,
    zeros_hij: list[tuple[int, int, int]],
    p: int,
    eps: float = 1e-6,
) -> float:
    """Independent reference central-FD oracle for v_{(g o f_h)|Z}(A0, A_+)."""
    n = A0.shape[0]
    k_reg = A_plus.shape[0]
    d = n * n + k_reg * n
    x0 = np.concatenate([A0.ravel(), A_plus.ravel()])
    max_h = max((h for h, _, _ in zeros_hij), default=0)

    def _null(M: np.ndarray) -> np.ndarray:
        if M.shape[0] == 0:
            return np.eye(M.shape[1])
        _, s, vt = np.linalg.svd(M, full_matrices=True)
        tol = 1e-10 * max(M.shape) * (s[0] if s.size else 1.0)
        return vt[int(np.sum(s > tol)) :].T

    def _unpack_rf(x: np.ndarray):
        a0 = x[: n * n].reshape(n, n)
        ap = x[n * n :].reshape(k_reg, n)
        a0_inv = np.linalg.inv(a0)
        B = ap @ a0_inv
        Sig = 0.5 * (a0_inv.T @ a0_inv + (a0_inv.T @ a0_inv).T)
        P = np.linalg.cholesky(Sig)
        Q = P.T @ a0
        A_list = [B[1 + l * n : 1 + (l + 1) * n, :].T for l in range(p)]
        return B, Sig, P, Q, A_list, a0_inv.T

    B_ref, _, P_ref, Q_ref, A_ref, _ = _unpack_rf(x0)
    by_col: dict[int, list[tuple[int, int]]] = {j: [] for j in range(n)}
    for h, i, j in zeros_hij:
        by_col[j].append((h, i))
    col_order = sorted(range(n), key=lambda c: (-len(by_col[c]), c))

    def _ma(A_list):
        Phi = [np.eye(n)]
        for h in range(1, max_h + 1):
            Ph = np.zeros((n, n))
            for l in range(1, min(h, p) + 1):
                Ph += Phi[h - l] @ A_list[l - 1]
            Phi.append(Ph)
        return Phi

    Phi_ref = _ma(A_ref)
    K_refs = {}
    prev = []
    for j in col_order:
        rows = [(Phi_ref[h] @ P_ref)[i, :] for h, i in by_col[j]] + prev
        M = np.array(rows) if rows else np.zeros((0, n))
        K_refs[j] = _null(M)
        prev.append(Q_ref[:, j])

    if zeros_hij:
        Dphi = np.zeros((len(zeros_hij), d))
        for k in range(d):
            dx = np.zeros(d)
            dx[k] = eps
            for sgn, sign_val in ((1.0, 1.0), (-1.0, -1.0)):
                _, _, _, _, A_p, B0_p = _unpack_rf(x0 + sgn * dx)
                Phi_p = _ma(A_p)
                val = np.array([(Phi_p[h] @ B0_p)[i, j] for h, i, j in zeros_hij])
                Dphi[:, k] += sign_val * val / (2.0 * eps)
        N = _null(Dphi)
    else:
        N = np.eye(d)

    tril_idx = np.tril_indices(n)

    def _psi(x: np.ndarray) -> np.ndarray:
        B, Sig, P, Q, A_list, _ = _unpack_rf(x)
        Phi = _ma(A_list)
        ws = []
        prev_q = []
        for j in col_order:
            rows = [(Phi[h] @ P)[i, :] for h, i in by_col[j]] + prev_q
            if rows:
                M = np.array(rows)
                K0 = K_refs[j]
                Y = K0 - M.T @ np.linalg.solve(M @ M.T, M @ K0)
                vals, vecs = np.linalg.eigh(Y.T @ Y)
                K = Y @ (vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T)
            else:
                K = K_refs[j]
            ws.append(K.T @ Q[:, j])
            prev_q.append(Q[:, j])
        return np.concatenate([B.ravel(), Sig[tril_idx]] + ws)

    r = N.shape[1]
    y0 = _psi(x0)
    J = np.zeros((len(y0), r))
    for k in range(r):
        v = N[:, k]
        J[:, k] = (_psi(x0 + eps * v) - _psi(x0 - eps * v)) / (2.0 * eps)
    return float(np.prod(np.linalg.svd(J, compute_uv=False)))


# ---------------------------------------------------------------------------
# 1. Zero accuracy (< 1e-10), strict signs, and orthogonality on every draw
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prior", ["flat_niw", "minnesota"])
def test_every_accepted_draw_satisfies_zeros_signs_and_orthogonality(prior):
    A = np.array([[0.45, 0.1, 0.0], [0.0, 0.5, 0.05], [0.0, 0.0, 0.4]])
    B0_true = np.array([[1.0, 0.0, 0.0], [0.5, 0.9, 0.0], [-0.4, 0.3, 0.8]])
    Y = _simulate_var1(T=180, A=A, B0=B0_true, seed=11, as_frame=True)

    zeros = [(0, 1), (0, 2), (1, 2)]
    signs = {(0, 0): 1, (1, 0): 1, (1, 1): 1, (2, 2): 1, (1, 0, 0): 1}
    res = sign_zero_arrw(
        Y,
        p=1,
        signs=signs,
        zeros=zeros,
        horizon=6,
        n_draws=40,
        prior=prior,
        weights="importance",
        seed=7,
    )
    assert isinstance(res, ARRWResult)
    assert res.accepted_count == 40
    assert res.status == "complete"
    assert res.weights_status == "importance"
    assert res.names == ("y0", "y1", "y2")

    n = 3
    for k in range(res.accepted_count):
        Q = res.accepted_Q[k]
        B0 = res.accepted_B0[k]
        Sig = res.accepted_Sigma[k]
        A_list = [res.accepted_A[k, l] for l in range(1)]

        # Orthogonality and covariance reconstruction
        np.testing.assert_allclose(Q.T @ Q, np.eye(n), rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(Q @ Q.T, np.eye(n), rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(B0 @ B0.T, Sig, rtol=1e-10, atol=1e-10)

        # Zero constraints hold to < 1e-10
        ir = _irf_from_matrices(A_list, B0, 6)
        for i, j in zeros:
            assert abs(ir[0, i, j]) < 1e-10

        # Sign restrictions hold strictly
        assert ir[0, 0, 0] > 0.0
        assert ir[0, 1, 0] > 0.0
        assert ir[0, 1, 1] > 0.0
        assert ir[0, 2, 2] > 0.0
        assert ir[1, 0, 0] > 0.0


def test_dynamic_horizon_zero_restriction_holds():
    A = np.array([[0.5, 0.15, 0.0], [0.1, 0.4, 0.1], [0.0, 0.05, 0.45]])
    B0_true = np.eye(3)
    Y = _simulate_var1(T=180, A=A, B0=B0_true, seed=5)
    zeros = [(1, 0, 0), (0, 2, 1)]  # horizon-1 zero on (0, 0) + impact zero on (2, 1)
    signs = {(0, 0, 0): 1, (0, 1, 1): 1}

    res = sign_zero_arrw(
        Y, p=1, signs=signs, zeros=zeros, horizon=5, n_draws=25, seed=3
    )
    assert res.accepted_count == 25
    for k in range(res.accepted_count):
        ir = _irf_from_matrices([res.accepted_A[k, 0]], res.accepted_B0[k], 5)
        assert abs(ir[1, 0, 0]) < 1e-10
        assert abs(ir[0, 2, 1]) < 1e-10
        assert ir[0, 0, 0] > 0.0
        assert ir[0, 1, 1] > 0.0


# ---------------------------------------------------------------------------
# 2. No zero restrictions gives constant weights
# ---------------------------------------------------------------------------


def test_no_zero_restrictions_gives_constant_weights():
    A = np.array([[0.5, 0.1], [0.05, 0.4]])
    B0_true = np.array([[1.0, -0.3], [0.4, 1.1]])
    Y = _simulate_var1(T=180, A=A, B0=B0_true, seed=19)

    res = sign_zero_arrw(
        Y,
        p=1,
        signs={(0, 0): 1, (1, 0): 1},
        zeros=None,
        horizon=4,
        n_draws=60,
        weights="importance",
        seed=2,
    )
    assert res.weights_status == "importance"
    expected = np.full(res.accepted_count, 1.0 / res.accepted_count)
    np.testing.assert_allclose(res.weights, expected, rtol=1e-8, atol=1e-10)
    assert res.weight_ess == pytest.approx(float(res.accepted_count), rel=1e-8)


# ---------------------------------------------------------------------------
# 3. For n=3 with one impact zero, null-space angle is uniform (KS test)
# ---------------------------------------------------------------------------


def test_n3_single_impact_zero_null_space_angle_is_uniform():
    alpha = 0.01  # predeclared significance level

    # 3a. Direct Algorithm 2 conditional Q sampler with non-diagonal Sigma
    Sigma = np.array([[1.2, 0.55, -0.3], [0.55, 1.5, 0.35], [-0.3, 0.35, 0.9]])
    P = np.linalg.cholesky(Sigma)
    _, _, vt = np.linalg.svd(P[[0], :], full_matrices=True)
    K0 = vt[1:].T  # (3, 2) orthonormal basis of ker(P[0, :])

    rng = np.random.default_rng(42)
    angles_q = []
    for _ in range(2000):
        Q = _draw_q_conditional([P], {0: [(0, 0)], 1: [], 2: []}, [0, 1, 2], rng)
        assert Q is not None
        coords = K0.T @ Q[:, 0]
        theta = float(np.arctan2(coords[1], coords[0]))
        angles_q.append((theta + np.pi) / (2.0 * np.pi))

    stat_q, pval_q = kstest(angles_q, "uniform")
    assert pval_q > alpha, f"Algorithm 2 null-space angle non-uniform: stat={stat_q}, p={pval_q}"

    # 3b. End-to-end sign_zero_arrw with isotropic DGP and importance weights
    A = 0.3 * np.eye(3)
    B0_true = np.eye(3)
    Y = _simulate_var1(T=500, A=A, B0=B0_true, seed=101)
    res = sign_zero_arrw(
        Y,
        p=1,
        signs=None,
        zeros=[(0, 0)],
        horizon=2,
        n_draws=800,
        weights="importance",
        seed=42,
    )
    # In isotropic coordinates around B0[0, 0] = 0, q0 = P^{-1} B0[:, 0] lies in
    # span(e1, e2); compute weighted empirical CDF vs Uniform(0, 1).
    thetas = np.arctan2(res.accepted_Q[:, 2, 0], res.accepted_Q[:, 1, 0])
    u = np.sort((thetas + np.pi) / (2.0 * np.pi))
    order = np.argsort((thetas + np.pi) / (2.0 * np.pi))
    cdf_w = np.cumsum(res.weights[order])
    cdf_prev = np.concatenate([[0.0], cdf_w[:-1]])
    ks_weighted = float(max(np.max(np.abs(cdf_w - u)), np.max(np.abs(cdf_prev - u))))
    # Critical value at alpha=0.01 for ESS: 1.63 / sqrt(ESS)
    crit = 1.63 / np.sqrt(res.weight_ess)
    assert ks_weighted < crit, f"Weighted null-space angle KS={ks_weighted:.4f} >= crit={crit:.4f}"


# ---------------------------------------------------------------------------
# 4. Volume element matches hand-derived n=2 closed form and central FD
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("zero_pair,diag_idx", [((0, 1), 0), ((1, 0), 1)])
@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_volume_element_matches_n2_closed_form(zero_pair, diag_idx, scale):
    rng = np.random.default_rng(77)
    p = 1
    k_reg = 1 + 2 * p
    Sig_base = np.array([[1.1, 0.45], [0.45, 1.6]])
    B_base = rng.standard_normal((k_reg, 2))

    Sig = (scale ** 2) * Sig_base
    P = np.linalg.cholesky(Sig)
    i_z, j_z = zero_pair
    _, _, vt = np.linalg.svd(P[[i_z], :], full_matrices=True)
    q_z = vt[1:, :].T[:, 0]
    q_other = vt[0, :]
    cols = [None, None]
    cols[j_z] = q_z
    cols[1 - j_z] = q_other
    Q = np.column_stack(cols)

    B = B_base.copy()
    B[0, :] *= scale
    A0 = np.linalg.solve(P.T, Q)
    Ap = B @ A0

    log_v = log_arrw_volume_element(A0, Ap, zeros=[zero_pair], p=p)
    _, logabsdet_A0 = np.linalg.slogdet(A0)
    # Closed form: v = 4 * |det(A0)|^{-(k_reg + 4)} * |A0[diag_idx, diag_idx]|^{-1}
    log_closed = (
        np.log(4.0)
        - (k_reg + 4) * logabsdet_A0
        - np.log(abs(A0[diag_idx, diag_idx]))
    )
    assert abs(log_v - log_closed) < 1e-9

    if scale == 1.0:
        v_fd = _independent_volume_element_fd(A0, Ap, [(0, i_z, j_z)], p=p)
        v_impl = arrw_volume_element(A0, Ap, zeros=[zero_pair], p=p)
        np.testing.assert_allclose(v_impl, v_fd, rtol=1e-9, atol=0.0)


def test_volume_element_n3_impact_and_dynamic_matches_central_fd():
    rng = np.random.default_rng(9)
    n, p = 3, 2
    k_reg = 1 + n * p
    B = rng.standard_normal((k_reg, n)) * 0.25
    Sig = np.array([[1.2, 0.3, -0.1], [0.3, 1.0, 0.2], [-0.1, 0.2, 0.8]])
    P = np.linalg.cholesky(Sig)
    A_list = [B[1 + l * n : 1 + (l + 1) * n, :].T for l in range(p)]

    # 4a. Impact-only zeros in n=3
    zeros_imp = [(0, 0, 0), (0, 1, 1)]
    Q_imp = _draw_q_conditional([P], {0: [(0, 0)], 1: [(0, 1)], 2: []}, [0, 1, 2], rng)
    assert Q_imp is not None
    A0_imp = np.linalg.solve(P.T, Q_imp)
    Ap_imp = B @ A0_imp
    v_impl_imp = arrw_volume_element(A0_imp, Ap_imp, zeros=[(0, 0), (1, 1)], p=p)
    v_fd_imp = _independent_volume_element_fd(A0_imp, Ap_imp, zeros_imp, p=p)
    np.testing.assert_allclose(v_impl_imp, v_fd_imp, rtol=1e-8, atol=0.0)

    # 4b. Dynamic zero at h=1 + impact zero at h=0 in n=3
    zeros_dyn = [(1, 0, 0), (0, 2, 1)]
    Phi = [np.eye(n), A_list[0]]
    Phi_P = [Ph @ P for Ph in Phi]
    Q_dyn = _draw_q_conditional(Phi_P, {0: [(1, 0)], 1: [(0, 2)], 2: []}, [0, 1, 2], rng)
    assert Q_dyn is not None
    A0_dyn = np.linalg.solve(P.T, Q_dyn)
    Ap_dyn = B @ A0_dyn
    v_impl_dyn = arrw_volume_element(A0_dyn, Ap_dyn, zeros=zeros_dyn, p=p)
    v_fd_dyn = _independent_volume_element_fd(A0_dyn, Ap_dyn, zeros_dyn, p=p)
    np.testing.assert_allclose(v_impl_dyn, v_fd_dyn, rtol=1e-7, atol=0.0)


# ---------------------------------------------------------------------------
# 5. Seed reproducibility
# ---------------------------------------------------------------------------


def test_seed_reproducibility():
    A = np.array([[0.5, 0.1], [0.0, 0.4]])
    B0_true = np.array([[1.0, 0.0], [0.6, 0.8]])
    Y = _simulate_var1(T=160, A=A, B0=B0_true, seed=21)

    kwargs = dict(
        p=1,
        signs={(0, 0): 1, (1, 0): 1, (1, 1): 1},
        zeros=[(0, 1)],
        horizon=5,
        n_draws=30,
    )
    r1 = sign_zero_arrw(Y, seed=123, **kwargs)
    r2 = sign_zero_arrw(Y, seed=123, **kwargs)
    r3 = sign_zero_arrw(Y, seed=456, **kwargs)

    np.testing.assert_array_equal(r1.irf_median, r2.irf_median)
    np.testing.assert_array_equal(r1.weights, r2.weights)
    np.testing.assert_array_equal(r1.accepted_B0, r2.accepted_B0)
    assert r1.weight_ess == r2.weight_ess
    assert r1.acceptance_rate == r2.acceptance_rate
    assert not np.allclose(r1.irf_median, r3.irf_median)


# ---------------------------------------------------------------------------
# 6. Agrees with existing sign_zero on the sign of median impact
# ---------------------------------------------------------------------------


def test_agrees_with_sign_zero_on_well_identified_dgp():
    # Lower-triangular 2-variable recursive DGP: point-identified up to sign,
    # and sign_zero only needs a single projection so it succeeds cleanly.
    A = np.array([[0.5, 0.0], [0.15, 0.45]])
    B0_true = np.array([
        [1.2, 0.0],
        [0.8, 0.9],
    ])
    Y = _simulate_var1(T=400, A=A, B0=B0_true, seed=88)
    A_ols, _, Sigma_ols, _, _ = fit_var(Y, p=1)

    zeros = [(0, 1)]
    signs = {(0, 0): 1, (1, 0): 1, (1, 1): 1}

    sz = sign_zero(
        A_ols,
        Sigma_ols,
        zero_constraints=zeros,
        sign_constraints=signs,
        n_draws=200,
        rng=np.random.default_rng(0),
    )
    assert sz.success and sz.B0 is not None

    arrw = sign_zero_arrw(
        Y, p=1, signs=signs, zeros=zeros, horizon=4, n_draws=100, seed=0
    )
    mask = np.array([[True, False], [True, True]])
    assert abs(arrw.irf_median[0, 0, 1]) < 1e-10
    np.testing.assert_array_equal(
        np.sign(arrw.irf_median[0][mask]),
        np.sign(sz.B0[mask]),
    )
    np.testing.assert_array_equal(
        np.sign(arrw.irf_median[0][mask]),
        np.sign(B0_true[mask]),
    )
    np.testing.assert_allclose(arrw.irf_median[0], sz.B0, atol=0.15)


# ---------------------------------------------------------------------------
# Contract, mixin, unweighted mode, partial completion, and fail-closed guards
# ---------------------------------------------------------------------------


def test_result_contract_exports_and_unweighted_mode():
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    A = np.array([[0.4, 0.0], [0.1, 0.5]])
    B0_true = np.array([[1.0, 0.0], [0.5, 0.9]])
    Y = _simulate_var1(T=150, A=A, B0=B0_true, seed=31, as_frame=True)

    res = sign_zero_arrw(
        Y,
        p=1,
        signs={(0, 0): 1, (1, 1): 1},
        zeros=[(0, 1)],
        horizon=4,
        n_draws=25,
        weights="unweighted",
        seed=5,
    )
    assert res.weights_status == "unweighted"
    assert res.volume_elements is None
    np.testing.assert_allclose(res.weights, np.full(25, 1.0 / 25.0))
    assert res.weight_ess == pytest.approx(25.0)
    assert res.ess == res.weight_ess
    assert res.n_accepted == res.accepted_count

    with pytest.raises(dataclasses.FrozenInstanceError):
        res.accepted_count = 99  # type: ignore[misc]

    blob = pickle.dumps(res)
    res2 = pickle.loads(blob)
    np.testing.assert_array_equal(res2.irf_median, res.irf_median)

    assert "ARRW" in res.summary()
    df = res.to_frame(target_idx=0, shock_idx=0)
    assert list(df.columns) == ["h", "point", "lower", "upper"]
    assert isinstance(res.to_markdown(target_idx=0, shock_idx=0), str)
    assert isinstance(res.to_latex(target_idx=0, shock_idx=0), str)
    assert isinstance(res.to_typst(target_idx=0, shock_idx=0), str)

    fig = res.plot(target_idx=0, shock_idx=0)
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_max_attempts_partial_and_infeasible_error():
    A = 0.4 * np.eye(2)
    B0_true = np.eye(2)
    Y = _simulate_var1(T=120, A=A, B0=B0_true, seed=17)

    # Partial completion: request 20 draws with 2 attempts and 50% sign acceptance
    with pytest.warns(RuntimeWarning, match="accepted"):
        res_partial = sign_zero_arrw(
            Y,
            p=1,
            signs={(0, 0): 1},
            zeros=[],
            horizon=2,
            n_draws=20,
            max_attempts=3,
            seed=1,
        )
    assert res_partial.status == "partial"
    assert 0 < res_partial.accepted_count < 20

    # Impossible orthogonal signs: both columns strictly positive for Sigma ~ I
    with pytest.raises(RuntimeError, match="0 draws satisfied"):
        sign_zero_arrw(
            Y,
            p=1,
            signs={(0, 0): 1, (1, 0): 1, (0, 1): 1, (1, 1): 1},
            zeros=[],
            horizon=1,
            n_draws=5,
            max_attempts=30,
            seed=0,
        )


def test_fail_closed_validation():
    Y = _simulate_var1(T=80, A=0.4 * np.eye(2), B0=np.eye(2), seed=0)

    with pytest.raises(ValueError, match="p must be"):
        sign_zero_arrw(Y, p=0)
    with pytest.raises(ValueError, match="p must be"):
        sign_zero_arrw(Y, p=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="horizon"):
        sign_zero_arrw(Y, p=1, horizon=-1)
    with pytest.raises(ValueError, match="n_draws"):
        sign_zero_arrw(Y, p=1, n_draws=0)
    with pytest.raises(ValueError, match="max_attempts"):
        sign_zero_arrw(Y, p=1, max_attempts=0)
    with pytest.raises(ValueError, match="prior"):
        sign_zero_arrw(Y, p=1, prior="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weights"):
        sign_zero_arrw(Y, p=1, weights="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ci must be"):
        sign_zero_arrw(Y, p=1, ci=1.0)
    with pytest.raises(ValueError, match="contradictory"):
        sign_zero_arrw(Y, p=1, signs={(0, 1): 1}, zeros=[(0, 1)])
    with pytest.raises(ValueError, match="overidentifying"):
        sign_zero_arrw(Y, p=1, zeros=[(0, 0), (1, 0)])
    with pytest.raises(ValueError, match="overidentifying"):
        sign_zero_arrw(Y, p=1, zeros=[(0, 0), (0, 1)])
    with pytest.raises(ValueError, match="non-finite"):
        Y_bad = Y.copy()
        Y_bad[5, 0] = np.nan
        sign_zero_arrw(Y_bad, p=1)
    with pytest.raises(ValueError, match="too short"):
        sign_zero_arrw(Y[:5], p=2, prior="flat_niw")

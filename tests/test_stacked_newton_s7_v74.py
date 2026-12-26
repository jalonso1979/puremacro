"""Tests for v7.4.0 Initiative S7: Sparse Block Stacked Newton-Krylov (<150 MB), Semismooth MCP & Adjoints."""
from __future__ import annotations

import tracemalloc
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp

from puremacro.dsge import solve_perfect_foresight
from puremacro.dsge.perfect_foresight import simulate_surprise_shocks
from puremacro.dsge.stacked_adjoint import linearize_stacked
from puremacro.dsge.stacked_newton import (
    BlockTridiagonalPreconditioner,
    StackedNewtonError,
    StackedProblem,
    simulate_stacked_surprise_shocks,
    solve_stacked_newton_krylov,
)


def _build_sparse_multisector_problem(
    n_vars: int,
    n_periods: int,
    *,
    block_format: str = "auto",
    use_analytic_sparse: bool = True,
) -> tuple[StackedProblem, sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    """Construct a nonlinear sparse coupled multi-sector Euler/accumulation system of size ``n_vars``."""
    rng = np.random.default_rng(20260704)
    # Sparse ring-coupled lead/current/lag blocks (~4 nonzeros per row -> 99.6% sparse at n=1000)
    idx = np.arange(n_vars)
    nxt = (idx + 1) % n_vars
    prv = (idx - 1) % n_vars

    a_diag = -0.22 * np.ones(n_vars)
    a_off = -0.03 * np.ones(n_vars)
    A_csr = sp.csr_matrix(
        (np.concatenate([a_diag, a_off]), (np.concatenate([idx, idx]), np.concatenate([idx, nxt]))),
        shape=(n_vars, n_vars),
    )

    c_diag = -0.35 * np.ones(n_vars)
    c_off = -0.02 * np.ones(n_vars)
    C_csr = sp.csr_matrix(
        (np.concatenate([c_diag, c_off]), (np.concatenate([idx, idx]), np.concatenate([idx, prv]))),
        shape=(n_vars, n_vars),
    )

    b_base = 1.15 * np.ones(n_vars)
    b_l = -0.04 * np.ones(n_vars)
    b_r = -0.04 * np.ones(n_vars)
    B0_csr = sp.csr_matrix(
        (
            np.concatenate([b_base, b_l, b_r]),
            (np.concatenate([idx, idx, idx]), np.concatenate([idx, prv, nxt])),
        ),
        shape=(n_vars, n_vars),
    )

    cubic_coeff = 0.08
    y_ss = np.zeros(n_vars, dtype=float)
    y_init = 0.12 * np.sin(np.linspace(0.0, 4.0 * np.pi, n_vars))
    exo = np.zeros((n_periods, 2), dtype=float)
    exo[: min(12, n_periods), 0] = 0.08 * (0.85 ** np.arange(min(12, n_periods)))
    exo[: min(8, n_periods), 1] = -0.04 * (0.80 ** np.arange(min(8, n_periods)))
    loading_0 = rng.uniform(0.5, 1.0, size=n_vars)
    loading_1 = rng.uniform(-0.5, 0.5, size=n_vars)

    def eq_fn(y_next: np.ndarray, y_curr: np.ndarray, y_prev: np.ndarray, eps: np.ndarray) -> np.ndarray:
        lin = A_csr @ y_next + B0_csr @ y_curr + C_csr @ y_prev
        nonlin = cubic_coeff * (y_curr ** 3)
        shock = loading_0 * eps[0] + loading_1 * eps[1]
        return np.asarray(lin + nonlin - shock)

    def jvp_fn(
        y_next: np.ndarray,
        y_curr: np.ndarray,
        y_prev: np.ndarray,
        eps: np.ndarray,
        v_next: np.ndarray,
        v_curr: np.ndarray,
        v_prev: np.ndarray,
    ) -> np.ndarray:
        del y_next, y_prev, eps
        diag_nl = (3.0 * cubic_coeff) * (y_curr ** 2) * v_curr
        return np.asarray(A_csr @ v_next + B0_csr @ v_curr + diag_nl + C_csr @ v_prev)

    def sparse_blocks_fn(
        y_next: np.ndarray, y_curr: np.ndarray, y_prev: np.ndarray, eps: np.ndarray
    ) -> tuple[sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
        del y_next, y_prev, eps
        B_t = B0_csr + sp.diags((3.0 * cubic_coeff) * (y_curr ** 2), 0, shape=(n_vars, n_vars), format="csr")
        return A_csr, B_t, C_csr

    if use_analytic_sparse:
        prob = StackedProblem(
            eq_fn,
            y_init=y_init,
            y_end=y_ss,
            exogenous_path=exo,
            n_periods=n_periods,
            jvp_fn=jvp_fn,
            sparse_blocks_fn=sparse_blocks_fn,
            block_format=block_format,
        )
    else:
        prob = StackedProblem(
            eq_fn,
            y_init=y_init,
            y_end=y_ss,
            exogenous_path=exo,
            n_periods=n_periods,
            block_format=block_format,
            sparsity_pattern=(A_csr != 0, B0_csr != 0, C_csr != 0),
        )
    return prob, A_csr, B0_csr, C_csr


def test_sparse_stacked_newton_1000vars_200periods_under_150mb() -> None:
    """S7 Flagship Gate: n_vars=1000, T=200 solves with < 150 MB peak tracemalloc allocation."""
    prob, _, _, _ = _build_sparse_multisector_problem(1000, 200, block_format="auto")
    assert prob.effective_block_format == "sparse"

    tracemalloc.start()
    try:
        res = solve_stacked_newton_krylov(
            prob,
            preconditioner="steady_ilu",
            tol=1e-9,
            step_tol=1e-9,
            ilu_drop_tol=1e-4,
            ilu_fill_factor=8.0,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert res.converged
    assert res.residual_norm < 1e-8
    assert res.metadata["block_format"] == "sparse"
    assert peak_bytes < 150 * 1024 * 1024, f"Peak traced memory {peak_bytes / (1024**2):.2f} MiB >= 150 MB"


def test_sparse_block_format_auto_threshold_colored_fd_and_preconditioners() -> None:
    """Verify auto block_format selection, graph-colored sparse FD accuracy, and ILU/SPLU parity."""
    # Small dense system (n_vars=6 < 64, dense blocks -> block_format="auto" stays "dense" with Thomas)
    A_d = -0.15 * np.eye(6)
    B_d = np.full((6, 6), 0.12) + 1.10 * np.eye(6)
    C_d = -0.25 * np.eye(6)
    p_dense = StackedProblem(
        lambda yn, yc, yp, e: A_d @ yn + B_d @ yc + C_d @ yp - e[0],
        y_init=0.05 * np.ones(6),
        y_end=np.zeros(6),
        exogenous_path=np.zeros((15, 1)),
        n_periods=15,
        block_format="auto",
    )
    assert p_dense.effective_block_format == "dense"
    r_dense = solve_stacked_newton_krylov(p_dense, tol=1e-10)
    assert r_dense.converged
    assert "thomas" in r_dense.preconditioner

    # Medium sparse system (n_vars=24 < 64, but >75% sparse -> auto selects "sparse" via sparsity_pattern)
    p_colored, A_ref, B0_ref, C_ref = _build_sparse_multisector_problem(
        24, 25, block_format="auto", use_analytic_sparse=False
    )
    assert p_colored.effective_block_format == "sparse"
    A_fd, B_fd, C_fd = p_colored.steady_sparse_blocks()
    assert float(np.max(np.abs((A_fd - A_ref).toarray()))) < 1e-8
    assert float(np.max(np.abs((B_fd - B0_ref).toarray()))) < 1e-8
    assert float(np.max(np.abs((C_fd - C_ref).toarray()))) < 1e-8

    r_ilu = solve_stacked_newton_krylov(p_colored, preconditioner="steady_ilu", tol=1e-10)
    r_cur_ilu = solve_stacked_newton_krylov(p_colored, preconditioner="current_ilu", tol=1e-10)
    r_splu = solve_stacked_newton_krylov(p_colored, preconditioner="steady_splu", tol=1e-10)
    assert r_ilu.converged and r_cur_ilu.converged and r_splu.converged
    np.testing.assert_allclose(r_ilu.to_numpy(), r_splu.to_numpy(), atol=1e-9)
    np.testing.assert_allclose(r_cur_ilu.to_numpy(), r_splu.to_numpy(), atol=1e-9)

    prec = BlockTridiagonalPreconditioner(A_fd, B_fd, C_fd, n_periods=25, method="spilu")
    assert prec.method == "spilu"
    rhs = np.ones(25 * 24)
    sol_vec = prec.apply(rhs)
    assert np.all(np.isfinite(sol_vec))


def test_semismooth_mcp_zlb_parity_and_kkt_audit() -> None:
    """Verify <1e-12 parity between stacked Newton-Krylov MCP and solve_perfect_foresight(..., mcp=True)."""
    T = 40
    ss = np.array([0.0, 0.0, 0.01], dtype=float)
    exo_vec = np.zeros((T, 1), dtype=float)
    exo_vec[0, 0] = -0.035
    exo_vec[1, 0] = -0.035

    def nk_eq(yn: np.ndarray, yc: np.ndarray, yp: np.ndarray, eps: np.ndarray) -> np.ndarray:
        del yp
        y_t, pi_t, i_t = yc
        y_n, pi_n, _ = yn
        e0 = float(np.ravel(eps)[0])
        i_bar = 0.01
        r0 = y_t - (y_n - (i_t - pi_n - i_bar) + e0)
        r1 = pi_t - (0.99 * pi_n + 0.12 * y_t)
        # Positive sign convention: i - (i_bar + 1.5*pi + 0.25*y) >= 0 complementary to i >= 0
        r2 = i_t - (i_bar + 1.5 * pi_t + 0.25 * y_t)
        return np.array([r0, r1, r2])

    pf_direct = solve_perfect_foresight(
        equations_fn=nk_eq,
        y_init=ss,
        y_ss=ss,
        exogenous_path=exo_vec,
        n_periods=T,
        variable_names=("y", "pi", "i"),
        mcp=True,
        mcp_bounds={"i": (0.0, None)},
        mcp_equations={"i": (2, 1.0)},
        linear_solver="direct",
        tol=1e-12,
    )
    pf_krylov = solve_perfect_foresight(
        equations_fn=nk_eq,
        y_init=ss,
        y_ss=ss,
        exogenous_path=exo_vec,
        n_periods=T,
        variable_names=("y", "pi", "i"),
        mcp=True,
        mcp_bounds={"i": (0.0, None)},
        mcp_equations={"i": (2, 1.0)},
        linear_solver="krylov",
        tol=1e-12,
    )
    assert pf_direct.converged and pf_krylov.converged
    np.testing.assert_allclose(pf_krylov.path.to_numpy(), pf_direct.path.to_numpy(), atol=1e-12)

    prob_mcp = StackedProblem(
        nk_eq,
        y_init=ss,
        y_end=ss,
        exogenous_path=exo_vec,
        n_periods=T,
        variable_names=("y", "pi", "i"),
        mcp=True,
        mcp_bounds={"i": (0.0, None)},
        mcp_equations={"i": (2, 1.0)},
    )
    sn_res = solve_stacked_newton_krylov(prob_mcp, tol=1e-12, step_tol=1e-12)
    assert sn_res.converged
    assert len(sn_res.metadata["binding_periods"]["i"]) >= 2
    assert sn_res.metadata["physical_kkt_residual"] < 1e-12
    assert sn_res.metadata["natural_complementarity_residual"] < 1e-12
    np.testing.assert_allclose(sn_res.path.to_numpy(), pf_direct.path.to_numpy(), atol=1e-12)

    mcp_view = sn_res.to_mcp_result()
    assert mcp_view.converged
    assert len(mcp_view.binding_periods["i"]) >= 2

    # KKT audit must reject a smoothed Fischer-Burmeister pseudo-root whose smoothed residual is 0
    # while true physical KKT complementarity min(a, b) is O(mcp_smoothing) >> tol!
    prob_over_smoothed = StackedProblem(
        nk_eq,
        y_init=ss,
        y_end=ss,
        exogenous_path=exo_vec,
        n_periods=T,
        variable_names=("y", "pi", "i"),
        mcp=True,
        mcp_bounds={"i": (0.0, None)},
        mcp_equations={"i": (2, 1.0)},
        mcp_smoothing=1e-4,
    )
    with pytest.raises(StackedNewtonError) as exc_info:
        solve_stacked_newton_krylov(prob_over_smoothed, tol=1e-8, step_tol=None, max_iter=25)
    assert exc_info.value.result is not None
    assert exc_info.value.result.residual_norm < 1e-8
    assert exc_info.value.result.metadata["physical_kkt_residual"] > 1e-6
    assert exc_info.value.result.metadata["converged_by"] == "kkt_audit_failure"


def test_stacked_surprise_shocks_parity() -> None:
    """Verify simulate_stacked_surprise_shocks matches solve_perfect_foresight(..., surprise=True) to <1e-12."""
    T_sim = 6
    H = 30
    shocks_seq = np.array([-0.03, -0.02, 0.0, 0.01, 0.0, 0.0], dtype=float).reshape(-1, 1)
    ss = np.array([0.0, 0.0, 0.01], dtype=float)

    def eq_fn(yn: np.ndarray, yc: np.ndarray, yp: np.ndarray, eps: np.ndarray) -> np.ndarray:
        del yp
        y_t, pi_t, i_t = yc
        y_n, pi_n, _ = yn
        e0 = float(np.ravel(eps)[0])
        return np.array(
            [
                y_t - (y_n - (i_t - pi_n - 0.01) + e0),
                pi_t - (0.99 * pi_n + 0.15 * y_t),
                i_t - (0.01 + 1.5 * pi_t),
            ]
        )

    pf_surp_direct = simulate_surprise_shocks(
        model_or_equations=eq_fn,
        surprise_shocks=shocks_seq,
        horizon=H,
        y_init=ss,
        y_ss=ss,
        variable_names=("y", "pi", "i"),
        mcp=True,
        mcp_bounds={"i": (0.0, None)},
        mcp_equations={"i": (2, 1.0)},
        linear_solver="direct",
        tol=1e-12,
    )
    pf_surp_krylov = simulate_surprise_shocks(
        model_or_equations=eq_fn,
        surprise_shocks=shocks_seq,
        horizon=H,
        y_init=ss,
        y_ss=ss,
        variable_names=("y", "pi", "i"),
        mcp=True,
        mcp_bounds={"i": (0.0, None)},
        mcp_equations={"i": (2, 1.0)},
        linear_solver="krylov",
        tol=1e-12,
    )
    np.testing.assert_allclose(pf_surp_krylov.path.to_numpy(), pf_surp_direct.path.to_numpy(), atol=1e-12)

    base_prob = StackedProblem(
        eq_fn,
        y_init=ss,
        y_end=ss,
        exogenous_path=shocks_seq,
        n_periods=T_sim,
        variable_names=("y", "pi", "i"),
        mcp=True,
        mcp_bounds={"i": (0.0, None)},
        mcp_equations={"i": (2, 1.0)},
    )
    surp_res = simulate_stacked_surprise_shocks(base_prob, horizon=H, tol=1e-12, step_tol=1e-12)
    assert surp_res.converged
    np.testing.assert_allclose(surp_res.path.to_numpy(), pf_surp_direct.path.to_numpy(), atol=1e-12)


def test_stacked_adjoint_terminal_policy_and_active_set_mcp_gradients() -> None:
    """Verify linearize_stacked JVP, VJP and implicit gradients across terminal_policy and active-set MCP."""
    T = 18

    def solve_for_param(theta: float, *, with_mcp: bool) -> tuple[StackedProblem, Any]:
        ss = np.array([0.0, 0.0, 0.01], dtype=float)
        exo = np.zeros((T, 1), dtype=float)
        exo[0, 0] = -0.032
        exo[1, 0] = -0.018

        def eq(yn: np.ndarray, yc: np.ndarray, yp: np.ndarray, eps: np.ndarray) -> np.ndarray:
            del yp
            y_t, pi_t, i_t = yc
            y_n, pi_n, _ = yn
            return np.array(
                [
                    y_t - (0.92 * y_n - (i_t - pi_n - 0.01) + eps[0]),
                    pi_t - (0.98 * pi_n + theta * y_t),
                    i_t - (0.01 + 1.5 * pi_t + 0.2 * y_t),
                ]
            )

        def term_pol(y_T: np.ndarray) -> np.ndarray:
            # Stationary continuation approximation y_{T+1} = 0.4 * theta * y_T around ss
            return np.array([0.4 * theta * y_T[0], 0.3 * y_T[1], 0.01], dtype=y_T.dtype)

        prob = StackedProblem(
            eq,
            y_init=ss,
            y_end=ss,
            exogenous_path=exo,
            n_periods=T,
            jvp_method="complex",
            variable_names=("y", "pi", "i"),
            terminal_policy=term_pol,
            mcp=with_mcp,
            mcp_bounds={"i": (0.0, None)} if with_mcp else None,
            mcp_equations={"i": (2, 1.0)} if with_mcp else None,
        )
        sol = solve_stacked_newton_krylov(prob, tol=1e-12, step_tol=1e-12)
        return prob, sol

    theta0 = 0.14
    for use_mcp in (False, True):
        prob0, sol0 = solve_for_param(theta0, with_mcp=use_mcp)
        assert sol0.converged
        if use_mcp:
            assert len(sol0.metadata["binding_periods"]["i"]) >= 1

        lin = linearize_stacked(prob0, sol0, residual_tol=1e-10)
        assert lin.has_terminal_policy
        assert lin.has_mcp is use_mcp

        # Verify JVP/VJP adjoint duality <J v, w> == <v, J^T w>
        rng = np.random.default_rng(42)
        v_dir = rng.normal(size=lin.n)
        w_cot = rng.normal(size=lin.n)
        assert float(np.dot(lin.jvp(v_dir), w_cot)) == pytest.approx(float(np.dot(v_dir, lin.vjp(w_cot))), rel=1e-12)

        # Objective U(Y) = 0.5 * ||Y||_2^2 -> U_Y = Y.ravel()
        Y0 = sol0.to_numpy()
        u_grad = Y0.ravel()
        # Raw equation partial dF_raw / dtheta: in period t, eq 1 is pi_t - (0.98 * pi_{t+1} + theta * y_t)
        # so dF_raw[t, 1] / dtheta = -y_t.
        F_p_raw = np.zeros((T * 3, 1), dtype=float)
        for t in range(T):
            F_p_raw[3 * t + 1, 0] = -Y0[t, 0]
        # Terminal policy direct parameter derivative d y_{T+1} / dtheta = [0.4 * y_T[0], 0, 0]
        term_p = np.array([[0.4 * Y0[-1, 0]], [0.0], [0.0]], dtype=float)

        grad_adj = lin.gradient(
            u_grad,
            F_p_raw,
            raw_equations=use_mcp,
            terminal_parameter_jacobian=term_p,
        )

        h = 1e-6
        _, sol_p = solve_for_param(theta0 + h, with_mcp=use_mcp)
        _, sol_m = solve_for_param(theta0 - h, with_mcp=use_mcp)
        u_p = 0.5 * float(np.sum(sol_p.to_numpy() ** 2))
        u_m = 0.5 * float(np.sum(sol_m.to_numpy() ** 2))
        grad_fd = (u_p - u_m) / (2.0 * h)
        assert float(grad_adj[0]) == pytest.approx(grad_fd, rel=1e-6, abs=1e-8)

    # Degenerate bi-active MCP kink (x - lb == 0 AND f == 0 simultaneously) must be rejected
    prob_kink = StackedProblem(
        lambda yn, yc, yp, eps: np.array([yc[0]]),
        y_init=np.array([0.0]),
        y_end=np.array([0.0]),
        exogenous_path=np.zeros(4),
        n_periods=4,
        variable_names=("x",),
        mcp=True,
        mcp_bounds={"x": (0.0, None)},
        mcp_equations={"x": (0, 1.0)},
    )
    sol_kink = solve_stacked_newton_krylov(prob_kink, np.zeros((4, 1)), tol=1e-12, step_tol=None)
    with pytest.raises(ValueError, match="bi-active kink"):
        linearize_stacked(prob_kink, sol_kink)

"""Continuous-Time Achdou et al. (2022) MIT Transitions & Sparse Sequence-Space Jacobians.

Implements:
1. ``solve_hjb_transition``:
   Coupled backward implicit upwind HJB PDE
   ``[(rho + 1/dt) I - A(c^n)] v^n = u(c^n) + (1/dt) v^{n+1}``
   and forward implicit adjoint Kolmogorov Forward Equation (KFE) PDE
   ``[I - dt A(c^n)^T] pi^{n+1} = pi^n``
   with ``< 1e-14`` probability mass conservation at every date ``t`` and
   sequence-space Newton-Krylov market clearing (preconditioned by the sparse
   continuous-time Sequence-Space Jacobian ``H_U^{-1}``) for partial-equilibrium
   MIT paths, Huggett bond-market transitions, Aiyagari capital-market
   transitions, and custom general-equilibrium closures.
2. ``hjb_sequence_jacobian``:
   Sparse resolvent continuous-time Fake-News Sequence-Space Jacobians using
   only ``scipy.sparse.linalg.splu`` factorizations of
   ``(rho + 1/dt) I - A_ss`` and ``I - dt A_ss``, directly pluggable into
   :class:`puremacro.dsge.ssj_dag.HetBlock` (and ``HetBlock.from_hjb``) with
   optional sub-period time integration (``substeps >= 1``).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
from scipy.optimize import newton_krylov, root
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from puremacro.core.results import _TabularResultMixin
from puremacro.solvers.diagnostics import (
    SolverDiagnosticRecord,
    make_solver_diagnostic_record,
)
from puremacro.vfi.hjb_achdou import (
    AiyagariContinuousHJBResult,
    HJBSolution,
    _default_generator,
    _quadrature_weights,
    _stationary_markov_distribution,
    _validate_generator,
    solve_hjb_achdou,
)


def _crra_primitives(gamma_r: float) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    g = float(gamma_r)

    def u_fn(c: np.ndarray) -> np.ndarray:
        if abs(g - 1.0) < 1e-7:
            return np.log(c)
        return (c ** (1.0 - g)) / (1.0 - g)

    def up_fn(c: np.ndarray) -> np.ndarray:
        return c ** (-g)

    def up_inv_fn(x: np.ndarray) -> np.ndarray:
        return x ** (-1.0 / g)

    def upp_inv_fn(c: np.ndarray) -> np.ndarray:
        # 1 / u''(c) = -c^(gamma + 1) / gamma
        return -(c ** (g + 1.0)) / g

    return u_fn, up_fn, up_inv_fn, upp_inv_fn


def _assemble_upwind_1d(
    V: np.ndarray,
    s0: np.ndarray,
    a_grid: np.ndarray,
    A_z: np.ndarray,
    u_prime: Callable[[np.ndarray], np.ndarray],
    u_prime_inv: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 1D upwind policy evaluation and sparse CSC M-matrix generator ``A``."""
    Na, Ne = V.shape
    da = np.diff(a_grid)
    da_fwd = np.append(da, da[-1])
    da_bwd = np.insert(da, 0, da[0])

    V_fwd = np.empty_like(V)
    V_bwd = np.empty_like(V)
    V_fwd[:-1, :] = (V[1:, :] - V[:-1, :]) / da[:, None]
    V_fwd[-1, :] = u_prime(np.maximum(s0[-1, :], 1e-8))
    V_bwd[1:, :] = (V[1:, :] - V[:-1, :]) / da[:, None]
    V_bwd[0, :] = u_prime(np.maximum(s0[0, :], 1e-8))

    c_fwd = np.maximum(u_prime_inv(np.maximum(V_fwd, 1e-12)), 1e-10)
    s_fwd = s0 - c_fwd
    c_bwd = np.maximum(u_prime_inv(np.maximum(V_bwd, 1e-12)), 1e-10)
    s_bwd = s0 - c_bwd
    c_zero = np.maximum(s0, 1e-10)

    use_fwd = s_fwd > 0.0
    use_fwd[-1, :] = False  # state constraint at a_max
    use_bwd = (s_bwd < 0.0) & (~use_fwd)
    use_bwd[0, :] = False   # borrowing constraint at a_min
    use_zero = (~use_fwd) & (~use_bwd)

    c_pol = c_fwd * use_fwd + c_bwd * use_bwd + c_zero * use_zero
    s_drift = s_fwd * use_fwd + s_bwd * use_bwd

    X = np.maximum(-s_drift, 0.0) / da_bwd[:, None]
    X[0, :] = 0.0
    Z = np.maximum(s_drift, 0.0) / da_fwd[:, None]
    Z[-1, :] = 0.0
    Y = -X - Z

    N = Na * Ne
    idx_grid = np.arange(N).reshape((Na, Ne), order="F")

    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    vals_l: list[np.ndarray] = []

    # Backward neighbor (i - 1, k)
    mask_x = X[1:, :] > 0.0
    if np.any(mask_x):
        rows_l.append(idx_grid[1:, :][mask_x])
        cols_l.append(idx_grid[:-1, :][mask_x])
        vals_l.append(X[1:, :][mask_x])

    # Forward neighbor (i + 1, k)
    mask_z = Z[:-1, :] > 0.0
    if np.any(mask_z):
        rows_l.append(idx_grid[:-1, :][mask_z])
        cols_l.append(idx_grid[1:, :][mask_z])
        vals_l.append(Z[:-1, :][mask_z])

    # Diagonal & Poisson jumps
    for k in range(Ne):
        col_k = idx_grid[:, k]
        for l in range(Ne):
            if l == k:
                diag_k = Y[:, k] + float(A_z[k, k])
                rows_l.append(col_k)
                cols_l.append(col_k)
                vals_l.append(diag_k)
            elif A_z[k, l] != 0.0:
                rows_l.append(col_k)
                cols_l.append(idx_grid[:, l])
                vals_l.append(np.full(Na, float(A_z[k, l]), dtype=float))

    A_mat = sp.csc_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(N, N),
    )
    return c_pol, s_drift, A_mat, use_fwd, use_bwd, use_zero


def _implicit_backward_hjb_step(
    V_next: np.ndarray,
    s0: np.ndarray,
    a_grid: np.ndarray,
    A_z: np.ndarray,
    rho_val: float,
    dt: float,
    utility: Callable[[np.ndarray], np.ndarray],
    u_prime: Callable[[np.ndarray], np.ndarray],
    u_prime_inv: Callable[[np.ndarray], np.ndarray],
    *,
    inner_max_iter: int = 12,
    inner_tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, sp.csc_matrix]:
    """Solve one implicit backward-in-time HJB step:
    ``[(rho + 1/dt) I - A(c^n)] v^n = u(c^n) + (1/dt) v^{n+1}``.
    """
    Na, Ne = V_next.shape
    N = Na * Ne
    inv_dt = 1.0 / float(dt)
    eye_N = sp.eye(N, format="csc")
    v_rhs_next = inv_dt * V_next.ravel(order="F")

    V_curr = V_next.copy()
    c_pol = np.zeros_like(V_curr)
    s_drift = np.zeros_like(V_curr)
    A_mat = eye_N

    for _ in range(max(1, int(inner_max_iter))):
        c_pol, s_drift, A_mat, _, _, _ = _assemble_upwind_1d(
            V_curr, s0, a_grid, A_z, u_prime, u_prime_inv
        )
        B = (float(rho_val) + inv_dt) * eye_N - A_mat
        rhs = utility(c_pol).ravel(order="F") + v_rhs_next
        v_new = spla.spsolve(B, rhs).reshape((Na, Ne), order="F")
        if float(np.max(np.abs(v_new - V_curr))) <= inner_tol:
            V_curr = v_new
            break
        V_curr = v_new

    # Re-evaluate upwind generator cleanly at converged V_curr
    c_pol, s_drift, A_mat, _, _, _ = _assemble_upwind_1d(
        V_curr, s0, a_grid, A_z, u_prime, u_prime_inv
    )
    return V_curr, c_pol, s_drift, A_mat


def _implicit_forward_kfe_step(
    pi_curr: np.ndarray,
    A_mat: sp.csc_matrix,
    dt: float,
) -> np.ndarray:
    """Solve one unconditionally non-negative, exact mass-conserving implicit KFE step:
    ``[I - dt A^T] pi^{n+1} = pi^n``.
    """
    N = len(pi_curr)
    M_kfe = sp.eye(N, format="csc") - float(dt) * A_mat.T.tocsc()
    pi_next = np.asarray(spla.spsolve(M_kfe, pi_curr), dtype=float)
    # Guard sub-machine-epsilon rounding noise only
    if np.any(pi_next < 0.0) and float(np.min(pi_next)) >= -1e-14:
        pi_next = np.maximum(pi_next, 0.0)
    return pi_next


@dataclass(frozen=True)
class HJBSequenceJacobianResult(Mapping, _TabularResultMixin):
    """Continuous-time sparse-resolvent Fake-News Sequence-Space Jacobians.

    Implements ``Mapping[str, dict[str, np.ndarray]]`` so instances pass directly
    into ``HetBlock(..., jacobian_fn=res)`` or subscripting ``res["C"]["r"]``.
    """

    jacobians: dict[str, dict[str, np.ndarray]]
    fake_news: dict[str, dict[str, np.ndarray]]
    expectation_vectors: dict[str, np.ndarray]
    steady_state: dict[str, float]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    horizon: int
    dt: float
    substeps: int = 1
    solver_diagnostics: SolverDiagnosticRecord | None = None

    def __getitem__(self, key: str) -> dict[str, np.ndarray]:
        return self.jacobians[key]

    def __iter__(self):
        return iter(self.jacobians)

    def __len__(self) -> int:
        return len(self.jacobians)

    def _as_summary_frame(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for out_nm in self.outputs:
            for in_nm in self.inputs:
                J_mat = self.jacobians[out_nm][in_nm]
                rows.append(
                    {
                        "output": out_nm,
                        "input": in_nm,
                        "impact_J_00": float(J_mat[0, 0]),
                        "max_abs": float(np.max(np.abs(J_mat))),
                        "frobenius_norm": float(np.linalg.norm(J_mat)),
                    }
                )
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class HJBTransitionResult(_TabularResultMixin):
    """Result container for continuous-time HJB/KFE MIT shock transitions."""

    paths: pd.DataFrame
    time_grid: np.ndarray
    V_path: np.ndarray
    c_path: np.ndarray
    g_path: np.ndarray
    mass_residuals: np.ndarray
    max_mass_residual: float
    market_residuals: np.ndarray
    max_market_residual: float
    initial_solution: HJBSolution
    terminal_solution: HJBSolution
    converged: bool
    iterations: int
    mode: str
    dt: float
    elapsed: float
    solver_diagnostics: SolverDiagnosticRecord | None = None

    def _as_summary_frame(self) -> pd.DataFrame:
        return self.paths.copy()

    def plot(
        self,
        *,
        variables: Sequence[str] | None = None,
        figsize: tuple[float, float] = (11.0, 4.0),
        show: bool = False,
    ) -> Any:
        import matplotlib.pyplot as plt

        cols = list(variables) if variables is not None else [c for c in ("r", "w", "K", "C", "A") if c in self.paths.columns][:4]
        if not cols:
            cols = list(self.paths.columns[:3])
        fig, axes = plt.subplots(1, len(cols), figsize=figsize, constrained_layout=True)
        if len(cols) == 1:
            axes = [axes]
        for ax, col in zip(axes, cols):
            ax.plot(self.time_grid, self.paths[col], lw=2.0)
            ax.set_title(col)
            ax.set_xlabel("Time t")
            ax.grid(True, alpha=0.3)
        if show:
            plt.show()
        return fig


def hjb_sequence_jacobian(
    steady_state: HJBSolution | AiyagariContinuousHJBResult | None = None,
    *,
    T: int = 100,
    dt: float = 1.0,
    substeps: int = 1,
    inputs: Sequence[str] = ("r", "w"),
    outputs: Sequence[str] = ("C", "A"),
    tax_ss: float = 0.0,
    transfer_ss: float = 0.0,
    output_fns: Mapping[str, Callable[[np.ndarray, np.ndarray, np.ndarray, dict[str, float]], np.ndarray]] | None = None,
    **hjb_kwargs: Any,
) -> HJBSequenceJacobianResult:
    """Compute continuous-time Fake-News Sequence-Space Jacobians via sparse resolvents.

    Uses ``scipy.sparse.linalg.splu`` on the stationary sparse M-matrix resolvents
    ``[(rho + 1/dt_sub) I - A_ss]`` and ``[I - dt_sub A_ss]`` — zero dense ``N x N``
    matrix inversions and zero grid-lottery kinks.

    Supported inputs
    ----------------
    - ``'r'``: real return on assets (``d(inc)/dr = a``)
    - ``'w'``: real wage per efficiency unit (``d(inc)/dw = (1 - tax_ss) * e``)
    - ``'y'``: aggregate income scaled to steady-state consumption/output
    - ``'tau'`` / ``'tax'``: proportional labor tax rate (``d(inc)/dtau = -w_ss * e``)
    - ``'transfer'``: lump-sum transfer (``d(inc)/dtransfer = 1``)

    Supported outputs
    -----------------
    - ``'C'``: aggregate consumption ``int c_t(a, e) g_t(a, e) da``
    - ``'A'`` / ``'B'`` / ``'K'``: beginning-of-period aggregate wealth ``int a g_t(a, e) da``
    - ``'A_end'``: end-of-step aggregate wealth ``int a g_{t+1}(a, e) da``
    - ``'S'``: aggregate net savings drift ``int s_t(a, e) g_t(a, e) da``
    - Any custom name supplied in ``output_fns``: ``fn(a_grid, e_grid, c_pol, params_dict) -> (Na, Ne)``
    """
    T_int = int(T)
    sub_int = int(substeps)
    if T_int < 1 or sub_int < 1:
        raise ValueError("T and substeps must be integers >= 1")
    dt_val = float(dt)
    if not (math.isfinite(dt_val) and dt_val > 0.0):
        raise ValueError(f"dt must be finite and positive; got {dt}")

    if isinstance(steady_state, AiyagariContinuousHJBResult):
        hjb_ss = steady_state.hjb_solution
    elif isinstance(steady_state, HJBSolution):
        hjb_ss = steady_state
    elif steady_state is None:
        kw = dict(hjb_kwargs)
        kw["compute_kfe"] = True
        hjb_ss = solve_hjb_achdou(**kw)
    else:
        raise TypeError(f"steady_state must be HJBSolution, AiyagariContinuousHJBResult, or None; got {type(steady_state).__name__}")

    if not hjb_ss.converged or hjb_ss.g_dist is None:
        raise RuntimeError("hjb_sequence_jacobian requires a converged HJBSolution with g_dist (compute_kfe=True)")

    a_grid = np.asarray(hjb_ss.a_grid, dtype=float)
    e_grid = np.asarray(hjb_ss.e_grid, dtype=float)
    Na, Ne = len(a_grid), len(e_grid)
    N = Na * Ne
    w_a = _quadrature_weights(a_grid)
    pi_ss = (np.asarray(hjb_ss.g_dist, dtype=float) * w_a[:, None]).ravel(order="F")
    pi_ss = pi_ss / float(pi_ss.sum())

    r_ss = float(hjb_ss.r_rate)
    w_ss = float(hjb_ss.w_rate)
    rho_val = float(hjb_ss.rho_val)
    gamma_r = float(hjb_ss.gamma_r)

    # Extract A_z from hjb_kwargs or reconstruct from A_generator off-diagonal blocks
    if "A_z" in hjb_kwargs and hjb_kwargs["A_z"] is not None:
        A_z = _validate_generator(hjb_kwargs["A_z"], Ne)
    elif hjb_ss.A_generator is not None:
        A_gen = hjb_ss.A_generator.tocsr()
        A_z = np.zeros((Ne, Ne), dtype=float)
        for k in range(Ne):
            for l in range(Ne):
                if k != l:
                    A_z[k, l] = float(A_gen[k * Na, l * Na])
            A_z[k, k] = -float(np.sum(A_z[k, :]))
    else:
        A_z = _default_generator(Ne)

    u_fn, up_fn, up_inv_fn, upp_inv_fn = _crra_primitives(gamma_r)
    s0_ss = r_ss * a_grid[:, None] + (1.0 - float(tax_ss)) * w_ss * e_grid[None, :] + float(transfer_ss)

    c_ss, s_ss, A_csc, use_fwd, use_bwd, use_zero = _assemble_upwind_1d(
        np.asarray(hjb_ss.V, dtype=float), s0_ss, a_grid, A_z, up_fn, up_inv_fn
    )
    da = np.diff(a_grid)
    da_fwd = np.append(da, da[-1])
    da_bwd = np.insert(da, 0, da[0])

    dt_sub = dt_val / float(sub_int)
    inv_dt_sub = 1.0 / dt_sub
    T_fine = T_int * sub_int

    eye_N = sp.eye(N, format="csc")
    # Sparse LU factorizations of the two continuous-time M-matrix resolvents!
    # 1. HJB backward resolvent: [(rho + 1/dt_sub) I - A_ss]
    lu_hjb = spla.splu(((rho_val + inv_dt_sub) * eye_N - A_csc).tocsc())
    # 2. KFE adjoint expectation resolvent: [I - dt_sub A_ss] = ([I - dt_sub A_ss^T])^T
    lu_kfe_T = spla.splu((eye_N - dt_sub * A_csc).tocsc())
    # 3. KFE forward resolvent: [I - dt_sub A_ss^T]
    lu_kfe = spla.splu((eye_N - dt_sub * A_csc.T).tocsc())

    in_tuple = tuple(str(x) for x in inputs)
    out_tuple = tuple(str(y) for y in outputs)
    custom_outs = dict(output_fns or {})

    # Input partial derivatives d(inc)/dx on (Na, Ne)
    C_ss_agg = float(np.sum(c_ss.ravel(order="F") * pi_ss))
    A_ss_agg = float(np.sum(np.tile(a_grid, Ne) * pi_ss))
    S_ss_agg = float(np.sum(s_ss.ravel(order="F") * pi_ss))

    dinc_map: dict[str, np.ndarray] = {}
    for x_nm in in_tuple:
        key = x_nm.lower()
        if key in ("r", "rate", "r_rate"):
            dinc_map[x_nm] = np.broadcast_to(a_grid[:, None], (Na, Ne)).copy()
        elif key in ("w", "wage", "w_rate"):
            dinc_map[x_nm] = np.broadcast_to(((1.0 - float(tax_ss)) * e_grid)[None, :], (Na, Ne)).copy()
        elif key in ("y", "income"):
            scale_y = w_ss / max(C_ss_agg, 1e-12)
            dinc_map[x_nm] = np.broadcast_to((scale_y * (1.0 - float(tax_ss)) * e_grid)[None, :], (Na, Ne)).copy()
        elif key in ("tau", "tax", "payroll_tax"):
            dinc_map[x_nm] = np.broadcast_to((-w_ss * e_grid)[None, :], (Na, Ne)).copy()
        elif key in ("transfer", "tr", "lump_sum"):
            dinc_map[x_nm] = np.ones((Na, Ne), dtype=float)
        else:
            raise ValueError(
                f"Unknown HJB input {x_nm!r}; supported inputs are ('r', 'w', 'y', 'tau', 'tax', 'transfer')"
            )

    # Steady-state node vectors y_ss and sensitivities dy/dc, dy/dx for each output
    params_ss_dict = {
        "r": r_ss,
        "w": w_ss,
        "tau": float(tax_ss),
        "tax": float(tax_ss),
        "transfer": float(transfer_ss),
    }
    a_flat = np.tile(a_grid, Ne)
    c_flat = c_ss.ravel(order="F")
    s_flat = s_ss.ravel(order="F")

    y_ss_vecs: dict[str, np.ndarray] = {}
    is_end_stock: dict[str, bool] = {}
    ss_summary: dict[str, float] = {
        "r": r_ss,
        "w": w_ss,
        "tau": float(tax_ss),
        "transfer": float(transfer_ss),
        "C": C_ss_agg,
        "A": A_ss_agg,
        "S": S_ss_agg,
    }

    for y_nm in out_tuple:
        if y_nm in custom_outs:
            yv = np.asarray(custom_outs[y_nm](a_grid, e_grid, c_ss, params_ss_dict), dtype=float).ravel(order="F")
            y_ss_vecs[y_nm] = yv
            is_end_stock[y_nm] = False
            ss_summary[y_nm] = float(np.sum(yv * pi_ss))
        elif y_nm in ("C", "c", "consumption"):
            y_ss_vecs[y_nm] = c_flat
            is_end_stock[y_nm] = False
            ss_summary[y_nm] = C_ss_agg
        elif y_nm in ("A", "B", "K", "a", "assets"):
            y_ss_vecs[y_nm] = a_flat
            is_end_stock[y_nm] = False
            ss_summary[y_nm] = A_ss_agg
        elif y_nm in ("A_end", "B_end", "K_end"):
            y_ss_vecs[y_nm] = a_flat
            is_end_stock[y_nm] = True
            ss_summary[y_nm] = A_ss_agg
        elif y_nm in ("S", "s", "savings"):
            y_ss_vecs[y_nm] = s_flat
            is_end_stock[y_nm] = False
            ss_summary[y_nm] = S_ss_agg
        else:
            raise ValueError(
                f"Unknown HJB output {y_nm!r}; choose from ('C', 'A', 'B', 'K', 'A_end', 'S') or pass output_fns"
            )

    # Precompute expectation vectors E_k = ((I - dt_sub A_ss)^{-1})^k y_ss for k = 0..T_fine
    exp_vecs: dict[str, np.ndarray] = {}
    for y_nm in out_tuple:
        E_mat = np.empty((T_fine + 1, N), dtype=float)
        E_mat[0] = y_ss_vecs[y_nm]
        for k in range(1, T_fine + 1):
            E_mat[k] = lu_kfe_T.solve(E_mat[k - 1])
        exp_vecs[y_nm] = E_mat

    inv_upp = upp_inv_fn(c_ss)  # (Na, Ne) = 1 / u''(c_ss)
    up_ss = up_fn(c_ss)         # (Na, Ne) = u'(c_ss)
    pi_2d = pi_ss.reshape((Na, Ne), order="F")
    idx_grid = np.arange(N).reshape((Na, Ne), order="F")
    fwd_mask = use_fwd & (np.arange(Na)[:, None] < Na - 1)
    bwd_mask = use_bwd & (np.arange(Na)[:, None] > 0)

    jac_out: dict[str, dict[str, np.ndarray]] = {y_nm: {} for y_nm in out_tuple}
    fn_out: dict[str, dict[str, np.ndarray]] = {y_nm: {} for y_nm in out_tuple}

    for x_nm in in_tuple:
        dinc = dinc_map[x_nm]
        f_x = (up_ss * dinc).ravel(order="F")

        # 1. Backward value impulse recursion:
        # dv^(0) = [(rho + 1/dt_sub) I - A_ss]^{-1} f_x
        # dv^(tau) = [(rho + 1/dt_sub) I - A_ss]^{-1} ((1/dt_sub) dv^(tau - 1))
        dc_tau = np.empty((T_fine, N), dtype=float)
        ds_tau = np.empty((T_fine, N), dtype=float)
        dpi1_tau = np.empty((T_fine, N), dtype=float)

        dv_curr = np.zeros(N, dtype=float)
        for tau in range(T_fine):
            rhs_tau = f_x if tau == 0 else (inv_dt_sub * dv_curr)
            dv_curr = lu_hjb.solve(rhs_tau)
            dv_2d = dv_curr.reshape((Na, Ne), order="F")

            # Upwind spatial derivative perturbation -> dc^(tau), ds^(tau)
            dv_f = np.zeros((Na, Ne), dtype=float)
            dv_b = np.zeros((Na, Ne), dtype=float)
            dv_f[:-1, :] = (dv_2d[1:, :] - dv_2d[:-1, :]) / da[:, None]
            dv_b[1:, :] = (dv_2d[1:, :] - dv_2d[:-1, :]) / da[:, None]

            dc_2d = (
                use_fwd * (inv_upp * dv_f)
                + use_bwd * (inv_upp * dv_b)
                + (use_zero * dinc if tau == 0 else 0.0)
            )
            ds_2d = (dinc if tau == 0 else 0.0) - dc_2d
            ds_2d = ds_2d * (~use_zero)

            dc_tau[tau] = dc_2d.ravel(order="F")
            ds_tau[tau] = ds_2d.ravel(order="F")

            # Perturbed generator action dq = (dA^(tau))^T pi_ss
            dq = np.zeros(N, dtype=float)
            if np.any(fwd_mask):
                flow_f = (ds_2d / da_fwd[:, None])[fwd_mask] * pi_2d[fwd_mask]
                np.add.at(dq, idx_grid[fwd_mask], -flow_f)
                np.add.at(dq, idx_grid[fwd_mask] + 1, flow_f)
            if np.any(bwd_mask):
                # X = -s / da_bwd -> dX = -ds / da_bwd
                flow_b = (-ds_2d / da_bwd[:, None])[bwd_mask] * pi_2d[bwd_mask]
                np.add.at(dq, idx_grid[bwd_mask], -flow_b)
                np.add.at(dq, idx_grid[bwd_mask] - 1, flow_b)

            # Date-1 node-mass perturbation dpi_1^(tau) = dt_sub * (I - dt_sub A_ss^T)^{-1} dq
            dpi1_tau[tau] = dt_sub * lu_kfe.solve(dq)

        # 2. Assemble fine-grid Fake-News F_fine and Jacobian J_fine for each output
        for y_nm in out_tuple:
            F_fine = np.zeros((T_fine, T_fine), dtype=float)
            E_mat = exp_vecs[y_nm]

            if is_end_stock[y_nm]:
                # Y_t = a^T pi^{t+1}: F[t, s] = E_t^T dpi_1^(s) for all t >= 0
                F_fine[:, :] = E_mat[:T_fine] @ dpi1_tau.T
            else:
                # Direct policy response at t = 0: F[0, s] = pi_ss^T dy_0^(s)
                if y_nm in custom_outs:
                    eps_c = 1e-6
                    fn_c = custom_outs[y_nm]
                    dy_dc = (
                        np.asarray(fn_c(a_grid, e_grid, c_ss + eps_c, params_ss_dict), dtype=float)
                        - np.asarray(fn_c(a_grid, e_grid, c_ss - eps_c, params_ss_dict), dtype=float)
                    ).ravel(order="F") / (2.0 * eps_c)
                    F_fine[0, :] = (dc_tau * dy_dc[None, :]) @ pi_ss
                    if x_nm in params_ss_dict:
                        p_up, p_dn = dict(params_ss_dict), dict(params_ss_dict)
                        p_up[x_nm] += eps_c
                        p_dn[x_nm] -= eps_c
                        dy_dx = (
                            np.asarray(fn_c(a_grid, e_grid, c_ss, p_up), dtype=float)
                            - np.asarray(fn_c(a_grid, e_grid, c_ss, p_dn), dtype=float)
                        ).ravel(order="F") / (2.0 * eps_c)
                        F_fine[0, 0] += float(np.sum(dy_dx * pi_ss))
                elif y_nm in ("C", "c", "consumption"):
                    F_fine[0, :] = dc_tau @ pi_ss
                elif y_nm in ("S", "s", "savings"):
                    F_fine[0, :] = ds_tau @ pi_ss
                else:
                    # Predetermined beginning-of-step stock ('A', 'B', 'K')
                    F_fine[0, :] = 0.0

                if T_fine > 1:
                    F_fine[1:, :] = E_mat[: T_fine - 1] @ dpi1_tau.T

            # ABRS Proposition 1 recursion: J[t, s] = J[t - 1, s - 1] + F[t, s]
            J_fine = F_fine.copy()
            for t_idx in range(1, T_fine):
                J_fine[t_idx, 1:] += J_fine[t_idx - 1, :-1]

            if sub_int == 1:
                jac_out[y_nm][x_nm] = J_fine
                fn_out[y_nm][x_nm] = F_fine
            else:
                # Aggregate piecewise-constant period shocks (sum over substeps in col block)
                # and period outputs (beginning-of-period sample for stocks A/B/K, mean over substeps for flows)
                J_col = J_fine.reshape(T_fine, T_int, sub_int).sum(axis=2)
                if y_nm in ("A", "B", "K", "a", "assets"):
                    J_coarse = J_col[0::sub_int, :]
                elif is_end_stock[y_nm]:
                    J_coarse = J_col[sub_int - 1 :: sub_int, :]
                else:
                    J_coarse = J_col.reshape(T_int, sub_int, T_int).mean(axis=1)
                jac_out[y_nm][x_nm] = J_coarse
                F_coarse = J_coarse.copy()
                if T_int > 1:
                    F_coarse[1:, 1:] -= J_coarse[:-1, :-1]
                fn_out[y_nm][x_nm] = F_coarse

    exp_coarse = {y_nm: exp_vecs[y_nm][0 : T_fine : sub_int] for y_nm in out_tuple}
    diag = make_solver_diagnostic_record(
        converged=True,
        iterations=T_fine,
        stopping_reason="exact_sparse_resolvent",
        solver_method="hjb_sparse_resolvent_fake_news",
        tolerance=0.0,
        is_accurate=True,
        max_residual=float(hjb_ss.mass_residual),
        residual_norm=float(hjb_ss.mass_residual),
        residual_type="kfe_stationary_mass_residual",
        accuracy_tolerance=1e-10,
        is_supported=True,
        regime="interior",
        evidence={"Na": Na, "Ne": Ne, "T": T_int, "dt": dt_val, "substeps": sub_int},
    )

    return HJBSequenceJacobianResult(
        jacobians=jac_out,
        fake_news=fn_out,
        expectation_vectors=exp_coarse,
        steady_state=ss_summary,
        inputs=in_tuple,
        outputs=out_tuple,
        horizon=T_int,
        dt=dt_val,
        substeps=sub_int,
        solver_diagnostics=diag,
    )


def solve_hjb_transition(
    initial_solution: HJBSolution | AiyagariContinuousHJBResult | None = None,
    terminal_solution: HJBSolution | AiyagariContinuousHJBResult | None = None,
    *,
    T: int = 120,
    dt: float = 0.25,
    mode: str = "partial_equilibrium",
    exogenous_paths: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    alpha: float = 0.33,
    delta: float = 0.05,
    bond_supply: float | Sequence[float] | np.ndarray | None = None,
    tax_path: Sequence[float] | np.ndarray | float = 0.0,
    transfer_path: Sequence[float] | np.ndarray | float = 0.0,
    market_residual_fn: Callable[[dict[str, np.ndarray], dict[str, np.ndarray]], np.ndarray] | None = None,
    unknown_names: Sequence[str] | None = None,
    A_z: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 60,
    inner_hjb_max_iter: int = 12,
    inner_hjb_tol: float = 1e-11,
    **hjb_kwargs: Any,
) -> HJBTransitionResult:
    """Solve a continuous-time HJB + adjoint KFE MIT transition path.

    Modes
    -----
    - ``mode="partial_equilibrium"``:
      Evolves backward HJB and forward KFE along given exogenous ``r``, ``w``,
      ``tau``, and ``transfer`` sequences in ``exogenous_paths``.
    - ``mode="aiyagari"``:
      General-equilibrium neoclassical production economy ``Y_t = Z_t K_t^alpha L^{1-alpha}``
      clearing ``K^s_t(r) - K^d_t(r_t, Z_t) = 0`` via sequence-space Newton-Krylov
      preconditioned by sparse continuous-time SSJ ``H_U^{-1}`` (supports TFP ``Z``,
      depreciation ``delta``, or fiscal paths in ``exogenous_paths``).
    - ``mode="huggett"``:
      General-equilibrium bond-market clearing ``B^s_{t+1}(r) - B_supply_t = 0``
      finding the market-clearing real interest rate path ``r_t`` via SSJ-preconditioned
      Newton-Krylov.
    - ``mode="custom_ge"``:
      Clears arbitrary ``market_residual_fn(unknown_paths, hh_aggregates) -> (T, n_u)``
      over ``unknown_names`` via sequence-space Newton-Krylov.
    """
    t0 = time.perf_counter()
    T_int = int(T)
    if T_int < 2:
        raise ValueError(f"T must be >= 2; got {T}")
    dt_val = float(dt)
    if not (math.isfinite(dt_val) and dt_val > 0.0):
        raise ValueError(f"dt must be finite and positive; got {dt}")

    mode_key = str(mode).strip().lower()
    if mode_key not in ("partial_equilibrium", "pe", "aiyagari", "huggett", "custom_ge"):
        raise ValueError(f"Unknown mode {mode!r}; choose 'partial_equilibrium', 'aiyagari', 'huggett', or 'custom_ge'")

    # Unpack or solve initial / terminal steady states
    aiy_init: AiyagariContinuousHJBResult | None = None
    if isinstance(initial_solution, AiyagariContinuousHJBResult):
        aiy_init = initial_solution
        hjb_init = initial_solution.hjb_solution
    elif isinstance(initial_solution, HJBSolution):
        hjb_init = initial_solution
    elif initial_solution is None:
        kw = dict(hjb_kwargs)
        kw["compute_kfe"] = True
        hjb_init = solve_hjb_achdou(**kw)
    else:
        raise TypeError(f"Unsupported initial_solution type {type(initial_solution).__name__}")

    if isinstance(terminal_solution, AiyagariContinuousHJBResult):
        hjb_term = terminal_solution.hjb_solution
    elif isinstance(terminal_solution, HJBSolution):
        hjb_term = terminal_solution
    elif terminal_solution is None:
        hjb_term = hjb_init
    else:
        raise TypeError(f"Unsupported terminal_solution type {type(terminal_solution).__name__}")

    if not hjb_init.converged or hjb_init.g_dist is None:
        raise RuntimeError("initial_solution must be converged with g_dist (compute_kfe=True)")
    if not hjb_term.converged:
        raise RuntimeError("terminal_solution must be converged")

    a_grid = np.asarray(hjb_init.a_grid, dtype=float)
    e_grid = np.asarray(hjb_init.e_grid, dtype=float)
    Na, Ne = len(a_grid), len(e_grid)
    N = Na * Ne
    w_a = _quadrature_weights(a_grid)

    if A_z is not None:
        Az_mat = _validate_generator(A_z, Ne)
    elif hjb_init.A_generator is not None:
        A_gen = hjb_init.A_generator.tocsr()
        Az_mat = np.zeros((Ne, Ne), dtype=float)
        for k in range(Ne):
            for l in range(Ne):
                if k != l:
                    Az_mat[k, l] = float(A_gen[k * Na, l * Na])
            Az_mat[k, k] = -float(np.sum(Az_mat[k, :]))
    else:
        Az_mat = _default_generator(Ne)

    rho_val = float(hjb_term.rho_val)
    gamma_r = float(hjb_term.gamma_r)
    u_fn, up_fn, up_inv_fn, _ = _crra_primitives(gamma_r)

    exo = dict(exogenous_paths or {})

    def _path_or_const(val: Any, default_val: float) -> np.ndarray:
        if val is None:
            return np.full(T_int, float(default_val), dtype=float)
        arr = np.asarray(val, dtype=float)
        if arr.ndim == 0:
            return np.full(T_int, float(arr), dtype=float)
        arr_1d = arr.ravel()
        if len(arr_1d) >= T_int:
            return arr_1d[:T_int].copy()
        out = np.full(T_int, float(arr_1d[-1]), dtype=float)
        out[: len(arr_1d)] = arr_1d
        return out

    tau_seq = _path_or_const(exo.get("tau", exo.get("tax", tax_path)), 0.0)
    tr_seq = _path_or_const(exo.get("transfer", transfer_path), 0.0)
    rho_seq = _path_or_const(exo.get("rho", None), rho_val)

    pi_0 = (np.asarray(hjb_init.g_dist, dtype=float) * w_a[:, None]).ravel(order="F")
    pi_0 = pi_0 / float(pi_0.sum())
    V_T = np.asarray(hjb_term.V, dtype=float)
    a_flat = np.tile(a_grid, Ne)

    def _sweep_household(
        r_seq: np.ndarray,
        w_seq: np.ndarray,
        tau_s: np.ndarray,
        tr_s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        V_hist = np.empty((T_int + 1, Na, Ne), dtype=float)
        V_hist[T_int] = V_T
        c_hist = np.empty((T_int, Na, Ne), dtype=float)
        s_hist = np.empty((T_int, Na, Ne), dtype=float)
        A_list: list[sp.csc_matrix] = [sp.csc_matrix((N, N)) for _ in range(T_int)]

        # 1. Backward implicit HJB sweep: n = T - 1 .. 0
        for n in range(T_int - 1, -1, -1):
            s0_n = (
                float(r_seq[n]) * a_grid[:, None]
                + (1.0 - float(tau_s[n])) * float(w_seq[n]) * e_grid[None, :]
                + float(tr_s[n])
            )
            V_n, c_n, s_n, A_n = _implicit_backward_hjb_step(
                V_hist[n + 1],
                s0_n,
                a_grid,
                Az_mat,
                float(rho_seq[n]),
                dt_val,
                u_fn,
                up_fn,
                up_inv_fn,
                inner_max_iter=inner_hjb_max_iter,
                inner_tol=inner_hjb_tol,
            )
            V_hist[n] = V_n
            c_hist[n] = c_n
            s_hist[n] = s_n
            A_list[n] = A_n

        # 2. Forward implicit adjoint KFE sweep: n = 0 .. T - 1
        g_hist = np.empty((T_int + 1, Na, Ne), dtype=float)
        mass_res = np.empty(T_int + 1, dtype=float)
        C_agg = np.empty(T_int, dtype=float)
        A_agg = np.empty(T_int, dtype=float)
        A_end_agg = np.empty(T_int, dtype=float)
        S_agg = np.empty(T_int, dtype=float)

        pi_curr = pi_0.copy()
        g_hist[0] = (pi_curr / np.tile(w_a, Ne)).reshape((Na, Ne), order="F")
        mass_res[0] = abs(float(np.sum(pi_curr)) - 1.0)

        for n in range(T_int):
            A_agg[n] = float(np.dot(a_flat, pi_curr))
            C_agg[n] = float(np.dot(c_hist[n].ravel(order="F"), pi_curr))
            S_agg[n] = float(np.dot(s_hist[n].ravel(order="F"), pi_curr))
            pi_curr = _implicit_forward_kfe_step(pi_curr, A_list[n], dt_val)
            A_end_agg[n] = float(np.dot(a_flat, pi_curr))
            g_hist[n + 1] = (pi_curr / np.tile(w_a, Ne)).reshape((Na, Ne), order="F")
            mass_res[n + 1] = abs(float(np.sum(pi_curr)) - 1.0)

        aggs = {
            "C": C_agg,
            "A": A_agg,
            "A_end": A_end_agg,
            "S": S_agg,
        }
        return V_hist, c_hist, g_hist, mass_res, aggs

    time_grid = np.arange(T_int, dtype=float) * dt_val

    if mode_key in ("partial_equilibrium", "pe"):
        r_seq = _path_or_const(exo.get("r", None), float(hjb_term.r_rate))
        w_seq = _path_or_const(exo.get("w", None), float(hjb_term.w_rate))
        V_hist, c_hist, g_hist, mass_res, aggs = _sweep_household(r_seq, w_seq, tau_seq, tr_seq)
        mkt_res = np.zeros(T_int, dtype=float)
        paths_df = pd.DataFrame(
            {
                "time": time_grid,
                "r": r_seq,
                "w": w_seq,
                "tau": tau_seq,
                "transfer": tr_seq,
                "A": aggs["A"],
                "A_end": aggs["A_end"],
                "C": aggs["C"],
                "S": aggs["S"],
            }
        )
        max_mass = float(np.max(mass_res))
        diag = make_solver_diagnostic_record(
            converged=True,
            iterations=1,
            stopping_reason="partial_equilibrium_direct_sweep",
            solver_method="implicit_upwind_hjb_kfe",
            tolerance=float(tol),
            is_accurate=bool(max_mass <= 1e-10),
            max_residual=max_mass,
            residual_norm=float(np.linalg.norm(mass_res)),
            residual_type="kfe_mass_conservation",
            accuracy_tolerance=1e-10,
            residuals={"max_mass_residual": max_mass},
            is_supported=True,
            regime="interior",
            evidence={"mode": "partial_equilibrium", "T": T_int, "dt": dt_val},
        )
        return HJBTransitionResult(
            paths=paths_df,
            time_grid=time_grid,
            V_path=V_hist,
            c_path=c_hist,
            g_path=g_hist,
            mass_residuals=mass_res,
            max_mass_residual=max_mass,
            market_residuals=mkt_res,
            max_market_residual=0.0,
            initial_solution=hjb_init,
            terminal_solution=hjb_term,
            converged=True,
            iterations=1,
            mode="partial_equilibrium",
            dt=dt_val,
            elapsed=time.perf_counter() - t0,
            solver_diagnostics=diag,
        )

    if mode_key == "aiyagari":
        # Competitive Cobb-Douglas production Y_t = Z_t K_t^alpha L^{1 - alpha}
        # Note: in continuous-time Aiyagari, at date n capital in production is K_n = A_n (predetermined at n=0,
        # and for n >= 1 determined by end-of-step wealth A_end_{n-1} = A_n)!
        # Solving in sequence-space over K_path (or r_path):
        p_z = _stationary_markov_distribution(Az_mat)
        L_star = float(aiy_init.L_star) if aiy_init is not None else float(np.sum(e_grid * p_z))
        Z_seq = _path_or_const(exo.get("Z", exo.get("tfp", None)), 1.0)
        delta_seq = _path_or_const(exo.get("delta", None), float(delta))

        K_init = float(np.dot(a_flat, pi_0))
        K_term = float(np.dot(a_flat, (np.asarray(hjb_term.g_dist, dtype=float) * w_a[:, None]).ravel(order="F")))
        decay = np.exp(-time_grid / max(10.0 * dt_val, 5.0))
        K_guess = K_term + decay * (K_init - K_term)
        K_guess[0] = K_init

        def _prices_from_K(K_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            K_pos = np.maximum(K_vec, 1e-6)
            kl = K_pos / L_star
            r_v = float(alpha) * Z_seq * (kl ** (float(alpha) - 1.0)) - delta_seq
            w_v = (1.0 - float(alpha)) * Z_seq * (kl ** float(alpha))
            Y_v = Z_seq * (K_pos ** float(alpha)) * (L_star ** (1.0 - float(alpha)))
            return r_v, w_v, Y_v

        # Build SSJ preconditioner H_K = I - (J^{A,r} dr/dK + J^{A,w} dw/dK) around terminal SS!
        ssj_term = hjb_sequence_jacobian(
            hjb_term, T=T_int, dt=dt_val, inputs=("r", "w"), outputs=("A",), A_z=Az_mat, tax_ss=float(tau_seq[-1]), transfer_ss=float(tr_seq[-1])
        )
        K_ss_p = max(K_term, 1e-6)
        dr_dK = float(alpha) * (float(alpha) - 1.0) * float(Z_seq[-1]) * (K_ss_p ** (float(alpha) - 2.0)) * (L_star ** (1.0 - float(alpha)))
        dw_dK = float(alpha) * (1.0 - float(alpha)) * float(Z_seq[-1]) * (K_ss_p ** (float(alpha) - 1.0)) * (L_star ** (-float(alpha)))
        H_K = np.eye(T_int) - (ssj_term["A"]["r"] * dr_dK + ssj_term["A"]["w"] * dw_dK)
        lu_HK = scipy.linalg.lu_factor(H_K)

        eval_cnt = {"n": 0}
        best_st: dict[str, Any] = {"err": float("inf"), "K": K_guess.copy()}

        def _res_K(K_cand: np.ndarray) -> np.ndarray:
            eval_cnt["n"] += 1
            K_eff = K_cand.copy()
            K_eff[0] = K_init
            r_v, w_v, _ = _prices_from_K(K_eff)
            _, _, _, _, ag = _sweep_household(r_v, w_v, tau_seq, tr_seq)
            gap = ag["A"] - K_eff
            err = float(np.max(np.abs(gap)))
            if err < best_st["err"]:
                best_st.update(err=err, K=K_eff.copy())
            return gap

        # Preconditioned quasi-Newton / Newton-Krylov using exact SSJ inverse!
        K_curr = K_guess.copy()
        for _ in range(int(max_iter)):
            gap = _res_K(K_curr)
            if float(np.max(np.abs(gap))) <= tol:
                break
            step = scipy.linalg.lu_solve(lu_HK, gap)
            K_next = np.maximum(K_curr + step, 1e-5)
            K_next[0] = K_init
            K_curr = K_next

        if best_st["err"] > tol:
            M_prec = spla.LinearOperator(
                (T_int, T_int),
                matvec=lambda v: -scipy.linalg.lu_solve(lu_HK, v),
            )
            try:
                K_nk = newton_krylov(
                    _res_K,
                    best_st["K"],
                    M=M_prec,
                    maxiter=max(15, int(max_iter) // 2),
                    f_tol=0.5 * float(tol),
                )
                _res_K(np.asarray(K_nk, dtype=float))
            except Exception:
                pass

        K_star_path = best_st["K"]
        r_star_path, w_star_path, Y_star_path = _prices_from_K(K_star_path)
        V_hist, c_hist, g_hist, mass_res, aggs = _sweep_household(r_star_path, w_star_path, tau_seq, tr_seq)
        mkt_res = aggs["A"] - K_star_path
        max_mkt = float(np.max(np.abs(mkt_res)))
        max_mass = float(np.max(mass_res))
        conv = bool(max_mkt <= tol)

        paths_df = pd.DataFrame(
            {
                "time": time_grid,
                "Z": Z_seq,
                "r": r_star_path,
                "w": w_star_path,
                "K": aggs["A"],
                "K_demand": K_star_path,
                "Y": Y_star_path,
                "C": aggs["C"],
                "S": aggs["S"],
                "excess_capital": mkt_res,
            }
        )
        diag = make_solver_diagnostic_record(
            converged=conv,
            iterations=int(eval_cnt["n"]),
            stopping_reason="tolerance_met" if conv else "max_iterations",
            solver_method="hjb_aiyagari_ssj_newton_krylov",
            tolerance=float(tol),
            is_accurate=bool(max_mkt <= tol and max_mass <= 1e-10),
            max_residual=max(max_mkt, max_mass),
            residual_norm=float(np.linalg.norm(mkt_res)),
            residual_type="capital_clearing_and_kfe_mass",
            accuracy_tolerance=float(tol),
            residuals={"max_capital_residual": max_mkt, "max_mass_residual": max_mass},
            is_supported=True,
            regime="interior",
            evidence={"mode": "aiyagari", "T": T_int, "dt": dt_val},
        )
        return HJBTransitionResult(
            paths=paths_df,
            time_grid=time_grid,
            V_path=V_hist,
            c_path=c_hist,
            g_path=g_hist,
            mass_residuals=mass_res,
            max_mass_residual=max_mass,
            market_residuals=mkt_res,
            max_market_residual=max_mkt,
            initial_solution=hjb_init,
            terminal_solution=hjb_term,
            converged=conv,
            iterations=int(eval_cnt["n"]),
            mode="aiyagari",
            dt=dt_val,
            elapsed=time.perf_counter() - t0,
            solver_diagnostics=diag,
        )

    if mode_key == "huggett":
        # Bond market clearing: end-of-step bond holdings A_end[n] == B_supply[n] for n = 0..T-1
        B_init = float(np.dot(a_flat, pi_0))
        B_seq = _path_or_const(bond_supply if bond_supply is not None else exo.get("B", None), B_init)
        w_seq = _path_or_const(exo.get("w", None), float(hjb_term.w_rate))
        r_init_g = np.linspace(float(hjb_init.r_rate), float(hjb_term.r_rate), T_int)

        ssj_hug = hjb_sequence_jacobian(
            hjb_term,
            T=T_int,
            dt=dt_val,
            inputs=("r",),
            outputs=("A_end",),
            A_z=Az_mat,
            tax_ss=float(tau_seq[-1]),
            transfer_ss=float(tr_seq[-1]),
        )
        H_B = ssj_hug["A_end"]["r"]
        lu_HB = scipy.linalg.lu_factor(H_B)

        eval_cnt_h = {"n": 0}
        best_h: dict[str, Any] = {"err": float("inf"), "r": r_init_g.copy()}

        def _res_r(r_cand: np.ndarray) -> np.ndarray:
            eval_cnt_h["n"] += 1
            _, _, _, _, ag = _sweep_household(r_cand, w_seq, tau_seq, tr_seq)
            gap = ag["A_end"] - B_seq
            err = float(np.max(np.abs(gap)))
            if err < best_h["err"]:
                best_h.update(err=err, r=r_cand.copy())
            return gap

        r_curr = r_init_g.copy()
        for _ in range(int(max_iter)):
            gap = _res_r(r_curr)
            if float(np.max(np.abs(gap))) <= tol:
                break
            dr = -scipy.linalg.lu_solve(lu_HB, gap)
            # Backtracking line search for robust globalization
            step_scale = 1.0
            base_norm = float(np.max(np.abs(gap)))
            accepted = False
            for _ in range(6):
                r_try = r_curr + step_scale * dr
                g_try = _res_r(r_try)
                if float(np.max(np.abs(g_try))) < base_norm:
                    r_curr = r_try
                    accepted = True
                    break
                step_scale *= 0.5
            if not accepted:
                r_curr = r_curr + 0.25 * dr
                break

        if best_h["err"] > tol:
            M_prec_h = spla.LinearOperator(
                (T_int, T_int),
                matvec=lambda v: scipy.linalg.lu_solve(lu_HB, v),
            )
            try:
                r_nk = newton_krylov(
                    _res_r,
                    best_h["r"],
                    M=M_prec_h,
                    maxiter=max(20, int(max_iter)),
                    f_tol=0.5 * float(tol),
                )
                _res_r(np.asarray(r_nk, dtype=float))
            except Exception:
                pass

        r_star_h = best_h["r"]
        V_hist, c_hist, g_hist, mass_res, aggs = _sweep_household(r_star_h, w_seq, tau_seq, tr_seq)
        mkt_res = aggs["A_end"] - B_seq
        max_mkt = float(np.max(np.abs(mkt_res)))
        max_mass = float(np.max(mass_res))
        conv = bool(max_mkt <= tol)

        paths_df = pd.DataFrame(
            {
                "time": time_grid,
                "r": r_star_h,
                "w": w_seq,
                "B": aggs["A_end"],
                "B_supply": B_seq,
                "C": aggs["C"],
                "S": aggs["S"],
                "excess_bonds": mkt_res,
            }
        )
        diag = make_solver_diagnostic_record(
            converged=conv,
            iterations=int(eval_cnt_h["n"]),
            stopping_reason="tolerance_met" if conv else "max_iterations",
            solver_method="hjb_huggett_ssj_newton_krylov",
            tolerance=float(tol),
            is_accurate=bool(max_mkt <= tol and max_mass <= 1e-10),
            max_residual=max(max_mkt, max_mass),
            residual_norm=float(np.linalg.norm(mkt_res)),
            residual_type="bond_clearing_and_kfe_mass",
            accuracy_tolerance=float(tol),
            residuals={"max_bond_residual": max_mkt, "max_mass_residual": max_mass},
            is_supported=True,
            regime="interior",
            evidence={"mode": "huggett", "T": T_int, "dt": dt_val},
        )
        return HJBTransitionResult(
            paths=paths_df,
            time_grid=time_grid,
            V_path=V_hist,
            c_path=c_hist,
            g_path=g_hist,
            mass_residuals=mass_res,
            max_mass_residual=max_mass,
            market_residuals=mkt_res,
            max_market_residual=max_mkt,
            initial_solution=hjb_init,
            terminal_solution=hjb_term,
            converged=conv,
            iterations=int(eval_cnt_h["n"]),
            mode="huggett",
            dt=dt_val,
            elapsed=time.perf_counter() - t0,
            solver_diagnostics=diag,
        )

    # mode == "custom_ge"
    if market_residual_fn is None or not unknown_names:
        raise ValueError("mode='custom_ge' requires market_residual_fn and unknown_names")
    u_names = tuple(str(u) for u in unknown_names)
    n_u = len(u_names)
    defaults_u = {
        "r": float(hjb_term.r_rate),
        "w": float(hjb_term.w_rate),
        "tau": float(tau_seq[-1]),
        "transfer": float(tr_seq[-1]),
    }
    u0_mat = np.column_stack([_path_or_const(exo.get(nm, None), defaults_u.get(nm, 0.0)) for nm in u_names])

    eval_cnt_c = {"n": 0}
    best_c: dict[str, Any] = {"err": float("inf"), "u": u0_mat.copy()}

    def _res_custom(u_flat: np.ndarray) -> np.ndarray:
        eval_cnt_c["n"] += 1
        u_mat = u_flat.reshape(T_int, n_u)
        u_map = {nm: u_mat[:, idx] for idx, nm in enumerate(u_names)}
        r_v = u_map.get("r", _path_or_const(exo.get("r", None), float(hjb_term.r_rate)))
        w_v = u_map.get("w", _path_or_const(exo.get("w", None), float(hjb_term.w_rate)))
        t_v = u_map.get("tau", u_map.get("tax", tau_seq))
        tr_v = u_map.get("transfer", tr_seq)
        _, _, _, _, ag = _sweep_household(r_v, w_v, t_v, tr_v)
        res_m = np.asarray(market_residual_fn(u_map, ag), dtype=float).reshape(T_int, n_u)
        err = float(np.max(np.abs(res_m)))
        if err < best_c["err"]:
            best_c.update(err=err, u=u_mat.copy())
        return res_m.ravel()

    _res_custom(u0_mat.ravel())
    if best_c["err"] > tol:
        try:
            u_nk = newton_krylov(_res_custom, best_c["u"].ravel(), maxiter=int(max_iter), f_tol=0.5 * float(tol))
            _res_custom(np.asarray(u_nk, dtype=float))
        except Exception:
            res_rt = root(_res_custom, best_c["u"].ravel(), method="hybr", options={"xtol": 1e-12})
            _res_custom(np.asarray(res_rt.x, dtype=float))

    u_star = best_c["u"]
    u_map_f = {nm: u_star[:, idx] for idx, nm in enumerate(u_names)}
    r_f = u_map_f.get("r", _path_or_const(exo.get("r", None), float(hjb_term.r_rate)))
    w_f = u_map_f.get("w", _path_or_const(exo.get("w", None), float(hjb_term.w_rate)))
    t_f = u_map_f.get("tau", u_map_f.get("tax", tau_seq))
    tr_f = u_map_f.get("transfer", tr_seq)
    V_hist, c_hist, g_hist, mass_res, aggs = _sweep_household(r_f, w_f, t_f, tr_f)
    mkt_res_c = np.asarray(market_residual_fn(u_map_f, aggs), dtype=float).reshape(T_int, n_u)
    max_mkt = float(np.max(np.abs(mkt_res_c)))
    max_mass = float(np.max(mass_res))
    conv = bool(max_mkt <= tol)

    cols_out: dict[str, np.ndarray] = {"time": time_grid, "r": r_f, "w": w_f, "A": aggs["A"], "C": aggs["C"], "S": aggs["S"]}
    for nm, val in u_map_f.items():
        cols_out[nm] = val
    paths_df = pd.DataFrame(cols_out)
    diag = make_solver_diagnostic_record(
        converged=conv,
        iterations=int(eval_cnt_c["n"]),
        stopping_reason="tolerance_met" if conv else "max_iterations",
        solver_method="hjb_custom_ge_newton_krylov",
        tolerance=float(tol),
        is_accurate=bool(max_mkt <= tol and max_mass <= 1e-10),
        max_residual=max(max_mkt, max_mass),
        residual_norm=float(np.linalg.norm(mkt_res_c)),
        residual_type="custom_ge_and_kfe_mass",
        accuracy_tolerance=float(tol),
        residuals={"max_market_residual": max_mkt, "max_mass_residual": max_mass},
        is_supported=True,
        regime="interior",
        evidence={"mode": "custom_ge", "T": T_int, "dt": dt_val, "unknowns": list(u_names)},
    )
    return HJBTransitionResult(
        paths=paths_df,
        time_grid=time_grid,
        V_path=V_hist,
        c_path=c_hist,
        g_path=g_hist,
        mass_residuals=mass_res,
        max_mass_residual=max_mass,
        market_residuals=mkt_res_c,
        max_market_residual=max_mkt,
        initial_solution=hjb_init,
        terminal_solution=hjb_term,
        converged=conv,
        iterations=int(eval_cnt_c["n"]),
        mode="custom_ge",
        dt=dt_val,
        elapsed=time.perf_counter() - t0,
        solver_diagnostics=diag,
    )


__all__ = [
    "HJBSequenceJacobianResult",
    "HJBTransitionResult",
    "hjb_sequence_jacobian",
    "solve_hjb_transition",
]

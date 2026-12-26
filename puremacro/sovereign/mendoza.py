"""Illustrative adjustment-cost economy with a collateral constraint.

Solves the small open economy with domestic capital accumulation and an
endogenous borrowing collateral constraint:
    b_{t+1} <= kappa * q_t * k_{t+1}
where q_t = 1 + phi * (k_{t+1} - k_t) / k_t is Tobin's q.

This planning problem is inspired by Mendoza (2010); it omits the published
competitive model's working-capital and imported-input mechanisms. Small-grid
Bellman checks do not establish a replication of its published crisis moments.
Amplification and crisis frequency are measurements, never imposed targets.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.stats import norm

import puremacro._backend as _bk
from puremacro.sovereign._results import SuddenStopResult

__all__ = [
    "solve_sudden_stop",
    "compute_pigouvian_debt_tax",
]


def _discretize_productivity(
    n_z: int,
    rho_z: float,
    sigma_z: float,
    m: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Discretize log productivity shock z via Tauchen (1986)."""
    if n_z < 2:
        return np.array([1.0]), np.array([[1.0]])

    sigma_unc = sigma_z / np.sqrt(1.0 - rho_z ** 2)
    z_max = m * sigma_unc
    log_z_grid = np.linspace(-z_max, z_max, n_z)
    step = log_z_grid[1] - log_z_grid[0]
    p_trans = np.zeros((n_z, n_z), dtype=np.float64)

    for i in range(n_z):
        mu_i = rho_z * log_z_grid[i]
        p_trans[i, 0] = norm.cdf((log_z_grid[0] - mu_i + step / 2.0) / sigma_z)
        p_trans[i, n_z - 1] = norm.sf((log_z_grid[n_z - 1] - mu_i - step / 2.0) / sigma_z)
        for j in range(1, n_z - 1):
            hi = norm.cdf((log_z_grid[j] - mu_i + step / 2.0) / sigma_z)
            lo = norm.cdf((log_z_grid[j] - mu_i - step / 2.0) / sigma_z)
            p_trans[i, j] = hi - lo

    z_grid = np.exp(log_z_grid)
    # Normalize mean to 1.0
    z_grid = z_grid / float(np.mean(z_grid))
    return z_grid, p_trans


def solve_sudden_stop(
    beta: float = 0.96,
    gamma: float = 2.0,
    r_star: float = 0.04,
    kappa_collateral: float = 0.30,
    *,
    alpha: float = 0.32,
    delta_k: float = 0.088,
    phi: float = 0.08,
    rho_z: float = 0.90,
    sigma_z: float = 0.025,
    n_b: int = 25,
    b_min: float = 0.0,
    b_max: float | None = None,
    n_k: int = 25,
    k_min: float | None = None,
    k_max: float | None = None,
    n_z: int = 3,
    m_tauchen: float = 3.0,
    tol: float = 1e-6,
    max_iter: int = 500,
    seed: int = 42,
    backend: str = "numpy",
    equilibrium: str = "planner",
    working_capital_phi: float = 0.0,
    debt_tax: np.ndarray | float | None = None,
    ce_damping: float = 0.50,
    ce_max_outer: int = 120,
) -> SuddenStopResult:
    """Solve an illustrative collateral-constrained small open economy.

    Parameters
    ----------
    beta : float, default 0.96
        Subjective annual/quarterly discount factor.
    gamma : float, default 2.0
        CRRA relative risk aversion parameter.
    r_star : float, default 0.04
        World real risk-free rate.
    kappa_collateral : float, default 0.30
        Collateral constraint parameter b' <= kappa * q * k'.
    alpha : float, default 0.32
        Capital share in production y = z * k^alpha.
    delta_k : float, default 0.088
        Capital depreciation rate.
    phi : float, default 0.08
        Capital adjustment cost parameter.
    rho_z : float, default 0.90
        Autoregressive persistence of TFP shocks.
    sigma_z : float, default 0.025
        Innovation standard deviation of TFP shocks.
    n_b : int, default 25
        Number of grid points for foreign debt.
    b_min : float, default 0.0
        Minimum debt on grid.
    b_max : float, optional
        Maximum debt on grid. Defaults to 1.05 * kappa * k_ss.
    n_k : int, default 25
        Number of grid points for physical capital.
    k_min : float, optional
        Minimum capital. Defaults to 0.82 * k_ss.
    k_max : float, optional
        Maximum capital. Defaults to 1.18 * k_ss.
    n_z : int, default 3
        Number of points for TFP shock.
    m_tauchen : float, default 3.0
        Standard deviation multiplier for Tauchen discretization.
    tol : float, default 1e-6
        Convergence tolerance on value function.
    max_iter : int, default 500
        Maximum value function iterations.
    seed : int, default 42
        Random seed for simulation diagnostics.

    Returns
    -------
    SuddenStopResult
        Result containing policy functions for debt, capital, consumption,
        Tobin's q, collateral multipliers, and crisis diagnostics.
    """
    if kappa_collateral <= 0.0:
        raise ValueError(f"kappa_collateral must be > 0; got {kappa_collateral}")
    if beta <= 0.0 or beta >= 1.0:
        raise ValueError(f"beta must be in (0, 1); got {beta}")
    if r_star <= 0.0:
        raise ValueError(f"r_star must be > 0; got {r_star}")
    if not np.all(np.isfinite([beta, gamma, r_star, kappa_collateral, alpha,
                               delta_k, phi, rho_z, sigma_z, m_tauchen, tol])):
        raise ValueError('parameters must be finite')
    if not (gamma > 0 and 0 < alpha < 1 and 0 <= delta_k <= 1 and phi >= 0
            and abs(rho_z) < 1 and sigma_z > 0 and m_tauchen > 0 and tol > 0):
        raise ValueError('invalid preference, production, productivity or tolerance parameter')
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer))
           for n in (n_b, n_k, n_z, max_iter)) or min(n_b, n_k) < 2 or n_z < 1 or max_iter < 1:
        raise ValueError('integer grids n_b,n_k >= 2, n_z >= 1 and max_iter >= 1 required')
    if backend not in ("numpy", "numba", "mlx", "cupy", "auto"):
        raise ValueError(f"Unknown backend {backend!r}; supported: ('numpy', 'numba', 'mlx', 'cupy', 'auto')")
    if equilibrium not in ("planner", "competitive"):
        raise ValueError(f"equilibrium must be 'planner' or 'competitive'; got {equilibrium!r}")
    wc_phi = float(working_capital_phi)
    if not np.isfinite(wc_phi) or wc_phi < 0.0:
        raise ValueError(f"working_capital_phi must be finite and >= 0; got {working_capital_phi!r}")
    if (1.0 - alpha) * wc_phi * r_star >= 0.95:
        raise ValueError("working_capital_phi * r_star * (1 - alpha) must be < 0.95 for positive net output")
    ce_damp = float(ce_damping)
    if not np.isfinite(ce_damp) or not (0.0 < ce_damp <= 1.0):
        raise ValueError(f"ce_damping must lie in (0, 1]; got {ce_damping!r}")
    if isinstance(ce_max_outer, bool) or not isinstance(ce_max_outer, (int, np.integer)) or int(ce_max_outer) < 1:
        raise ValueError(f"ce_max_outer must be an integer >= 1; got {ce_max_outer!r}")
    eff_backend = ("numba" if _bk.backend_available("numba") else "numpy") if backend == "auto" else backend
    if equilibrium != "planner" or wc_phi > 0.0 or debt_tax is not None:
        eff_backend = "numpy"

    # Steady-state capital: alpha * k_ss^(alpha - 1) = r_star + delta_k
    k_ss = float(((r_star + delta_k) / alpha) ** (1.0 / (alpha - 1.0)))

    if k_min is None:
        k_min = 0.82 * k_ss
    if k_max is None:
        k_max = 1.18 * k_ss
    if b_max is None:
        b_max = 1.05 * kappa_collateral * k_ss
    if not np.all(np.isfinite([b_min, b_max, k_min, k_max])) or not (b_max > b_min and k_max > k_min > 0):
        raise ValueError('finite increasing debt and positive capital grid bounds required')

    k_grid = np.linspace(k_min, k_max, n_k)
    b_grid = np.linspace(b_min, b_max, n_b)
    z_grid, p_trans = _discretize_productivity(n_z, rho_z, sigma_z, m=m_tauchen)

    tax_schedule: np.ndarray | None = None
    if debt_tax is not None:
        tax_arr = np.asarray(debt_tax, dtype=np.float64)
        if tax_arr.ndim == 0:
            tax_schedule = np.full((n_b, n_k, n_z), float(tax_arr), dtype=np.float64)
        elif tax_arr.shape == (n_b, n_k, n_z):
            tax_schedule = tax_arr.copy()
        else:
            raise ValueError(f"debt_tax must be a scalar or shape {(n_b, n_k, n_z)}, got {tax_arr.shape}")
        if not np.all(np.isfinite(tax_schedule)) or np.any(tax_schedule >= 1.0):
            raise ValueError("debt_tax must be finite and < 1.0")

    # Working-capital output and collateral factors:
    # Net output after intra-period working-capital interest: [1 - wc_phi * r_star * (1 - alpha)] * y
    # Working-capital collateral usage: wc_phi * (1 + r_star) * (1 - alpha) * y
    wc_net_factor = 1.0 - wc_phi * r_star * (1.0 - alpha)
    wc_col_factor = wc_phi * (1.0 + r_star) * (1.0 - alpha)

    # Precalculate investment and Tobin's q matrices: shape (n_k, n_k)
    # Row: current k_i, Column: next k_j
    k_cur_mat = k_grid[:, None]
    k_next_mat = k_grid[None, :]
    i_mat = k_next_mat - (1.0 - delta_k) * k_cur_mat + 0.5 * phi * (k_next_mat - k_cur_mat) ** 2 / k_cur_mat
    q_mat = 1.0 + phi * (k_next_mat - k_cur_mat) / k_cur_mat
    collateral_limit = kappa_collateral * q_mat * k_next_mat  # (n_k, n_k)

    def u_func(c_arr: np.ndarray) -> np.ndarray:
        feasible = c_arr > 0
        val = np.full_like(c_arr, -np.inf)
        val[feasible] = (np.log(c_arr[feasible]) if gamma == 1 else
                         (c_arr[feasible] ** (1 - gamma) - 1) / (1 - gamma))
        return val

    def marg_u(c_arr: np.ndarray) -> np.ndarray:
        return c_arr ** (-gamma)

    # Flat choice grid over (b', k'): total n_choices = n_b * n_k
    n_choices = n_b * n_k
    b_next_flat = np.repeat(b_grid, n_k)
    k_next_flat = np.tile(k_grid, n_b)
    k_next_idx = np.tile(np.arange(n_k), n_b)
    b_next_idx = np.repeat(np.arange(n_b), n_k)

    def _solve_inner(enforce_collateral: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int, float]:
        if eff_backend in ("mlx", "cupy"):
            from puremacro.sovereign._kernels_accel import solve_mendoza_xp

            return solve_mendoza_xp(
                backend=eff_backend,
                b_grid=np.ascontiguousarray(b_grid, dtype=np.float64),
                k_grid=np.ascontiguousarray(k_grid, dtype=np.float64),
                z_grid=np.ascontiguousarray(z_grid, dtype=np.float64),
                p_trans=np.ascontiguousarray(p_trans, dtype=np.float64),
                i_mat=np.ascontiguousarray(i_mat, dtype=np.float64),
                collateral_limit=np.ascontiguousarray(collateral_limit, dtype=np.float64),
                beta=float(beta),
                gamma=float(gamma),
                r_star=float(r_star),
                alpha=float(alpha),
                delta_k=float(delta_k),
                phi=float(phi),
                tol=float(tol),
                max_iter=int(max_iter),
                enforce_collateral=bool(enforce_collateral),
            )
        if eff_backend == "numba":
            from puremacro.sovereign._kernels_accel import mendoza_vfi_kernel

            v_init = np.zeros((n_b, n_k, n_z), dtype=np.float64)
            return mendoza_vfi_kernel(
                np.ascontiguousarray(b_grid, dtype=np.float64),
                np.ascontiguousarray(k_grid, dtype=np.float64),
                np.ascontiguousarray(z_grid, dtype=np.float64),
                np.ascontiguousarray(p_trans, dtype=np.float64),
                np.ascontiguousarray(i_mat, dtype=np.float64),
                np.ascontiguousarray(collateral_limit, dtype=np.float64),
                float(beta),
                float(gamma),
                float(r_star),
                float(alpha),
                float(delta_k),
                float(phi),
                float(tol),
                int(max_iter),
                bool(enforce_collateral),
                v_init,
            )

        v_inner = np.zeros((n_b, n_k, n_z), dtype=np.float64)
        policy_best = np.zeros((n_b, n_k, n_z), dtype=int)
        converged_inner = False
        iters_taken = 0

        for it in range(max_iter):
            iters_taken = it + 1
            ev = v_inner @ p_trans.T  # (n_b, n_k, n_z)
            ev_flat = ev[b_next_idx, k_next_idx, :]  # (n_choices, n_z)
            v_new = np.zeros_like(v_inner)
            u_opt = np.zeros_like(v_inner)

            for iz in range(n_z):
                y_raw = z_grid[iz] * (k_grid ** alpha)
                y_cur = wc_net_factor * y_raw if wc_phi > 0.0 else y_raw
                wc_col = wc_col_factor * y_raw if wc_phi > 0.0 else np.zeros_like(y_raw)
                for ik in range(n_k):
                    i_choices = i_mat[ik, k_next_idx]  # (n_choices,)
                    col_lim = collateral_limit[ik, k_next_idx] - wc_col[ik]  # (n_choices,)

                    if enforce_collateral:
                        valid = (b_next_flat <= col_lim + 1e-8)[None, :]
                    else:
                        valid = np.ones((n_b, n_choices), dtype=bool)

                    # Vectorized across all debt states ib
                    c_cand = (y_cur[ik] - i_choices)[None, :] - (1.0 + r_star) * b_grid[:, None] + b_next_flat[None, :]
                    c_cand = np.where(valid, c_cand, -1.0)
                    if np.any(~np.any(c_cand > 0, axis=1)):
                        raise ValueError('grid contains a state with no feasible consumption and collateral choice')
                    w_cand = u_func(c_cand) + beta * ev_flat[None, :, iz]

                    best_idx = np.argmax(w_cand, axis=1)
                    v_new[:, ik, iz] = np.take_along_axis(w_cand, best_idx[:, None], axis=1).squeeze(axis=1)
                    policy_best[:, ik, iz] = best_idx
                    c_chosen = np.take_along_axis(c_cand, best_idx[:, None], axis=1).squeeze(axis=1)
                    u_opt[:, ik, iz] = u_func(c_chosen)

            diff = float(np.max(np.abs(v_new - v_inner)))
            v_inner = v_new
            if diff < tol:
                converged_inner = True
                break

            # Howard policy evaluation acceleration
            b_target = b_next_idx[policy_best]
            k_target = k_next_idx[policy_best]
            for _ in range(15):
                ev_h = v_inner @ p_trans.T
                ev_opt = ev_h[b_target, k_target, np.arange(n_z)[None, None, :]]
                v_inner = u_opt + beta * ev_opt

        pb = b_next_flat[policy_best]
        pk = k_next_flat[policy_best]
        pc = np.zeros((n_b, n_k, n_z), dtype=np.float64)
        pq = np.zeros((n_b, n_k, n_z), dtype=np.float64)

        for iz in range(n_z):
            y_raw = z_grid[iz] * (k_grid ** alpha)
            y_cur = wc_net_factor * y_raw if wc_phi > 0.0 else y_raw
            for ik in range(n_k):
                k_val = k_grid[ik]
                for ib in range(n_b):
                    k_next_val = pk[ib, ik, iz]
                    b_next_val = pb[ib, ik, iz]
                    inv = k_next_val - (1.0 - delta_k) * k_val + 0.5 * phi * (k_next_val - k_val) ** 2 / k_val
                    q_val = 1.0 + phi * (k_next_val - k_val) / k_val
                    c_val = y_cur[ik] - (1.0 + r_star) * b_grid[ib] + b_next_val - inv
                    pc[ib, ik, iz] = c_val
                    pq[ib, ik, iz] = q_val

        # Independent final Bellman evaluation at the returned value function;
        # Howard iteration counts alone do not certify convergence.
        residual = 0.
        ev_final = (v_inner @ p_trans.T)[b_next_idx, k_next_idx, :]
        for iz in range(n_z):
            y_raw = z_grid[iz] * (k_grid ** alpha)
            y_cur = wc_net_factor * y_raw if wc_phi > 0.0 else y_raw
            wc_col = wc_col_factor * y_raw if wc_phi > 0.0 else np.zeros_like(y_raw)
            for ik in range(n_k):
                c = (y_cur[ik] - i_mat[ik, k_next_idx])[None, :] \
                    - (1 + r_star) * b_grid[:, None] + b_next_flat[None, :]
                if enforce_collateral:
                    col_lim_chk = collateral_limit[ik, k_next_idx] - wc_col[ik]
                    c = np.where(b_next_flat[None, :] <= col_lim_chk[None, :] + 1e-8, c, -1.)
                best = np.max(u_func(c) + beta * ev_final[None, :, iz], axis=1)
                residual = max(residual, float(np.max(np.abs(best - v_inner[:, ik, iz]))))
        return pb, pk, pc, pq, v_inner, converged_inner and residual <= tol, iters_taken, residual

    def _solve_competitive_inner() -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int, float, float, int
    ]:
        """Decentralized rational-expectations equilibrium where atomistic agents take Q(B, K, z) as given.

        In competitive equilibrium:
        1. Given aggregate asset price schedule Q(B, K, z) and aggregate borrowing policy B*(B, K, z)
           (which determines lump-sum Pigouvian tax rebates T(B, K, z) = tau_b(B, K, z) * B*(B, K, z)),
           atomistic agents face collateral constraint:
               b' + wc_col(k, z) <= kappa * Q(B, K, z) * k'
           (linear in k' rather than internalizing Q = 1 + phi * (k' - k) / k).
        2. Private agents take tomorrow's aggregate asset price schedule Q_{t+1} as independent of
           their individual debt choice b', so the uninternalized dynamic fire-sale externality
           wedge Psi(B, K, z) = beta * E[mu_{t+1} * kappa * K'_{t+2} * max(0, -dQ_{t+1}/dB')] >= 0
           is stripped from the private debt marginal valuation unless offset by Pigouvian debt_tax.
        3. Market clearing on the representative-agent diagonal (b, k) = (B, K) updates
           Q_target(B, K, z) = 1 + phi * (K'(B, K, z) - K) / K until convergence.
        """
        # Warm-start aggregate price schedule from the planner solution
        pb_init, pk_init, pc_init, pq_init, v_init, _, _, _ = _solve_inner(enforce_collateral=True)
        q_agg = pq_init.copy()
        b_agg = pb_init.copy()
        k_agg = pk_init.copy()
        v_comp = v_init.copy()
        debt_step_ce = max(float(b_grid[1] - b_grid[0]), 1e-12)
        cap_step_ce = max(float(k_grid[1] - k_grid[0]), 1e-12)
        tau_ce = 1e-4

        def _interp2d_bk(grid_3d: np.ndarray, b_pts: np.ndarray, k_pts: np.ndarray) -> np.ndarray:
            pos_b = np.clip((b_pts - b_grid[0]) / debt_step_ce, 0.0, float(n_b - 1))
            ib0 = np.minimum(np.floor(pos_b).astype(int), n_b - 2)
            wb = pos_b - ib0
            pos_k = np.clip((k_pts - k_grid[0]) / cap_step_ce, 0.0, float(n_k - 1))
            ik0 = np.minimum(np.floor(pos_k).astype(int), n_k - 2)
            wk = pos_k - ik0
            z_idx = np.broadcast_to(np.arange(n_z)[None, None, :], b_pts.shape) if b_pts.ndim == 3 else None
            if z_idx is not None:
                v00 = grid_3d[ib0, ik0, z_idx]
                v10 = grid_3d[ib0 + 1, ik0, z_idx]
                v01 = grid_3d[ib0, ik0 + 1, z_idx]
                v11 = grid_3d[ib0 + 1, ik0 + 1, z_idx]
                return (1.0 - wb) * ((1.0 - wk) * v00 + wk * v01) + wb * ((1.0 - wk) * v10 + wk * v11)
            raise ValueError("Expected 3D query arrays for bilinear interpolation")

        ce_price_err = float("inf")
        ce_converged = False
        outer_taken = 0
        total_vfi_iters = 0
        bellman_res = float("inf")
        cur_damp = ce_damp
        prev_dq: np.ndarray | None = None

        for outer in range(int(ce_max_outer)):
            outer_taken = outer + 1
            # Compute current shadow multiplier and uninternalized fire-sale price wedge dQ/dB <= 0
            # along the current aggregate schedule (q_agg, b_agg, k_agg):
            c_agg = np.empty((n_b, n_k, n_z), dtype=np.float64)
            for iz in range(n_z):
                y_raw = z_grid[iz] * (k_grid ** alpha)
                y_cur = wc_net_factor * y_raw
                for ik in range(n_k):
                    k_val = k_grid[ik]
                    k_n = k_agg[:, ik, iz]
                    inv = k_n - (1.0 - delta_k) * k_val + 0.5 * phi * (k_n - k_val) ** 2 / k_val
                    c_agg[:, ik, iz] = np.maximum(1e-8, y_cur[ik] - (1.0 + r_star) * b_grid + b_agg[:, ik, iz] - inv)
            up_agg = marg_u(c_agg)
            cap_agg = kappa_collateral * q_agg * k_agg
            wc_3d = wc_col_factor * (k_grid[None, :, None] ** alpha) * z_grid[None, None, :]
            slack_agg = (cap_agg - wc_3d) - b_agg
            bind_weight = np.clip(1.0 - np.maximum(0.0, slack_agg) / debt_step_ce, 0.0, 1.0) * (
                (cap_agg - wc_3d) < b_grid[-1] + 1e-8
            )
            # Expected next-period marginal utility E[u'(c_{t+1}) | z] interpolated smoothly at (b_agg, k_agg)
            e_up_grid = up_agg @ p_trans.T
            e_up_next = _interp2d_bk(e_up_grid, b_agg, k_agg)
            eff_up_agg = (1.0 - tax_schedule) * up_agg if tax_schedule is not None else up_agg
            lam_agg = eff_up_agg - beta * (1.0 + r_star) * e_up_next
            mu_agg = bind_weight * np.maximum(0.0, lam_agg)

            # Fire-sale pecuniary derivative -dQ/dB >= 0 on the debt grid
            dq_db = np.gradient(q_agg, b_grid, axis=0)
            neg_dq_db = np.maximum(0.0, -dq_db)
            ext_marg = mu_agg * kappa_collateral * k_agg * neg_dq_db  # (n_b, n_k, n_z)
            cum_ext = np.zeros_like(ext_marg)
            cum_ext[1:, :, :] = np.cumsum(
                0.5 * (ext_marg[:-1, :, :] + ext_marg[1:, :, :]) * np.diff(b_grid)[:, None, None],
                axis=0,
            )
            e_cum_ext = cum_ext @ p_trans.T  # (n_b, n_k, n_z)
            wedge_base_all = _interp2d_bk(e_cum_ext, b_agg, k_agg)  # (n_b, n_k, n_z)

            pb_new = np.zeros((n_b, n_k, n_z), dtype=np.float64)
            pk_new = np.zeros((n_b, n_k, n_z), dtype=np.float64)
            inner_cap = min(max_iter, 65)
            for it_in in range(inner_cap):
                total_vfi_iters += 1
                ev = v_comp @ p_trans.T
                v_new = np.zeros_like(v_comp)

                for iz in range(n_z):
                    y_raw = z_grid[iz] * (k_grid ** alpha)
                    y_cur = wc_net_factor * y_raw
                    wc_col = wc_col_factor * y_raw
                    for ik in range(n_k):
                        i_choices = i_mat[ik, k_next_idx]  # (n_choices,)
                        # Atomistic agent takes market asset price q_agg[ib, ik, iz] as GIVEN!
                        col_lim_ce = (
                            kappa_collateral * q_agg[:, ik, iz][:, None] * k_next_flat[None, :]
                            - wc_col[ik]
                        )
                        valid_col = col_lim_ce >= b_grid[0] - 1e-8
                        # Smoothly clamp debt candidates onto the continuous collateral ceiling max(b_0, col_lim_ce)
                        b_eff = np.minimum(b_next_flat[None, :], np.maximum(b_grid[0], col_lim_ce))
                        if tax_schedule is not None:
                            tau_vec = tax_schedule[:, ik, iz]
                            net_borrowing = (1.0 - tau_vec[:, None]) * b_eff + (
                                tau_vec * b_agg[:, ik, iz]
                            )[:, None]
                        else:
                            net_borrowing = b_eff
                        c_cand = (y_cur[ik] - i_choices)[None, :] - (1.0 + r_star) * b_grid[:, None] + net_borrowing
                        c_cand = np.where(valid_col, c_cand, -1.0)
                        if np.any(~np.any(c_cand > 0, axis=1)):
                            min_b_mask = b_next_idx == 0
                            c_fallback = (
                                (y_cur[ik] - i_choices)[None, :]
                                - (1.0 + r_star) * b_grid[:, None]
                                + net_borrowing
                            )
                            c_cand = np.where(valid_col | min_b_mask[None, :], c_fallback, -1.0)
                            if np.any(~np.any(c_cand > 0, axis=1)):
                                raise ValueError(
                                    "grid contains a state with no feasible consumption in competitive equilibrium"
                                )

                        # Linearly interpolate continuation value and externality wedge along continuous b_eff
                        pos_b = np.clip((b_eff - b_grid[0]) / debt_step_ce, 0.0, float(n_b - 1))
                        ib0 = np.minimum(np.floor(pos_b).astype(int), n_b - 2)
                        wb = pos_b - ib0
                        ev_eff = (1.0 - wb) * ev[ib0, k_next_idx[None, :], iz] + wb * ev[
                            ib0 + 1, k_next_idx[None, :], iz
                        ]
                        ecum_eff = (1.0 - wb) * e_cum_ext[ib0, k_next_idx[None, :], iz] + wb * e_cum_ext[
                            ib0 + 1, k_next_idx[None, :], iz
                        ]
                        wedge_base = wedge_base_all[:, ik, iz]
                        pecuniary_bonus = beta * (ecum_eff - wedge_base[:, None])
                        w_cand = u_func(c_cand) + beta * ev_eff + pecuniary_bonus

                        feas_mask = c_cand > 0.0
                        w_masked = np.where(feas_mask, w_cand, -np.inf)
                        w_max = np.max(w_masked, axis=1, keepdims=True)
                        exp_w = np.where(
                            feas_mask,
                            np.exp(np.clip((w_masked - w_max) / tau_ce, -500.0, 0.0)),
                            0.0,
                        )
                        sum_exp = np.sum(exp_w, axis=1, keepdims=True)
                        v_new[:, ik, iz] = (w_max + tau_ce * np.log(np.maximum(sum_exp, 1e-300))).squeeze(
                            axis=1
                        )
                        p_choice = exp_w / np.maximum(sum_exp, 1e-300)
                        pb_new[:, ik, iz] = np.sum(p_choice * b_eff, axis=1)
                        pk_new[:, ik, iz] = p_choice @ k_next_flat

                v_diff = float(np.max(np.abs(v_new - v_comp)))
                v_comp = v_new
                bellman_res = v_diff
                if v_diff < tol:
                    break

            q_implied = 1.0 + phi * (pk_new - k_grid[None, :, None]) / k_grid[None, :, None]

            dq = q_implied - q_agg
            price_diff = float(np.max(np.abs(dq)))
            pol_b_diff = float(np.max(np.abs(pb_new - b_agg)))
            ce_price_err = price_diff
            if price_diff <= max(tol * 2.0, 1e-6) and pol_b_diff <= max(tol * 5.0, 1e-6):
                q_agg = q_implied
                b_agg = pb_new
                k_agg = pk_new
                ce_converged = True
                break
            if prev_dq is not None:
                if float(np.sum(dq * prev_dq)) < 0.0:
                    cur_damp = max(0.10, cur_damp * 0.60)
                else:
                    cur_damp = min(ce_damp, cur_damp * 1.05)
            prev_dq = dq.copy()
            q_agg = (1.0 - cur_damp) * q_agg + cur_damp * q_implied
            b_agg = (1.0 - cur_damp) * b_agg + cur_damp * pb_new
            k_agg = (1.0 - cur_damp) * k_agg + cur_damp * pk_new

        # Finalize equilibrium quantities on the consistency diagonal (T_rebate == tau_b * b')
        pc_out = np.zeros((n_b, n_k, n_z), dtype=np.float64)
        pq_out = 1.0 + phi * (k_agg - k_grid[None, :, None]) / k_grid[None, :, None]
        for iz in range(n_z):
            y_cur = wc_net_factor * z_grid[iz] * (k_grid ** alpha)
            for ik in range(n_k):
                k_val = k_grid[ik]
                inv = k_agg[:, ik, iz] - (1.0 - delta_k) * k_val + 0.5 * phi * (k_agg[:, ik, iz] - k_val) ** 2 / k_val
                pc_out[:, ik, iz] = y_cur[ik] - (1.0 + r_star) * b_grid + b_agg[:, ik, iz] - inv
        return (
            b_agg,
            k_agg,
            pc_out,
            pq_out,
            v_comp,
            bool(ce_converged or ce_price_err <= 1e-4),
            total_vfi_iters,
            float(bellman_res),
            float(ce_price_err),
            outer_taken,
        )

    # Solve constrained model (planner or competitive decentralized equilibrium)
    ce_price_residual: float | None = None
    ce_outer_iters: int | None = None
    planner_ref_b: np.ndarray | None = None
    if equilibrium == "competitive":
        planner_ref_b, _, _, _, _, _, _, _ = _solve_inner(enforce_collateral=True)
        (
            pb_c, pk_c, pc_c, pq_c, v_c, conv_c, iters_c, residual_c, ce_price_residual, ce_outer_iters
        ) = _solve_competitive_inner()
    else:
        pb_c, pk_c, pc_c, pq_c, v_c, conv_c, iters_c, residual_c = _solve_inner(enforce_collateral=True)

    # Solve unconstrained model for amplification benchmark
    pb_u, pk_u, pc_u, pq_u, v_u, conv_u, _, residual_u = _solve_inner(enforce_collateral=False)

    # On a discrete debt grid, binding means the next higher debt node is
    # excluded by collateral, at the chosen capital. The Euler residual is
    # only a grid approximation to a multiplier, not an imposed positive value.
    wc_usage = (
        wc_col_factor * (k_grid[None, :, None] ** alpha) * z_grid[None, None, :]
        if wc_phi > 0.0
        else 0.0
    )
    capacity = kappa_collateral * pq_c * pk_c - wc_usage
    debt_step = b_grid[1] - b_grid[0]
    binding = (pb_c + debt_step > capacity + 1e-8) & (capacity < b_grid[-1] + 1e-8)
    mu_lambda = np.zeros((n_b, n_k, n_z), dtype=np.float64)
    euler_residual = np.zeros_like(mu_lambda)
    u_prime_c = marg_u(pc_c)

    for iz in range(n_z):
        for ik in range(n_k):
            for ib in range(n_b):
                b_next_val = pb_c[ib, ik, iz]
                k_next_val = pk_c[ib, ik, iz]
                ib_next = int(np.argmin(np.abs(b_grid - b_next_val)))
                ik_next = int(np.argmin(np.abs(k_grid - k_next_val)))
                eu_prime_next = float(np.dot(p_trans[iz], u_prime_c[ib_next, ik_next, :]))
                tau_here = float(tax_schedule[ib, ik, iz]) if tax_schedule is not None else 0.0
                lam = float((1.0 - tau_here) * u_prime_c[ib, ik, iz] - beta * (1.0 + r_star) * eu_prime_next)
                euler_residual[ib, ik, iz] = lam
                mu_lambda[ib, ik, iz] = max(0., lam) if binding[ib, ik, iz] else 0.

    metadata: dict[str, Any] = {
        "k_ss": k_ss,
        "model_scope": "illustrative_adjustment_cost_collateral_planner",
        "value_function": v_c,
        "bellman_residual": residual_c,
        "unconstrained_bellman_residual": residual_u,
        "unconstrained_converged": conv_u,
        "grid_binding_mask": binding,
        "collateral_slack": capacity - pb_c,
        "debt_euler_residual": euler_residual,
        "multiplier_interpretation": "positive_debt_euler_residual_at_grid_binding_states",
        "unconstrained_policy_b": pb_u,
        "unconstrained_policy_c": pc_u,
        "simulation_periods": 2500, "simulation_burn": 500, "simulation_seed": seed,
        "crisis_definition": "grid collateral binding, falling consumption and increasing current account",
        "amplification_definition": "ratio of mean mid-to-low-productivity consumption drops at identical simulated debt/capital states",
        "amplification_status": "undefined_zero_benchmark_response",
        "parameters": dict(beta=beta, gamma=gamma, r_star=r_star, alpha=alpha,
                            delta_k=delta_k, phi=phi, rho_z=rho_z, sigma_z=sigma_z,
                            m_tauchen=m_tauchen, tol=tol, max_iter=max_iter),
    }
    if backend != "numpy":
        metadata["backend"] = backend
    if equilibrium != "planner" or wc_phi > 0.0 or tax_schedule is not None:
        metadata["equilibrium"] = equilibrium
        metadata["working_capital_phi"] = wc_phi
        metadata["model_scope"] = (
            "competitive_decentralized_pecuniary_externality_mendoza"
            if equilibrium == "competitive"
            else "illustrative_adjustment_cost_collateral_planner_with_working_capital"
        )
        if ce_price_residual is not None:
            metadata["competitive_price_fixed_point_residual"] = ce_price_residual
            metadata["competitive_outer_iterations"] = ce_outer_iters
        if planner_ref_b is not None:
            overborrowing = pb_c - planner_ref_b
            metadata["planner_policy_b"] = planner_ref_b
            metadata["overborrowing_wedge"] = overborrowing
            metadata["mean_overborrowing_wedge"] = float(np.mean(overborrowing))
            metadata["max_overborrowing_wedge"] = float(np.max(overborrowing))
        if tax_schedule is not None:
            metadata["applied_debt_tax"] = tax_schedule

    result = SuddenStopResult(
        k_grid=k_grid,
        b_grid=b_grid,
        z_grid=z_grid,
        policy_k_prime=pk_c,
        policy_b_prime=pb_c,
        policy_c=pc_c,
        policy_q_asset=pq_c,
        collateral_binding_fraction=float(binding.mean()),
        multiplier_lambda=mu_lambda,
        policy_b=pb_c,
        policy_k=pk_c,
        asset_price_q=pq_c,
        kappa_collateral=kappa_collateral,
        crisis_probability=0.,
        amplification_ratio=float('nan'),
        converged=conv_c and conv_u,
        iterations=iters_c,
        p_trans=p_trans,
        metadata=metadata,
    )
    sample = _simulate_sudden_stop(result, 2500, seed).iloc[500:]
    crisis_probability = float(sample['crisis'].mean())
    mean_capacity = float(sample['collateral_capacity'].mean())
    mean_new_debt = float(sample['b_next'].mean())
    metadata.update(mean_debt=float(sample['b'].mean()), mean_new_debt=mean_new_debt,
                    mean_capital=float(sample['k'].mean()), mean_tobin_q=float(sample['tobin_q'].mean()),
                    mean_collateral_capacity=mean_capacity,
                    precautionary_buffer_pct=100 * (mean_capacity - mean_new_debt) / mean_capacity,
                    simulated_binding_frequency=float(sample['collateral_binding'].mean()))
    ib = np.searchsorted(b_grid, sample['b'].to_numpy())
    ik = np.searchsorted(k_grid, sample['k'].to_numpy())
    weights = np.bincount(ib * n_k + ik, minlength=n_b * n_k).reshape(n_b, n_k) / len(sample)
    mid, low = n_z // 2, 0
    drop_c = float(np.sum(weights * (pc_c[:, :, mid] - pc_c[:, :, low])))
    drop_u = float(np.sum(weights * (pc_u[:, :, mid] - pc_u[:, :, low])))
    metadata.update(amplification_weights=weights, constrained_consumption_drop=drop_c,
                    unconstrained_consumption_drop=drop_u,
                    amplification_productivity_states=[float(z_grid[mid]), float(z_grid[low])])
    amplification_ratio = float('nan')
    if drop_u > 1e-12 and result.converged:
        amplification_ratio = drop_c / drop_u
        metadata['amplification_status'] = 'computed'
    elif not result.converged:
        metadata['amplification_status'] = 'undefined_unconverged_model'
    elif drop_u < -1e-12:
        metadata['amplification_status'] = 'undefined_benchmark_consumption_increases'
    final_result = replace(result, crisis_probability=crisis_probability, amplification_ratio=amplification_ratio)
    if equilibrium != "planner" or wc_phi > 0.0 or tax_schedule is not None:
        tau_pigou = compute_pigouvian_debt_tax(final_result)
        metadata["pigouvian_debt_tax"] = tau_pigou
        metadata["mean_precautionary_pigouvian_tax"] = float(
            np.mean(tau_pigou[~binding]) if np.any(~binding) else np.mean(tau_pigou)
        )
    return final_result


def compute_pigouvian_debt_tax(result: SuddenStopResult) -> np.ndarray:
    """Compute the optimal Pigouvian macroprudential debt-tax schedule ``tau_b*(b, k, z) >= 0``.

    Follows Bianchi (2011) / Mendoza (2010) / Jeanne & Korinek (2010):
        tau_b*(b, k, z) = beta * E_{z'|z}[ mu(b', k', z') * kappa * k''(b', k', z')
                          * max(0, -dQ(b', k', z')/db' + wc_wedge(k', z')) ] / u'(c(b, k, z))
    which internalizes how marginal borrowing depresses tomorrow's Tobin's q and
    tightens tomorrow's collateral constraint in fire-sale states.
    """
    params = result.metadata.get("parameters", {})
    beta = float(params.get("beta", 0.96))
    gamma = float(params.get("gamma", 2.0))
    alpha = float(params.get("alpha", 0.32))
    r_star = float(params.get("r_star", 0.04))
    wc_phi = float(result.metadata.get("working_capital_phi", 0.0))

    b_grid = np.asarray(result.b_grid, dtype=np.float64)
    k_grid = np.asarray(result.k_grid, dtype=np.float64)
    z_grid = np.asarray(result.z_grid, dtype=np.float64)
    p_trans = np.asarray(result.p_trans, dtype=np.float64)
    q_sched = np.asarray(result.asset_price_q, dtype=np.float64)
    mu = np.asarray(result.multiplier_lambda, dtype=np.float64)
    pk = np.asarray(result.policy_k, dtype=np.float64)
    pb = np.asarray(result.policy_b, dtype=np.float64)
    pc = np.asarray(result.policy_c, dtype=np.float64)
    kappa = float(result.kappa_collateral)

    n_b, n_k, n_z = pb.shape
    dq_db = np.gradient(q_sched, b_grid, axis=0)
    neg_dq_db = np.maximum(0.0, -dq_db)
    # Also capture cross-capital fire-sale sensitivity when higher b' depresses k' and tomorrow's collateral:
    dq_dk = np.gradient(q_sched, k_grid, axis=1)
    dk_db = np.gradient(pk, b_grid, axis=0)
    indirect_q_drop = np.maximum(0.0, -dq_dk * dk_db)
    wc_col_factor = wc_phi * (1.0 + r_star) * (1.0 - alpha)
    dwc_dk = (
        wc_col_factor * alpha * (k_grid[None, :, None] ** (alpha - 1.0)) * z_grid[None, None, :]
        if wc_phi > 0.0
        else np.zeros_like(pk)
    )
    wc_effect = np.maximum(0.0, -dwc_dk * dk_db)

    # Marginal fire-sale collateral tightening per unit of inherited debt tomorrow
    pecuniary_severity = mu * (kappa * pk * (neg_dq_db + indirect_q_drop) + wc_effect)
    u_prime = np.maximum(pc, 1e-10) ** (-gamma)

    tau_star = np.zeros((n_b, n_k, n_z), dtype=np.float64)
    for iz in range(n_z):
        for ik in range(n_k):
            for ib in range(n_b):
                ib_n = int(np.argmin(np.abs(b_grid - pb[ib, ik, iz])))
                ik_n = int(np.argmin(np.abs(k_grid - pk[ib, ik, iz])))
                expected_wedge = float(np.dot(p_trans[iz], pecuniary_severity[ib_n, ik_n, :]))
                tau_star[ib, ik, iz] = min(0.95, max(0.0, beta * expected_wedge / float(u_prime[ib, ik, iz])))
    return tau_star


def _simulate_sudden_stop(result: SuddenStopResult, periods: int, seed: int) -> pd.DataFrame:
    """Shared path engine: crises and grid binding are distinct observations."""
    if isinstance(periods, bool) or int(periods) != periods or periods < 1:
        raise ValueError('periods must be a positive integer')
    rng = np.random.default_rng(seed)
    nb, nk, nz = len(result.b_grid), len(result.k_grid), len(result.z_grid)
    ib, ik, iz = nb // 4, nk // 2, nz // 2
    binding = result.metadata.get('grid_binding_mask')
    wc_phi = float(result.metadata.get('working_capital_phi', 0.0))
    params = result.metadata.get('parameters', {})
    alpha = float(params.get('alpha', 0.32))
    r_star = float(params.get('r_star', 0.04))
    wc_col_factor = wc_phi * (1.0 + r_star) * (1.0 - alpha)
    previous_c, previous_ca = None, None
    rows = []
    for t in range(periods):
        iz = int(rng.choice(nz, p=result.p_trans[iz]))
        state = (ib, ik, iz)
        b, k = float(result.b_grid[ib]), float(result.k_grid[ik])
        bp, kp = float(result.policy_b[state]), float(result.policy_k[state])
        c, q, multiplier = float(result.policy_c[state]), float(result.asset_price_q[state]), float(result.multiplier_lambda[state])
        z_val = float(result.z_grid[iz])
        wc_use = wc_col_factor * z_val * (k ** alpha) if wc_phi > 0.0 else 0.0
        capacity = result.kappa_collateral * q * kp - wc_use
        is_binding = bool(binding[state]) if binding is not None else bool(multiplier > 0)
        current_account = b - bp
        crisis = bool(is_binding and previous_c is not None and previous_ca is not None
                      and c < previous_c and current_account > previous_ca)
        rows.append(dict(period=t, z=float(result.z_grid[iz]), b=b, debt=b, b_next=bp,
                         k=k, k_next=kp, consumption=c, c=c, tobin_q=q,
                         multiplier=multiplier, multiplier_lambda=multiplier, crisis=crisis,
                         collateral_binding=is_binding, collateral_capacity=capacity,
                         collateral_slack=capacity - bp, current_account=current_account))
        previous_c, previous_ca = c, current_account
        ib, ik = int(np.searchsorted(result.b_grid, bp)), int(np.searchsorted(result.k_grid, kp))
    return pd.DataFrame(rows)

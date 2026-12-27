"""Compiled Numba hot kernels for DSGE Kalman filter/score & parallel SMC/Particle Filter.

Preserves puremacro's Pyodide 4-package import-core contract: ``numba`` is never
imported at module load time. ``@_bk.njit_fallback(cache=True)`` and
``@_njit_parallel_fallback(cache=True)`` defer compilation until first execution
and fall back transparently to pure NumPy/Python when ``numba`` is absent.
"""
from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

import puremacro._backend as _bk

# Bound to numba.prange lazily inside _njit_parallel_fallback right before compilation;
# remains built-in range when numba is unavailable (e.g. Pyodide).
prange: Any = range


def _njit_parallel_fallback(cache: bool = True):
    """Compile with ``numba.njit(parallel=True, cache=cache)`` lazily, or fallback cleanly."""
    def decorator(fn):
        compiled = None
        attempted = False

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            nonlocal compiled, attempted
            if not attempted:
                attempted = True
                if _bk.backend_available("numba"):
                    try:
                        import numba

                        globals()["prange"] = numba.prange
                        try:
                            compiled = numba.njit(parallel=True, cache=cache)(fn)
                        except Exception:
                            compiled = numba.njit(cache=cache)(fn)
                    except Exception:
                        compiled = None
            if compiled is not None:
                return compiled(*args, **kwargs)
            return fn(*args, **kwargs)

        wrapper.py_func = fn
        return wrapper

    return decorator


@_bk.njit_fallback(cache=True)
def kalman_filter_stationary_kernel(
    y: np.ndarray,
    Tm: np.ndarray,
    Z: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    RQR: np.ndarray,
    H: np.ndarray,
    a0: np.ndarray,
    P0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compiled time-invariant linear Gaussian Kalman filter recursion (supports NaN missing obs)."""
    T_obs, n = y.shape
    m = Tm.shape[0]
    a_pred = np.zeros((T_obs + 1, m), dtype=np.float64)
    P_pred = np.zeros((T_obs + 1, m, m), dtype=np.float64)
    a_filt = np.zeros((T_obs, m), dtype=np.float64)
    P_filt = np.zeros((T_obs, m, m), dtype=np.float64)
    innov = np.full((T_obs, n), np.nan, dtype=np.float64)
    F_arr = np.zeros((T_obs, n, n), dtype=np.float64)
    K_arr = np.zeros((T_obs, m, n), dtype=np.float64)

    a_pred[0] = a0
    P_pred[0] = P0
    loglik = 0.0
    log2pi = math.log(2.0 * math.pi)
    eye_n = np.eye(n, dtype=np.float64)

    for t in range(T_obs):
        a_t = a_pred[t]
        P_t = P_pred[t]
        y_t = y[t]

        n_obs = 0
        for k in range(n):
            if not math.isnan(y_t[k]):
                n_obs += 1

        if n_obs == 0:
            a_filt[t] = a_t
            P_filt[t] = P_t
            a_pred[t + 1] = Tm @ a_t + c
            P_pred[t + 1] = Tm @ P_t @ Tm.T + RQR
            continue

        if n_obs == n:
            v = y_t - (Z @ a_t) - d
            F = Z @ P_t @ Z.T + H
            # Use the same lower triangle as state_space.kalman_filter.
            min_diag = F[0, 0]
            for k in range(n):
                if F[k, k] < min_diag:
                    min_diag = F[k, k]
            if min_diag <= 0.0:
                F = F + 1e-10 * eye_n
            F_chol = np.linalg.cholesky(F)
            Zt_Pt = Z @ P_t.T
            P_Zt = Zt_Pt.T
            F_inv_v = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, v))
            F_inv_Zt = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, Zt_Pt))
            K = Tm @ F_inv_Zt.T

            a_filt[t] = a_t + P_Zt @ F_inv_v
            P_filt[t] = P_t - P_Zt @ F_inv_Zt
            a_pred[t + 1] = Tm @ a_t + c + K @ v
            P_pred[t + 1] = Tm @ P_t @ Tm.T + RQR - (Tm @ P_Zt) @ K.T
            innov[t] = v
            F_arr[t] = F
            K_arr[t] = K

            log_det = 0.0
            for k in range(n):
                log_det += 2.0 * math.log(F_chol[k, k])
            quad = 0.0
            for k in range(n):
                quad += v[k] * F_inv_v[k]
            loglik += -0.5 * (n * log2pi + log_det + quad)
        else:
            obs_idx = np.empty(n_obs, dtype=np.int64)
            pos = 0
            for k in range(n):
                if not math.isnan(y_t[k]):
                    obs_idx[pos] = k
                    pos += 1
            Z_sub = np.empty((n_obs, m), dtype=np.float64)
            d_sub = np.empty(n_obs, dtype=np.float64)
            y_sub = np.empty(n_obs, dtype=np.float64)
            H_sub = np.empty((n_obs, n_obs), dtype=np.float64)
            for i in range(n_obs):
                ri = obs_idx[i]
                y_sub[i] = y_t[ri]
                d_sub[i] = d[ri]
                for col in range(m):
                    Z_sub[i, col] = Z[ri, col]
                for j in range(n_obs):
                    H_sub[i, j] = H[ri, obs_idx[j]]

            v = y_sub - (Z_sub @ a_t) - d_sub
            F = Z_sub @ P_t @ Z_sub.T + H_sub
            # Use the same lower triangle as state_space.kalman_filter.
            F_chol = np.linalg.cholesky(F)
            Zt_Pt = Z_sub @ P_t.T
            P_Zt = Zt_Pt.T
            F_inv_v = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, v))
            F_inv_Zt = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, Zt_Pt))
            K = Tm @ F_inv_Zt.T

            a_filt[t] = a_t + P_Zt @ F_inv_v
            P_filt[t] = P_t - P_Zt @ F_inv_Zt
            a_pred[t + 1] = Tm @ a_t + c + K @ v
            P_pred[t + 1] = Tm @ P_t @ Tm.T + RQR - (Tm @ P_Zt) @ K.T

            for i in range(n_obs):
                ri = obs_idx[i]
                innov[t, ri] = v[i]
                for col in range(m):
                    K_arr[t, col, ri] = K[col, i]
                for j in range(n_obs):
                    F_arr[t, ri, obs_idx[j]] = F[i, j]

            log_det = 0.0
            quad = 0.0
            for i in range(n_obs):
                log_det += 2.0 * math.log(F_chol[i, i])
                quad += v[i] * F_inv_v[i]
            loglik += -0.5 * (n_obs * log2pi + log_det + quad)

    return a_pred, P_pred, a_filt, P_filt, innov, F_arr, K_arr, loglik


@_bk.njit_fallback(cache=True)
def kalman_loglik_stationary_kernel(
    y: np.ndarray,
    Tm: np.ndarray,
    Z: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    RQR: np.ndarray,
    H: np.ndarray,
    a0: np.ndarray,
    P0: np.ndarray,
    presample: int = 0,
) -> float:
    """Allocation-free compiled Kalman log-likelihood evaluation for SMC/MCMC draws."""
    T_obs, n = y.shape
    m = Tm.shape[0]
    a_t = a0.copy()
    P_t = P0.copy()
    loglik = 0.0
    log2pi = math.log(2.0 * math.pi)
    eye_n = np.eye(n, dtype=np.float64)

    for t in range(T_obs):
        y_t = y[t]
        n_obs = 0
        for k in range(n):
            if not math.isnan(y_t[k]):
                n_obs += 1

        if n_obs == 0:
            a_t = Tm @ a_t + c
            P_t = Tm @ P_t @ Tm.T + RQR
            continue

        if n_obs == n:
            v = y_t - (Z @ a_t) - d
            F = Z @ P_t @ Z.T + H
            # Use the same lower triangle as state_space.kalman_filter.
            for k in range(n):
                if F[k, k] <= 0.0:
                    F = F + 1e-10 * eye_n
                    break
            F_chol = np.linalg.cholesky(F)
            Zt_Pt = Z @ P_t.T
            P_Zt = Zt_Pt.T
            F_inv_v = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, v))
            F_inv_Zt = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, Zt_Pt))
            K = Tm @ F_inv_Zt.T

            a_t = Tm @ a_t + c + K @ v
            P_t = Tm @ P_t @ Tm.T + RQR - (Tm @ P_Zt) @ K.T

            if t >= presample:
                log_det = 0.0
                quad = 0.0
                for k in range(n):
                    log_det += 2.0 * math.log(F_chol[k, k])
                    quad += v[k] * F_inv_v[k]
                loglik += -0.5 * (n * log2pi + log_det + quad)
        else:
            obs_idx = np.empty(n_obs, dtype=np.int64)
            pos = 0
            for k in range(n):
                if not math.isnan(y_t[k]):
                    obs_idx[pos] = k
                    pos += 1
            Z_sub = np.empty((n_obs, m), dtype=np.float64)
            d_sub = np.empty(n_obs, dtype=np.float64)
            y_sub = np.empty(n_obs, dtype=np.float64)
            H_sub = np.empty((n_obs, n_obs), dtype=np.float64)
            for i in range(n_obs):
                ri = obs_idx[i]
                y_sub[i] = y_t[ri]
                d_sub[i] = d[ri]
                for col in range(m):
                    Z_sub[i, col] = Z[ri, col]
                for j in range(n_obs):
                    H_sub[i, j] = H[ri, obs_idx[j]]

            v = y_sub - (Z_sub @ a_t) - d_sub
            F = Z_sub @ P_t @ Z_sub.T + H_sub
            # Use the same lower triangle as state_space.kalman_filter.
            F_chol = np.linalg.cholesky(F)
            Zt_Pt = Z_sub @ P_t.T
            P_Zt = Zt_Pt.T
            F_inv_v = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, v))
            F_inv_Zt = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, Zt_Pt))
            K = Tm @ F_inv_Zt.T

            a_t = Tm @ a_t + c + K @ v
            P_t = Tm @ P_t @ Tm.T + RQR - (Tm @ P_Zt) @ K.T

            if t >= presample:
                log_det = 0.0
                quad = 0.0
                for i in range(n_obs):
                    log_det += 2.0 * math.log(F_chol[i, i])
                    quad += v[i] * F_inv_v[i]
                loglik += -0.5 * (n_obs * log2pi + log_det + quad)

    return loglik


@_bk.njit_fallback(cache=True)
def kalman_score_stationary_kernel(
    y: np.ndarray,
    T_mat: np.ndarray,
    Z_mat: np.ndarray,
    R_mat: np.ndarray,
    Q_mat: np.ndarray,
    H_mat: np.ndarray,
    c_vec: np.ndarray,
    d_vec: np.ndarray,
    a0: np.ndarray,
    P0: np.ndarray,
    dT_all: np.ndarray,
    dZ_all: np.ndarray,
    dR_all: np.ndarray,
    dQ_all: np.ndarray,
    dH_all: np.ndarray,
    dc_all: np.ndarray,
    dd_all: np.ndarray,
    da0_all: np.ndarray,
    dP0_all: np.ndarray,
    presample: int = 0,
) -> tuple[float, np.ndarray]:
    """Compiled single-pass forward Kalman log-likelihood and analytical score recursion."""
    T_obs, n_y = y.shape
    m = T_mat.shape[0]
    K = dT_all.shape[0]

    RQR = R_mat @ Q_mat @ R_mat.T
    dRQR_all = np.empty((K, m, m), dtype=np.float64)
    for j in range(K):
        dR_j = dR_all[j]
        dQ_j = dQ_all[j]
        dRQR_all[j] = dR_j @ Q_mat @ R_mat.T + R_mat @ dQ_j @ R_mat.T + R_mat @ Q_mat @ dR_j.T

    a_curr = a0.copy()
    P_curr = P0.copy()
    da_curr = da0_all.copy()
    dP_curr = dP0_all.copy()

    score = np.zeros(K, dtype=np.float64)
    loglik = 0.0
    log2pi = math.log(2.0 * math.pi)
    eye_ny = np.eye(n_y, dtype=np.float64)

    for t in range(T_obs):
        y_t = y[t]
        n_obs = 0
        for k in range(n_y):
            if math.isfinite(y_t[k]):
                n_obs += 1

        if n_obs == 0:
            a_next = T_mat @ a_curr + c_vec
            P_next = T_mat @ P_curr @ T_mat.T + RQR
            P_next = 0.5 * (P_next + P_next.T)
            for j in range(K):
                dT_j = dT_all[j]
                da_curr[j] = dT_j @ a_curr + T_mat @ da_curr[j] + dc_all[j]
                dP_j = (
                    dT_j @ P_curr @ T_mat.T
                    + T_mat @ dP_curr[j] @ T_mat.T
                    + T_mat @ P_curr @ dT_j.T
                    + dRQR_all[j]
                )
                dP_curr[j] = 0.5 * (dP_j + dP_j.T)
            a_curr = a_next
            P_curr = P_next
            continue

        if n_obs == n_y:
            v = y_t - (Z_mat @ a_curr) - d_vec
            F = Z_mat @ P_curr @ Z_mat.T + H_mat
            F = 0.5 * (F + F.T)
            for k in range(n_y):
                if F[k, k] <= 0.0:
                    F = F + 1e-10 * eye_ny
                    break
            F_chol = np.linalg.cholesky(F)
            log_det = 0.0
            for k in range(n_y):
                log_det += 2.0 * math.log(F_chol[k, k])
            F_inv_v = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, v))
            F_inv = np.linalg.inv(F)

            if t >= presample:
                quad = 0.0
                for k in range(n_y):
                    quad += v[k] * F_inv_v[k]
                loglik += -0.5 * (n_y * log2pi + log_det + quad)

            M_t = T_mat @ P_curr @ Z_mat.T
            K_t = M_t @ F_inv
            L_t = T_mat - K_t @ Z_mat

            for j in range(K):
                dT_j = dT_all[j]
                dZ_j = dZ_all[j]
                dH_j = dH_all[j]
                dc_j = dc_all[j]
                dd_j = dd_all[j]

                dv_j = -(dZ_j @ a_curr) - (Z_mat @ da_curr[j]) - dd_j
                dF_j = (
                    dZ_j @ P_curr @ Z_mat.T
                    + Z_mat @ dP_curr[j] @ Z_mat.T
                    + Z_mat @ P_curr @ dZ_j.T
                    + dH_j
                )
                dF_j = 0.5 * (dF_j + dF_j.T)

                if t >= presample:
                    tr_term = 0.0
                    for r in range(n_y):
                        for col in range(n_y):
                            tr_term += F_inv[r, col] * dF_j[r, col]
                    grad_v = 0.0
                    for r in range(n_y):
                        grad_v += dv_j[r] * F_inv_v[r]
                    grad_v *= 2.0
                    dF_Finvv = dF_j @ F_inv_v
                    grad_F = 0.0
                    for r in range(n_y):
                        grad_F += F_inv_v[r] * dF_Finvv[r]
                    score[j] += -0.5 * (tr_term + grad_v - grad_F)

                dM_j = dT_j @ P_curr @ Z_mat.T + T_mat @ dP_curr[j] @ Z_mat.T + T_mat @ P_curr @ dZ_j.T
                dK_j = (dM_j - K_t @ dF_j) @ F_inv
                dL_j = dT_j - dK_j @ Z_mat - K_t @ dZ_j

                da_curr[j] = dT_j @ a_curr + T_mat @ da_curr[j] + dc_j + dK_j @ v + K_t @ dv_j
                dP_next_j = (
                    dT_j @ P_curr @ L_t.T
                    + T_mat @ dP_curr[j] @ L_t.T
                    + T_mat @ P_curr @ dL_j.T
                    + dRQR_all[j]
                )
                dP_curr[j] = 0.5 * (dP_next_j + dP_next_j.T)

            a_curr = T_mat @ a_curr + c_vec + K_t @ v
            P_curr = T_mat @ P_curr @ L_t.T + RQR
            P_curr = 0.5 * (P_curr + P_curr.T)
        else:
            obs_idx = np.empty(n_obs, dtype=np.int64)
            pos = 0
            for k in range(n_y):
                if math.isfinite(y_t[k]):
                    obs_idx[pos] = k
                    pos += 1
            Z_t = np.empty((n_obs, m), dtype=np.float64)
            d_t = np.empty(n_obs, dtype=np.float64)
            y_obs = np.empty(n_obs, dtype=np.float64)
            H_t = np.empty((n_obs, n_obs), dtype=np.float64)
            for r in range(n_obs):
                ri = obs_idx[r]
                y_obs[r] = y_t[ri]
                d_t[r] = d_vec[ri]
                for col in range(m):
                    Z_t[r, col] = Z_mat[ri, col]
                for c2 in range(n_obs):
                    H_t[r, c2] = H_mat[ri, obs_idx[c2]]

            v = y_obs - (Z_t @ a_curr) - d_t
            F = Z_t @ P_curr @ Z_t.T + H_t
            F = 0.5 * (F + F.T)
            F_chol = np.linalg.cholesky(F)
            log_det = 0.0
            for r in range(n_obs):
                log_det += 2.0 * math.log(F_chol[r, r])
            F_inv_v = np.linalg.solve(F_chol.T, np.linalg.solve(F_chol, v))
            F_inv = np.linalg.inv(F)

            if t >= presample:
                quad = 0.0
                for r in range(n_obs):
                    quad += v[r] * F_inv_v[r]
                loglik += -0.5 * (n_obs * log2pi + log_det + quad)

            M_t = T_mat @ P_curr @ Z_t.T
            K_t = M_t @ F_inv
            L_t = T_mat - K_t @ Z_t

            for j in range(K):
                dT_j = dT_all[j]
                dZ_t = np.empty((n_obs, m), dtype=np.float64)
                dd_t = np.empty(n_obs, dtype=np.float64)
                dH_t = np.empty((n_obs, n_obs), dtype=np.float64)
                for r in range(n_obs):
                    ri = obs_idx[r]
                    dd_t[r] = dd_all[j, ri]
                    for col in range(m):
                        dZ_t[r, col] = dZ_all[j, ri, col]
                    for c2 in range(n_obs):
                        dH_t[r, c2] = dH_all[j, ri, obs_idx[c2]]

                dv_j = -(dZ_t @ a_curr) - (Z_t @ da_curr[j]) - dd_t
                dF_j = (
                    dZ_t @ P_curr @ Z_t.T
                    + Z_t @ dP_curr[j] @ Z_t.T
                    + Z_t @ P_curr @ dZ_t.T
                    + dH_t
                )
                dF_j = 0.5 * (dF_j + dF_j.T)

                if t >= presample:
                    tr_term = 0.0
                    for r in range(n_obs):
                        for col in range(n_obs):
                            tr_term += F_inv[r, col] * dF_j[r, col]
                    grad_v = 0.0
                    for r in range(n_obs):
                        grad_v += dv_j[r] * F_inv_v[r]
                    grad_v *= 2.0
                    dF_Finvv = dF_j @ F_inv_v
                    grad_F = 0.0
                    for r in range(n_obs):
                        grad_F += F_inv_v[r] * dF_Finvv[r]
                    score[j] += -0.5 * (tr_term + grad_v - grad_F)

                dM_j = dT_j @ P_curr @ Z_t.T + T_mat @ dP_curr[j] @ Z_t.T + T_mat @ P_curr @ dZ_t.T
                dK_j = (dM_j - K_t @ dF_j) @ F_inv
                dL_j = dT_j - dK_j @ Z_t - K_t @ dZ_t

                da_curr[j] = dT_j @ a_curr + T_mat @ da_curr[j] + dc_all[j] + dK_j @ v + K_t @ dv_j
                dP_next_j = (
                    dT_j @ P_curr @ L_t.T
                    + T_mat @ dP_curr[j] @ L_t.T
                    + T_mat @ P_curr @ dL_j.T
                    + dRQR_all[j]
                )
                dP_curr[j] = 0.5 * (dP_next_j + dP_next_j.T)

            a_curr = T_mat @ a_curr + c_vec + K_t @ v
            P_curr = T_mat @ P_curr @ L_t.T + RQR
            P_curr = 0.5 * (P_curr + P_curr.T)

    return loglik, score


@_bk.njit_fallback(cache=True)
def systematic_resample_kernel(weights: np.ndarray, u: float) -> np.ndarray:
    """Compiled O(N) systematic resampling sweep given uniform offset ``u ~ U[0, 1/N)``."""
    N = len(weights)
    if N <= 0:
        return np.empty(0, dtype=np.int64)
    if N == 1:
        return np.zeros(1, dtype=np.int64)

    total_w = 0.0
    for i in range(N):
        total_w += weights[i]
    cumsum = np.empty(N, dtype=np.float64)
    if total_w <= 0.0 or not math.isfinite(total_w):
        inv_n = 1.0 / N
        run = 0.0
        for i in range(N):
            run += inv_n
            cumsum[i] = run
    else:
        inv_tot = 1.0 / total_w
        run = 0.0
        for i in range(N):
            run += weights[i] * inv_tot
            cumsum[i] = run
    cumsum[N - 1] = 1.0

    indices = np.empty(N, dtype=np.int64)
    inv_N = 1.0 / N
    k = 0
    for i in range(N):
        target = u + i * inv_N
        while k < N - 1 and target > cumsum[k]:
            k += 1
        indices[i] = k
    return indices


@_bk.njit_fallback(cache=True)
def solve_adaptive_phi_kernel(
    phi_prev: float,
    log_liks: np.ndarray,
    weights_prev: np.ndarray,
    target_ess_ratio: float = 0.95,
    min_step: float = 1e-4,
) -> float:
    """Compiled 1D bisection for adaptive tempering schedule ``phi_n``."""
    if phi_prev >= 1.0 - 1e-7:
        return 1.0
    N = len(weights_prev)
    sum_w2 = 0.0
    for i in range(N):
        sum_w2 += weights_prev[i] * weights_prev[i]
    ess_prev = 1.0 / sum_w2
    target_ess = target_ess_ratio * ess_prev

    def _ess(phi_val: float) -> float:
        delta = phi_val - phi_prev
        v_max = -np.inf
        for i in range(N):
            vi = delta * log_liks[i]
            if vi > v_max:
                v_max = vi
        if not math.isfinite(v_max):
            return 1.0
        sum_w = 0.0
        for i in range(N):
            vi = delta * log_liks[i]
            sum_w += weights_prev[i] * math.exp(vi - v_max)
        if sum_w <= 0.0 or not math.isfinite(sum_w):
            return 1.0
        inv_sum = 1.0 / sum_w
        acc2 = 0.0
        for i in range(N):
            vi = delta * log_liks[i]
            wn = weights_prev[i] * math.exp(vi - v_max) * inv_sum
            acc2 += wn * wn
        return 1.0 / acc2

    if _ess(1.0) >= target_ess:
        return 1.0

    low = phi_prev + min_step
    if low > 1.0:
        low = 1.0
    high = 1.0
    for _ in range(50):
        mid = 0.5 * (low + high)
        if _ess(mid) - target_ess > 0.0:
            low = mid
        else:
            high = mid
        if (high - low) < 1e-6:
            break
    cand = 0.5 * (low + high)
    if cand < phi_prev + min_step:
        cand = phi_prev + min_step
    if cand > 1.0:
        cand = 1.0
    return cand


@_njit_parallel_fallback(cache=True)
def pf_step_order2_parallel_kernel(
    x1: np.ndarray,
    x2: np.ndarray,
    z_shocks: np.ndarray,
    L_Q: np.ndarray,
    G: np.ndarray,
    N_mat: np.ndarray,
    F: np.ndarray,
    L_mat: np.ndarray,
    H_xx: np.ndarray,
    G_xx: np.ndarray,
    H_xu: np.ndarray,
    G_xu: np.ndarray,
    H_uu: np.ndarray,
    G_uu: np.ndarray,
    H_ss: np.ndarray,
    G_ss: np.ndarray,
    ss_vec: np.ndarray,
    obs_indices: np.ndarray,
    y_obs: np.ndarray,
    inv_R: np.ndarray,
    const_log_density: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel ``prange`` particle propagation & Gaussian log-weight kernel for order-2 pruned DSGE."""
    M = x1.shape[0]
    n_x = x1.shape[1]
    n_y = F.shape[0]
    n_e = L_Q.shape[0]
    n_vars = n_x + n_y
    k_obs = len(obs_indices)

    x1_next = np.empty((M, n_x), dtype=np.float64)
    x2_next = np.empty((M, n_x), dtype=np.float64)
    V_particles = np.empty((M, n_vars), dtype=np.float64)
    log_w = np.empty(M, dtype=np.float64)
    e_all = np.empty((M, n_e), dtype=np.float64)

    for m in prange(M):
        # 1. Structural innovations e_t = L_Q @ z_shocks[m]
        for ie in range(n_e):
            acc_e = 0.0
            for je in range(n_e):
                acc_e += L_Q[ie, je] * z_shocks[m, je]
            e_all[m, ie] = acc_e

        # 2. First- and second-order states
        for ix in range(n_x):
            acc1 = 0.0
            acc2 = 0.5 * H_ss[ix]
            for jx in range(n_x):
                acc1 += G[ix, jx] * x1[m, jx]
                acc2 += G[ix, jx] * x2[m, jx]
            for ie in range(n_e):
                acc1 += N_mat[ix, ie] * e_all[m, ie]

            col = 0
            for j1 in range(n_x):
                x1_j1 = x1[m, j1]
                for j2 in range(n_x):
                    acc2 += 0.5 * H_xx[ix, col] * x1_j1 * x1[m, j2]
                    col += 1
            col = 0
            for j1 in range(n_x):
                x1_j1 = x1[m, j1]
                for ie in range(n_e):
                    acc2 += H_xu[ix, col] * x1_j1 * e_all[m, ie]
                    col += 1
            col = 0
            for ie1 in range(n_e):
                e1 = e_all[m, ie1]
                for ie2 in range(n_e):
                    acc2 += 0.5 * H_uu[ix, col] * e1 * e_all[m, ie2]
                    col += 1

            x1_next[m, ix] = acc1
            x2_next[m, ix] = acc2
            V_particles[m, ix] = acc1 + acc2 + ss_vec[ix]

        # 3. First- and second-order controls
        for iy in range(n_y):
            accy1 = 0.0
            accy2 = 0.5 * G_ss[iy]
            for jx in range(n_x):
                accy1 += F[iy, jx] * x1[m, jx]
                accy2 += F[iy, jx] * x2[m, jx]
            for ie in range(n_e):
                accy1 += L_mat[iy, ie] * e_all[m, ie]

            col = 0
            for j1 in range(n_x):
                x1_j1 = x1[m, j1]
                for j2 in range(n_x):
                    accy2 += 0.5 * G_xx[iy, col] * x1_j1 * x1[m, j2]
                    col += 1
            col = 0
            for j1 in range(n_x):
                x1_j1 = x1[m, j1]
                for ie in range(n_e):
                    accy2 += G_xu[iy, col] * x1_j1 * e_all[m, ie]
                    col += 1
            col = 0
            for ie1 in range(n_e):
                e1 = e_all[m, ie1]
                for ie2 in range(n_e):
                    accy2 += 0.5 * G_uu[iy, col] * e1 * e_all[m, ie2]
                    col += 1

            V_particles[m, n_x + iy] = accy1 + accy2 + ss_vec[n_x + iy]

        # 4. Gaussian observation log-density
        quad = 0.0
        for r1 in range(k_obs):
            res1 = y_obs[r1] - V_particles[m, obs_indices[r1]]
            acc_r = 0.0
            for r2 in range(k_obs):
                acc_r += inv_R[r1, r2] * (y_obs[r2] - V_particles[m, obs_indices[r2]])
            quad += res1 * acc_r
        log_w[m] = const_log_density - 0.5 * quad

    return x1_next, x2_next, V_particles, log_w


@_njit_parallel_fallback(cache=True)
def pf_step_order3_parallel_kernel(
    x1: np.ndarray,
    x2: np.ndarray,
    x3: np.ndarray,
    z_shocks: np.ndarray,
    L_Q: np.ndarray,
    G: np.ndarray,
    N_mat: np.ndarray,
    F: np.ndarray,
    L_mat: np.ndarray,
    H_xx: np.ndarray,
    G_xx: np.ndarray,
    H_xu: np.ndarray,
    G_xu: np.ndarray,
    H_uu: np.ndarray,
    G_uu: np.ndarray,
    H_ss: np.ndarray,
    G_ss: np.ndarray,
    H_xxx: np.ndarray,
    G_xxx: np.ndarray,
    H_xxu: np.ndarray,
    G_xxu: np.ndarray,
    H_xuu: np.ndarray,
    G_xuu: np.ndarray,
    H_uuu: np.ndarray,
    G_uuu: np.ndarray,
    H_x_ss: np.ndarray,
    G_x_ss: np.ndarray,
    H_u_ss: np.ndarray,
    G_u_ss: np.ndarray,
    ss_vec: np.ndarray,
    obs_indices: np.ndarray,
    y_obs: np.ndarray,
    inv_R: np.ndarray,
    const_log_density: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel ``prange`` particle propagation & Gaussian log-weight kernel for order-3 pruned DSGE."""
    M = x1.shape[0]
    n_x = x1.shape[1]
    n_y = F.shape[0]
    n_e = L_Q.shape[0]
    n_vars = n_x + n_y
    k_obs = len(obs_indices)
    inv6 = 1.0 / 6.0

    x1_next = np.empty((M, n_x), dtype=np.float64)
    x2_next = np.empty((M, n_x), dtype=np.float64)
    x3_next = np.empty((M, n_x), dtype=np.float64)
    V_particles = np.empty((M, n_vars), dtype=np.float64)
    log_w = np.empty(M, dtype=np.float64)

    for m in prange(M):
        e_m = np.empty(n_e, dtype=np.float64)
        for ie in range(n_e):
            acc_e = 0.0
            for je in range(n_e):
                acc_e += L_Q[ie, je] * z_shocks[m, je]
            e_m[ie] = acc_e

        for ix in range(n_x):
            acc1 = 0.0
            acc2 = 0.5 * H_ss[ix]
            acc3 = 0.0
            for jx in range(n_x):
                acc1 += G[ix, jx] * x1[m, jx]
                acc2 += G[ix, jx] * x2[m, jx]
                acc3 += G[ix, jx] * x3[m, jx] + 0.5 * H_x_ss[ix, jx] * x1[m, jx]
            for ie in range(n_e):
                acc1 += N_mat[ix, ie] * e_m[ie]
                acc3 += 0.5 * H_u_ss[ix, ie] * e_m[ie]

            col = 0
            for j1 in range(n_x):
                x1_1 = x1[m, j1]
                for j2 in range(n_x):
                    acc2 += 0.5 * H_xx[ix, col] * x1_1 * x1[m, j2]
                    acc3 += H_xx[ix, col] * x1_1 * x2[m, j2]
                    col += 1
            col = 0
            for j1 in range(n_x):
                x1_1 = x1[m, j1]
                x2_1 = x2[m, j1]
                for ie in range(n_e):
                    acc2 += H_xu[ix, col] * x1_1 * e_m[ie]
                    acc3 += H_xu[ix, col] * x2_1 * e_m[ie]
                    col += 1
            col = 0
            for ie1 in range(n_e):
                e1 = e_m[ie1]
                for ie2 in range(n_e):
                    acc2 += 0.5 * H_uu[ix, col] * e1 * e_m[ie2]
                    col += 1

            col = 0
            for j1 in range(n_x):
                for j2 in range(n_x):
                    p12 = x1[m, j1] * x1[m, j2]
                    for j3 in range(n_x):
                        acc3 += inv6 * H_xxx[ix, col] * p12 * x1[m, j3]
                        col += 1
            col = 0
            for j1 in range(n_x):
                for j2 in range(n_x):
                    p12 = x1[m, j1] * x1[m, j2]
                    for ie in range(n_e):
                        acc3 += 0.5 * H_xxu[ix, col] * p12 * e_m[ie]
                        col += 1
            col = 0
            for j1 in range(n_x):
                x1_1 = x1[m, j1]
                for ie1 in range(n_e):
                    for ie2 in range(n_e):
                        acc3 += 0.5 * H_xuu[ix, col] * x1_1 * e_m[ie1] * e_m[ie2]
                        col += 1
            col = 0
            for ie1 in range(n_e):
                for ie2 in range(n_e):
                    pe12 = e_m[ie1] * e_m[ie2]
                    for ie3 in range(n_e):
                        acc3 += inv6 * H_uuu[ix, col] * pe12 * e_m[ie3]
                        col += 1

            x1_next[m, ix] = acc1
            x2_next[m, ix] = acc2
            x3_next[m, ix] = acc3
            V_particles[m, ix] = acc1 + acc2 + acc3 + ss_vec[ix]

        for iy in range(n_y):
            accy1 = 0.0
            accy2 = 0.5 * G_ss[iy]
            accy3 = 0.0
            for jx in range(n_x):
                accy1 += F[iy, jx] * x1[m, jx]
                accy2 += F[iy, jx] * x2[m, jx]
                accy3 += F[iy, jx] * x3[m, jx] + 0.5 * G_x_ss[iy, jx] * x1[m, jx]
            for ie in range(n_e):
                accy1 += L_mat[iy, ie] * e_m[ie]
                accy3 += 0.5 * G_u_ss[iy, ie] * e_m[ie]

            col = 0
            for j1 in range(n_x):
                x1_1 = x1[m, j1]
                for j2 in range(n_x):
                    accy2 += 0.5 * G_xx[iy, col] * x1_1 * x1[m, j2]
                    accy3 += G_xx[iy, col] * x1_1 * x2[m, j2]
                    col += 1
            col = 0
            for j1 in range(n_x):
                x1_1 = x1[m, j1]
                x2_1 = x2[m, j1]
                for ie in range(n_e):
                    accy2 += G_xu[iy, col] * x1_1 * e_m[ie]
                    accy3 += G_xu[iy, col] * x2_1 * e_m[ie]
                    col += 1
            col = 0
            for ie1 in range(n_e):
                e1 = e_m[ie1]
                for ie2 in range(n_e):
                    accy2 += 0.5 * G_uu[iy, col] * e1 * e_m[ie2]
                    col += 1

            col = 0
            for j1 in range(n_x):
                for j2 in range(n_x):
                    p12 = x1[m, j1] * x1[m, j2]
                    for j3 in range(n_x):
                        accy3 += inv6 * G_xxx[iy, col] * p12 * x1[m, j3]
                        col += 1
            col = 0
            for j1 in range(n_x):
                for j2 in range(n_x):
                    p12 = x1[m, j1] * x1[m, j2]
                    for ie in range(n_e):
                        accy3 += 0.5 * G_xxu[iy, col] * p12 * e_m[ie]
                        col += 1
            col = 0
            for j1 in range(n_x):
                x1_1 = x1[m, j1]
                for ie1 in range(n_e):
                    for ie2 in range(n_e):
                        accy3 += 0.5 * G_xuu[iy, col] * x1_1 * e_m[ie1] * e_m[ie2]
                        col += 1
            col = 0
            for ie1 in range(n_e):
                for ie2 in range(n_e):
                    pe12 = e_m[ie1] * e_m[ie2]
                    for ie3 in range(n_e):
                        accy3 += inv6 * G_uuu[iy, col] * pe12 * e_m[ie3]
                        col += 1

            V_particles[m, n_x + iy] = accy1 + accy2 + accy3 + ss_vec[n_x + iy]

        quad = 0.0
        for r1 in range(k_obs):
            res1 = y_obs[r1] - V_particles[m, obs_indices[r1]]
            acc_r = 0.0
            for r2 in range(k_obs):
                acc_r += inv_R[r1, r2] * (y_obs[r2] - V_particles[m, obs_indices[r2]])
            quad += res1 * acc_r
        log_w[m] = const_log_density - 0.5 * quad

    return x1_next, x2_next, x3_next, V_particles, log_w


@_bk.njit_fallback(cache=True)
def pf_weight_update_kernel(
    log_w: np.ndarray,
    weights: np.ndarray,
    V_particles: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Compiled log-sum-exp particle weight update, filtered state mean, and ESS."""
    M, n_vars = V_particles.shape
    lw_w = np.empty(M, dtype=np.float64)
    max_lw = -np.inf
    for m in range(M):
        w_m = weights[m] if weights[m] > 1e-300 else 1e-300
        val = log_w[m] + math.log(w_m)
        lw_w[m] = val
        if val > max_lw:
            max_lw = val

    new_weights = np.empty(M, dtype=np.float64)
    if not math.isfinite(max_lw) or max_lw < -600.0:
        log_lik_incr = max_lw if max_lw > -100.0 else -100.0
        inv_m = 1.0 / M
        for m in range(M):
            new_weights[m] = inv_m
    else:
        sum_exp = 0.0
        for m in range(M):
            d_lw = lw_w[m] - max_lw
            if d_lw < -700.0:
                d_lw = -700.0
            elif d_lw > 50.0:
                d_lw = 50.0
            ew = math.exp(d_lw)
            new_weights[m] = ew
            sum_exp += ew
        if sum_exp <= 0.0 or not math.isfinite(sum_exp):
            log_lik_incr = max_lw
            inv_m = 1.0 / M
            for m in range(M):
                new_weights[m] = inv_m
        else:
            log_lik_incr = max_lw + math.log(sum_exp)
            inv_s = 1.0 / sum_exp
            for m in range(M):
                new_weights[m] *= inv_s

    filt_mean = np.zeros(n_vars, dtype=np.float64)
    sum_w2 = 0.0
    for m in range(M):
        wm = new_weights[m]
        sum_w2 += wm * wm
        for j in range(n_vars):
            filt_mean[j] += wm * V_particles[m, j]

    ess = 1.0 / sum_w2
    return log_lik_incr, new_weights, filt_mean, ess


@_njit_parallel_fallback(cache=True)
def rwmh_proposals_and_accept_kernel(
    particles: np.ndarray,
    ll_curr: np.ndarray,
    lp_curr: np.ndarray,
    z_step: np.ndarray,
    u_step: np.ndarray,
    L_prop: np.ndarray,
    prop_ll: np.ndarray,
    prop_lp: np.ndarray,
    phi_next: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compiled parallel RWMH Metropolis-Hastings accept/reject update for a single mutation step."""
    M, d = particles.shape
    new_particles = particles.copy()
    new_ll = ll_curr.copy()
    new_lp = lp_curr.copy()
    accepted = np.zeros(M, dtype=np.int64)

    for i in prange(M):
        p_lp = prop_lp[i]
        p_ll = prop_ll[i]
        if math.isfinite(p_lp) and math.isfinite(p_ll):
            curr_post = phi_next * ll_curr[i] + lp_curr[i]
            prop_post = phi_next * p_ll + p_lp
            log_alpha = prop_post - curr_post
            u_val = u_step[i] if u_step[i] > 1e-12 else 1e-12
            if math.log(u_val) < log_alpha:
                for j in range(d):
                    acc = particles[i, j]
                    for k in range(d):
                        acc += L_prop[j, k] * z_step[i, k]
                    new_particles[i, j] = acc
                new_ll[i] = p_ll
                new_lp[i] = p_lp
                accepted[i] = 1

    total_acc = 0
    for i in range(M):
        total_acc += accepted[i]
    return new_particles, new_ll, new_lp, int(total_acc)


__all__ = [
    "kalman_filter_stationary_kernel",
    "kalman_loglik_stationary_kernel",
    "kalman_score_stationary_kernel",
    "systematic_resample_kernel",
    "solve_adaptive_phi_kernel",
    "pf_step_order2_parallel_kernel",
    "pf_step_order3_parallel_kernel",
    "pf_weight_update_kernel",
    "rwmh_proposals_and_accept_kernel",
]

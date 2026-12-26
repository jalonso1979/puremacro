"""Compiled Numba and XP (MLX/CuPy) hot kernels for Sovereign Default & Sudden Stops.

Zero top-level accelerator imports (`numba`, `mlx`, `cupy`): CPU JIT kernels
compile lazily on first invocation via ``@_njit_kernel(cache=True)`` (with
transparent pure-NumPy fallback in Pyodide), while ``mlx`` / ``cupy`` array
contractions run through ``_bk.get_array_namespace`` followed by host ``float64``
verification and Bellman polishing so parity vs the NumPy oracle holds within
``<= 1e-12``.
"""
from __future__ import annotations

import functools
import math
import subprocess
import sys
import types
import warnings
from typing import Any

import numpy as np

import puremacro._backend as _bk

_KERNEL_REGISTRY: list[tuple[str, Any, dict[str, Any]]] = []
_COMPILED_CACHE: dict[str, Any] = {}
_COMPILE_ATTEMPTED = False
prange: Any = range


def _ensure_all_compiled() -> bool:
    global _COMPILE_ATTEMPTED
    if not _bk.backend_available("numba"):
        return False
    if _COMPILED_CACHE:
        return True
    if _COMPILE_ATTEMPTED:
        return False
    _COMPILE_ATTEMPTED = True
    try:
        import numba

        jit_globals = dict(globals())
        jit_globals["prange"] = numba.prange
        for name, fn, njit_kw in _KERNEL_REGISTRY:
            rebound = types.FunctionType(
                fn.__code__, jit_globals, fn.__name__, fn.__defaults__, fn.__closure__
            )
            kw = dict(njit_kw)
            try:
                disp = numba.njit(**kw)(rebound)
            except Exception:
                kw.pop("cache", None)
                try:
                    disp = numba.njit(**kw)(rebound)
                except Exception:
                    kw.pop("parallel", None)
                    disp = numba.njit(**kw)(rebound)
            _COMPILED_CACHE[name] = disp
            jit_globals[name] = disp
        return True
    except Exception:
        _COMPILED_CACHE.clear()
        return False


def _njit_kernel(**njit_kwargs: Any):
    def decorator(fn):
        name = fn.__name__
        _KERNEL_REGISTRY.append((name, fn, dict(njit_kwargs)))

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if _ensure_all_compiled():
                return _COMPILED_CACHE[name](*args, **kwargs)
            return fn(*args, **kwargs)

        wrapper.py_func = fn
        return wrapper

    return decorator


@_njit_kernel(cache=True)
def _crra_scalar(c: float, gamma: float) -> float:
    """CRRA utility with linear barrier at ``c <= 1e-6`` matching ``arellano._crra_utility``."""
    c_safe = c if c > 1e-6 else 1e-6
    if abs(gamma - 1.0) < 1e-4:
        val = math.log(c_safe)
    elif gamma == 2.0:
        val = -(1.0 / c_safe - 1.0)
    elif gamma == 1.5:
        val = -2.0 * (1.0 / math.sqrt(c_safe) - 1.0)
    else:
        val = (c_safe ** (1.0 - gamma) - 1.0) / (1.0 - gamma)
    if c <= 1e-6:
        return -1e12 + 1e6 * c
    return val


@_njit_kernel(cache=True)
def monotone_maximize_kernel(
    b_grid: np.ndarray,
    y_grid: np.ndarray,
    sorted_q: np.ndarray,
    sorted_b: np.ndarray,
    sorted_ev: np.ndarray,
    order: np.ndarray,
    beta: float,
    gamma: float,
    has_pen: bool,
    sorted_pen: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compiled O(n_b log n_b) Topkis divide-and-conquer repayment maximizer."""
    n_b, n_y = sorted_q.shape
    value = np.empty((n_b, n_y), dtype=np.float64)
    policy = np.empty((n_b, n_y), dtype=np.int64)

    cap = 4 * (n_b + 2)
    st_lo = np.empty(cap, dtype=np.int64)
    st_hi = np.empty(cap, dtype=np.int64)
    st_clo = np.empty(cap, dtype=np.int64)
    st_chi = np.empty(cap, dtype=np.int64)

    for j in range(n_y):
        yj = y_grid[j]
        sp = 0
        st_lo[sp] = 0
        st_hi[sp] = n_b - 1
        st_clo[sp] = 0
        st_chi[sp] = n_b - 1
        sp += 1

        while sp > 0:
            sp -= 1
            lo = st_lo[sp]
            hi = st_hi[sp]
            clo = st_clo[sp]
            chi = st_chi[sp]
            if lo > hi:
                continue
            mid = (lo + hi) // 2
            debt = n_b - 1 - mid
            w_row = yj - 1.0 * b_grid[debt]

            best = -np.inf
            best_col = clo
            for col in range(clo, chi + 1):
                c = w_row + sorted_q[col, j] * sorted_b[col, j]
                obj = _crra_scalar(c, gamma) + beta * sorted_ev[col, j]
                if has_pen:
                    obj = obj - sorted_pen[col, j]
                if obj > best:
                    best = obj
                    best_col = col
            # All-infeasible (-inf) tie: leftmost index clo wins just like np.minimum.reduceat
            value[debt, j] = best
            policy[debt, j] = order[best_col, j]

            if lo < mid:
                st_lo[sp] = lo
                st_hi[sp] = mid - 1
                st_clo[sp] = clo
                st_chi[sp] = best_col
                sp += 1
            if mid < hi:
                st_lo[sp] = mid + 1
                st_hi[sp] = hi
                st_clo[sp] = best_col
                st_chi[sp] = chi
                sp += 1

    return value, policy


@_njit_kernel(cache=True)
def _sort_proceeds_desc_stable(q: np.ndarray, b_grid: np.ndarray, order: np.ndarray) -> None:
    """In-place stable descending mergesort of ``q[:, j] * b_grid`` per column ``j``."""
    n_b, n_y = q.shape
    keys = np.empty(n_b, dtype=np.float64)
    tmp_idx = np.empty(n_b, dtype=np.int64)

    for j in range(n_y):
        for i in range(n_b):
            keys[i] = -(q[i, j] * b_grid[i])
            order[i, j] = i

        width = 1
        while width < n_b:
            left = 0
            while left < n_b:
                mid = left + width
                if mid > n_b:
                    mid = n_b
                right = left + 2 * width
                if right > n_b:
                    right = n_b
                p1 = left
                p2 = mid
                k = left
                while p1 < mid and p2 < right:
                    i1 = order[p1, j]
                    i2 = order[p2, j]
                    # <= preserves original index order on ties (stable sort)
                    if keys[i1] <= keys[i2]:
                        tmp_idx[k] = i1
                        p1 += 1
                    else:
                        tmp_idx[k] = i2
                        p2 += 1
                    k += 1
                while p1 < mid:
                    tmp_idx[k] = order[p1, j]
                    p1 += 1
                    k += 1
                while p2 < right:
                    tmp_idx[k] = order[p2, j]
                    p2 += 1
                    k += 1
                for m in range(left, right):
                    order[m, j] = tmp_idx[m]
                left += 2 * width
            width *= 2


@_njit_kernel(cache=True)
def _interp_zero_row(b_grid: np.ndarray, v_exp: np.ndarray, v_zero: np.ndarray) -> None:
    """Evaluate ``np.interp(0.0, b_grid, v_exp[:, j])`` for all ``j``."""
    n_b, n_y = v_exp.shape
    if 0.0 <= b_grid[0]:
        for j in range(n_y):
            v_zero[j] = v_exp[0, j]
        return
    if 0.0 >= b_grid[n_b - 1]:
        for j in range(n_y):
            v_zero[j] = v_exp[n_b - 1, j]
        return
    lo = 0
    hi = n_b - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if b_grid[mid] <= 0.0:
            lo = mid
        else:
            hi = mid
    if b_grid[lo] == 0.0:
        for j in range(n_y):
            v_zero[j] = v_exp[lo, j]
    elif b_grid[hi] == 0.0:
        for j in range(n_y):
            v_zero[j] = v_exp[hi, j]
    else:
        w = (0.0 - b_grid[lo]) / (b_grid[hi] - b_grid[lo])
        for j in range(n_y):
            v_zero[j] = v_exp[lo, j] + w * (v_exp[hi, j] - v_exp[lo, j])


@_njit_kernel(cache=True, parallel=True)
def arellano_short_term_bellman_kernel(
    b_grid: np.ndarray,
    p_trans: np.ndarray,
    resources: np.ndarray,
    resources_default: np.ndarray,
    beta: float,
    gamma: float,
    r_star: float,
    delta: float,
    kappa: float,
    sigma_eps: float,
    theta: float,
    tol: float,
    max_iter: int,
    damping: float,
    recovery_rate: float,
    howard_steps: int,
    enforce_monotonicity: bool,
    use_monotone: bool,
    v_rep_init: np.ndarray,
    v_def_init: np.ndarray,
    q_init: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool, int]:
    """Compiled short-term Arellano Bellman + Howard + bond-pricing fixed-point loop."""
    n_b = b_grid.shape[0]
    n_y = resources.shape[0]
    service_coeff = delta + (1.0 - delta) * kappa
    retention_coeff = 1.0 - delta
    q_rf = service_coeff / (r_star + delta)

    u_def = np.empty(n_y, dtype=np.float64)
    for j in range(n_y):
        u_def[j] = _crra_scalar(resources_default[j], gamma)

    v_rep = v_rep_init.copy()
    v_def = v_def_init.copy()
    q = q_init.copy()

    p_def = np.zeros((n_b, n_y), dtype=np.float64)
    v_exp = np.zeros((n_b, n_y), dtype=np.float64)
    ev = np.zeros((n_b, n_y), dtype=np.float64)
    v_rep_new = np.zeros((n_b, n_y), dtype=np.float64)
    v_def_new = np.zeros(n_y, dtype=np.float64)
    m_opt = np.zeros((n_b, n_y), dtype=np.int64)
    c_opt = np.zeros((n_b, n_y), dtype=np.float64)
    u_opt = np.zeros((n_b, n_y), dtype=np.float64)
    proceeds = np.zeros((n_b, n_y), dtype=np.float64)
    bev = np.zeros((n_b, n_y), dtype=np.float64)
    q_tomorrow = np.zeros((n_b, n_y), dtype=np.float64)
    payoff_tomorrow = np.zeros((n_b, n_y), dtype=np.float64)
    q_target = np.zeros((n_b, n_y), dtype=np.float64)
    v_zero = np.zeros(n_y, dtype=np.float64)

    order = np.zeros((n_b, n_y), dtype=np.int64)
    sorted_q = np.zeros((n_b, n_y), dtype=np.float64)
    sorted_b = np.zeros((n_b, n_y), dtype=np.float64)
    sorted_ev = np.zeros((n_b, n_y), dtype=np.float64)
    dummy_pen = np.zeros((1, 1), dtype=np.float64)
    v_exp_h = np.zeros((n_b, n_y), dtype=np.float64)
    ev_h = np.zeros((n_b, n_y), dtype=np.float64)

    converged = False
    residual = 1.0
    iteration = 0

    for it in range(max_iter):
        iteration = it + 1

        if sigma_eps == 0.0:
            for i in range(n_b):
                for j in range(n_y):
                    vr = v_rep[i, j]
                    vd = v_def[j]
                    p_def[i, j] = 1.0 if vd > vr else 0.0
                    v_exp[i, j] = vd if vd > vr else vr
        else:
            for i in range(n_b):
                for j in range(n_y):
                    vr = v_rep[i, j]
                    vd = v_def[j]
                    diff = (vr - vd) / sigma_eps
                    if diff < -60.0:
                        diff = -60.0
                    elif diff > 60.0:
                        diff = 60.0
                    p_def[i, j] = 1.0 / (1.0 + math.exp(diff))
                    a_s = vr / sigma_eps
                    b_s = vd / sigma_eps
                    mx = a_s if a_s >= b_s else b_s
                    v_exp[i, j] = sigma_eps * (mx + math.log(math.exp(a_s - mx) + math.exp(b_s - mx)))

        # ev = v_exp @ p_trans.T
        for i in range(n_b):
            for j in range(n_y):
                acc = 0.0
                for jp in range(n_y):
                    acc += v_exp[i, jp] * p_trans[j, jp]
                ev[i, j] = acc

        if use_monotone:
            min_c = np.inf
            for j in range(n_y):
                min_proc = np.inf
                for m in range(n_b):
                    pr = q[m, j] * b_grid[m]
                    if pr < min_proc:
                        min_proc = pr
                cand = (resources[j] - 1.0 * b_grid[n_b - 1]) + min_proc
                if cand < min_c:
                    min_c = cand
            if min_c <= 1e-6:
                raise ValueError("Candidate consumption reaches the 1e-6 utility barrier")

            _sort_proceeds_desc_stable(q, b_grid, order)
            for m in range(n_b):
                for j in range(n_y):
                    idx = order[m, j]
                    sorted_q[m, j] = q[idx, j]
                    sorted_b[m, j] = b_grid[idx]
                    sorted_ev[m, j] = ev[idx, j]
            v_rep_new, m_opt = monotone_maximize_kernel(
                b_grid, resources, sorted_q, sorted_b, sorted_ev, order, beta, gamma, False, dummy_pen
            )
            for i in range(n_b):
                bi = b_grid[i]
                for j in range(n_y):
                    m_idx = m_opt[i, j]
                    cij = (resources[j] - 1.0 * bi) + q[m_idx, j] * b_grid[m_idx]
                    c_opt[i, j] = cij
                    u_opt[i, j] = _crra_scalar(cij, gamma)
        else:
            for m in range(n_b):
                bm = b_grid[m]
                for j in range(n_y):
                    proceeds[m, j] = q[m, j] * bm
                    bev[m, j] = beta * ev[m, j]
            if retention_coeff == 0.0:
                for i in prange(n_b):
                    sb = service_coeff * b_grid[i]
                    for j in range(n_y):
                        base = resources[j] - sb
                        best = -np.inf
                        best_m = 0
                        best_c = 1e-4
                        for m in range(n_b):
                            c_val = base + proceeds[m, j]
                            w_val = _crra_scalar(c_val, gamma) + bev[m, j]
                            if w_val > best:
                                best = w_val
                                best_m = m
                                best_c = c_val
                        v_rep_new[i, j] = best
                        m_opt[i, j] = best_m
                        c_opt[i, j] = best_c
                        u_opt[i, j] = _crra_scalar(best_c, gamma)
            else:
                for i in prange(n_b):
                    bi = b_grid[i]
                    sb = service_coeff * bi
                    ret_b = retention_coeff * bi
                    for j in range(n_y):
                        base = resources[j] - sb
                        best = -np.inf
                        best_m = 0
                        best_c = 1e-4
                        for m in range(n_b):
                            c_val = base + q[m, j] * (b_grid[m] - ret_b)
                            w_val = _crra_scalar(c_val, gamma) + bev[m, j]
                            if w_val > best:
                                best = w_val
                                best_m = m
                                best_c = c_val
                        v_rep_new[i, j] = best
                        m_opt[i, j] = best_m
                        c_opt[i, j] = best_c
                        u_opt[i, j] = _crra_scalar(best_c, gamma)

        for _ in range(howard_steps):
            if sigma_eps == 0.0:
                for i in range(n_b):
                    for j in range(n_y):
                        vr = v_rep_new[i, j]
                        vd = v_def[j]
                        v_exp_h[i, j] = vd if vd > vr else vr
            else:
                for i in range(n_b):
                    for j in range(n_y):
                        a_s = v_rep_new[i, j] / sigma_eps
                        b_s = v_def[j] / sigma_eps
                        mx = a_s if a_s >= b_s else b_s
                        v_exp_h[i, j] = sigma_eps * (mx + math.log(math.exp(a_s - mx) + math.exp(b_s - mx)))
            for i in range(n_b):
                for j in range(n_y):
                    acc = 0.0
                    for jp in range(n_y):
                        acc += v_exp_h[i, jp] * p_trans[j, jp]
                    ev_h[i, j] = acc
            for i in range(n_b):
                for j in range(n_y):
                    m_idx = m_opt[i, j]
                    v_rep_new[i, j] = u_opt[i, j] + beta * ev_h[m_idx, j]

        for i in range(n_b):
            for j in range(n_y):
                q_tomorrow[i, j] = q[m_opt[i, j], j]

        _interp_zero_row(b_grid, v_exp, v_zero)
        for j in range(n_y):
            ev0_j = 0.0
            evd_j = 0.0
            for jp in range(n_y):
                p = p_trans[j, jp]
                ev0_j += v_zero[jp] * p
                evd_j += v_def[jp] * p
            v_def_new[j] = u_def[j] + beta * (theta * ev0_j + (1.0 - theta) * evd_j)

        for i in range(n_b):
            for j in range(n_y):
                pd_ij = p_def[i, j]
                payoff_tomorrow[i, j] = (1.0 - pd_ij) * (service_coeff + retention_coeff * q_tomorrow[i, j]) + pd_ij * recovery_rate

        inv_1pr = 1.0 / (1.0 + r_star)
        for i in range(n_b):
            for j in range(n_y):
                acc = 0.0
                for jp in range(n_y):
                    acc += payoff_tomorrow[i, jp] * p_trans[j, jp]
                qt = acc * inv_1pr
                if qt < 0.0:
                    qt = 0.0
                elif qt > q_rf:
                    qt = q_rf
                q_target[i, j] = qt

        if enforce_monotonicity:
            for j in range(n_y):
                run_min = q_target[0, j]
                for i in range(1, n_b):
                    if q_target[i, j] < run_min:
                        run_min = q_target[i, j]
                    else:
                        q_target[i, j] = run_min

        err_v = 0.0
        err_q = 0.0
        for i in range(n_b):
            for j in range(n_y):
                dv = abs(v_rep_new[i, j] - v_rep[i, j])
                if dv > err_v:
                    err_v = dv
                dq = abs(q_target[i, j] - q[i, j])
                if dq > err_q:
                    err_q = dq
        for j in range(n_y):
            dvd = abs(v_def_new[j] - v_def[j])
            if dvd > err_v:
                err_v = dvd

        residual = err_v if err_v >= err_q else err_q

        for i in range(n_b):
            for j in range(n_y):
                v_rep[i, j] = v_rep_new[i, j]
                q[i, j] = (1.0 - damping) * q[i, j] + damping * q_target[i, j]
        for j in range(n_y):
            v_def[j] = v_def_new[j]

        if residual < tol:
            converged = True
            break

    if sigma_eps == 0.0:
        for i in range(n_b):
            for j in range(n_y):
                vr = v_rep[i, j]
                vd = v_def[j]
                p_def[i, j] = 1.0 if vd > vr else 0.0
                v_exp[i, j] = vd if vd > vr else vr
    else:
        for i in range(n_b):
            for j in range(n_y):
                vr = v_rep[i, j]
                vd = v_def[j]
                diff = (vr - vd) / sigma_eps
                if diff < -60.0:
                    diff = -60.0
                elif diff > 60.0:
                    diff = 60.0
                p_def[i, j] = 1.0 / (1.0 + math.exp(diff))
                a_s = vr / sigma_eps
                b_s = vd / sigma_eps
                mx = a_s if a_s >= b_s else b_s
                v_exp[i, j] = sigma_eps * (mx + math.log(math.exp(a_s - mx) + math.exp(b_s - mx)))

    return v_rep, v_def, v_exp, q, p_def, m_opt, residual, converged, iteration


@_njit_kernel(cache=True)
def arellano_long_term_bellman_kernel(
    b_grid: np.ndarray,
    p_trans: np.ndarray,
    resources: np.ndarray,
    resources_default: np.ndarray,
    beta: float,
    gamma: float,
    r_star: float,
    delta: float,
    kappa: float,
    sigma_eps: float,
    theta: float,
    tol: float,
    max_iter: int,
    damping: float,
    recovery_rate: float,
    enforce_monotonicity: bool,
    v_rep_init: np.ndarray,
    v_def_init: np.ndarray,
    q_init: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool, int]:
    """Compiled long-term debt (``delta < 0.999``) smoothed quantal choice & pricing loop."""
    n_b = b_grid.shape[0]
    n_y = resources.shape[0]
    service_coeff = delta + (1.0 - delta) * kappa
    retention_coeff = 1.0 - delta
    q_rf = service_coeff / (r_star + delta)
    tau_b = sigma_eps / 2.0
    if tau_b < 1e-4:
        tau_b = 1e-4
    elif tau_b > 0.005:
        tau_b = 0.005

    u_def = np.empty(n_y, dtype=np.float64)
    for j in range(n_y):
        u_def[j] = _crra_scalar(resources_default[j], gamma)

    v_rep = v_rep_init.copy()
    v_def = v_def_init.copy()
    q = q_init.copy()

    p_def = np.zeros((n_b, n_y), dtype=np.float64)
    v_exp = np.zeros((n_b, n_y), dtype=np.float64)
    ev = np.zeros((n_b, n_y), dtype=np.float64)
    v_rep_new = np.zeros((n_b, n_y), dtype=np.float64)
    v_def_new = np.zeros(n_y, dtype=np.float64)
    m_opt = np.zeros((n_b, n_y), dtype=np.int64)
    q_tomorrow = np.zeros((n_b, n_y), dtype=np.float64)
    payoff_tomorrow = np.zeros((n_b, n_y), dtype=np.float64)
    q_target = np.zeros((n_b, n_y), dtype=np.float64)
    v_zero = np.zeros(n_y, dtype=np.float64)
    w_row = np.empty(n_b, dtype=np.float64)

    converged = False
    residual = 1.0
    iteration = 0

    for it in range(max_iter):
        iteration = it + 1

        if sigma_eps == 0.0:
            for i in range(n_b):
                for j in range(n_y):
                    vr = v_rep[i, j]
                    vd = v_def[j]
                    p_def[i, j] = 1.0 if vd > vr else 0.0
                    v_exp[i, j] = vd if vd > vr else vr
        else:
            for i in range(n_b):
                for j in range(n_y):
                    vr = v_rep[i, j]
                    vd = v_def[j]
                    diff = (vr - vd) / sigma_eps
                    if diff < -60.0:
                        diff = -60.0
                    elif diff > 60.0:
                        diff = 60.0
                    p_def[i, j] = 1.0 / (1.0 + math.exp(diff))
                    a_s = vr / sigma_eps
                    b_s = vd / sigma_eps
                    mx = a_s if a_s >= b_s else b_s
                    v_exp[i, j] = sigma_eps * (mx + math.log(math.exp(a_s - mx) + math.exp(b_s - mx)))

        for i in range(n_b):
            for j in range(n_y):
                acc = 0.0
                for jp in range(n_y):
                    acc += v_exp[i, jp] * p_trans[j, jp]
                ev[i, j] = acc

        for j in range(n_y):
            yj = resources[j]
            for i in range(n_b):
                bi = b_grid[i]
                base = yj - service_coeff * bi
                ret_b = retention_coeff * bi
                w_max = -np.inf
                best_m = 0
                for m in range(n_b):
                    c_val = base + q[m, j] * (b_grid[m] - ret_b)
                    wm = _crra_scalar(c_val, gamma) + beta * ev[m, j]
                    w_row[m] = wm
                    if wm > w_max:
                        w_max = wm
                        best_m = m
                m_opt[i, j] = best_m

                sum_exp = 0.0
                sum_vw = 0.0
                sum_qw = 0.0
                for m in range(n_b):
                    scaled = (w_row[m] - w_max) / tau_b
                    if scaled < -50.0:
                        scaled = -50.0
                    elif scaled > 50.0:
                        scaled = 50.0
                    ew = math.exp(scaled)
                    sum_exp += ew
                    sum_vw += ew * w_row[m]
                    sum_qw += ew * q[m, j]
                v_rep_new[i, j] = sum_vw / sum_exp
                q_tomorrow[i, j] = sum_qw / sum_exp

        _interp_zero_row(b_grid, v_exp, v_zero)
        for j in range(n_y):
            ev0_j = 0.0
            evd_j = 0.0
            for jp in range(n_y):
                p = p_trans[j, jp]
                ev0_j += v_zero[jp] * p
                evd_j += v_def[jp] * p
            v_def_new[j] = u_def[j] + beta * (theta * ev0_j + (1.0 - theta) * evd_j)

        for i in range(n_b):
            for j in range(n_y):
                pd_ij = p_def[i, j]
                payoff_tomorrow[i, j] = (1.0 - pd_ij) * (service_coeff + retention_coeff * q_tomorrow[i, j]) + pd_ij * recovery_rate

        inv_1pr = 1.0 / (1.0 + r_star)
        for i in range(n_b):
            for j in range(n_y):
                acc = 0.0
                for jp in range(n_y):
                    acc += payoff_tomorrow[i, jp] * p_trans[j, jp]
                qt = acc * inv_1pr
                if qt < 0.0:
                    qt = 0.0
                elif qt > q_rf:
                    qt = q_rf
                q_target[i, j] = qt

        if enforce_monotonicity:
            for j in range(n_y):
                run_min = q_target[0, j]
                for i in range(1, n_b):
                    if q_target[i, j] < run_min:
                        run_min = q_target[i, j]
                    else:
                        q_target[i, j] = run_min

        err_v = 0.0
        err_q = 0.0
        for i in range(n_b):
            for j in range(n_y):
                dv = abs(v_rep_new[i, j] - v_rep[i, j])
                if dv > err_v:
                    err_v = dv
                dq = abs(q_target[i, j] - q[i, j])
                if dq > err_q:
                    err_q = dq
        for j in range(n_y):
            dvd = abs(v_def_new[j] - v_def[j])
            if dvd > err_v:
                err_v = dvd

        residual = err_v if err_v >= err_q else err_q

        for i in range(n_b):
            for j in range(n_y):
                v_rep[i, j] = v_rep_new[i, j]
                q[i, j] = (1.0 - damping) * q[i, j] + damping * q_target[i, j]
        for j in range(n_y):
            v_def[j] = v_def_new[j]

        if residual < tol:
            converged = True
            break

    if sigma_eps == 0.0:
        for i in range(n_b):
            for j in range(n_y):
                vr = v_rep[i, j]
                vd = v_def[j]
                p_def[i, j] = 1.0 if vd > vr else 0.0
                v_exp[i, j] = vd if vd > vr else vr
    else:
        for i in range(n_b):
            for j in range(n_y):
                vr = v_rep[i, j]
                vd = v_def[j]
                diff = (vr - vd) / sigma_eps
                if diff < -60.0:
                    diff = -60.0
                elif diff > 60.0:
                    diff = 60.0
                p_def[i, j] = 1.0 / (1.0 + math.exp(diff))
                a_s = vr / sigma_eps
                b_s = vd / sigma_eps
                mx = a_s if a_s >= b_s else b_s
                v_exp[i, j] = sigma_eps * (mx + math.log(math.exp(a_s - mx) + math.exp(b_s - mx)))

    return v_rep, v_def, v_exp, q, p_def, m_opt, residual, converged, iteration


@_njit_kernel(cache=True)
def mendoza_vfi_kernel(
    b_grid: np.ndarray,
    k_grid: np.ndarray,
    z_grid: np.ndarray,
    p_trans: np.ndarray,
    i_mat: np.ndarray,
    collateral_limit: np.ndarray,
    beta: float,
    gamma: float,
    r_star: float,
    alpha: float,
    delta_k: float,
    phi: float,
    tol: float,
    max_iter: int,
    enforce_collateral: bool,
    v_init: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int, float]:
    """Compiled 3D ``(b, k, z)`` collateral VFI + Howard + independent residual audit."""
    n_b = len(b_grid)
    n_k = len(k_grid)
    n_z = len(z_grid)
    v_inner = v_init.copy()
    policy_b_idx = np.zeros((n_b, n_k, n_z), dtype=np.int64)
    policy_k_idx = np.zeros((n_b, n_k, n_z), dtype=np.int64)
    u_opt = np.zeros((n_b, n_k, n_z), dtype=np.float64)
    ev = np.zeros((n_b, n_k, n_z), dtype=np.float64)
    v_new = np.zeros((n_b, n_k, n_z), dtype=np.float64)
    ev_h = np.zeros((n_b, n_k, n_z), dtype=np.float64)

    R_star = 1.0 + r_star
    is_log = gamma == 1.0
    converged_inner = False
    iters_taken = 0

    for it in range(max_iter):
        iters_taken = it + 1
        for ib in range(n_b):
            for ik in range(n_k):
                for iz in range(n_z):
                    acc = 0.0
                    for jz in range(n_z):
                        acc += v_inner[ib, ik, jz] * p_trans[iz, jz]
                    ev[ib, ik, iz] = acc

        diff = 0.0
        for iz in range(n_z):
            z_val = z_grid[iz]
            for ik in range(n_k):
                y_val = z_val * (k_grid[ik] ** alpha)
                for ib in range(n_b):
                    debt_service = R_star * b_grid[ib]
                    best = -np.inf
                    best_jb = 0
                    best_jk = 0
                    best_u = -np.inf
                    any_pos = False

                    for jb in range(n_b):
                        bn = b_grid[jb]
                        for jk in range(n_k):
                            if enforce_collateral and bn > collateral_limit[ik, jk] + 1e-8:
                                continue
                            c_val = (y_val - i_mat[ik, jk]) - debt_service + bn
                            if c_val > 0.0:
                                any_pos = True
                                if is_log:
                                    u_val = math.log(c_val)
                                else:
                                    u_val = (c_val ** (1.0 - gamma) - 1.0) / (1.0 - gamma)
                                w_val = u_val + beta * ev[jb, jk, iz]
                                if w_val > best:
                                    best = w_val
                                    best_jb = jb
                                    best_jk = jk
                                    best_u = u_val

                    if not any_pos:
                        raise ValueError("grid contains a state with no feasible consumption and collateral choice")
                    v_new[ib, ik, iz] = best
                    policy_b_idx[ib, ik, iz] = best_jb
                    policy_k_idx[ib, ik, iz] = best_jk
                    u_opt[ib, ik, iz] = best_u
                    d_abs = abs(best - v_inner[ib, ik, iz])
                    if d_abs > diff:
                        diff = d_abs

        for ib in range(n_b):
            for ik in range(n_k):
                for iz in range(n_z):
                    v_inner[ib, ik, iz] = v_new[ib, ik, iz]

        if diff < tol:
            converged_inner = True
            break

        for _ in range(15):
            for ib in range(n_b):
                for ik in range(n_k):
                    for iz in range(n_z):
                        acc = 0.0
                        for jz in range(n_z):
                            acc += v_inner[ib, ik, jz] * p_trans[iz, jz]
                        ev_h[ib, ik, iz] = acc
            for ib in range(n_b):
                for ik in range(n_k):
                    for iz in range(n_z):
                        jb = policy_b_idx[ib, ik, iz]
                        jk = policy_k_idx[ib, ik, iz]
                        v_inner[ib, ik, iz] = u_opt[ib, ik, iz] + beta * ev_h[jb, jk, iz]

    pb = np.empty((n_b, n_k, n_z), dtype=np.float64)
    pk = np.empty((n_b, n_k, n_z), dtype=np.float64)
    pc = np.empty((n_b, n_k, n_z), dtype=np.float64)
    pq = np.empty((n_b, n_k, n_z), dtype=np.float64)

    for iz in range(n_z):
        z_val = z_grid[iz]
        for ik in range(n_k):
            k_val = k_grid[ik]
            y_val = z_val * (k_val ** alpha)
            for ib in range(n_b):
                jb = policy_b_idx[ib, ik, iz]
                jk = policy_k_idx[ib, ik, iz]
                b_next_val = b_grid[jb]
                k_next_val = k_grid[jk]
                inv = k_next_val - (1.0 - delta_k) * k_val + 0.5 * phi * ((k_next_val - k_val) ** 2) / k_val
                q_val = 1.0 + phi * (k_next_val - k_val) / k_val
                c_val = y_val - R_star * b_grid[ib] + b_next_val - inv
                pb[ib, ik, iz] = b_next_val
                pk[ib, ik, iz] = k_next_val
                pc[ib, ik, iz] = c_val
                pq[ib, ik, iz] = q_val

    # Independent final Bellman residual evaluation
    for ib in range(n_b):
        for ik in range(n_k):
            for iz in range(n_z):
                acc = 0.0
                for jz in range(n_z):
                    acc += v_inner[ib, ik, jz] * p_trans[iz, jz]
                ev[ib, ik, iz] = acc

    residual = 0.0
    for iz in range(n_z):
        z_val = z_grid[iz]
        for ik in range(n_k):
            y_val = z_val * (k_grid[ik] ** alpha)
            for ib in range(n_b):
                debt_service = R_star * b_grid[ib]
                best = -np.inf
                for jb in range(n_b):
                    bn = b_grid[jb]
                    for jk in range(n_k):
                        if enforce_collateral and bn > collateral_limit[ik, jk] + 1e-8:
                            continue
                        c_val = (y_val - i_mat[ik, jk]) - debt_service + bn
                        if c_val > 0.0:
                            if is_log:
                                u_val = math.log(c_val)
                            else:
                                u_val = (c_val ** (1.0 - gamma) - 1.0) / (1.0 - gamma)
                            w_val = u_val + beta * ev[jb, jk, iz]
                            if w_val > best:
                                best = w_val
                gap = abs(best - v_inner[ib, ik, iz])
                if gap > residual:
                    residual = gap

    return pb, pk, pc, pq, v_inner, bool(converged_inner and residual <= tol), iters_taken, residual


@functools.lru_cache(maxsize=1)
def _mlx_runtime_usable() -> bool:
    """Probe MLX Metal initialization in a child process to avoid host SIGABRT in sandboxes."""
    if not _bk.backend_available("mlx"):
        return False
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import mlx.core as mx; mx.eval(mx.array([1.0]))"],
            capture_output=True,
            timeout=15,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def solve_arellano_xp(
    *,
    backend: str,
    b_grid: np.ndarray,
    p_trans: np.ndarray,
    resources: np.ndarray,
    resources_default: np.ndarray,
    beta: float,
    gamma: float,
    r_star: float,
    delta: float,
    kappa: float,
    sigma_eps: float,
    theta: float,
    tol: float,
    max_iter: int,
    damping: float,
    recovery_rate: float,
    howard_steps: int,
    enforce_monotonicity: bool,
    use_monotone: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, bool, int]:
    """Batched GPU (``mlx`` / ``cupy``) sovereign contraction + float64 host verification/polish."""
    if (
        backend == "mlx"
        and _bk.get_array_namespace.__module__ == "puremacro._backend"
        and not _mlx_runtime_usable()
    ):
        warnings.warn(
            "MLX Metal device unavailable in current environment; falling back to float64 Bellman kernel.",
            RuntimeWarning,
            stacklevel=2,
        )
        service_coeff = delta + (1.0 - delta) * kappa
        q_rf = service_coeff / (r_star + delta)
        u_def0 = np.array([_crra_scalar(float(yd), gamma) for yd in resources_default], dtype=np.float64)
        v_def0 = u_def0 / (1.0 - beta)
        c_init0 = np.maximum(1e-4, resources[None, :] - service_coeff * b_grid[:, None])
        u_init0 = np.vectorize(lambda x: _crra_scalar(float(x), gamma))(c_init0)
        v_rep0 = u_init0 / (1.0 - beta)
        q0 = np.full((b_grid.shape[0], resources.shape[0]), q_rf, dtype=np.float64)
        if delta < 0.999:
            return arellano_long_term_bellman_kernel(
                b_grid, p_trans, resources, resources_default,
                beta, gamma, r_star, delta, kappa, sigma_eps, theta,
                tol, max_iter, damping, recovery_rate, enforce_monotonicity,
                v_rep0, v_def0, q0,
            )
        return arellano_short_term_bellman_kernel(
            b_grid, p_trans, resources, resources_default,
            beta, gamma, r_star, delta, kappa, sigma_eps, theta,
            tol, max_iter, damping, recovery_rate, howard_steps,
            enforce_monotonicity, use_monotone,
            v_rep0, v_def0, q0,
        )
    xp = _bk.get_array_namespace(backend)
    is_f32 = backend == "mlx"
    xp_tol = max(float(tol), 2e-5) if is_f32 else float(tol)
    zero_idx = int(np.argmin(np.abs(b_grid)))

    service_coeff = delta + (1.0 - delta) * kappa
    retention_coeff = 1.0 - delta
    q_rf = service_coeff / (r_star + delta)
    tau_b = min(0.005, max(1e-4, sigma_eps / 2.0))

    b_xp = xp.array(b_grid.astype(np.float32 if is_f32 else np.float64))
    P_xp = xp.array(p_trans.astype(np.float32 if is_f32 else np.float64))
    y_xp = xp.array(resources.astype(np.float32 if is_f32 else np.float64))
    yd_xp = xp.array(resources_default.astype(np.float32 if is_f32 else np.float64))

    def u_xp(c_arr: Any) -> Any:
        c_safe = xp.maximum(c_arr, 1e-6)
        if abs(gamma - 1.0) < 1e-4:
            val = xp.log(c_safe)
        else:
            val = (xp.power(c_safe, 1.0 - gamma) - 1.0) / (1.0 - gamma)
        return xp.where(c_arr <= 1e-6, -1e9 + 1e5 * c_arr, val)

    u_def_xp = u_xp(yd_xp)
    v_def_xp = u_def_xp / (1.0 - beta)
    c_init_xp = xp.maximum(1e-4, y_xp[None, :] - service_coeff * b_xp[:, None])
    v_rep_xp = u_xp(c_init_xp) / (1.0 - beta)
    q_xp = xp.full((b_grid.shape[0], resources.shape[0]), q_rf, dtype=b_xp.dtype)

    b_cur = b_xp[:, None, None]
    b_next = b_xp[None, :, None]
    y_cur = y_xp[None, None, :]

    xp_iters = min(max_iter, 1500)
    taken_xp = 0
    for it in range(xp_iters):
        taken_xp = it + 1
        if sigma_eps == 0.0:
            p_def_xp = xp.where(v_def_xp[None, :] > v_rep_xp, 1.0, 0.0)
            v_exp_xp = xp.maximum(v_rep_xp, v_def_xp[None, :])
        else:
            diff_xp = xp.clip((v_rep_xp - v_def_xp[None, :]) / sigma_eps, -40.0, 40.0)
            p_def_xp = 1.0 / (1.0 + xp.exp(diff_xp))
            mx = xp.maximum(v_rep_xp / sigma_eps, v_def_xp[None, :] / sigma_eps)
            v_exp_xp = sigma_eps * (
                mx + xp.log(xp.exp(v_rep_xp / sigma_eps - mx) + xp.exp(v_def_xp[None, :] / sigma_eps - mx))
            )

        ev_xp = v_exp_xp @ P_xp.T
        c_tensor = y_cur - service_coeff * b_cur + q_xp[None, :, :] * (b_next - retention_coeff * b_cur)
        w_tensor = u_xp(c_tensor) + beta * ev_xp[None, :, :]

        if delta < 0.999:
            w_max = xp.max(w_tensor, axis=1, keepdims=True)
            exp_w = xp.exp(xp.clip((w_tensor - w_max) / tau_b, -40.0, 40.0))
            prob_b = exp_w / xp.sum(exp_w, axis=1, keepdims=True)
            v_rep_new = xp.sum(prob_b * w_tensor, axis=1)
            q_tom = xp.sum(prob_b * q_xp[None, :, :], axis=1)
        else:
            m_opt_xp = xp.argmax(w_tensor, axis=1)
            v_rep_new = xp.max(w_tensor, axis=1)
            q_tom = xp.take_along_axis(q_xp, m_opt_xp, axis=0)

        v_zero_xp = v_exp_xp[zero_idx, :]
        ev0_xp = v_zero_xp @ P_xp.T
        v_def_new = u_def_xp + beta * (theta * ev0_xp + (1.0 - theta) * (v_def_xp @ P_xp.T))

        payoff_xp = (1.0 - p_def_xp) * (service_coeff + retention_coeff * q_tom) + p_def_xp * recovery_rate
        q_target_xp = xp.clip((payoff_xp @ P_xp.T) / (1.0 + r_star), 0.0, q_rf)

        err_v = float(
            max(
                float(_bk.to_numpy(xp.max(xp.abs(v_rep_new - v_rep_xp)))),
                float(_bk.to_numpy(xp.max(xp.abs(v_def_new - v_def_xp)))),
            )
        )
        err_q = float(_bk.to_numpy(xp.max(xp.abs(q_target_xp - q_xp))))
        v_rep_xp = v_rep_new
        v_def_xp = v_def_new
        q_xp = (1.0 - damping) * q_xp + damping * q_target_xp
        if max(err_v, err_q) < xp_tol:
            break

    # Float64 host verification & exact Bellman fixed-point polish
    v_rep_64 = np.asarray(_bk.to_numpy(v_rep_xp), dtype=np.float64)
    v_def_64 = np.asarray(_bk.to_numpy(v_def_xp), dtype=np.float64)
    q_64 = np.asarray(_bk.to_numpy(q_xp), dtype=np.float64)
    if enforce_monotonicity:
        q_64 = np.minimum.accumulate(q_64, axis=0)

    rem_iters = max(250, max_iter - taken_xp)
    polish_tol = min(float(tol) * 1e-3, 1e-14)
    if delta < 0.999:
        vr, vd, ve, qf, pdf, mopt, res, conv, it_pol = arellano_long_term_bellman_kernel(
            b_grid, p_trans, resources, resources_default,
            beta, gamma, r_star, delta, kappa, sigma_eps, theta,
            polish_tol, rem_iters, damping, recovery_rate, enforce_monotonicity,
            v_rep_64, v_def_64, q_64,
        )
    else:
        vr, vd, ve, qf, pdf, mopt, res, conv, it_pol = arellano_short_term_bellman_kernel(
            b_grid, p_trans, resources, resources_default,
            beta, gamma, r_star, delta, kappa, sigma_eps, theta,
            polish_tol, rem_iters, damping, recovery_rate, howard_steps,
            enforce_monotonicity, use_monotone,
            v_rep_64, v_def_64, q_64,
        )
    return vr, vd, ve, qf, pdf, mopt, res, bool(conv or res <= tol), taken_xp + it_pol


def solve_mendoza_xp(
    *,
    backend: str,
    b_grid: np.ndarray,
    k_grid: np.ndarray,
    z_grid: np.ndarray,
    p_trans: np.ndarray,
    i_mat: np.ndarray,
    collateral_limit: np.ndarray,
    beta: float,
    gamma: float,
    r_star: float,
    alpha: float,
    delta_k: float,
    phi: float,
    tol: float,
    max_iter: int,
    enforce_collateral: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int, float]:
    """Batched GPU (``mlx`` / ``cupy``) 3D collateral VFI + float64 host verification/polish."""
    if (
        backend == "mlx"
        and _bk.get_array_namespace.__module__ == "puremacro._backend"
        and not _mlx_runtime_usable()
    ):
        warnings.warn(
            "MLX Metal device unavailable in current environment; falling back to float64 Mendoza VFI kernel.",
            RuntimeWarning,
            stacklevel=2,
        )
        v0 = np.zeros((len(b_grid), len(k_grid), len(z_grid)), dtype=np.float64)
        return mendoza_vfi_kernel(
            b_grid, k_grid, z_grid, p_trans, i_mat, collateral_limit,
            beta, gamma, r_star, alpha, delta_k, phi,
            tol, max_iter, enforce_collateral, v0,
        )
    xp = _bk.get_array_namespace(backend)
    is_f32 = backend == "mlx"
    dt = np.float32 if is_f32 else np.float64
    xp_tol = max(float(tol), 2e-5) if is_f32 else float(tol)

    n_b, n_k, n_z = len(b_grid), len(k_grid), len(z_grid)
    n_choices = n_b * n_k
    b_next_flat = np.repeat(b_grid, n_k)
    k_next_idx = np.tile(np.arange(n_k), n_b)
    b_next_idx = np.repeat(np.arange(n_b), n_k)

    # Prebuild static 4D consumption tensor (n_b, n_k, n_z, n_choices) once in float64 -> device
    y_mat = (k_grid[:, None] ** alpha) * z_grid[None, :]  # (n_k, n_z)
    c_4d = (
        y_mat[None, :, :, None]
        - i_mat[None, :, None, k_next_idx]
        - (1.0 + r_star) * b_grid[:, None, None, None]
        + b_next_flat[None, None, None, :]
    )
    if enforce_collateral:
        valid_mask = b_next_flat[None, :] <= collateral_limit[:, k_next_idx] + 1e-8  # (n_k, n_choices)
        c_4d = np.where(valid_mask[None, :, None, :], c_4d, -1.0)
    if np.any(~np.any(c_4d > 0.0, axis=-1)):
        raise ValueError("grid contains a state with no feasible consumption and collateral choice")

    u_4d = np.full(c_4d.shape, -1e9 if is_f32 else -np.inf, dtype=dt)
    pos = c_4d > 0.0
    if gamma == 1.0:
        u_4d[pos] = np.log(c_4d[pos]).astype(dt)
    else:
        u_4d[pos] = ((c_4d[pos] ** (1.0 - gamma) - 1.0) / (1.0 - gamma)).astype(dt)

    u_xp = xp.array(u_4d)
    P_xp = xp.array(p_trans.astype(dt))
    v_xp = xp.zeros((n_b, n_k, n_z), dtype=u_xp.dtype)
    b_idx_xp = xp.array(b_next_idx.astype(np.int32))
    k_idx_xp = xp.array(k_next_idx.astype(np.int32))

    xp_iters = min(max_iter, 400)
    taken_xp = 0
    for it in range(xp_iters):
        taken_xp = it + 1
        ev_xp = v_xp @ P_xp.T  # (n_b, n_k, n_z)
        ev_flat = xp.reshape(ev_xp, (n_choices, n_z))
        # Broadcast beta * ev_flat.T -> (1, 1, n_z, n_choices)
        w_xp = u_xp + beta * xp.transpose(ev_flat)[None, None, :, :]
        v_new_xp = xp.max(w_xp, axis=3)
        diff = float(_bk.to_numpy(xp.max(xp.abs(v_new_xp - v_xp))))
        v_xp = v_new_xp
        if diff < xp_tol:
            break

    # Float64 host verification & exact Bellman polish
    v_64 = np.asarray(_bk.to_numpy(v_xp), dtype=np.float64)
    _ = b_idx_xp, k_idx_xp
    rem_iters = max(250, max_iter - taken_xp)
    polish_tol = min(float(tol) * 1e-3, 1e-14)
    pb, pk, pc, pq, vf, conv, it_pol, resid = mendoza_vfi_kernel(
        b_grid, k_grid, z_grid, p_trans, i_mat, collateral_limit,
        beta, gamma, r_star, alpha, delta_k, phi,
        polish_tol, rem_iters, enforce_collateral, v_64,
    )
    return pb, pk, pc, pq, vf, bool(conv or resid <= tol), taken_xp + it_pol, resid


__all__ = [
    "monotone_maximize_kernel",
    "arellano_short_term_bellman_kernel",
    "arellano_long_term_bellman_kernel",
    "mendoza_vfi_kernel",
    "solve_arellano_xp",
    "solve_mendoza_xp",
]

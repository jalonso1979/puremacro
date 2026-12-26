"""Compiled Numba hot kernels with transparent pure-NumPy fallback for 1D/2D HANK.

All kernels are decorated with ``@_njit_kernel(cache=True)`` so importing
this module never loads ``numba`` at top level (preserving the Pyodide 4-package
import core), and environments without ``numba`` execute the pure-NumPy/Python
functions seamlessly.
"""
from __future__ import annotations

import functools
import types
from typing import Any

import numpy as np

import puremacro._backend as _bk

_TA_C_FLOOR = 1e-12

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
def egm_1d_step_kernel(
    V_next: np.ndarray,
    a_grid: np.ndarray,
    pi_s: np.ndarray,
    beta_s: np.ndarray,
    gamma: float,
    r_s: np.ndarray,
    y_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compiled 1D backward EGM step supporting per-state discount factor and returns."""
    n_a, n_s = V_next.shape
    c_t = np.empty((n_a, n_s), dtype=np.float64)
    a_t = np.empty((n_a, n_s), dtype=np.float64)
    V_t = np.empty((n_a, n_s), dtype=np.float64)
    inv_neg_gamma = -1.0 / gamma

    a_endo = np.empty(n_a, dtype=np.float64)
    c_endo = np.empty(n_a, dtype=np.float64)

    exp_V = np.ascontiguousarray(V_next) @ np.ascontiguousarray(pi_s.T)

    for j in range(n_s):
        R_j = 1.0 + r_s[j]
        if R_j < 1e-6:
            R_j = 1e-6
        y_j = y_s[j]
        beta_j = beta_s[j]

        for i in range(n_a):
            ev = exp_V[i, j]
            if ev < 1e-300:
                ev = 1e-300
            ce = (beta_j * ev) ** inv_neg_gamma
            c_endo[i] = ce
            a_endo[i] = (ce + a_grid[i] - y_j) / R_j

        # Monotone two-pointer linear interpolation matching np.interp(a_grid, a_endo, c_endo)
        ptr = 0
        e0 = a_endo[0]
        e_last = a_endo[n_a - 1]
        for i in range(n_a):
            ag = a_grid[i]
            if ag <= e0:
                c_val = c_endo[0]
            elif ag >= e_last:
                c_val = c_endo[n_a - 1]
            else:
                while ptr < n_a - 2 and a_endo[ptr + 1] < ag:
                    ptr += 1
                denom = a_endo[ptr + 1] - a_endo[ptr]
                if denom > 0.0:
                    slope = (c_endo[ptr + 1] - c_endo[ptr]) / denom
                    c_val = c_endo[ptr] + slope * (ag - a_endo[ptr])
                else:
                    c_val = c_endo[ptr]

            cash = R_j * ag + y_j
            if c_val > cash:
                c_val = cash
            if c_val < 1e-12:
                c_val = 1e-12
            c_t[i, j] = c_val
            a_t[i, j] = cash - c_val
            V_t[i, j] = R_j * (c_val ** (-gamma))

    return V_t, c_t, a_t


@_njit_kernel(cache=True)
def lottery_1d_forward_kernel(
    D: np.ndarray,
    a_pol: np.ndarray,
    a_grid: np.ndarray,
    pi_s: np.ndarray,
) -> np.ndarray:
    """Compiled sparse 1D lottery forward distribution sweep."""
    n_a, n_s = D.shape
    D_end = np.zeros((n_a, n_s), dtype=np.float64)

    for j in range(n_s):
        for i in range(n_a):
            mass = D[i, j]
            if mass == 0.0:
                continue
            ad = a_pol[i, j]
            # Binary search matching np.searchsorted(a_grid, ad, side='left')
            lo = 0
            hi = n_a
            while lo < hi:
                mid = (lo + hi) // 2
                if a_grid[mid] < ad:
                    lo = mid + 1
                else:
                    hi = mid
            idx_h = lo
            if idx_h >= n_a:
                idx_h = n_a - 1
            idx_l = lo - 1
            if idx_l < 0:
                idx_l = 0
            elif idx_l >= n_a:
                idx_l = n_a - 1

            span = a_grid[idx_h] - a_grid[idx_l]
            if span > 0.0:
                w_h = (ad - a_grid[idx_l]) / span
                if w_h < 0.0:
                    w_h = 0.0
                elif w_h > 1.0:
                    w_h = 1.0
            else:
                w_h = 0.0
            w_l = 1.0 - w_h
            D_end[idx_l, j] += mass * w_l
            D_end[idx_h, j] += mass * w_h

    return D_end @ np.ascontiguousarray(pi_s)


@_njit_kernel(cache=True)
def lottery_1d_transpose_kernel(
    E: np.ndarray,
    a_pol: np.ndarray,
    a_grid: np.ndarray,
    pi_s: np.ndarray,
) -> np.ndarray:
    """Compiled sparse 1D lottery transpose expectation sweep ``Lambda.T @ E``."""
    n_a, n_s = E.shape
    EV = np.ascontiguousarray(E) @ np.ascontiguousarray(pi_s.T)

    out = np.empty((n_a, n_s), dtype=np.float64)
    for j in range(n_s):
        for i in range(n_a):
            ad = a_pol[i, j]
            lo = 0
            hi = n_a
            while lo < hi:
                mid = (lo + hi) // 2
                if a_grid[mid] < ad:
                    lo = mid + 1
                else:
                    hi = mid
            idx_h = lo if lo < n_a else n_a - 1
            idx_l = lo - 1
            if idx_l < 0:
                idx_l = 0
            elif idx_l >= n_a:
                idx_l = n_a - 1
            span = a_grid[idx_h] - a_grid[idx_l]
            if span > 0.0:
                w_h = (ad - a_grid[idx_l]) / span
                if w_h < 0.0:
                    w_h = 0.0
                elif w_h > 1.0:
                    w_h = 1.0
            else:
                w_h = 0.0
            out[i, j] = (1.0 - w_h) * EV[idx_l, j] + w_h * EV[idx_h, j]
    return out


@_njit_kernel(cache=True)
def _cost_scalar(
    a_next: float,
    a_cur: float,
    r_a: float,
    chi_0: float,
    chi_1: float,
    a_bar: float,
) -> tuple[float, float, float, float]:
    """Scalar portfolio adjustment cost and derivatives ``(chi, chi_d, chi_a, chi_dd)``."""
    d = a_next - (1.0 + r_a) * a_cur
    den = a_cur + a_bar
    abs_d = abs(d)
    ratio = abs_d / den
    if chi_1 == 1.0:
        core = ratio
        chi = 0.5 * chi_0 * abs_d * core
        chi_dd = chi_0 / den
    else:
        core = ratio ** chi_1
        chi = (chi_0 / (1.0 + chi_1)) * abs_d * core
        if abs_d == 0.0:
            chi_dd = 0.0
        else:
            chi_dd = chi_0 * chi_1 * (ratio ** (chi_1 - 1.0)) / den
    if d > 0.0:
        sgn = 1.0
    elif d < 0.0:
        sgn = -1.0
    else:
        sgn = 0.0
    chi_d = chi_0 * sgn * core
    chi_a = -(1.0 + r_a) * chi_d - chi_1 * chi / den
    return chi, chi_d, chi_a, chi_dd


@_njit_kernel(cache=True, parallel=True)
def egm_2d_step_kernel(
    Va_next: np.ndarray,
    Vb_next: np.ndarray,
    a_grid: np.ndarray,
    b_grid: np.ndarray,
    s_grid: np.ndarray,
    pi_s: np.ndarray,
    beta_s: np.ndarray,
    gamma: float,
    r_b_s: np.ndarray,
    r_a_s: np.ndarray,
    z: float,
    chi_0: float,
    chi_1: float,
    a_bar: float,
    transfer: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled parallel 2D EGM step with safeguarded Newton convex adjustment-cost root finding."""
    na = len(a_grid)
    nb = len(b_grid)
    ns = len(s_grid)

    Wa = np.empty((na, nb, ns), dtype=np.float64)
    Wb = np.empty((na, nb, ns), dtype=np.float64)
    for ia in prange(na):
        for ib in range(nb):
            for s in range(ns):
                acc_a = 0.0
                acc_b = 0.0
                for sp in range(ns):
                    p = pi_s[s, sp]
                    acc_a += Va_next[ia, ib, sp] * p
                    acc_b += Vb_next[ia, ib, sp] * p
                b_fac = beta_s[s]
                Wa[ia, ib, s] = b_fac * acc_a
                Wb[ia, ib, s] = b_fac * acc_b

    Va = np.empty((na, nb, ns), dtype=np.float64)
    Vb = np.empty((na, nb, ns), dtype=np.float64)
    c_out = np.empty((na, nb, ns), dtype=np.float64)
    ap_out = np.empty((na, nb, ns), dtype=np.float64)
    bp_out = np.empty((na, nb, ns), dtype=np.float64)
    d_out = np.empty((na, nb, ns), dtype=np.float64)
    chi_out = np.empty((na, nb, ns), dtype=np.float64)

    inv_neg_gamma = -1.0 / gamma
    n_sa = ns * na
    chi_node_all = np.empty((n_sa, na), dtype=np.float64)
    chid_node_all = np.empty((n_sa, na), dtype=np.float64)
    ap_endo_all = np.empty((n_sa, nb), dtype=np.float64)
    b_endo_all = np.empty((n_sa, nb), dtype=np.float64)

    for idx_sa in prange(n_sa):
        s = idx_sa // na
        ia = idx_sa - s * na
        rb = r_b_s[s]
        ra = r_a_s[s]
        inc = z * s_grid[s] + transfer
        R_b = 1.0 + rb
        R_a = 1.0 + ra
        a_cur = a_grid[ia]

        for j in range(na):
            c_j, cd_j, _, _ = _cost_scalar(a_grid[j], a_cur, ra, chi_0, chi_1, a_bar)
            chi_node_all[idx_sa, j] = c_j
            chid_node_all[idx_sa, j] = cd_j

        # 1. Unconstrained a'(a_cur, b', s) for each b'
        for ibp in range(nb):
            first_neg = -1
            g_prev = 0.0
            g_curr = 0.0
            for j in range(na):
                gj = Wa[j, ibp, s] - Wb[j, ibp, s] * (1.0 + chid_node_all[idx_sa, j])
                if gj < 0.0:
                    first_neg = j
                    g_curr = gj
                    break
                g_prev = gj

            if first_neg == 0:
                ap_val = a_grid[0]
                Wb_at = Wb[0, ibp, s]
            elif first_neg == -1:
                ap_val = a_grid[na - 1]
                Wb_at = Wb[na - 1, ibp, s]
            else:
                j1 = first_neg
                j0 = j1 - 1
                x0 = a_grid[j0]
                x1 = a_grid[j1]
                dx = x1 - x0
                Wa0 = Wa[j0, ibp, s]
                Wb0 = Wb[j0, ibp, s]
                sWa = (Wa[j1, ibp, s] - Wa0) / dx
                sWb = (Wb[j1, ibp, s] - Wb0) / dx

                lo = x0
                hi = x1
                denom_sec = g_prev - g_curr
                if denom_sec != 0.0 and np.isfinite(denom_sec):
                    frac = g_prev / denom_sec
                    if frac < 0.0:
                        frac = 0.0
                    elif frac > 1.0:
                        frac = 1.0
                    x = lo + (hi - lo) * frac
                else:
                    x = 0.5 * (lo + hi)

                for _ in range(60):
                    Wa_x = Wa0 + sWa * (x - x0)
                    Wb_x = Wb0 + sWb * (x - x0)
                    _, cd_x, _, cdd_x = _cost_scalar(x, a_cur, ra, chi_0, chi_1, a_bar)
                    gx = Wa_x - Wb_x * (1.0 + cd_x)
                    dgx = sWa - sWb * (1.0 + cd_x) - Wb_x * cdd_x
                    if gx >= 0.0:
                        lo = x
                    else:
                        hi = x
                    if dgx != 0.0 and np.isfinite(dgx):
                        x_new = x - gx / dgx
                        if not np.isfinite(x_new) or x_new < lo or x_new > hi:
                            x_new = 0.5 * (lo + hi)
                    else:
                        x_new = 0.5 * (lo + hi)
                    step = abs(x_new - x)
                    x = x_new
                    if step <= 1e-15 * (1.0 + abs(x)):
                        break

                ap_val = x
                clamped_dx = ap_val - x0
                if clamped_dx < 0.0:
                    clamped_dx = 0.0
                elif clamped_dx > dx:
                    clamped_dx = dx
                Wb_at = Wb0 + sWb * clamped_dx

            ap_endo_all[idx_sa, ibp] = ap_val
            c_e = Wb_at ** inv_neg_gamma
            chi_e, _, _, _ = _cost_scalar(ap_val, a_cur, ra, chi_0, chi_1, a_bar)
            b_endo_all[idx_sa, ibp] = (c_e + ap_val + b_grid[ibp] + chi_e - R_a * a_cur - inc) / R_b

        # 2 & 3. Map onto b_grid and resolve constrained b' = b_min
        b_endo_min = b_endo_all[idx_sa, 0]
        for kb in range(nb):
            bg = b_grid[kb]
            cash = R_b * bg + R_a * a_cur + inc
            if bg < b_endo_min:
                bp_val = b_grid[0]
                cash_c = cash - b_grid[0]
                fc = -1
                h_prev = 1.0
                h_curr = -1.0
                for m in range(na):
                    c_node = cash_c - a_grid[m] - chi_node_all[idx_sa, m]
                    slope_m = 1.0 + chid_node_all[idx_sa, m]
                    if c_node > 0.0:
                        cp = c_node if c_node > 1e-300 else 1e-300
                        hm = Wa[m, 0, s] - (cp ** (-gamma)) * slope_m
                    else:
                        hm = -np.inf if slope_m > 0.0 else np.inf
                    if hm < 0.0:
                        fc = m
                        h_curr = hm if np.isfinite(hm) else -1.0
                        break
                    h_prev = hm if np.isfinite(hm) else 1.0

                if fc == 0:
                    ap_val = a_grid[0]
                elif fc == -1:
                    ap_val = a_grid[na - 1]
                else:
                    m1 = fc
                    m0 = m1 - 1
                    x0c = a_grid[m0]
                    x1c = a_grid[m1]
                    Wa0c = Wa[m0, 0, s]
                    sWac = (Wa[m1, 0, s] - Wa0c) / (x1c - x0c)
                    lo = x0c
                    hi = x1c
                    denom_c = h_prev - h_curr
                    if denom_c != 0.0 and np.isfinite(denom_c):
                        frac = h_prev / denom_c
                        if frac < 0.0:
                            frac = 0.0
                        elif frac > 1.0:
                            frac = 1.0
                        x = lo + (hi - lo) * frac
                    else:
                        x = 0.5 * (lo + hi)

                    for _ in range(60):
                        chi_x, cd_x, _, cdd_x = _cost_scalar(x, a_cur, ra, chi_0, chi_1, a_bar)
                        cx = cash_c - x - chi_x
                        if cx > 0.0:
                            cp = cx if cx > 1e-300 else 1e-300
                            u1 = cp ** (-gamma)
                            hx = Wa0c + sWac * (x - x0c) - u1 * (1.0 + cd_x)
                            dhx = sWac - (gamma * (cp ** (-gamma - 1.0)) * ((1.0 + cd_x) ** 2) + u1 * cdd_x)
                        else:
                            hx = -np.inf if (1.0 + cd_x) > 0.0 else np.inf
                            dhx = np.nan
                        if hx >= 0.0:
                            lo = x
                        else:
                            hi = x
                        if np.isfinite(dhx) and dhx != 0.0 and np.isfinite(hx):
                            x_new = x - hx / dhx
                            if not np.isfinite(x_new) or x_new < lo or x_new > hi:
                                x_new = 0.5 * (lo + hi)
                        else:
                            x_new = 0.5 * (lo + hi)
                        step = abs(x_new - x)
                        x = x_new
                        if step <= 1e-15 * (1.0 + abs(x)):
                            break
                    ap_val = x
            else:
                cnt = 0
                for m in range(nb):
                    if b_endo_all[idx_sa, m] <= bg:
                        cnt += 1
                k = cnt - 1
                if k < 0:
                    k = 0
                elif k > nb - 2:
                    k = nb - 2
                xb0 = b_endo_all[idx_sa, k]
                xb1 = b_endo_all[idx_sa, k + 1]
                span = xb1 - xb0
                denom_b = span if abs(span) > 1e-300 else 1e-300
                w = (bg - xb0) / denom_b
                bp_val = b_grid[k] + w * (b_grid[k + 1] - b_grid[k])
                ap_val = ap_endo_all[idx_sa, k] * (1.0 - w) + ap_endo_all[idx_sa, k + 1] * w

            if ap_val < a_grid[0]:
                ap_val = a_grid[0]
            elif ap_val > a_grid[na - 1]:
                ap_val = a_grid[na - 1]
            if bp_val < b_grid[0]:
                bp_val = b_grid[0]
            elif bp_val > b_grid[nb - 1]:
                bp_val = b_grid[nb - 1]

            chi_f, _, chi_a_f, _ = _cost_scalar(ap_val, a_cur, ra, chi_0, chi_1, a_bar)
            c_val = cash - ap_val - bp_val - chi_f
            if c_val < _TA_C_FLOOR:
                c_val = _TA_C_FLOOR
            uc = c_val ** (-gamma)
            Vb[ia, kb, s] = R_b * uc
            Va[ia, kb, s] = (R_a - chi_a_f) * uc
            c_out[ia, kb, s] = c_val
            ap_out[ia, kb, s] = ap_val
            bp_out[ia, kb, s] = bp_val
            d_out[ia, kb, s] = ap_val - R_a * a_cur
            chi_out[ia, kb, s] = chi_f

    return Va, Vb, c_out, ap_out, bp_out, d_out, chi_out


@_njit_kernel(cache=True)
def lottery_2d_forward_kernel(
    D: np.ndarray,
    a_pol: np.ndarray,
    b_pol: np.ndarray,
    a_grid: np.ndarray,
    b_grid: np.ndarray,
    pi_s: np.ndarray,
) -> np.ndarray:
    """Compiled sparse 2D bilinear lottery forward distribution sweep."""
    na, nb, ns = D.shape
    D_end = np.zeros((na, nb, ns), dtype=np.float64)

    for s in range(ns):
        for ia in range(na):
            for ib in range(nb):
                mass = D[ia, ib, s]
                if mass == 0.0:
                    continue
                ad = a_pol[ia, ib, s]
                bd = b_pol[ia, ib, s]

                # Searchsorted on a_grid
                lo = 0
                hi = na
                while lo < hi:
                    mid = (lo + hi) // 2
                    if a_grid[mid] < ad:
                        lo = mid + 1
                    else:
                        hi = mid
                iah = lo if lo < na else na - 1
                ial = lo - 1
                if ial < 0:
                    ial = 0
                elif ial >= na:
                    ial = na - 1
                span_a = a_grid[iah] - a_grid[ial]
                if span_a > 0.0:
                    wah = (ad - a_grid[ial]) / span_a
                    if wah < 0.0:
                        wah = 0.0
                    elif wah > 1.0:
                        wah = 1.0
                else:
                    wah = 0.0
                wal = 1.0 - wah

                # Searchsorted on b_grid
                lo = 0
                hi = nb
                while lo < hi:
                    mid = (lo + hi) // 2
                    if b_grid[mid] < bd:
                        lo = mid + 1
                    else:
                        hi = mid
                ibh = lo if lo < nb else nb - 1
                ibl = lo - 1
                if ibl < 0:
                    ibl = 0
                elif ibl >= nb:
                    ibl = nb - 1
                span_b = b_grid[ibh] - b_grid[ibl]
                if span_b > 0.0:
                    wbh = (bd - b_grid[ibl]) / span_b
                    if wbh < 0.0:
                        wbh = 0.0
                    elif wbh > 1.0:
                        wbh = 1.0
                else:
                    wbh = 0.0
                wbl = 1.0 - wbh

                D_end[ial, ibl, s] += mass * wal * wbl
                D_end[ial, ibh, s] += mass * wal * wbh
                D_end[iah, ibl, s] += mass * wah * wbl
                D_end[iah, ibh, s] += mass * wah * wbh

    D_next_2d = D_end.reshape(na * nb, ns) @ np.ascontiguousarray(pi_s)
    return D_next_2d.reshape((na, nb, ns))


@_njit_kernel(cache=True)
def lottery_2d_transpose_kernel(
    E: np.ndarray,
    a_pol: np.ndarray,
    b_pol: np.ndarray,
    a_grid: np.ndarray,
    b_grid: np.ndarray,
    pi_s: np.ndarray,
) -> np.ndarray:
    """Compiled sparse 2D bilinear lottery transpose expectation sweep."""
    na, nb, ns = E.shape
    EV = (np.ascontiguousarray(E).reshape(na * nb, ns) @ np.ascontiguousarray(pi_s.T)).reshape((na, nb, ns))

    out = np.empty((na, nb, ns), dtype=np.float64)
    for s in range(ns):
        for ia in range(na):
            for ib in range(nb):
                ad = a_pol[ia, ib, s]
                bd = b_pol[ia, ib, s]

                lo = 0
                hi = na
                while lo < hi:
                    mid = (lo + hi) // 2
                    if a_grid[mid] < ad:
                        lo = mid + 1
                    else:
                        hi = mid
                iah = lo if lo < na else na - 1
                ial = lo - 1
                if ial < 0:
                    ial = 0
                elif ial >= na:
                    ial = na - 1
                span_a = a_grid[iah] - a_grid[ial]
                if span_a > 0.0:
                    wah = (ad - a_grid[ial]) / span_a
                    if wah < 0.0:
                        wah = 0.0
                    elif wah > 1.0:
                        wah = 1.0
                else:
                    wah = 0.0
                wal = 1.0 - wah

                lo = 0
                hi = nb
                while lo < hi:
                    mid = (lo + hi) // 2
                    if b_grid[mid] < bd:
                        lo = mid + 1
                    else:
                        hi = mid
                ibh = lo if lo < nb else nb - 1
                ibl = lo - 1
                if ibl < 0:
                    ibl = 0
                elif ibl >= nb:
                    ibl = nb - 1
                span_b = b_grid[ibh] - b_grid[ibl]
                if span_b > 0.0:
                    wbh = (bd - b_grid[ibl]) / span_b
                    if wbh < 0.0:
                        wbh = 0.0
                    elif wbh > 1.0:
                        wbh = 1.0
                else:
                    wbh = 0.0
                wbl = 1.0 - wbh

                out[ia, ib, s] = (
                    wal * wbl * EV[ial, ibl, s]
                    + wal * wbh * EV[ial, ibh, s]
                    + wah * wbl * EV[iah, ibl, s]
                    + wah * wbh * EV[iah, ibh, s]
                )
    return out


__all__ = [
    "egm_1d_step_kernel",
    "lottery_1d_forward_kernel",
    "lottery_1d_transpose_kernel",
    "egm_2d_step_kernel",
    "lottery_2d_forward_kernel",
    "lottery_2d_transpose_kernel",
]

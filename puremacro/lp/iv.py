"""Single-country LP-IV (Stock-Watson 2018; Plagborg-Møller-Wolf 2021).

First stage: x_t = π_z' z_t + π_w' W_t + ν_t.
Second stage: y_{t+h} - y_{t-1} = α_h + β_h x_t + γ' W_t + ε_{t,h}
              with x_t replaced by its first-stage projection x̂_t.
HAC SE via Newey-West with bandwidth L = h + 1.

Provides Montiel Olea & Pflueger (2013) effective F-statistic (F_eff),
data-dependent Patnaik K_eff effective degrees of freedom, weak-IV-robust
Anderson-Rubin (1949) and Kleibergen (2002) KLM confidence sets, and
simultaneous sup-t / sup-AR horizon projection.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2, ncx2, norm

from ..inference._ols_helpers import ols_hac, tsls_hac
from ..inference.supt import supt_band
from ._common import (
    _DEFAULT_ALPHA_10,
    _DEFAULT_HORIZONS_21,
    _DEFAULT_N_LAGS_2,
    check_regular_index,
    cumulative_windows,
    format_sample_bounds,
    resolve_lp_kwargs,
    validate_lp_columns_finite,
)

__all__ = [
    "patnaik_effective_df",
    "mop_critical_values",
    "compute_mop_effective_f",
    "compute_mop_diagnostics",
    "lp_iv",
]


def patnaik_effective_df(
    W: np.ndarray,
    tau: float | None = 0.10,
) -> float:
    """Montiel Olea & Pflueger (2013, Section 4) Patnaik effective degrees of freedom ``K_eff``.

    Given the ``(k_z, k_z)`` symmetric positive-semidefinite first-stage score
    covariance matrix ``W`` in orthonormalized instrument coordinates, computes
    the worst-case Nagar-bias Patnaik approximation

        K_eff(W, tau) = (1 + 2 / tau) / (tr(W^2) / (tr W)^2 + (2 / tau) * lambda_max(W) / tr W).

    When ``tau is None``, returns the central Satterthwaite-Patnaik effective
    degrees of freedom ``(tr W)^2 / tr(W^2)``.

    Satisfies ``K_eff(c * I_{k_z}, tau) == k_z`` identically for all ``c > 0``
    and ``1.0 <= K_eff <= k_z``.
    """
    W_arr = np.asarray(W, dtype=float)
    if W_arr.ndim != 2 or W_arr.shape[0] != W_arr.shape[1] or W_arr.shape[0] < 1:
        raise ValueError(f"patnaik_effective_df: W must be a nonempty square 2-D matrix; got {W_arr.shape}")
    k_z = W_arr.shape[0]
    if k_z == 1:
        return 1.0
    W_sym = 0.5 * (W_arr + W_arr.T)
    eigvals = np.maximum(np.linalg.eigvalsh(W_sym), 0.0)
    tr_w = float(np.sum(eigvals))
    if not math.isfinite(tr_w) or tr_w <= 1e-30:
        return 1.0
    tr_w2 = float(np.sum(eigvals ** 2))
    lam_max = float(np.max(eigvals))
    ratio_sq = tr_w2 / (tr_w * tr_w)
    if tau is None:
        ke = 1.0 / max(ratio_sq, 1.0 / k_z)
        return float(np.clip(ke, 1.0, float(k_z)))
    tau_f = float(tau)
    if not math.isfinite(tau_f) or not (0.0 < tau_f < 1.0):
        raise ValueError(f"patnaik_effective_df: tau must lie in (0, 1); got {tau!r}")
    x = 1.0 / tau_f
    denom = ratio_sq + 2.0 * x * (lam_max / tr_w)
    ke = (1.0 + 2.0 * x) / max(denom, 1e-15)
    return float(np.clip(ke, 1.0, float(k_z)))


def mop_critical_values(
    k_z: int,
    alpha: float = 0.05,
    *,
    tau: float | Sequence[float] = (0.10, 0.20),
    W: np.ndarray | None = None,
    k_eff: float | None = None,
) -> tuple[float, ...]:
    """Montiel Olea & Pflueger (2013) critical values for the effective F-statistic.

    When ``W is None`` and ``k_eff is None``, evaluates the ``W = I_{k_z}``
    tabulated formula ``ncx2.ppf(1 - alpha, df=k_z, nc=k_z / t) / k_z``.
    When ``W`` is provided (the ``k_z x k_z`` first-stage score covariance in
    orthonormalized instrument coordinates), replaces ``k_z`` with the data-
    dependent Patnaik effective degrees of freedom ``K_eff(W, t)`` of MOP
    Section 4. Passing an explicit ``k_eff > 0`` evaluates directly at that
    effective degrees of freedom.
    """
    if isinstance(k_z, (bool, np.bool_)) or not isinstance(k_z, (int, np.integer)):
        k = int(k_z)
    else:
        k = int(k_z)
    if k < 1:
        raise ValueError(f"mop_critical_values: k_z must be >= 1, got {k_z}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"mop_critical_values: alpha must be in (0, 1), got {alpha}")
    taus = (float(tau),) if isinstance(tau, (int, float, np.number)) else tuple(float(t) for t in tau)
    if not taus:
        raise ValueError("mop_critical_values: tau must contain at least one threshold")
    for t in taus:
        if not (0.0 < t < 1.0):
            raise ValueError(f"mop_critical_values: tau must be in (0, 1), got {t}")

    if W is not None and k_eff is not None:
        raise ValueError("mop_critical_values: pass at most one of W or k_eff")

    if k_eff is not None:
        ke_val = float(k_eff)
        if not math.isfinite(ke_val) or ke_val <= 0.0:
            raise ValueError(f"mop_critical_values: k_eff must be > 0; got {k_eff!r}")
        return tuple(float(ncx2.ppf(1.0 - alpha, df=ke_val, nc=ke_val / t)) / ke_val for t in taus)

    if W is not None:
        W_arr = np.asarray(W, dtype=float)
        if W_arr.shape != (k, k):
            raise ValueError(f"mop_critical_values: W shape {W_arr.shape} must match (k_z, k_z) = ({k}, {k})")
        out: list[float] = []
        for t in taus:
            ke_t = patnaik_effective_df(W_arr, tau=t)
            out.append(float(ncx2.ppf(1.0 - alpha, df=ke_t, nc=ke_t / t)) / ke_t)
        return tuple(out)

    return tuple(float(ncx2.ppf(1.0 - alpha, df=k, nc=k / t)) / k for t in taus)


def compute_mop_diagnostics(
    x: np.ndarray,
    Z: np.ndarray,
    W_ctl: np.ndarray,
    lags: int,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute Montiel Olea-Pflueger ``F_eff``, orthonormal score matrix ``W_1``, Patnaik ``K_eff``, and CVs."""
    x_arr = np.asarray(x, dtype=float).ravel()
    Z_arr = np.asarray(Z, dtype=float)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr[:, None]
    k_z = Z_arr.shape[1]
    W_ctl_arr = np.asarray(W_ctl, dtype=float)

    W_inv = np.linalg.pinv(W_ctl_arr.T @ W_ctl_arr)
    x_tilde = x_arr - W_ctl_arr @ (W_inv @ (W_ctl_arr.T @ x_arr))
    Z_tilde = Z_arr - W_ctl_arr @ (W_inv @ (W_ctl_arr.T @ Z_arr))

    ZtZ = 0.5 * (Z_tilde.T @ Z_tilde + (Z_tilde.T @ Z_tilde).T)
    ZtZ_inv = np.linalg.pinv(ZtZ)
    pi_hat = ZtZ_inv @ (Z_tilde.T @ x_tilde)
    v_hat = x_tilde - Z_tilde @ pi_hat

    scores = Z_tilde * v_hat[:, None]
    Omega_zz = _bartlett_lrv(scores, scores, lags)
    Omega_zz = 0.5 * (Omega_zz + Omega_zz.T)

    ew, ev = np.linalg.eigh(ZtZ)
    inv_sqrt = np.where(ew > 1e-24, 1.0 / np.sqrt(np.maximum(ew, 1e-30)), 0.0)
    ZtZ_inv_sqrt = (ev * inv_sqrt) @ ev.T
    W_1 = 0.5 * (ZtZ_inv_sqrt @ Omega_zz @ ZtZ_inv_sqrt + (ZtZ_inv_sqrt @ Omega_zz @ ZtZ_inv_sqrt).T)

    num = float(pi_hat.T @ ZtZ @ pi_hat)
    denom = float(np.trace(ZtZ_inv @ Omega_zz))
    f_eff = float(num / denom) if denom > 0.0 else float("inf")
    k_eff_10 = patnaik_effective_df(W_1, tau=0.10)
    k_eff_20 = patnaik_effective_df(W_1, tau=0.20)
    cv_10, cv_20 = mop_critical_values(k_z, alpha=alpha, tau=(0.10, 0.20), W=W_1)
    return {
        "f_eff": f_eff,
        "W": W_1,
        "k_eff": k_eff_10,
        "k_eff_10": k_eff_10,
        "k_eff_20": k_eff_20,
        "patnaik_cv_10": cv_10,
        "patnaik_cv_20": cv_20,
    }


def compute_mop_effective_f(
    x: np.ndarray,
    Z: np.ndarray,
    W_ctl: np.ndarray,
    lags: int,
) -> float:
    """Compute Montiel Olea & Pflueger (2013) effective F-statistic with Newey-West HAC errors."""
    return float(compute_mop_diagnostics(x, Z, W_ctl, lags)["f_eff"])


def _compute_anderson_rubin_ci(
    y_target: np.ndarray,
    x: np.ndarray,
    W_mat: np.ndarray,
    lags: int,
    alpha: float,
    *,
    crit_override: float | None = None,
) -> tuple[float, float, str]:
    """Exact closed-form Anderson-Rubin (1949) confidence interval for scalar LP-IV."""
    MtM_inv = np.linalg.pinv(W_mat.T @ W_mat)
    w_z = MtM_inv[1, :]

    res_y = ols_hac(y_target, W_mat, lags=lags)
    gamma_y = float(res_y["beta"][1])
    u_y = y_target - W_mat @ res_y["beta"]

    res_x = ols_hac(x, W_mat, lags=lags)
    gamma_x = float(res_x["beta"][1])
    u_x = x - W_mat @ res_x["beta"]

    h_vec = W_mat @ w_z
    score_y = h_vec * u_y
    score_x = h_vec * u_x

    def _nw_var(s1: np.ndarray, s2: np.ndarray) -> float:
        v = float(np.dot(s1, s2))
        for ell in range(1, lags + 1):
            weight = 1.0 - ell / (lags + 1.0)
            gamma_ell = float(np.dot(s1[ell:], s2[:-ell]) + np.dot(s2[ell:], s1[:-ell]))
            v += weight * gamma_ell
        return v

    V_yy = _nw_var(score_y, score_y)
    V_xx = _nw_var(score_x, score_x)
    V_yx = _nw_var(score_y, score_x)

    crit = float(chi2.ppf(1.0 - alpha, df=1)) if crit_override is None else float(crit_override)

    A = gamma_x ** 2 - crit * V_xx
    B = -2.0 * (gamma_y * gamma_x - crit * V_yx)
    C = gamma_y ** 2 - crit * V_yy

    disc = B ** 2 - 4.0 * A * C
    if A > 0:
        if disc >= 0:
            r1 = (-B - np.sqrt(disc)) / (2.0 * A)
            r2 = (-B + np.sqrt(disc)) / (2.0 * A)
            return float(min(r1, r2)), float(max(r1, r2)), "bounded"
        return np.nan, np.nan, "empty"
    if disc >= 0:
        r1 = (-B - np.sqrt(disc)) / (2.0 * A)
        r2 = (-B + np.sqrt(disc)) / (2.0 * A)
        return float(max(r1, r2)), float(min(r1, r2)), "unbounded_rays"
    return -np.inf, np.inf, "all_real"


def _bartlett_lrv(A: np.ndarray, B: np.ndarray, lags: int) -> np.ndarray:
    """Bartlett-kernel long-run cross-covariance of score matrices ``A`` and ``B``."""
    out = A.T @ B
    for ell in range(1, lags + 1):
        if ell >= A.shape[0]:
            break
        weight = 1.0 - ell / (lags + 1.0)
        out = out + weight * (A[ell:].T @ B[:-ell] + A[:-ell].T @ B[ell:])
    return out


def _eval_klm_statistic(
    b_arr: np.ndarray,
    delta_y: np.ndarray,
    delta_x: np.ndarray,
    Sigma_yy: np.ndarray,
    Sigma_yx: np.ndarray,
    Sigma_xx: np.ndarray,
) -> np.ndarray:
    """Evaluate Kleibergen's (2002, *Econometrica*) ``KLM(b)`` ``chi2(1)`` statistic.

    Uses the cancellation-free projective identity for ``|b| > 1``:

        b * d_tilde(b) = delta_y - (Sigma_yy - b Sigma_yx) V_{gg}(b)^{-1} g(b)

    so that ``KLM(b)`` never suffers catastrophic floating-point cancellation
    in the far tails ``|b| -> inf``.
    """
    b_vec = np.atleast_1d(np.asarray(b_arr, dtype=float)).ravel()
    Scross = Sigma_yx + Sigma_yx.T
    out = np.empty(b_vec.shape[0], dtype=float)
    for idx, b in enumerate(b_vec):
        g = delta_y - b * delta_x
        if np.all(g == 0.0):
            out[idx] = 0.0
            continue
        V_gg = 0.5 * (
            Sigma_yy - b * Scross + (b * b) * Sigma_xx
            + (Sigma_yy - b * Scross + (b * b) * Sigma_xx).T
        )
        try:
            Vinv_g = np.linalg.solve(V_gg, g)
        except np.linalg.LinAlgError:
            Vinv_g = np.linalg.pinv(V_gg) @ g

        if abs(b) <= 1.0:
            d_tilde = delta_x - (Sigma_yx.T - b * Sigma_xx) @ Vinv_g
        else:
            # Projective identity: equals b * d_tilde(b) without O(b) cancellation
            d_tilde = delta_y - (Sigma_yy - b * Sigma_yx) @ Vinv_g

        try:
            Vinv_d = np.linalg.solve(V_gg, d_tilde)
        except np.linalg.LinAlgError:
            Vinv_d = np.linalg.pinv(V_gg) @ d_tilde

        denom = float(d_tilde @ Vinv_d)
        num_s = float(d_tilde @ Vinv_g)
        if denom > 1e-30:
            out[idx] = max(0.0, (num_s * num_s) / denom)
        else:
            out[idx] = 0.0
    return out


def _invert_ar_statistic_with_intervals(
    ar_stat: Callable[[np.ndarray], np.ndarray],
    crit: float,
    stat_inf: float,
    beta_hat: float,
    se_hat: float,
    *,
    extra_seeds: Sequence[float] = (),
    max_roots: int | None = None,
    n_grid: int = 401,
    max_expand: int = 24,
    outer_decades: int = 8,
) -> tuple[float, float, str, tuple[tuple[float, float], ...]]:
    """Invert ``{b : ar_stat(b) <= crit}`` to root-finding tolerance, returning exact disjoint intervals."""
    tails_rejected = bool(stat_inf > crit)
    sign = 1.0 if tails_rejected else -1.0

    def f(b: np.ndarray) -> np.ndarray:
        return sign * (np.asarray(ar_stat(np.atleast_1d(np.asarray(b, dtype=float))), dtype=float) - crit)

    def f1(b: float) -> float:
        return float(f(np.array([float(b)]))[0])

    se_scale = 10.0 * float(se_hat) if (np.isfinite(se_hat) and se_hat > 0) else 0.0
    centre0 = float(beta_hat) if np.isfinite(beta_hat) else 0.0
    seeds: list[tuple[float, float]] = [(centre0, se_scale if se_scale > 0 else max(abs(centre0), 1.0))]
    finite_extra = [float(s) for s in extra_seeds if np.isfinite(s)]
    spread = (max(finite_extra) - min(finite_extra)) if len(finite_extra) > 1 else 0.0
    for s in finite_extra:
        if all(s != c for c, _ in seeds):
            seeds.append((s, max(se_scale, spread, abs(s)) or 1.0))

    b_star: float | None = None
    centre, half = seeds[0]
    for centre, half in seeds:
        for _ in range(max_expand):
            grid = np.linspace(centre - half, centre + half, n_grid)
            fv = f(grid)
            finite = np.isfinite(fv)
            if finite.any():
                i = int(np.flatnonzero(finite)[np.argmin(fv[finite])])
                if fv[i] < 0.0:
                    b_star = float(grid[i])
                    break
                lo_i, hi_i = max(i - 1, 0), min(i + 1, n_grid - 1)
                res = minimize_scalar(f1, bounds=(grid[lo_i], grid[hi_i]), method="bounded")
                if res.fun < 0.0:
                    b_star = float(res.x)
                    break
            half *= 2.0
        if b_star is not None:
            break

    if b_star is None:
        if tails_rejected:
            return np.nan, np.nan, "empty", ()
        return -np.inf, np.inf, "all_real", ((-np.inf, np.inf),)

    def _first_positive(direction: float) -> float:
        step = max(half / 16.0, 1e-12)
        b = b_star
        assert b is not None
        limit = 1e15 * max(abs(b), half, 1.0)
        for _ in range(80):
            b = b + direction * step
            if not np.isfinite(b) or abs(b) > limit:
                break
            if f1(b) > 0.0:
                return float(b)
            step *= 2.0
        return direction * np.inf

    left = _first_positive(-1.0)
    right = _first_positive(1.0)

    lo_w = min(centre - half, left if np.isfinite(left) else b_star - half)
    hi_w = max(centre + half, right if np.isfinite(right) else b_star + half)
    span = max(hi_w - lo_w, 1e-8)
    outer = span * np.logspace(-2.0, float(outer_decades), 25 * (outer_decades + 2))
    grid = np.unique(np.concatenate([np.linspace(lo_w, hi_w, n_grid), lo_w - outer, hi_w + outer, [b_star]]))
    fv = f(grid)
    finite = np.isfinite(fv)
    grid, fv = grid[finite], fv[finite]

    def _n_changes(vals: np.ndarray) -> int:
        neg = vals < 0.0
        return int(np.count_nonzero(neg[1:] != neg[:-1]))

    budget = 2 * max_roots if max_roots is not None else 8
    if max_roots is None or _n_changes(fv) < max_roots:
        interior = np.arange(1, len(grid) - 1)
        dips = interior[(fv[1:-1] > 0.0) & (fv[1:-1] < fv[:-2]) & (fv[1:-1] < fv[2:])]
        bumps = interior[(fv[1:-1] < 0.0) & (fv[1:-1] > fv[:-2]) & (fv[1:-1] > fv[2:])]
        cands = sorted(np.concatenate([dips, bumps]).tolist(), key=lambda j: abs(fv[j]))[:budget]
        new_b: list[float] = []
        new_f: list[float] = []
        for j in cands:
            want_dip = fv[j] > 0.0
            res = minimize_scalar(
                f1 if want_dip else (lambda b: -f1(b)),
                bounds=(grid[j - 1], grid[j + 1]),
                method="bounded",
            )
            val = float(res.fun) if want_dip else -float(res.fun)
            if (val < 0.0) == want_dip and val != 0.0:
                new_b.append(float(res.x))
                new_f.append(val)
                if max_roots is not None and _n_changes(np.concatenate([fv, new_f])) >= max_roots:
                    break
        if new_b:
            order = np.argsort(np.concatenate([grid, new_b]))
            grid = np.concatenate([grid, new_b])[order]
            fv = np.concatenate([fv, new_f])[order]

    def _root(a: float, b: float) -> float:
        ref = min(abs(a), abs(b)) if a * b > 0.0 else max(abs(a), abs(b))
        tol = 1e-12 * max(ref, 1e-300)
        r = float(brentq(f1, a, b, xtol=tol, maxiter=500))
        if a * b <= 0.0 and r != 0.0 and 1e-12 * abs(r) < tol:
            lo_r, hi_r = r - 2.0 * tol, r + 2.0 * tol
            if (f1(lo_r) < 0.0) != (f1(hi_r) < 0.0):
                r = float(brentq(f1, lo_r, hi_r, xtol=1e-12 * abs(r), maxiter=500))
        return r

    roots: list[float] = []
    for j in range(len(grid) - 1):
        if (fv[j] < 0.0) != (fv[j + 1] < 0.0):
            roots.append(_root(float(grid[j]), float(grid[j + 1])))
    if fv[0] < 0.0:
        roots.insert(0, -np.inf)
    if fv[-1] < 0.0:
        roots.append(np.inf)

    if tails_rejected:
        ivs = tuple((float(roots[j]), float(roots[j + 1])) for j in range(0, len(roots) - 1, 2))
        if len(roots) > 2:
            warnings.warn(
                "Anderson-Rubin confidence set is disconnected; reporting the "
                "enclosing interval [ar_lo, ar_hi].",
                RuntimeWarning,
                stacklevel=3,
            )
        return float(min(roots)), float(max(roots)), "bounded", ivs

    gaps = [(float(roots[j]), float(roots[j + 1])) for j in range(0, len(roots) - 1, 2)]
    if len(gaps) > 1:
        warnings.warn(
            "Anderson-Rubin confidence set has more than two components; "
            "reporting the two rays around the widest rejected gap.",
            RuntimeWarning,
            stacklevel=3,
        )
    gap_lo, gap_hi = max(gaps, key=lambda g: g[1] - g[0])
    # Exact disjoint accepted intervals around all rejected gaps:
    acc_ivs: list[tuple[float, float]] = []
    cur_left = -np.inf
    for g_lo, g_hi in gaps:
        if g_lo > cur_left:
            acc_ivs.append((cur_left, g_lo))
        cur_left = g_hi
    if cur_left < np.inf:
        acc_ivs.append((cur_left, np.inf))
    return float(gap_hi), float(gap_lo), "unbounded_rays", tuple(acc_ivs)


def _invert_ar_statistic(
    ar_stat: Callable[[np.ndarray], np.ndarray],
    crit: float,
    stat_inf: float,
    beta_hat: float,
    se_hat: float,
    *,
    extra_seeds: Sequence[float] = (),
    max_roots: int | None = None,
    n_grid: int = 401,
    max_expand: int = 24,
    outer_decades: int = 8,
) -> tuple[float, float, str]:
    lo, hi, kind, _ = _invert_ar_statistic_with_intervals(
        ar_stat,
        crit,
        stat_inf,
        beta_hat,
        se_hat,
        extra_seeds=extra_seeds,
        max_roots=max_roots,
        n_grid=n_grid,
        max_expand=max_expand,
        outer_decades=outer_decades,
    )
    return lo, hi, kind


def _compute_anderson_rubin_multi(
    y_target: np.ndarray,
    x: np.ndarray,
    W_ctl: np.ndarray,
    Z_mat: np.ndarray,
    lags: int,
    alpha: float,
    beta_hat: float = 0.0,
    se_hat: float = 1.0,
    *,
    crit_override: float | None = None,
) -> tuple[float, float, str]:
    """Weak-IV-robust Anderson-Rubin confidence set for multi-instrument LP-IV."""
    k_z = Z_mat.shape[1]
    crit = float(chi2.ppf(1.0 - alpha, df=k_z)) if crit_override is None else float(crit_override)
    W_inv = np.linalg.pinv(W_ctl.T @ W_ctl)
    y_tilde = y_target - W_ctl @ (W_inv @ (W_ctl.T @ y_target))
    x_tilde = x - W_ctl @ (W_inv @ (W_ctl.T @ x))
    Z_tilde = Z_mat - W_ctl @ (W_inv @ (W_ctl.T @ Z_mat))
    ZtZ_inv = np.linalg.pinv(Z_tilde.T @ Z_tilde)

    delta_y = ZtZ_inv @ (Z_tilde.T @ y_tilde)
    delta_x = ZtZ_inv @ (Z_tilde.T @ x_tilde)
    S_y = Z_tilde * (y_tilde - Z_tilde @ delta_y)[:, None]
    S_x = Z_tilde * (x_tilde - Z_tilde @ delta_x)[:, None]
    Om_yy = _bartlett_lrv(S_y, S_y, lags)
    Om_xx = _bartlett_lrv(S_x, S_x, lags)
    Om_yx = _bartlett_lrv(S_y, S_x, lags)
    Om_cross = Om_yx + Om_yx.T

    def _wald(delta: np.ndarray, Omega: np.ndarray) -> float:
        V_delta = ZtZ_inv @ Omega @ ZtZ_inv
        try:
            return float(delta @ np.linalg.solve(V_delta, delta))
        except np.linalg.LinAlgError:
            return float(delta @ np.linalg.pinv(V_delta) @ delta)

    def ar_stat(b: np.ndarray) -> np.ndarray:
        b_c = np.asarray(b, dtype=float)
        scale = np.hypot(1.0, b_c)
        u = 1.0 / scale
        v = np.where(np.isinf(b_c), np.sign(b_c), b_c / scale)
        d = u[:, None] * delta_y[None, :] - v[:, None] * delta_x[None, :]
        Om = (
            (u * u)[:, None, None] * Om_yy[None, :, :]
            - (u * v)[:, None, None] * Om_cross[None, :, :]
            + (v * v)[:, None, None] * Om_xx[None, :, :]
        )
        V = ZtZ_inv[None, :, :] @ Om @ ZtZ_inv[None, :, :]
        try:
            sol = np.linalg.solve(V, d[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            sol = np.stack([np.linalg.pinv(V_i) @ d_i for V_i, d_i in zip(V, d)])
        return np.maximum(0.0, np.einsum("ij,ij->i", d, sol))

    stat_inf = _wald(delta_x, Om_xx)
    with np.errstate(divide="ignore", invalid="ignore"):
        iv_ratios = delta_y / delta_x
    return _invert_ar_statistic(
        ar_stat, crit, stat_inf, beta_hat, se_hat, extra_seeds=iv_ratios, max_roots=2 * k_z
    )


def _compute_kleibergen_lm_multi(
    y_target: np.ndarray,
    x: np.ndarray,
    W_ctl: np.ndarray,
    Z_mat: np.ndarray,
    lags: int,
    alpha: float,
    beta_hat: float = 0.0,
    se_hat: float = 1.0,
    *,
    crit_override: float | None = None,
) -> tuple[float, float, str]:
    """Kleibergen (2002, *Econometrica*) weak-IV-robust ``KLM(b)`` ``chi2(1)`` confidence set."""
    k_z = Z_mat.shape[1]
    if k_z == 1:
        W_mat = np.column_stack([W_ctl[:, :1], Z_mat[:, 0], W_ctl[:, 1:]])
        return _compute_anderson_rubin_ci(
            y_target, x, W_mat, lags=lags, alpha=alpha, crit_override=crit_override
        )

    crit = float(chi2.ppf(1.0 - alpha, df=1)) if crit_override is None else float(crit_override)
    W_inv = np.linalg.pinv(W_ctl.T @ W_ctl)
    y_tilde = y_target - W_ctl @ (W_inv @ (W_ctl.T @ y_target))
    x_tilde = x - W_ctl @ (W_inv @ (W_ctl.T @ x))
    Z_tilde = Z_mat - W_ctl @ (W_inv @ (W_ctl.T @ Z_mat))
    ZtZ_inv = np.linalg.pinv(Z_tilde.T @ Z_tilde)

    delta_y = ZtZ_inv @ (Z_tilde.T @ y_tilde)
    delta_x = ZtZ_inv @ (Z_tilde.T @ x_tilde)
    S_y = Z_tilde * (y_tilde - Z_tilde @ delta_y)[:, None]
    S_x = Z_tilde * (x_tilde - Z_tilde @ delta_x)[:, None]
    Sigma_yy = ZtZ_inv @ _bartlett_lrv(S_y, S_y, lags) @ ZtZ_inv
    Sigma_xx = ZtZ_inv @ _bartlett_lrv(S_x, S_x, lags) @ ZtZ_inv
    Sigma_yx = ZtZ_inv @ _bartlett_lrv(S_y, S_x, lags) @ ZtZ_inv

    Sigma_yy = 0.5 * (Sigma_yy + Sigma_yy.T)
    Sigma_xx = 0.5 * (Sigma_xx + Sigma_xx.T)

    try:
        sxx_inv_dx = np.linalg.solve(Sigma_xx, delta_x)
    except np.linalg.LinAlgError:
        sxx_inv_dx = np.linalg.pinv(Sigma_xx) @ delta_x
    dy_orth = delta_y - Sigma_yx @ sxx_inv_dx
    try:
        sxx_inv_dyo = np.linalg.solve(Sigma_xx, dy_orth)
    except np.linalg.LinAlgError:
        sxx_inv_dyo = np.linalg.pinv(Sigma_xx) @ dy_orth
    denom_inf = float(dy_orth @ sxx_inv_dyo)
    if denom_inf > 1e-28:
        stat_inf = float(((dy_orth @ sxx_inv_dx) ** 2) / denom_inf)
    else:
        stat_inf = float(delta_x @ sxx_inv_dx)

    def klm_stat(b: np.ndarray) -> np.ndarray:
        return _eval_klm_statistic(b, delta_y, delta_x, Sigma_yy, Sigma_yx, Sigma_xx)

    with np.errstate(divide="ignore", invalid="ignore"):
        iv_ratios = delta_y / delta_x
    return _invert_ar_statistic(
        klm_stat, crit, stat_inf, beta_hat, se_hat, extra_seeds=iv_ratios, max_roots=4 * k_z
    )


def lp_iv(
    df: pd.DataFrame,
    y: str,
    x: str,
    z: str | Sequence[str],
    horizons: Iterable[int] = _DEFAULT_HORIZONS_21,
    n_lags: int = _DEFAULT_N_LAGS_2,
    controls: Sequence[str] | None = None,
    alpha: float = _DEFAULT_ALPHA_10,
    *,
    anderson_rubin: bool = False,
    weak_iv_robust: bool = False,
    kleibergen_lm: bool = False,
    patnaik_cv: bool = False,
    simultaneous: bool = False,
    n_supt_mc: int = 20_000,
    supt_seed: int = 0,
    cumulative: bool = False,
    lags: int | None = None,
    horizon: int | None = None,
    ci: float | None = None,
    allow_index_gaps: bool = False,
) -> pd.DataFrame:
    """Single-country local projections with instrumental variables (LP-IV)."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("lp_iv: df must be a pandas DataFrame.")

    horizons_list, n_lags_int, alpha_val = resolve_lp_kwargs(
        horizons,
        n_lags,
        alpha,
        lags=lags,
        horizon=horizon,
        ci=ci,
        name="lp_iv",
        strict_aliases=True,
    )
    if not horizons_list:
        raise ValueError("lp_iv: horizons cannot be empty.")
    if any(h < 0 for h in horizons_list):
        raise ValueError(
            f"lp_iv: horizons must be non-negative integers >= 0; got {horizons_list!r}"
        )

    ctl = [str(c) for c in (controls or [])]
    z_names = [z] if isinstance(z, str) else [str(zi) for zi in z]
    k_z = len(z_names)
    if k_z == 0:
        raise ValueError("lp_iv: z must name at least one instrument column.")

    check_regular_index(
        df.index,
        "lp_iv",
        cumulative=bool(cumulative),
        allow_gaps=bool(allow_index_gaps and not cumulative),
    )
    validate_lp_columns_finite(df, [y, x] + z_names + ctl, "lp_iv")

    cv_10_tab, cv_20_tab = mop_critical_values(k_z)
    z_crit = float(norm.ppf(1.0 - alpha_val / 2.0))
    do_ar = bool(anderson_rubin or weak_iv_robust)
    do_klm = bool(kleibergen_lm)
    do_sim = bool(simultaneous)

    rows: list[dict[str, Any]] = []
    n_obs_by_h: dict[int, int] = {}
    start_by_h: dict[int, str | int | None] = {}
    end_by_h: dict[int, str | int | None] = {}
    bw_by_h: dict[int, int] = {}
    f_by_h: dict[int, float] = {}
    mop_by_h: dict[int, float] = {}
    keff_by_h: dict[int, float] = {}
    pat_cv10_by_h: dict[int, float] = {}
    pat_cv20_by_h: dict[int, float] = {}
    ar_type_by_h: dict[int, str] = {}
    klm_type_by_h: dict[int, str] = {}
    weak_iv_hs: list[int] = []

    T_total = len(df)
    pos_map = {idx_val: pos for pos, idx_val in enumerate(df.index)}
    tsls_scores_full = np.zeros((T_total, len(horizons_list)), dtype=float)
    ar_whitened_scores = np.zeros((T_total, len(horizons_list) * k_z), dtype=float)
    horizon_inputs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    req_cols = list(dict.fromkeys([y, x] + z_names + ctl))
    for idx_h, h in enumerate(horizons_list):
        bw_by_h[h] = int(h + 1)
        sub = df[req_cols].copy()
        for lag in range(1, n_lags_int + 1):
            sub[f"{x}_L{lag}"] = sub[x].shift(lag)
            sub[f"{y}_L{lag}"] = sub[y].shift(lag)
            for c in ctl:
                sub[f"{c}_L{lag}"] = sub[c].shift(lag)
        if cumulative:
            sub["dy_h"], sub["__x_w__"] = cumulative_windows(sub[y], sub[x], h)
        else:
            sub["dy_h"] = sub[y].shift(-h) - sub[y].shift(1)
            sub["__x_w__"] = sub[x]
        sub = sub.dropna()
        n = int(len(sub))
        n_obs_by_h[h] = n
        s_lo, s_hi = format_sample_bounds(sub.index)
        start_by_h[h] = s_lo
        end_by_h[h] = s_hi
        if sub.empty:
            f_by_h[h] = float("nan")
            mop_by_h[h] = float("nan")
            keff_by_h[h] = float("nan")
            pat_cv10_by_h[h] = float("nan")
            pat_cv20_by_h[h] = float("nan")
            row: dict[str, Any] = {
                "h": h,
                "beta": np.nan,
                "se": np.nan,
                "t": np.nan,
                "lo": np.nan,
                "hi": np.nan,
                "first_stage_f": np.nan,
                "mop_f": np.nan,
                "mop_cv_10": cv_10_tab,
                "mop_cv_20": cv_20_tab,
            }
            if k_z >= 2 or patnaik_cv:
                row.update({"mop_k_eff": np.nan, "mop_patnaik_cv_10": np.nan, "mop_patnaik_cv_20": np.nan})
            if do_ar:
                row.update({"ar_lo": np.nan, "ar_hi": np.nan, "ar_set_type": "empty"})
                ar_type_by_h[h] = "empty"
            if do_klm:
                row.update({"klm_lo": np.nan, "klm_hi": np.nan, "klm_set_type": "empty"})
                klm_type_by_h[h] = "empty"
            rows.append(row)
            continue

        W_ctl_list = [np.ones(n)]
        for lag in range(1, n_lags_int + 1):
            W_ctl_list.append(sub[f"{x}_L{lag}"].values)
            W_ctl_list.append(sub[f"{y}_L{lag}"].values)
            for c in ctl:
                W_ctl_list.append(sub[f"{c}_L{lag}"].values)
        for c in ctl:
            W_ctl_list.append(sub[c].values)
        W_ctl_mat = np.column_stack(W_ctl_list)
        Z_mat = np.column_stack([sub[zn].values for zn in z_names])

        if k_z == 1:
            W_mat_list = [np.ones(n), sub[z_names[0]].values]
            for lag in range(1, n_lags_int + 1):
                W_mat_list.append(sub[f"{x}_L{lag}"].values)
                W_mat_list.append(sub[f"{y}_L{lag}"].values)
                for c in ctl:
                    W_mat_list.append(sub[f"{c}_L{lag}"].values)
            for c in ctl:
                W_mat_list.append(sub[c].values)
            W_mat = np.column_stack(W_mat_list)
        else:
            W_mat = np.column_stack([W_ctl_mat, Z_mat])

        fs = ols_hac(sub["__x_w__"].values, W_mat, lags=h + 1)
        x_hat = W_mat @ fs["beta"]

        mop_diag = compute_mop_diagnostics(sub["__x_w__"].values, Z_mat, W_ctl_mat, lags=h + 1)
        mop_f = float(mop_diag["f_eff"])
        keff_h = float(mop_diag["k_eff"])
        pat_cv10 = float(mop_diag["patnaik_cv_10"])
        pat_cv20 = float(mop_diag["patnaik_cv_20"])

        cv_10_h = pat_cv10 if patnaik_cv else cv_10_tab
        cv_20_h = pat_cv20 if patnaik_cv else cv_20_tab

        if k_z == 1:
            first_stage_f = (
                float((fs["beta"][1] / fs["se"][1]) ** 2) if fs["se"][1] > 0 else np.nan
            )
        else:
            first_stage_f = mop_f

        f_by_h[h] = float(first_stage_f)
        mop_by_h[h] = float(mop_f)
        keff_by_h[h] = keff_h
        pat_cv10_by_h[h] = pat_cv10
        pat_cv20_by_h[h] = pat_cv20
        if np.isfinite(mop_f) and mop_f < cv_10_h:
            weak_iv_hs.append(int(h))

        X2 = [np.ones(n), x_hat]
        for lag in range(1, n_lags_int + 1):
            X2.append(sub[f"{x}_L{lag}"].values)
            X2.append(sub[f"{y}_L{lag}"].values)
            for c in ctl:
                X2.append(sub[f"{c}_L{lag}"].values)
        for c in ctl:
            X2.append(sub[c].values)
        X2_mat = np.column_stack(X2)
        X_actual = X2_mat.copy()
        X_actual[:, 1] = sub["__x_w__"].values
        out = tsls_hac(sub["dy_h"].values, X_actual, X2_mat, lags=h + 1)
        beta_h = float(out["beta"][1])
        se_h = float(out["se"][1])

        row = {
            "h": h,
            "beta": beta_h,
            "se": se_h,
            "t": beta_h / se_h if se_h > 0 else np.nan,
            "lo": beta_h - z_crit * se_h,
            "hi": beta_h + z_crit * se_h,
            "first_stage_f": first_stage_f,
            "mop_f": mop_f,
            "mop_cv_10": cv_10_h,
            "mop_cv_20": cv_20_h,
        }
        if k_z >= 2 or patnaik_cv:
            row.update({
                "mop_k_eff": keff_h,
                "mop_patnaik_cv_10": pat_cv10,
                "mop_patnaik_cv_20": pat_cv20,
            })

        dy_vals = sub["dy_h"].values
        xw_vals = sub["__x_w__"].values
        horizon_inputs[h] = (dy_vals, xw_vals, W_ctl_mat, Z_mat, W_mat)

        if do_ar:
            if k_z == 1:
                ar_lo, ar_hi, ar_kind = _compute_anderson_rubin_ci(
                    dy_vals, xw_vals, W_mat, lags=h + 1, alpha=alpha_val
                )
            else:
                ar_lo, ar_hi, ar_kind = _compute_anderson_rubin_multi(
                    dy_vals, xw_vals, W_ctl_mat, Z_mat, lags=h + 1, alpha=alpha_val,
                    beta_hat=beta_h, se_hat=se_h,
                )
            row.update({"ar_lo": ar_lo, "ar_hi": ar_hi, "ar_set_type": ar_kind})
            ar_type_by_h[h] = ar_kind

        if do_klm:
            klm_lo, klm_hi, klm_kind = _compute_kleibergen_lm_multi(
                dy_vals, xw_vals, W_ctl_mat, Z_mat, lags=h + 1, alpha=alpha_val,
                beta_hat=beta_h, se_hat=se_h,
            )
            row.update({"klm_lo": klm_lo, "klm_hi": klm_hi, "klm_set_type": klm_kind})
            klm_type_by_h[h] = klm_kind

        if do_sim and np.isfinite(beta_h):
            t_pos = np.array([pos_map[idx_val] for idx_val in sub.index], dtype=int)
            bread2 = np.linalg.pinv(X2_mat.T @ X2_mat)
            u_2sls = dy_vals - X_actual @ out["beta"]
            tsls_scores_full[t_pos, idx_h] = (X2_mat @ bread2[:, 1]) * u_2sls

            # Reduced-form whitened AR score at beta_h for simultaneous sup-AR projection
            W_inv = np.linalg.pinv(W_ctl_mat.T @ W_ctl_mat)
            Z_t = Z_mat - W_ctl_mat @ (W_inv @ (W_ctl_mat.T @ Z_mat))
            w_res = (dy_vals - beta_h * xw_vals)
            w_t = w_res - W_ctl_mat @ (W_inv @ (W_ctl_mat.T @ w_res))
            ZtZ_inv = np.linalg.pinv(Z_t.T @ Z_t)
            delta_w = ZtZ_inv @ (Z_t.T @ w_t)
            u_w = w_t - Z_t @ delta_w
            S_w = (Z_t * u_w[:, None]) @ ZtZ_inv  # (n, k_z)
            V_hh = _bartlett_lrv(S_w, S_w, h + 1)
            V_hh = 0.5 * (V_hh + V_hh.T)
            ew_v, ev_v = np.linalg.eigh(V_hh)
            inv_sq_v = (ev_v * (1.0 / np.sqrt(np.maximum(ew_v, 1e-30)))) @ ev_v.T
            ar_whitened_scores[t_pos, idx_h * k_z : (idx_h + 1) * k_z] = S_w @ inv_sq_v

        rows.append(row)

    # Simultaneous supt / sup-AR horizon projection across estimated horizons
    supt_crit_val: float | None = None
    ar_supt_crit_val: float | None = None
    if do_sim and rows:
        bw_joint = max(horizons_list) + 1
        Sigma_tsls = _bartlett_lrv(tsls_scores_full, tsls_scores_full, bw_joint)
        Sigma_tsls = 0.5 * (Sigma_tsls + Sigma_tsls.T)
        betas = np.array([float(r["beta"]) for r in rows], dtype=float)
        ses = np.array([float(r["se"]) for r in rows], dtype=float)
        valid_hs = np.flatnonzero(np.isfinite(betas) & (np.diag(Sigma_tsls) > 1e-24) & (ses > 0))
        if valid_hs.size >= 1:
            sb = supt_band(
                betas[valid_hs],
                Sigma_tsls[np.ix_(valid_hs, valid_hs)],
                method="plugin",
                alpha=alpha_val,
                n_mc=int(n_supt_mc),
                rng=int(supt_seed),
            )
            supt_crit_val = float(sb.crit_value)
        else:
            supt_crit_val = z_crit

        for r in rows:
            bh, seh = float(r["beta"]), float(r["se"])
            r["supt_lo"] = bh - supt_crit_val * seh if np.isfinite(bh) and np.isfinite(seh) else np.nan
            r["supt_hi"] = bh + supt_crit_val * seh if np.isfinite(bh) and np.isfinite(seh) else np.nan

        if do_ar or do_klm:
            Omega_ar = _bartlett_lrv(ar_whitened_scores, ar_whitened_scores, bw_joint)
            Omega_ar = 0.5 * (Omega_ar + Omega_ar.T)
            ew_a, ev_a = np.linalg.eigh(Omega_ar)
            fac_a = ev_a * np.sqrt(np.clip(ew_a, 0.0, None))
            rng_s = np.random.default_rng(int(supt_seed) + 1)
            Z_sim = rng_s.standard_normal((int(n_supt_mc), Omega_ar.shape[0])) @ fac_a.T
            Z_blk = Z_sim.reshape(int(n_supt_mc), len(horizons_list), k_z)
            sup_chi2 = np.max(np.sum(Z_blk ** 2, axis=2), axis=1)
            ar_supt_crit_val = float(max(chi2.ppf(1.0 - alpha_val, df=k_z), float(np.quantile(sup_chi2, 1.0 - alpha_val))))
            klm_supt_crit = float(max(chi2.ppf(1.0 - alpha_val, df=1), supt_crit_val ** 2))

            for r in rows:
                h_cur = int(r["h"])
                if h_cur not in horizon_inputs:
                    if do_ar:
                        r.update({"ar_supt_lo": np.nan, "ar_supt_hi": np.nan, "ar_supt_set_type": "empty"})
                    if do_klm:
                        r.update({"klm_supt_lo": np.nan, "klm_supt_hi": np.nan, "klm_supt_set_type": "empty"})
                    continue
                dy_v, xw_v, Wc_v, Zm_v, Wm_v = horizon_inputs[h_cur]
                bh_cur = float(r["beta"])
                se_cur = float(r["se"])
                if do_ar:
                    if k_z == 1:
                        asl, ash, ask = _compute_anderson_rubin_ci(
                            dy_v, xw_v, Wm_v, lags=h_cur + 1, alpha=alpha_val, crit_override=ar_supt_crit_val
                        )
                    else:
                        asl, ash, ask = _compute_anderson_rubin_multi(
                            dy_v, xw_v, Wc_v, Zm_v, lags=h_cur + 1, alpha=alpha_val,
                            beta_hat=bh_cur, se_hat=se_cur, crit_override=ar_supt_crit_val,
                        )
                    r.update({"ar_supt_lo": asl, "ar_supt_hi": ash, "ar_supt_set_type": ask})
                if do_klm:
                    ksl, ksh, ksk = _compute_kleibergen_lm_multi(
                        dy_v, xw_v, Wc_v, Zm_v, lags=h_cur + 1, alpha=alpha_val,
                        beta_hat=bh_cur, se_hat=se_cur, crit_override=klm_supt_crit,
                    )
                    r.update({"klm_supt_lo": ksl, "klm_supt_hi": ksh, "klm_supt_set_type": ksk})

    from ._results import LPResult

    method_str = "LP-IV (cumulative)" if cumulative else "LP-IV"
    res = LPResult(rows)
    if "h" in res.columns:
        res.index = res["h"]
    res.y_name = str(y)
    res.x_name = str(x)
    res.method = method_str
    res.is_cumulative = bool(cumulative)
    res.ci_level = 1.0 - alpha_val
    spec: dict[str, Any] = {
        "estimator": "lp_iv",
        "method": method_str,
        "y_name": str(y),
        "x_name": str(x),
        "z_names": list(z_names),
        "controls": list(ctl),
        "n_lags": int(n_lags_int),
        "horizons": list(horizons_list),
        "cumulative": bool(cumulative),
        "estimand": "cumulative_multiplier" if cumulative else "diff_from_t_minus_1",
        "outcome_formula": (
            "sum_{j=0..h}(y_{t+j} - y_{t-1}) / sum_{j=0..h} x_{t+j}"
            if cumulative
            else "y_{t+h} - y_{t-1}"
        ),
        "cov_type": "HAC",
        "kernel": "bartlett",
        "bandwidth_rule": "h + 1",
        "bandwidth_by_horizon": bw_by_h,
        "small_sample_correction": False,
        "cov_summary": "2SLS HAC Bartlett(h+1)",
        "alpha": float(alpha_val),
        "ci_level": float(1.0 - alpha_val),
        "interval_method": "normal_wald_plus_anderson_rubin" if do_ar else "normal_wald",
        "anderson_rubin": bool(do_ar),
        "kleibergen_lm": bool(do_klm),
        "patnaik_cv": bool(patnaik_cv),
        "simultaneous": bool(do_sim),
        "index_type": type(df.index).__name__,
        "allow_index_gaps": bool(allow_index_gaps and not cumulative),
        "n_obs_by_horizon": n_obs_by_h,
        "sample_start_by_horizon": start_by_h,
        "sample_end_by_horizon": end_by_h,
        "first_stage_f_by_horizon": f_by_h,
        "mop_f_by_horizon": mop_by_h,
        "mop_k_eff_by_horizon": keff_by_h,
        "mop_patnaik_cv_10_by_horizon": pat_cv10_by_h,
        "mop_patnaik_cv_20_by_horizon": pat_cv20_by_h,
        "mop_cv_10": float(cv_10_tab),
        "mop_cv_20": float(cv_20_tab),
        "weak_iv_horizons_10": weak_iv_hs,
    }
    if do_ar:
        spec["ar_set_type_by_horizon"] = ar_type_by_h
    if do_klm:
        spec["klm_set_type_by_horizon"] = klm_type_by_h
    if supt_crit_val is not None:
        spec["supt_crit"] = supt_crit_val
    if ar_supt_crit_val is not None:
        spec["ar_supt_crit"] = ar_supt_crit_val
    res._set_specification(spec)
    return res

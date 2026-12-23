"""Bai-Perron (1998, 2003) multiple structural breaks via DP.

Estimates the optimal partition for a regression y = X β + ε with up
to `max_breaks` breaks, subject to a minimum-segment-length constraint
(`trim` fraction of T).

:func:`bai_perron` covers the constant-regression model (y_t = μ_g + ε_t),
i.e. the "mean-shift" case; :func:`bai_perron_regression` takes any design X
whose coefficients all change at each break.

The algorithm:
  1. Pre-compute SSR(s, t) — the residual SS of OLS on segment [s, t].
  2. For each m ∈ {1, …, max_breaks}, find the partition into m+1
     segments that minimises total SSR, subject to each segment having
     length ≥ trim*T. Use dynamic programming.
  3. Sequential test sup F_T(ℓ+1 | ℓ) of Bai and Perron (1998, Section 3.3):
     keep the ℓ estimated breaks, add the single break that lowers the SSR
     most, and compare

         F = (SSR_ℓ − SSR_{ℓ+1}) / σ̂²,   σ̂² = SSR_{ℓ+1} / (T − (ℓ+2) q)

     with the critical value for ℓ breaks under the null, q changing
     coefficients, the trimming and the significance level
     (:mod:`puremacro.tests._bp_tables`). m̂ is the first ℓ that is not
     rejected; the user can override it via `force_m`.

The test assumes serially uncorrelated errors. Autocorrelated errors look like
level shifts and produce spurious breaks, so the functions warn when the
residuals are positively autocorrelated; ``hac_lags`` in :func:`bai_perron` replaces σ̂² by
a long-run variance.
"""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np

from .._linalg import _column_norms
from ._bp_tables import (
    LEVELS,
    MAX_COEFFICIENTS,
    MAX_NULL_BREAKS,
    SEQUENTIAL_CV,
    TRIMMINGS,
)


def _sequential_cv(ell: int, q: int, trim: float, alpha: float, func: str) -> float:
    """Critical value of sup F(ℓ+1 | ℓ); between trimmings, that of the smaller one.

    A smaller trimming has a larger critical value, so the choice is conservative.
    """
    level = next((lv for lv in LEVELS if abs(lv - alpha) < 1e-9), None)
    if level is None:
        raise ValueError(
            f"{func}: alpha must be one of {sorted(LEVELS)}, the levels tabulated by Bai "
            f"and Perron; got {alpha!r}"
        )
    if q > MAX_COEFFICIENTS:
        raise ValueError(
            f"{func}: critical values cover up to {MAX_COEFFICIENTS} changing coefficients; "
            f"X has {q}. Pass force_m to choose the number of breaks yourself."
        )
    below = [t for t in TRIMMINGS if t <= trim + 1e-9]
    if not below:
        raise ValueError(
            f"{func}: critical values start at trim={TRIMMINGS[0]}; got trim={trim!r}. "
            "Raise trim, or pass force_m to choose the number of breaks yourself."
        )
    return SEQUENTIAL_CV[(below[-1], level)][q - 1][min(ell, MAX_NULL_BREAKS)]


def _best_extra_break(
    ssr: np.ndarray, breaks: list[int], min_len: int
) -> tuple[float, list[int]] | None:
    """Total SSR after adding the best single break to a given partition.

    Returns ``(SSR, breaks)``, or ``None`` when no segment is long enough.
    """
    T = ssr.shape[0]
    edges = [0, *breaks, T]
    base = [float(ssr[a, b]) for a, b in zip(edges[:-1], edges[1:])]
    best: tuple[float, int] | None = None
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        cuts = np.arange(a + min_len, b - min_len + 1)
        if cuts.size == 0:
            continue
        cost = ssr[a, cuts] + ssr[cuts, b]
        j = int(np.argmin(cost))
        total = sum(base) - base[i] + float(cost[j])
        if best is None or total < best[0]:
            best = (total, int(cuts[j]))
    if best is None:
        return None
    return best[0], sorted([*breaks, best[1]])


def _bartlett_long_run_variance(u: np.ndarray, lags: int, dof: int) -> float:
    """Bartlett long-run variance of residuals, scaled by ``T / dof``."""
    s = float(u @ u)
    for ell in range(1, min(lags, len(u) - 1) + 1):
        s += 2.0 * (1.0 - ell / (lags + 1.0)) * float(u[ell:] @ u[:-ell])
    return s / dof


def _warn_autocorrelation(u: np.ndarray, func: str, advice: str) -> None:
    """Warn when the residuals have significant positive first-order autocorrelation.

    Negative autocorrelation makes the test conservative and is left alone.
    """
    n = len(u)
    denom = float(u @ u)
    if n < 10 or denom <= 0.0:
        return
    rho = float(u[1:] @ u[:-1]) / denom
    if rho * np.sqrt(n) > 2.576:
        warnings.warn(
            f"{func}: the residuals have first-order autocorrelation {rho:.2f}, but the "
            "sequential test assumes that they are uncorrelated; it finds spurious breaks "
            f"in persistent series. {advice}",
            UserWarning,
            stacklevel=3,
        )


def _segment_ssr(y: np.ndarray) -> np.ndarray:
    """SSR(s, t) = Σ_{i=s..t} (y_i - mean(y[s..t+1]))^2 for all (s, t)."""
    T = len(y)
    csum = np.concatenate([[0.0], np.cumsum(y)])
    csum2 = np.concatenate([[0.0], np.cumsum(y ** 2)])
    ssr = np.full((T, T + 1), np.inf)
    for s in range(T):
        for t in range(s + 1, T + 1):
            n = t - s
            mean = (csum[t] - csum[s]) / n
            sumsq = csum2[t] - csum2[s]
            ssr[s, t] = sumsq - n * mean ** 2
    return ssr


def _dp_partition(ssr: np.ndarray, m: int, min_len: int) -> tuple[list[int], float]:
    """Find the optimal m-break partition (i.e., m+1 segments).

    Returns (break_dates, total_SSR).
    """
    T = ssr.shape[0]
    # cost[k][t] = best total SSR partitioning [0, t] into k+1 segments.
    # We want cost[m][T].
    cost = np.full((m + 1, T + 1), np.inf)
    last = np.full((m + 1, T + 1), -1, dtype=int)  # back-pointer
    # k = 0: one segment [0, t]
    for t in range(min_len, T + 1):
        cost[0, t] = ssr[0, t]
    # k breaks: best of cost[k-1, s] + ssr[s, t]
    for k in range(1, m + 1):
        for t in range((k + 1) * min_len, T + 1):
            for s in range(k * min_len, t - min_len + 1):
                if cost[k - 1, s] + ssr[s, t] < cost[k, t]:
                    cost[k, t] = cost[k - 1, s] + ssr[s, t]
                    last[k, t] = s
    # Recover break dates
    breaks: list[int] = []
    t = T
    for k in range(m, 0, -1):
        s = int(last[k, t])
        if s < 0:
            break
        breaks.append(s)
        t = s
    breaks.reverse()
    return breaks, float(cost[m, T])


def bai_perron(y, max_breaks: int = 5, trim: float = 0.15,
                force_m: int | None = None, alpha: float = 0.05,
                hac_lags: int | str | None = None) -> dict:
    """Bai-Perron multiple structural breaks for a constant-regression model.

    Parameters
    ----------
    y : (T,) array without missing values.
    max_breaks : int — largest number of breaks considered.
    trim : float — minimum segment length as a fraction of T (at least 0.05 for the
        sequential test; critical values are those of the next smaller trimming in
        0.05, 0.10, 0.15, 0.20, 0.25).
    force_m : int or None — use this number of breaks instead of the test.
    alpha : 0.10, 0.05, 0.025 or 0.01 — level of each sequential test.
    hac_lags : int, 'auto' or None — number of autocovariances (Bartlett weights) in
        the variance of the test. ``None`` assumes uncorrelated errors, and warns
        when the residuals contradict it. ``'auto'`` uses
        ``ceil(1.1447 (a T)^(1/3))`` with ``a = 4 r^2 / ((1-r)^2 (1+r)^2)`` and
        ``r`` the first-order residual autocorrelation (Andrews 1991). The
        correction reduces the spurious breaks of a persistent series but does not
        eliminate them: in simulations with 120 observations, no break and an
        autocorrelation of 0.5, the 5% test finds a break in 53% of the samples
        with ``None`` and in 18% with ``'auto'``.

    Returns
    -------
    dict with keys:
        breaks : dict[int, list[int]] — for each m ∈ {0, …, max_breaks},
                 the optimal break dates (rising indices, exclusive — a
                 break at index k means segments [..k) and [k..])
        ssrs   : dict[int, float] — total SSR at each m
        selected_m : int — m̂ chosen by sequential F at level alpha
        max_breaks : int — input echoed
        f_stats : list[float] — sup F(ℓ+1 | ℓ) for each step carried out
        critical_values : list[float] — the values they were compared with
        alpha : float — input echoed
    """
    y = np.asarray(y, dtype=float).ravel()
    _require_finite(y, "bai_perron")
    if hac_lags is not None and hac_lags != "auto":
        if isinstance(hac_lags, (bool, str)) or int(hac_lags) != hac_lags or hac_lags < 0:
            raise ValueError(
                f"bai_perron: hac_lags must be a non-negative integer, 'auto' or None; got {hac_lags!r}"
            )
        hac_lags = int(hac_lags)
    T = len(y)
    min_len = max(1, int(np.floor(trim * T)))
    ssr = _segment_ssr(y)

    breaks: dict[int, list[int]] = {0: []}
    ssrs: dict[int, float] = {0: ssr[0, T]}
    for m in range(1, max_breaks + 1):
        if (m + 1) * min_len > T:
            breaks[m] = breaks[m - 1]
            ssrs[m] = ssrs[m - 1]
            continue
        b, total = _dp_partition(ssr, m, min_len)
        breaks[m] = b
        ssrs[m] = total

    def residuals(cuts: list[int]) -> np.ndarray:
        edges = [0, *cuts, T]
        return np.concatenate([y[a:b] - y[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])

    def variance(total: float, cuts: list[int], dof: int) -> float:
        if hac_lags is None:
            return total / dof
        u = residuals(cuts)
        lags = _andrews_lags(u) if isinstance(hac_lags, str) else hac_lags
        return _bartlett_long_run_variance(u, lags, dof)

    selected_m, f_stats, cvs = _select_sequentially(
        ssr, breaks, ssrs, 1, max_breaks, min_len, trim, alpha, force_m, "bai_perron", variance)
    if force_m is None and hac_lags is None:
        _warn_autocorrelation(
            residuals(breaks[selected_m]), "bai_perron",
            "Pass hac_lags='auto' to allow for the autocorrelation in the test.")

    return {
        "breaks": breaks,
        "ssrs": ssrs,
        "selected_m": int(selected_m),
        "max_breaks": int(max_breaks),
        "f_stats": f_stats,
        "critical_values": cvs,
        "alpha": float(alpha),
    }


def _require_finite(a: np.ndarray, func: str) -> None:
    bad = int(np.count_nonzero(~np.isfinite(a)))
    if bad:
        raise ValueError(
            f"{func}: the data have {bad} missing or infinite value(s); drop or interpolate "
            "them first."
        )


def _andrews_lags(u: np.ndarray) -> int:
    """Andrews (1991) AR(1) plug-in bandwidth for the Bartlett kernel, capped at T/4."""
    T = len(u)
    denom = float(u @ u)
    rho = float(np.clip(u[1:] @ u[:-1] / denom, -0.97, 0.97)) if denom > 0.0 else 0.0
    a = 4.0 * rho ** 2 / ((1.0 - rho) ** 2 * (1.0 + rho) ** 2)
    return int(min(np.ceil(1.1447 * (a * T) ** (1.0 / 3.0)), T // 4))


def _select_sequentially(
    ssr: np.ndarray,
    breaks: dict[int, list[int]],
    ssrs: dict[int, float],
    q: int,
    max_breaks: int,
    min_len: int,
    trim: float,
    alpha: float,
    force_m: int | None,
    func: str,
    variance: Callable[[float, list[int], int], float],
) -> tuple[int, list[float], list[float]]:
    """Number of breaks from the sup F(ℓ+1 | ℓ) sequence, with statistics and critical values."""
    if force_m is not None:
        return int(force_m), [], []
    T = ssr.shape[0]
    f_stats: list[float] = []
    cvs: list[float] = []
    for ell in range(max_breaks):
        cv = _sequential_cv(ell, q, trim, alpha, func)
        extra = _best_extra_break(ssr, breaks[ell], min_len)
        dof = T - (ell + 2) * q
        if extra is None or dof <= 0 or extra[0] <= 0.0:
            return ell, f_stats, cvs
        f_stats.append(float((ssrs[ell] - extra[0]) / variance(extra[0], extra[1], dof)))
        cvs.append(cv)
        if not f_stats[-1] > cv:
            return ell, f_stats, cvs
    return max_breaks, f_stats, cvs


def _segment_ssr_regression(y: np.ndarray, X: np.ndarray, min_len: int) -> np.ndarray:
    """SSR(s, t) of OLS y[s:t] on X[s:t] for all valid (s, t) with t-s >= min_len."""
    T, k = X.shape
    ssr = np.full((T, T + 1), np.inf)
    for s in range(T):
        # Iterate t expanding from s + min_len so every segment has identifiable OLS.
        for t in range(s + min_len, T + 1):
            Xs = X[s:t]
            ys = y[s:t]
            try:
                beta, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
                resid = ys - Xs @ beta
                ssr[s, t] = float(resid @ resid)
            except np.linalg.LinAlgError:
                continue
    return ssr


def bai_perron_regression(y, X, max_breaks: int = 5, trim: float = 0.15,
                          force_m: int | None = None, alpha: float = 0.05) -> dict:
    """Bai-Perron multiple breaks for a generic regression y = X beta + u.

    Identical DP recursion to ``bai_perron``, but each segment is fit by
    full OLS on the supplied design matrix X (e.g., y_t = alpha + x_t' beta + u_t
    where the intercept and slopes both shift across regimes).

    Parameters
    ----------
    y : (T,) ndarray
    X : (T, k) ndarray (include a constant column if you want intercept shifts)
    max_breaks : int
    trim : float — minimum-segment fraction.
    force_m : int or None — override sequential-F selection.
    alpha : 0.10, 0.05, 0.025 or 0.01 — level of each sequential test. The critical
        value depends on the number of columns of X (at most 10), since all the
        coefficients change at a break.

    The test assumes serially uncorrelated errors and warns when the residuals are
    autocorrelated; lags of y in X are the usual remedy.

    Returns
    -------
    Same dict as ``bai_perron``.
    """
    y = np.asarray(y, dtype=float).ravel()
    X = np.atleast_2d(X if np.asarray(X).ndim > 1 else np.asarray(X)[:, None]).astype(float)
    _require_finite(y, "bai_perron_regression (y)")
    _require_finite(X, "bai_perron_regression (X)")
    X = X / _column_norms(X)  # the residuals do not depend on the units of the regressors
    T = len(y)
    k = X.shape[1]
    min_len = max(k + 1, int(np.floor(trim * T)))
    ssr = _segment_ssr_regression(y, X, min_len)

    breaks: dict[int, list[int]] = {0: []}
    ssrs: dict[int, float] = {0: ssr[0, T]}
    for m in range(1, max_breaks + 1):
        if (m + 1) * min_len > T:
            breaks[m] = breaks[m - 1]
            ssrs[m] = ssrs[m - 1]
            continue
        b, total = _dp_partition(ssr, m, min_len)
        breaks[m] = b
        ssrs[m] = total

    selected_m, f_stats, cvs = _select_sequentially(
        ssr, breaks, ssrs, k, max_breaks, min_len, trim, alpha, force_m,
        "bai_perron_regression", lambda total, _cuts, dof: total / dof)
    if force_m is None:
        edges = [0, *breaks[selected_m], T]
        u = np.concatenate([
            y[a:b] - X[a:b] @ np.linalg.lstsq(X[a:b], y[a:b], rcond=None)[0]
            for a, b in zip(edges[:-1], edges[1:])
        ])
        _warn_autocorrelation(
            u, "bai_perron_regression", "Add lags of y to X, or judge the breaks with care.")

    return {
        "breaks": breaks,
        "ssrs": ssrs,
        "selected_m": int(selected_m),
        "max_breaks": int(max_breaks),
        "f_stats": f_stats,
        "critical_values": cvs,
        "alpha": float(alpha),
    }


__all__ = ["bai_perron", "bai_perron_regression"]

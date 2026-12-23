"""Diebold-Yilmaz (2009, 2012) spillover index via FEVD.

Total spillover index:
    S(H) = 100 * (sum_{i != j} theta_tilde_{ij}(H)) / N
where theta_tilde_{ij}(H) is the share of variable i's H-step forecast-error
variance attributable to shock j (FEVD), normalised so each row sums to 1. The
H-step error accumulates the moving-average terms h = 0, ..., H - 1.

Directional measures and the pairwise N x N matrix are also returned.

The default is the generalised FEVD of Pesaran and Shin (1998) used by
Diebold-Yilmaz (2012), which does not depend on the order of the variables. The
Cholesky FEVD of Diebold-Yilmaz (2009), which does, is available as an option.

References
----------
Diebold, F. X. and Yilmaz, K. (2009). Measuring financial asset return and
    volatility spillovers, with application to global equity markets. Economic
    Journal 119(534), 158-171.
Diebold, F. X. and Yilmaz, K. (2012). Better to give than to receive: predictive
    directional measurement of volatility spillovers. International Journal of
    Forecasting 28(1), 57-66.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .._linalg import scaled_lstsq
from ..var.estimate import estimate_var
from ..var.identify.cholesky import cholesky_factor
from ..var.irf import fevd as compute_fevd, gfevd as compute_gfevd


def spillover_index(
    returns_panel: pd.DataFrame,
    var_lags: int = 4,
    fevd_horizon: int = 12,
    window: int | None = None,
    identification: str = "gfevd",
) -> dict:
    """Compute the Diebold-Yilmaz total / directional / pairwise spillover.

    Parameters
    ----------
    returns_panel : pd.DataFrame
        Panel of return / growth-rate series, shape (T, n), one row per
        consecutive period. Rows with missing values are reported with a warning
        and left out together with every observation that has them among its lags;
        rows on either side of a gap are not treated as consecutive.
    var_lags : int
        Number of VAR lags p.
    fevd_horizon : int
        Forecast horizon H >= 1: the decomposition of the H-step-ahead forecast
        error, which sums the moving-average terms 0 to H - 1 as in Diebold-Yilmaz
        (2012). H = 1 is the one-step error, whose shares are squared residual
        correlations.
    window : int or None
        If given, roll a window of this many rows across the panel and attach a
        time series of total spillover under key ``total_series``. Windows whose
        VAR cannot be estimated are left out of it, with a warning, and listed
        under ``failed_windows``.
    identification : {"gfevd", "cholesky"}
        FEVD identification scheme. ``gfevd`` (Pesaran-Shin 1998,
        Diebold-Yilmaz 2012) is order-invariant and the modern default;
        ``cholesky`` reproduces Diebold-Yilmaz 2009 and depends on the
        column order of ``returns_panel``.

    Returns
    -------
    dict with keys:
        total             : float — total spillover index (%)
        directional_to    : (n,) array — to-spillover for each variable (%)
        directional_from  : (n,) array — from-spillover for each variable (%)
        net               : (n,) array — net spillover = to - from
        pairwise_matrix   : (n, n) array — normalised FEVD matrix theta
        total_series      : pd.Series (only when window is not None)
        failed_windows    : list of end dates of the windows left out
                            (only when window is not None)
    """
    if isinstance(fevd_horizon, bool) or int(fevd_horizon) != fevd_horizon or fevd_horizon < 1:
        raise ValueError(
            f"spillover_index: fevd_horizon must be an integer >= 1 (steps ahead), got {fevd_horizon!r}"
        )
    fevd_horizon = int(fevd_horizon)
    Y = returns_panel.astype(float).replace([np.inf, -np.inf], np.nan)
    complete = Y.notna().all(axis=1).to_numpy()
    if not complete.any():
        raise ValueError("spillover_index: no row of returns_panel is complete.")
    # Series that start late or end early only shorten the sample.
    first, last = np.flatnonzero(complete)[[0, -1]]
    Y, inside = Y.iloc[first: last + 1], complete[first: last + 1]
    if not complete.all():
        warnings.warn(
            f"spillover_index: {int(np.sum(~complete))} of {len(complete)} rows have missing values, "
            f"{int(np.sum(~inside))} of them inside the sample. They are left out, together with the "
            "observations that need them as lags.",
            UserWarning,
            stacklevel=2,
        )
    if window is None:
        return _compute_one(Y.values, var_lags, fevd_horizon, identification)
    # Rolling window
    series = []
    dates = []
    failed = []
    for end in range(window, len(Y) + 1):
        sub = Y.iloc[end - window: end]
        try:
            s = _compute_one(sub.values, var_lags, fevd_horizon, identification)
            series.append(s["total"])
            dates.append(Y.index[end - 1])
        except (np.linalg.LinAlgError, ValueError):
            failed.append(Y.index[end - 1])
    out = _compute_one(Y.values, var_lags, fevd_horizon, identification)
    out["total_series"] = pd.Series(series, index=dates)
    out["failed_windows"] = failed
    if failed:
        warnings.warn(
            f"spillover_index: the VAR could not be estimated in {len(failed)} of "
            f"{len(series) + len(failed)} windows (ending {failed[0]!s}"
            f"{' to ' + str(failed[-1]) if len(failed) > 1 else ''}); they are absent from "
            "total_series. Lengthen the window or drop series that do not vary.",
            UserWarning,
            stacklevel=2,
        )
    return out


def _fit_var(Y: np.ndarray, p: int) -> tuple[list[np.ndarray], np.ndarray]:
    """VAR(p) coefficients and residual covariance from the complete lag windows."""
    T, n = Y.shape
    rows = np.isfinite(Y).all(axis=1)
    usable = np.array([rows[t - p: t + 1].all() for t in range(p, T)], dtype=bool)
    spare = int(usable.sum()) - 1 - n * p
    if spare < 1:
        raise ValueError(
            f"spillover_index: {int(usable.sum())} usable observations cannot estimate a VAR({p}) in "
            f"{n} variables; use fewer lags or more data."
        )
    if usable.all():
        A_list, _c, Sigma, _resid, _X = estimate_var(Y, p)
        return A_list, Sigma
    X = np.column_stack([np.ones(T - p)] + [Y[p - l: T - l] for l in range(1, p + 1)])[usable]
    target = Y[p:][usable]
    B = scaled_lstsq(X, target)
    resid = target - X @ B
    return [B[1 + l * n: 1 + (l + 1) * n].T for l in range(p)], resid.T @ resid / spare


def _compute_one(Y: np.ndarray, p: int, H: int, identification: str = "gfevd") -> dict:
    """Estimate VAR, compute FEVD, and return spillover measures."""
    A_list, Sigma = _fit_var(np.asarray(Y, dtype=float), p)
    # The arrays below hold the h-step-ahead error at index h - 1.
    if identification == "cholesky":
        B0 = cholesky_factor(Sigma)
        fev = compute_fevd(A_list, B0, H - 1)
        theta = fev[H - 1]
    elif identification == "gfevd":
        gfev = compute_gfevd(A_list, Sigma, H - 1, normalize=True)
        theta = gfev[H - 1]
    else:
        raise ValueError(f"unknown identification {identification!r}")
    n = theta.shape[0]
    # Total: 100 * (off-diagonal sum) / n
    off_diag_sum = float(theta.sum() - np.trace(theta))
    total = 100.0 * off_diag_sum / n
    # Directional to-others: column sums minus diagonal (off-diag col sums) / n
    dir_to = 100.0 * (theta.sum(axis=0) - np.diag(theta)) / n
    # Directional from-others: row sums minus diagonal (off-diag row sums) / n
    dir_from = 100.0 * (theta.sum(axis=1) - np.diag(theta)) / n
    net = dir_to - dir_from
    return {
        "total": float(total),
        "directional_to": dir_to,
        "directional_from": dir_from,
        "net": net,
        "pairwise_matrix": theta,
    }


__all__ = ["spillover_index"]

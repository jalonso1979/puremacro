"""Diebold-Mariano (1995) + Giacomini-White (2006) forecast tests.

DM tests unconditional equal predictive ability of two forecasts.
GW tests conditional predictive ability — i.e., whether the loss
differential is forecastable from a vector of conditioning variables.

Small-sample correction (Harvey-Leybourne-Newbold 1997) applied to DM.

For ``h``-step forecasts both tests estimate the long-run variance with equal
weights on the first ``h-1`` autocovariances, as the papers do; see
:mod:`puremacro.forecast._lrv` for the fallback when that is not positive.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm, t as t_dist

from .._data_helpers import complete_vectors, require_same_rows
from ._lrv import forecast_long_run_variance


def _loss_diff(e1: np.ndarray, e2: np.ndarray, loss: str, power: float) -> np.ndarray:
    """Per-period loss differential L1 - L2."""
    e1 = np.asarray(e1, dtype=float).ravel()
    e2 = np.asarray(e2, dtype=float).ravel()
    if loss == "mse":
        return e1 ** 2 - e2 ** 2
    if loss == "mae":
        return np.abs(e1) - np.abs(e2)
    if loss == "lp":
        return np.abs(e1) ** power - np.abs(e2) ** power
    raise ValueError(f"unknown loss {loss!r}")


def diebold_mariano(e1, e2, h: int = 1, loss: str = "mse", power: float = 2.0,
                    small_sample: bool = True,
                    kernel: str = "rectangular") -> dict:
    """Diebold-Mariano (1995) test of H_0: E[L(e1) - L(e2)] = 0.

    The variance of the mean loss differential is
    ``(g0 + 2 (g1 + ... + g_{h-1})) / T``: the autocovariances of an ``h``-step
    differential get equal weights up to ``h-1`` (Diebold and Mariano 1995; the
    default of R's ``forecast::dm.test``). If the estimate is not positive the
    function warns and uses Bartlett weights. ``kernel="bartlett"`` uses them from
    the start, as version 7.1.1 and earlier did; they understate the variance when
    ``h > 1`` and reject too often. ``kernel`` in the result names the one used.

    With small_sample=True, applies the Harvey-Leybourne-Newbold (1997)
    correction: t* = sqrt((T + 1 - 2h + h(h-1)/T) / T) * t, compared with a t
    distribution with T-1 degrees of freedom.

    ``e1`` and ``e2`` hold the errors of the same periods in the same order. Series
    with different dates and missing values raise ``ValueError``.
    """
    e1, e2 = complete_vectors("diebold_mariano", e1=e1, e2=e2)
    d = _loss_diff(e1, e2, loss, power)
    T = len(d)
    d_bar = float(np.mean(d))
    L = max(0, h - 1)
    S, used = forecast_long_run_variance((d - d_bar)[:, None], h, kernel, "diebold_mariano")
    s2 = float(S[0, 0])
    if s2 <= 0:
        return {"stat": np.nan, "p_value": np.nan,
                "n_obs": int(T), "lag_used": int(L), "kernel": used}
    stat = d_bar / np.sqrt(s2 / T)
    if small_sample and T > 0:
        correction = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
        stat = correction * stat
        # Use t-distribution with T-1 df under HLN correction
        p_value = 2.0 * t_dist.sf(abs(stat), df=T - 1)
    else:
        p_value = 2.0 * norm.sf(abs(stat))
    return {
        "stat": float(stat),
        "p_value": float(p_value),
        "n_obs": int(T),
        "lag_used": int(L),
        "kernel": used,
    }


def giacomini_white(e1, e2, h: int = 1, conditioning_vars=None,
                    loss: str = "mse", power: float = 2.0,
                    kernel: str = "rectangular") -> dict:
    """Giacomini-White (2006) conditional predictive ability test.

    H_0: E[L_diff_t * h_t] = 0 for instrument vector h_t. Test stat is
    a Wald chi-squared with df = q (the number of conditioning variables
    plus one for the constant).

    If `conditioning_vars` is None or has 0 columns, falls back to a
    constant — effectively the unconditional DM-style test using a
    chi-square(1) reference distribution.

    For ``h > 1`` the covariance of the moments sums ``h-1`` autocovariances. The
    weights must tend to one for the test to have the right size (Giacomini and
    White 2006, multistep tests), so they are equal; if the matrix is not positive
    definite the function warns and uses Bartlett weights. ``kernel="bartlett"``
    reproduces version 7.1.1 and earlier.

    The errors and ``conditioning_vars`` have one row per period, in the same order.
    Different dates and missing values raise ``ValueError``.
    """
    require_same_rows("giacomini_white", e1=e1, e2=e2, conditioning_vars=conditioning_vars)
    e1, e2 = complete_vectors("giacomini_white", e1=e1, e2=e2)
    d = _loss_diff(e1, e2, loss, power)
    T = len(d)
    if conditioning_vars is None or (
        hasattr(conditioning_vars, "shape") and conditioning_vars.shape[-1] == 0
    ):
        H = np.ones((T, 1))
    else:
        H = np.asarray(conditioning_vars, dtype=float)
        if H.ndim == 1:
            H = H.reshape(-1, 1)
        if len(H) != T or not np.all(np.isfinite(H)):
            raise ValueError(
                f"giacomini_white: conditioning_vars needs {T} complete rows, one per forecast "
                f"error; it has {len(H)} rows and {int((~np.isfinite(H)).sum())} missing or "
                "infinite value(s). Drop those periods from the errors as well."
            )
        # Stack a constant
        H = np.column_stack([np.ones(T), H])
    # Sample moment Z_T = mean(H * d)
    moments = H * d[:, None]
    Z = moments.mean(axis=0)
    Sigma, used = forecast_long_run_variance(moments, h, kernel, "giacomini_white")
    try:
        Sigma_inv = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        return {"stat": np.nan, "p_value": np.nan, "df": Sigma.shape[0], "kernel": used}
    stat = T * (Z @ Sigma_inv @ Z)
    df = Sigma.shape[0]
    p_value = chi2.sf(stat, df=df)
    return {
        "stat": float(stat),
        "p_value": float(p_value),
        "df": int(df),
        "kernel": used,
    }


__all__ = ["diebold_mariano", "giacomini_white"]

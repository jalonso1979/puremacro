"""Reduced-form VAR(p) estimator and lag-selection helpers."""

from __future__ import annotations

import warnings

import numpy as np

from .._linalg import safe_cholesky


def estimate_var(Y: np.ndarray, p: int | None = None, *, lags: int | None = None):
    """OLS estimation with a constant.

    Parameters
    ----------
    Y : array-like of shape (T, n)
        Endogenous variables. Can be a NumPy ndarray or pandas DataFrame.
    p : int, optional
        Lag order (positional or keyword).
    lags : int, optional
        Keyword alias for ``p``.

    Returns
    -------
    VarEstimateResult
        Frozen dataclass with attributes ``A_list``, ``c``, ``Sigma``,
        ``resid``, ``X``, ``names``. Iterable so existing 5-tuple unpacks continue to work.
    """
    from ._results import VarEstimateResult

    if lags is not None:
        if p is not None and p != lags:
            raise ValueError(f"Conflicting lag arguments: p={p}, lags={lags}")
        p = lags
    if p is None:
        raise ValueError("Must specify lag order via positional `p` or keyword `lags=...`")

    names: tuple[str, ...] = ()
    if hasattr(Y, "columns"):
        names = tuple(str(c) for c in Y.columns)

    Y_arr = np.asarray(Y, dtype=float)
    T, n = Y_arr.shape
    # `np.linalg.lstsq` does NOT raise on a non-finite design matrix. LAPACK
    # prints "** On entry to DLASCL parameter number 4 had an illegal value"
    # straight to the terminal -- bypassing sys.stderr, so it survives a `2>`
    # redirect and is invisible to pytest -- and then returns a coefficient
    # matrix of NaN. Every downstream object (Sigma, the residuals, every IRF
    # and every bootstrap band built on them) is silently NaN-valued but
    # perfectly well-formed. This is the whole package's second promise, so it
    # is a named error here rather than garbage downstream.
    # asarray first: callers pass DataFrames here too, and `np.isfinite(df)`
    # returns a DataFrame whose truth value is ambiguous.
    finite = np.isfinite(Y_arr)
    if not finite.all():
        bad = int((~finite).sum())
        raise np.linalg.LinAlgError(
            f"estimate_var: Y contains {bad} non-finite value(s). OLS on them "
            "returns all-NaN coefficients without raising, so every IRF and "
            "band built from this fit would be NaN. Drop or interpolate the "
            "missing observations first."
        )
    X = np.column_stack([np.ones(T - p)] + [Y_arr[p - l - 1 : T - l - 1] for l in range(p)])
    Yd = Y_arr[p:]
    B = np.linalg.lstsq(X, Yd, rcond=None)[0]
    c = B[0]
    A_list = [B[1 + l * n : 1 + (l + 1) * n].T for l in range(p)]
    resid = Yd - X @ B
    Sigma = resid.T @ resid / (T - p - 1 - n * p)
    return VarEstimateResult(A_list=A_list, c=c, Sigma=Sigma, resid=resid, X=X, names=names)


_LAG_CRITERIA = ("aic", "hq", "bic")


def _select_order(Y, maxlags: int, ic: str, *, caller: str) -> int:
    """Order in ``1..maxlags`` that minimises an information criterion."""
    key = ic.strip().lower() if isinstance(ic, str) else ic
    if key not in _LAG_CRITERIA:
        raise ValueError(f"{caller}: unknown criterion {ic!r}; use 'aic', 'hq' or 'bic'.")
    maxlags = int(maxlags)
    if maxlags < 1:
        raise ValueError(f"{caller}: maxlags must be >= 1; got {maxlags}.")
    Y_arr = np.asarray(Y, dtype=float)
    if Y_arr.ndim != 2:
        raise ValueError(f"{caller}: Y must be a (T, n) matrix; got shape {Y_arr.shape}.")
    T, n = Y_arr.shape
    if not np.isfinite(Y_arr).all():
        raise np.linalg.LinAlgError(
            f"{caller}: Y contains {int((~np.isfinite(Y_arr)).sum())} non-finite "
            "value(s). Drop or interpolate the missing observations first."
        )
    # The residual covariance of a VAR(m) has full rank only if the T - m
    # observations exceed the 1 + n m regressors by at least n.
    feasible = (T - 1 - n) // (n + 1)
    if feasible < 1:
        raise ValueError(
            f"{caller}: the sample is too short: {T} observations of {n} variables "
            "cannot estimate a VAR(1) with a full-rank residual covariance."
        )
    if maxlags > feasible:
        warnings.warn(
            f"{caller}: maxlags={maxlags} cannot be estimated with {T} observations "
            f"of {n} variables; orders 1 to {feasible} are compared instead.",
            RuntimeWarning,
            stacklevel=3,
        )
        maxlags = feasible
    # Rescaling shifts every criterion by the same constant and keeps the rank
    # check below independent of units.
    sd = Y_arr.std(axis=0)
    if not np.all(sd > 1e-12 * np.maximum(1e-300, np.abs(Y_arr).max(axis=0))):
        raise np.linalg.LinAlgError(f"{caller}: Y contains a constant column.")
    Y_std = (Y_arr - Y_arr.mean(axis=0)) / sd

    N = T - maxlags
    penalty = {"aic": 2.0, "hq": 2.0 * np.log(np.log(N)), "bic": np.log(N)}[key]
    best_p, best_val = 1, np.inf
    for p in range(1, maxlags + 1):
        # Dropping the first maxlags - p rows gives every order the same N targets.
        resid = estimate_var(Y_std[maxlags - p :], p).resid
        chol = safe_cholesky(resid.T @ resid / N, name=f"{caller} (VAR({p}) residuals)")
        val = 2.0 * float(np.log(np.diag(chol)).sum()) + penalty * p * n * n / N
        if val < best_val:
            best_p, best_val = p, val

    # As the regressors approach N, log|S_p| falls without bound and outruns
    # every penalty, so the longest order wins whatever the true one is.
    left = N - 1 - n * best_p
    if left < 3 * n:
        smaller = (T - 1 - 3 * n) // (n + 1)
        advice = (
            f"Pass maxlags={smaller} or less" if smaller >= 1
            else "Use fewer variables or a longer sample"
        )
        warnings.warn(
            f"{caller}: the selected order {best_p} has {1 + n * best_p} regressors per "
            f"equation for {N} observations. With so few residual degrees of freedom "
            f"({left} for {n} variables) the criterion favours long lags whatever the "
            f"true order. {advice}, or set the order by hand.",
            RuntimeWarning,
            stacklevel=3,
        )
    return best_p


def select_lag_bic(Y: np.ndarray, max_p: int = 8, *, max_lags: int | None = None) -> int:
    """VAR order chosen by BIC; ``lag_select(Y, max_p, ic="bic")``."""
    if max_lags is not None:
        max_p = max_lags
    return _select_order(Y, max_p, "bic", caller="select_lag_bic")


def lag_select(Y, maxlags=8, ic="bic", *, max_lags: int | None = None):
    """Choose the VAR lag order by an information criterion.

    Minimises, over ``p = 1, ..., maxlags``,

        ``log|S_p| + c * p * n**2 / N``,  ``c = 2`` (AIC), ``2 log(log N)`` (HQ)
        or ``log N`` (BIC),

    where ``S_p = U'U / N`` is the maximum-likelihood residual covariance and
    all orders use the same ``N = T - maxlags`` observations (Luetkepohl 2005,
    section 4.3). statsmodels' ``VAR.select_order`` applies the same criteria;
    it also considers order zero, which this function does not.

    Parameters
    ----------
    Y : array-like, shape (T, n)
        Data without missing values.
    maxlags : int, default 8
        Largest order considered (``max_lags`` is an alias). The choice can
        depend on it, because it sets the common sample. Orders that the sample
        cannot estimate are dropped with a ``RuntimeWarning``. A second
        ``RuntimeWarning`` reports a selected order that leaves fewer than
        ``3 n`` residual degrees of freedom per equation: close to that limit
        all three criteria pick the longest lag, so use a smaller ``maxlags``.
    ic : {"aic", "hq", "bic"}, default "bic"
        Criterion, in any case.

    Returns
    -------
    int
        The selected order.

    Raises
    ------
    ValueError
        For an unknown criterion or a sample too short for a VAR(1).
    numpy.linalg.LinAlgError
        For missing values, a constant column or linearly dependent columns.

    Notes
    -----
    ``fit_var(Y, p).Sigma`` divides by ``T - p - 1 - n p`` and is not the
    covariance of these criteria: with it, ``log|Sigma|`` already contains a
    penalty of about ``n**2 p / T``.
    """
    if max_lags is not None:
        maxlags = max_lags
    return _select_order(Y, maxlags, ic, caller="lag_select")


def companion(A_list):
    """Return (np × np) companion matrix for stability checks."""
    p = len(A_list)
    n = A_list[0].shape[0]
    C = np.zeros((n * p, n * p))
    C[:n] = np.hstack(A_list)
    if p > 1:
        C[n:, :-n] = np.eye(n * (p - 1))
    return C


def is_stable(A_list):
    """Eigenvalues of companion all inside the unit circle."""
    eigs = np.linalg.eigvals(companion(A_list))
    return bool(np.all(np.abs(eigs) < 1.0))

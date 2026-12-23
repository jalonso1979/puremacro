"""Portfolio optimization, covariance shrinkage, HRP, and Black-Litterman allocation.

Strictly Pyodide-compatible implementation built on ``numpy`` and ``scipy``:
- Covariance shrinkage: analytical Ledoit-Wolf (2004) and Marčenko-Pastur RMT denoising.
- Classical & modern optimization: Max-Sharpe, Minimum-Variance, Target-Return,
  Equal-Risk-Contribution (Maillard-Roncalli-Teïletche 2010 / Spinu 2013),
  Hierarchical Risk Parity (López de Prado 2016), Rockafellar-Uryasev (2000)
  Minimum-CVaR, Fractional Kelly, and Equal-Weight.
- Bayesian views: Black-Litterman (1992) with He-Litterman (1999) and Idzorek (2005)
  confidence levels.
"""
from __future__ import annotations

import warnings
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linprog, minimize
from scipy.spatial.distance import squareform
from scipy.stats import norm

from puremacro._warnings import _caller_stacklevel
from puremacro.portfolio._inputs import (
    check_finite,
    default_names,
    index_of,
    is_labelled,
    named_vector,
    resolve_periods_per_year,
    warn_if_percent,
)
from puremacro.portfolio._results import AllocationResult

__all__ = [
    "shrink_covariance",
    "optimize_portfolio",
    "markowitz_frontier",
    "hierarchical_risk_parity",
    "black_litterman",
]


_COV_UNITS = ("per_period", "annual")

#: Relative first-order optimality gap above which weights are reported as not converged.
_GAP_TOL = 1e-3

_SINGULAR_ADVICE = (
    "A nearly singular covariance is the usual cause: use more observations than assets, or "
    "shrink='ledoit_wolf'."
)


def _extract_returns_and_names(
    data: np.ndarray | pd.DataFrame | pd.Series | Sequence[float],
    asset_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Coerce an array, DataFrame or labelled Series and extract asset names."""
    arr = np.asarray(data, dtype=float)
    n_assets = arr.shape[-1] if arr.ndim else 0
    if asset_names is not None:
        names = tuple(str(c) for c in asset_names)
        if arr.ndim in (1, 2) and len(names) != n_assets:
            raise ValueError(f"asset_names has {len(names)} entries for {n_assets} assets.")
    elif isinstance(data, pd.DataFrame):
        names = tuple(str(c) for c in data.columns)
    elif isinstance(data, pd.Series) and is_labelled(data.index):
        names = tuple(str(c) for c in data.index)
    else:
        names = default_names(n_assets)
    return arr, names


def _check_returns(
    arr: np.ndarray, names: tuple[str, ...], func: str, *, stacklevel: int = 4
) -> None:
    """Refuse missing returns and warn about percent-scaled ones."""
    check_finite(arr, names, func)
    warn_if_percent(arr, names, func, stacklevel=stacklevel)


def _data_labels(data: Any) -> tuple[str, ...] | None:
    """Asset labels carried by the data themselves (not by ``asset_names``)."""
    if isinstance(data, pd.DataFrame) and is_labelled(data.columns):
        return tuple(str(c) for c in data.columns)
    if isinstance(data, pd.Series) and is_labelled(data.index):
        return tuple(str(c) for c in data.index)
    return None


def _read_cov(
    cov: Any,
    n_assets: int,
    labels: tuple[str, ...] | None,
    func: str,
    names: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Validate a supplied covariance and put its assets in the order of the data.

    A labelled DataFrame is matched by name to the ``labels`` of the data or to
    the ``names`` given to the assets, whichever hold its columns. Labels that
    match neither raise when the data carry their own; anything else is taken to
    be in the order of the data already.
    """
    arr = np.asarray(cov, dtype=float)
    if arr.shape != (n_assets, n_assets):
        raise ValueError(f"{func}: cov has shape {arr.shape}; expected ({n_assets}, {n_assets}).")
    if isinstance(cov, pd.DataFrame) and is_labelled(cov.columns):
        cols = [str(c) for c in cov.columns]
        if is_labelled(cov.index) and [str(c) for c in cov.index] != cols:
            raise ValueError(
                f"{func}: the rows and columns of cov are labelled differently: {list(cov.index)} and "
                f"{cols}. Both need the same labels in the same order; cov.loc[cov.columns] puts the "
                "rows in the order of the columns."
            )
        known = [given for given in (labels, names) if given is not None]
        match = next((given for given in known if set(given) == set(cols)), None)
        if match is not None and len(set(cols)) == len(cols):
            order = [cols.index(name) for name in match]
            arr = arr[np.ix_(order, order)]
        elif labels is not None:
            raise ValueError(f"{func}: cov is labelled {cols} but the assets are {list(labels)}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{func}: cov holds NaN or infinite values.")
    scale = max(float(np.max(np.abs(arr))), np.finfo(float).tiny)
    asymmetry = float(np.max(np.abs(arr - arr.T))) / scale
    lowest = float(np.min(np.linalg.eigvalsh(0.5 * (arr + arr.T)))) / scale
    if asymmetry > 1e-6 or lowest < -1e-8:
        warnings.warn(
            f"{func}: cov is not a covariance matrix (relative asymmetry {asymmetry:.1e}, "
            f"smallest relative eigenvalue {lowest:.1e}). It is replaced by its symmetric part "
            "with negative eigenvalues set to zero.",
            UserWarning,
            stacklevel=4,
        )
    return arr


def _cov_scale(
    cov: np.ndarray,
    cov_units: str | None,
    periods_per_year: float,
    sample_var: np.ndarray | None,
    func: str,
) -> tuple[float, str]:
    """Factor that annualizes a supplied covariance, and the unit it was read in.

    The unit is never inferred from the numbers. They only serve to warn when
    the variances sit nearer to the other unit than to the one in force.
    """
    if cov_units is not None and cov_units not in _COV_UNITS:
        raise ValueError(f"{func}: cov_units must be one of {_COV_UNITS}; got {cov_units!r}")
    units = cov_units or ("per_period" if sample_var is not None else "annual")
    p_yr = float(periods_per_year)
    if sample_var is not None and p_yr > 1.0:
        diag = np.diag(cov)
        ok = (sample_var > 0.0) & (diag > 0.0)
        if ok.any():
            ratio = float(np.exp(np.mean(np.log(diag[ok] / sample_var[ok]))))
            # A stated unit is only questioned when the numbers match the other one.
            if cov_units is None:
                doubtful = ratio > np.sqrt(p_yr)
            elif units == "per_period":
                doubtful = ratio > 0.8 * p_yr
            else:
                doubtful = ratio < 1.25
            if doubtful:
                other = "annual" if units == "per_period" else "per_period"
                warnings.warn(
                    f"{func}: cov is read as {units}, but its variances are {ratio:.3g} times the "
                    f"per-period sample variances with periods_per_year={p_yr:g}, which looks like "
                    f"a covariance in {other} units. Pass cov_units={other!r} if so"
                    + (f", or cov_units={units!r} to confirm." if cov_units is None else "."),
                    UserWarning,
                    stacklevel=4,
                )
    return (p_yr if units == "per_period" else 1.0), units


def _weight_bounds(
    n_assets: int, long_only: bool, max_weight: float, min_weight: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Common lower and upper weight bounds, refusing a set that cannot sum to one."""
    lb = max(0.0, float(min_weight)) if long_only else (
        float(min_weight) if min_weight != 0.0 else -float(max_weight)
    )
    ub = float(max_weight)
    if lb > ub or lb * n_assets > 1.0 + 1e-9 or ub * n_assets < 1.0 - 1e-9:
        raise ValueError(
            f"Infeasible weight bounds [{lb}, {ub}] for N={n_assets} assets summing to 1.0."
        )
    return np.full(n_assets, lb, dtype=float), np.full(n_assets, ub, dtype=float)


def _linear_minimizer(cost: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Exact minimizer of ``cost @ w`` over ``sum(w) = 1`` and ``lb <= w <= ub``."""
    w = lb.astype(float).copy()
    room = 1.0 - float(np.sum(w))
    for i in np.argsort(cost, kind="stable"):
        step = min(float(ub[i] - lb[i]), max(room, 0.0))
        w[i] += step
        room -= step
    return w


def _accept_weights(
    res: Any,
    lb: np.ndarray,
    ub: np.ndarray,
    method: str,
    gradient: Callable[[np.ndarray], np.ndarray] | None = None,
    scale: Callable[[np.ndarray], float] | None = None,
    corner: Callable[[np.ndarray], np.ndarray | None] | None = None,
    violation: Callable[[np.ndarray], float] | None = None,
    diagnostics: dict[str, Any] | None = None,
    stacklevel: int = 3,
) -> np.ndarray:
    """Weights from a solver result, with a warning when they are not a solution.

    For a convex objective ``gradient @ (w - corner)`` bounds the distance from
    the optimum, so the gap is judged rather than the solver's own status: SLSQP
    reports line-search failures at the optimum, and success far away from it
    when the covariance is nearly singular. Without a gradient the status is all
    there is.
    """
    w = np.clip(np.asarray(res.x, dtype=float), lb, ub)
    total = float(np.sum(w))
    if not np.all(np.isfinite(w)) or abs(total) < 1e-12:
        raise RuntimeError(f"{method}: the optimizer returned no usable weights ({res.message}).")
    w = w / total
    gap = float("nan")
    if gradient is not None and scale is not None:
        g = gradient(w)
        best = corner(g) if corner is not None else _linear_minimizer(g, lb, ub)
        if best is not None:
            gap = max(0.0, float(g @ (w - best))) / max(scale(w), np.finfo(float).tiny)
    failed = gap > _GAP_TOL if np.isfinite(gap) else not bool(res.success)
    if violation is not None and violation(w) > 1e-6:
        failed = True
    if diagnostics is not None:
        diagnostics.update(
            {"solver_success": bool(res.success), "solver_message": str(res.message),
             "relative_optimality_gap": gap, "converged": not failed}
        )
    if failed:
        detail = f"relative optimality gap {gap:.1e}" if np.isfinite(gap) else "solver failure"
        warnings.warn(
            f"{method}: the optimizer did not converge ({detail}; solver message: {res.message}). "
            f"The weights are feasible but not optimal. {_SINGULAR_ADVICE}",
            RuntimeWarning,
            stacklevel=stacklevel,
        )
    return w


def _ensure_psd(cov: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    """Symmetrize covariance matrix and floor eigenvalues for strict positive definiteness."""
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if np.min(eigvals) < floor:
        eigvals = np.maximum(eigvals, floor)
        sym = (eigvecs * eigvals) @ eigvecs.T
        sym = 0.5 * (sym + sym.T)
    return sym


def shrink_covariance(
    returns: np.ndarray | pd.DataFrame,
    *,
    method: str = "ledoit_wolf",
) -> np.ndarray:
    """Estimate a well-conditioned, positive-definite asset return covariance matrix.

    Parameters
    ----------
    returns : np.ndarray | pd.DataFrame
        Matrix of periodic asset returns of shape ``(T, N)``.
    method : str, default ``"ledoit_wolf"``
        Covariance estimator:
        - ``"ledoit_wolf"``: Analytical Ledoit-Wolf (2004) shrinkage toward a
          scaled identity target ``(tr(S) / N) * I_N``.
        - ``"rmt"``: Marčenko-Pastur Random Matrix Theory eigenvalue clipping
          preserving the trace and asset variances.
        - ``"sample"``: Standard unbiased sample covariance matrix.

    Returns
    -------
    np.ndarray
        Positive-definite covariance matrix of shape ``(N, N)``, per period (the
        unit of ``returns``; it is not annualized) and without asset names.
    """
    X, names = _extract_returns_and_names(returns)
    if X.ndim != 2:
        raise ValueError(f"returns must be a 2D array of shape (T, N); got shape {X.shape}")
    T, N = X.shape
    if T < 2 or N < 1:
        raise ValueError(f"returns must have T >= 2 and N >= 1; got T={T}, N={N}")
    check_finite(X, names, "shrink_covariance")

    X_c = X - np.mean(X, axis=0, keepdims=True)
    S_sample = (X_c.T @ X_c) / float(T - 1)
    S_sample = 0.5 * (S_sample + S_sample.T)

    m = method.lower().strip()
    if m == "sample":
        return _ensure_psd(S_sample, floor=1e-12)

    if m == "ledoit_wolf":
        S_ml = (X_c.T @ X_c) / float(T)
        mu_tr = float(np.trace(S_ml)) / float(N)
        F_ml = mu_tr * np.eye(N)
        d2 = float(np.sum((S_ml - F_ml) ** 2)) / float(N)
        if d2 <= 1e-18:
            return _ensure_psd(
                (float(np.trace(S_sample)) / float(N)) * np.eye(N),
                floor=1e-10,
            )

        row_sq_norms = np.sum(X_c ** 2, axis=1)
        b_bar2 = (float(np.sum(row_sq_norms ** 2)) - float(T) * float(np.sum(S_ml ** 2))) / (
            float(N) * float(T ** 2)
        )
        b2 = min(max(b_bar2, 0.0), d2)
        delta = float(np.clip(b2 / d2, 0.0, 1.0))
        if N >= T:
            delta = max(delta, 1e-2)

        target_sample = (float(np.trace(S_sample)) / float(N)) * np.eye(N)
        shrunk = (1.0 - delta) * S_sample + delta * target_sample
        return _ensure_psd(shrunk, floor=1e-10)

    if m == "rmt":
        variances = np.maximum(np.diag(S_sample), 1e-12)
        stds = np.sqrt(variances)
        inv_stds = 1.0 / stds
        corr = S_sample * np.outer(inv_stds, inv_stds)
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)

        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 0.0)

        q = float(N) / float(T)
        lambda_plus = (1.0 + np.sqrt(q)) ** 2
        noise_mask = eigvals <= lambda_plus
        if np.all(noise_mask):
            noise_mask[-1] = False

        if np.any(noise_mask):
            avg_noise = max(float(np.mean(eigvals[noise_mask])), 1e-4)
            eigvals_clipped = eigvals.copy()
            eigvals_clipped[noise_mask] = avg_noise
        else:
            eigvals_clipped = np.maximum(eigvals, 1e-4)

        eigvals_clipped *= float(N) / float(np.sum(eigvals_clipped))
        corr_clean = (eigvecs * eigvals_clipped) @ eigvecs.T
        corr_clean = 0.5 * (corr_clean + corr_clean.T)
        diag_clean = np.sqrt(np.maximum(np.diag(corr_clean), 1e-12))
        corr_clean = corr_clean / np.outer(diag_clean, diag_clean)
        np.fill_diagonal(corr_clean, 1.0)

        cov_rmt = corr_clean * np.outer(stds, stds)
        return _ensure_psd(cov_rmt, floor=1e-10)

    raise ValueError(
        f"Unknown covariance shrinkage method {method!r}. "
        "Expected one of ('ledoit_wolf', 'rmt', 'sample')."
    )


def _solve_risk_budgeting(
    cov: np.ndarray,
    budgets: np.ndarray | None = None,
    max_iter: int = 200,
    tol: float = 1e-14,
) -> np.ndarray:
    """Solve the strictly convex Spinu (2013) / Roncalli (2013) risk-budgeting problem.

    Finds ``w > 0``, ``sum(w) = 1`` such that ``w_i * (Sigma w)_i / (w' Sigma w) = b_i``
    by minimizing ``0.5 y' C y - sum(b log y)`` over volatility-scaled weights ``y``,
    with ``C`` the correlation matrix. Damped Newton steps are used because
    coordinate descent stalls when assets nearly offset each other. The caller
    checks the result with :func:`_check_risk_budgets`.
    """
    N = cov.shape[0]
    if budgets is None:
        b = np.full(N, 1.0 / float(N), dtype=float)
    else:
        b = np.asarray(budgets, dtype=float)
        b = np.maximum(b, 1e-8)
        b = b / float(np.sum(b))

    Sigma = _ensure_psd(cov, floor=1e-12)
    vols = np.sqrt(np.maximum(np.diag(Sigma), 1e-12))
    corr = Sigma / np.outer(vols, vols)

    def _objective(v: np.ndarray) -> float:
        return 0.5 * float(v @ corr @ v) - float(b @ np.log(v))

    y = np.sqrt(b)
    y = y / np.sqrt(max(float(y @ corr @ y), np.finfo(float).tiny))
    for _ in range(max_iter):
        grad = corr @ y - b / y
        if float(np.max(np.abs(y * grad))) < tol:
            break
        step = -np.linalg.solve(corr + np.diag(b / y**2), grad)
        slope = float(grad @ step)
        shrinkage = float(np.max(-step / y))
        t = 1.0 if shrinkage <= 0.95 else 0.95 / shrinkage      # keeps every weight positive
        current = _objective(y)
        # Close to the optimum the decrease is below rounding error, hence the allowance.
        slack = 1e-15 * (1.0 + abs(current))
        while t > 1e-12 and _objective(y + t * step) > current + 1e-4 * t * slope + slack:
            t *= 0.5
        if t <= 1e-12:
            break
        y = y + t * step

    x = y / vols
    return x / float(np.sum(x))


def _check_risk_budgets(
    w: np.ndarray,
    cov: np.ndarray,
    budgets: np.ndarray,
    label: str,
    diagnostics: dict[str, Any] | None = None,
) -> None:
    """Warn when the risk contributions of ``w`` miss their budgets."""
    marginal = cov @ w
    variance = max(float(w @ marginal), np.finfo(float).tiny)
    gap = float(np.max(np.abs(w * marginal / variance / budgets - 1.0)))
    converged = gap <= _GAP_TOL
    if diagnostics is not None:
        diagnostics.update({"relative_optimality_gap": gap, "converged": converged})
    if not converged:
        warnings.warn(
            f"{label}: the optimizer did not converge (risk contributions miss their targets by up "
            f"to {100.0 * gap:.2g}%). {_SINGULAR_ADVICE}",
            RuntimeWarning,
            stacklevel=_caller_stacklevel(),
        )


def _warn_if_riskless(w: np.ndarray, cov: np.ndarray, label: str) -> None:
    """Warn when risk is budgeted over a portfolio whose variance is numerically zero."""
    variance, average = float(w @ cov @ w), float(np.mean(np.diag(cov)))
    if variance <= 1e-6 * average * float(w @ w):
        warnings.warn(
            f"{label}: the covariance is singular and leaves these weights almost no risk "
            f"(annualized volatility {np.sqrt(max(variance, 0.0)):.1e} against {np.sqrt(average):.1e} "
            "for a typical asset), so their risk contributions reflect rounding error. Use more "
            "observations than assets, drop assets that offset each other or do not vary, or pass "
            "shrink='ledoit_wolf'.",
            RuntimeWarning,
            stacklevel=_caller_stacklevel(),
        )


def _build_allocation_result(
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    asset_names: tuple[str, ...],
    method: str,
    rf: float = 0.0,
    cvar_alpha: float = 0.05,
    periods_per_year: float = 12,
    scenario_returns: np.ndarray | None = None,
    frontier_returns: np.ndarray | None = None,
    frontier_vols: np.ndarray | None = None,
    frontier_weights: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> AllocationResult:
    """Compute portfolio diagnostics and construct an AllocationResult.

    ``mu``, ``cov`` and ``rf`` share one time unit, which holds
    ``periods_per_year`` return periods; the CVaR is for one return period.
    """
    w = np.asarray(weights, dtype=float).ravel()
    exp_ret = float(np.dot(w, mu))
    port_var = max(float(w @ cov @ w), 1e-18)
    port_vol = float(np.sqrt(port_var))
    sharpe = (exp_ret - float(rf)) / port_vol if port_vol > 1e-12 else 0.0

    marginal_contrib = cov @ w
    rc = (w * marginal_contrib) / port_var
    rc_sum = float(np.sum(rc))
    if abs(rc_sum) > 1e-12:
        rc = rc / rc_sum

    asset_vols = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    weighted_vol_sum = float(np.dot(w, asset_vols))
    div_ratio = weighted_vol_sum / port_vol if port_vol > 1e-12 else 1.0

    hhi = max(float(np.sum(w ** 2)), 1e-12)
    eff_n = 1.0 / hhi

    alpha_tail = float(np.clip(cvar_alpha, 1e-4, 0.5))
    if scenario_returns is not None and scenario_returns.ndim == 2:
        port_scen = scenario_returns @ w
        losses = -port_scen
        var_q = float(np.percentile(losses, 100.0 * (1.0 - alpha_tail)))
        tail_losses = losses[losses >= var_q]
        cvar_val = float(np.mean(tail_losses)) if tail_losses.size > 0 else var_q
    else:
        p_yr = max(float(periods_per_year), 1.0)
        mu_p = exp_ret / p_yr
        sig_p = port_vol / np.sqrt(p_yr)
        z_a = float(norm.ppf(alpha_tail))
        es_mult = float(norm.pdf(z_a)) / alpha_tail
        cvar_val = -mu_p + es_mult * sig_p

    return AllocationResult(
        weights=w,
        asset_names=asset_names,
        method=method,
        expected_return=exp_ret,
        volatility=port_vol,
        sharpe_ratio=sharpe,
        cvar_95=cvar_val,
        diversification_ratio=div_ratio,
        effective_n_assets=eff_n,
        risk_contributions=rc,
        frontier_returns=frontier_returns,
        frontier_vols=frontier_vols,
        frontier_weights=frontier_weights,
        metadata=dict(metadata) if metadata is not None else {},
    )


def _parse_mu_cov(
    returns_or_mu: np.ndarray | pd.DataFrame | pd.Series | Sequence[float],
    cov: np.ndarray | pd.DataFrame | None,
    shrink: str | None,
    periods_per_year: float,
    asset_names: Sequence[str] | None,
    cov_units: str | None,
    func: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[str, ...], dict[str, Any]]:
    """Annualized ``(mu, cov)``, raw scenario returns, asset names and provenance."""
    arr, names = _extract_returns_and_names(returns_or_mu, asset_names)
    p_yr = float(periods_per_year)
    if arr.ndim == 2:
        _check_returns(arr, names, func, stacklevel=5)
        mu = np.mean(arr, axis=0) * p_yr
        if cov is None:
            if cov_units not in (None, *_COV_UNITS):
                raise ValueError(f"{func}: cov_units must be one of {_COV_UNITS}; got {cov_units!r}")
            estimator = shrink or "sample"
            cov_mat = shrink_covariance(arr, method=estimator) * p_yr
            return mu, cov_mat, arr, names, {"cov_source": estimator, "cov_units": "per_period"}
        cov_in = _read_cov(cov, arr.shape[1], _data_labels(returns_or_mu), func, names)
        sample_var = np.var(arr, axis=0, ddof=1) if len(arr) > 1 else np.zeros(arr.shape[1])
        factor, units = _cov_scale(cov_in, cov_units, p_yr, sample_var, func)
        cov_mat = _ensure_psd(cov_in * factor, floor=1e-12)
        return mu, cov_mat, arr, names, {"cov_source": "supplied", "cov_units": units}

    if arr.ndim == 1:
        if cov is None:
            raise ValueError(
                f"{func}: cov is required when returns_or_mu is a vector of expected returns; a "
                "covariance cannot be estimated from means. Pass cov, or a (T, N) matrix of returns."
            )
        check_finite(arr, names, func, "expected returns")
        labels = _data_labels(returns_or_mu)
        if labels is None and asset_names is None:
            labels = _data_labels(cov)
            names = labels if labels is not None else names
        cov_in = _read_cov(cov, len(arr), labels, func, names)
        factor, units = _cov_scale(cov_in, cov_units, p_yr, None, func)
        cov_mat = _ensure_psd(cov_in * factor, floor=1e-12)
        return arr.astype(float), cov_mat, None, names, {"cov_source": "supplied", "cov_units": units}

    raise ValueError(f"returns_or_mu must be 1D or 2D; got shape {arr.shape}")


def _solve_min_variance(
    cov: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    mu: np.ndarray | None = None,
    target_return: float | None = None,
    *,
    method: str = "min_variance",
    diagnostics: dict[str, Any] | None = None,
) -> np.ndarray:
    """Solve minimum-variance portfolio with optional target return constraint."""
    N = cov.shape[0]
    w0 = np.clip(np.full(N, 1.0 / float(N)), lb, ub)
    if float(np.sum(w0)) > 0:
        w0 = w0 / float(np.sum(w0))

    constraints: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0, "jac": lambda w: np.ones(N)}
    ]
    corner: Callable[[np.ndarray], np.ndarray | None] | None = None
    violation: Callable[[np.ndarray], float] | None = None
    if mu is not None and target_return is not None:
        goal = float(target_return)
        means = mu
        constraints.append(
            {
                "type": "eq",
                "fun": lambda w: float(np.dot(w, means)) - goal,
                "jac": lambda w: means,
            }
        )

        def _corner_on_target(g: np.ndarray) -> np.ndarray | None:
            # The lowest linearized objective among weights that also meet the target.
            size = max(float(np.max(np.abs(g))), np.finfo(float).tiny)
            lp = linprog(g / size, A_eq=np.vstack([np.ones(N), means]), b_eq=[1.0, goal],
                         bounds=list(zip(lb, ub)), method="highs")
            return lp.x if lp.success else None

        corner = _corner_on_target
        spread = max(float(np.max(np.abs(means))), 1e-12)
        violation = lambda w: abs(float(np.dot(w, means)) - goal) / spread

    # The solver's stopping tolerance is absolute, so the variance is measured in
    # units of the average asset variance.
    unit = max(float(np.mean(np.diag(cov))), np.finfo(float).tiny)
    scaled = cov / unit
    res = minimize(
        fun=lambda w: 0.5 * float(w @ scaled @ w),
        x0=w0,
        jac=lambda w: scaled @ w,
        bounds=list(zip(lb, ub)),
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    # A portfolio variance far below the assets' own is noise, so it does not set the scale.
    floor = 1e-4 * unit
    return _accept_weights(
        res, lb, ub, method,
        gradient=lambda w: cov @ w,
        scale=lambda w: max(float(w @ cov @ w), floor),
        corner=corner,
        violation=violation,
        diagnostics=diagnostics,
        stacklevel=4,
    )


def optimize_portfolio(
    returns_or_mu: np.ndarray | pd.DataFrame | Sequence[float],
    cov: np.ndarray | pd.DataFrame | None = None,
    *,
    method: str = "max_sharpe",
    rf: float = 0.0,
    target_return: float | None = None,
    cvar_alpha: float = 0.05,
    kelly_fraction: float = 0.5,
    long_only: bool = True,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
    shrink: str | None = None,
    periods_per_year: int | None = None,
    asset_names: Sequence[str] | None = None,
    cov_units: str | None = None,
) -> AllocationResult:
    """Optimize portfolio weights across classical and modern allocation paradigms.

    Parameters
    ----------
    returns_or_mu : np.ndarray | pd.DataFrame | Sequence[float]
        Either a 2D ``(T, N)`` matrix/DataFrame of periodic asset returns in
        decimals, without missing values, or a 1D ``(N,)`` vector of annualized
        expected returns.
    cov : np.ndarray | pd.DataFrame | None, optional
        Asset covariance matrix ``(N, N)`` in the units named by ``cov_units``.
        Estimated from ``returns_or_mu`` when ``None``; required when
        ``returns_or_mu`` is a vector of expected returns. A DataFrame is matched
        to the assets by name, their own or that in ``asset_names``. It does not
        change ``cvar_95`` or the minimum-CVaR weights when returns are supplied:
        those come from the historical scenarios.
    method : str, default ``"max_sharpe"``
        Optimization rule in ``("max_sharpe", "min_variance", "target_return",
        "risk_parity", "hrp", "min_cvar", "kelly", "equal_weight")``.
    rf : float, default 0.0
        Annualized risk-free rate.
    target_return : float | None, optional
        Target annualized return when ``method="target_return"`` (the mean of the
        assets' expected returns when ``None``). A target that no portfolio within
        the weight bounds can reach raises ``ValueError``.
    cvar_alpha : float, default 0.05
        Tail probability level for CVaR minimization (0.05 = 95% CVaR).
    kelly_fraction : float, default 0.5
        Fractional Kelly multiplier (0.5 = Half-Kelly).
    long_only : bool, default True
        Restrict weights to be non-negative.
    max_weight : float, default 1.0
        Upper bound on individual asset weight.
    min_weight : float, default 0.0
        Lower bound on individual asset weight.
    shrink : str | None, optional
        Covariance shrinkage estimator (``"ledoit_wolf"``, ``"rmt"``, or ``"sample"``).
        ``None`` means ``"sample"``, and ``"ledoit_wolf"`` for ``method="hrp"``.
    periods_per_year : int | None, optional
        Number of return observations per year. When ``None`` it is read off the
        dates of ``returns_or_mu`` (252 for daily data, 52, 12, 4 or 1), with a
        warning when that is not 12; undated input counts as monthly (12).
    asset_names : Sequence[str] | None, optional
        Explicit asset names.
    cov_units : {"per_period", "annual"} | None, optional
        Time unit of ``cov``. ``None`` means ``"per_period"`` next to a matrix of
        returns, which is what :func:`shrink_covariance` returns for them, and
        ``"annual"`` next to a vector of annualized expected returns. The unit is
        never guessed from the size of the numbers; a warning is issued when they
        look like the other unit.

    Returns
    -------
    AllocationResult
        ``expected_return``, ``volatility`` and ``sharpe_ratio`` are annualized;
        ``cvar_95`` is the loss over one return period: the mean of the worst
        historical outcomes when returns are supplied, the normal expected shortfall
        otherwise. ``metadata`` records the source and units of the covariance and
        the solver diagnostics.

    Notes
    -----
    A ``RuntimeWarning`` is issued when the weights fail a first-order optimality
    check, which for ``method="risk_parity"`` is that the risk contributions are
    equal. ``metadata["converged"]`` holds the outcome for every method that uses an
    optimizer. The check cannot tell a local optimum from the global one. That
    matters for ``method="risk_parity"`` with binding weight bounds, and for
    ``method="max_sharpe"`` when no portfolio beats ``rf`` and the bounds are tighter
    than 0 to 1; with the default bounds the best portfolio is then a single asset.
    ``method="hrp"`` does not impose ``max_weight`` or ``min_weight``.
    """
    m = method.lower().strip()
    valid_methods = (
        "max_sharpe",
        "min_variance",
        "target_return",
        "risk_parity",
        "hrp",
        "min_cvar",
        "kelly",
        "equal_weight",
    )
    if m not in valid_methods:
        raise ValueError(f"Unknown optimization method {method!r}. Expected one of {valid_methods}.")

    func = "optimize_portfolio"
    p_yr = resolve_periods_per_year(
        periods_per_year, index_of(returns_or_mu) if np.ndim(returns_or_mu) == 2 else None, func
    )
    if m == "hrp" and cov is None and np.ndim(returns_or_mu) == 1:
        raise ValueError("cov must be provided when returns_or_mu is 1D and method='hrp'")
    mu, cov_mat, scenario_returns, names, provenance = _parse_mu_cov(
        returns_or_mu, cov, shrink or ("ledoit_wolf" if m == "hrp" else None), p_yr, asset_names,
        cov_units, func,
    )
    N = len(mu)
    lb_arr, ub_arr = _weight_bounds(N, long_only, max_weight, min_weight)
    bounds = list(zip(lb_arr, ub_arr))
    solver: dict[str, Any] = {}
    tgt = float("nan")

    if m == "equal_weight":
        w = np.clip(np.full(N, 1.0 / float(N), dtype=float), lb_arr, ub_arr)
        w = w / float(np.sum(w))

    elif m == "hrp":
        w, sort_ix, link = _hrp_weights(cov_mat, "single")
        solver = {"sort_ix": sort_ix, "linkage": link, "linkage_method": "single"}
        if np.any(w < lb_arr - 1e-9) or np.any(w > ub_arr + 1e-9):
            warnings.warn(
                "optimize_portfolio: method='hrp' does not impose min_weight or max_weight, and "
                "the weights returned violate them.",
                UserWarning,
                stacklevel=2,
            )

    elif m == "min_variance":
        w = _solve_min_variance(cov_mat, lb_arr, ub_arr, diagnostics=solver)

    elif m == "target_return":
        w_low = _linear_minimizer(mu, lb_arr, ub_arr)
        w_high = _linear_minimizer(-mu, lb_arr, ub_arr)
        r_low, r_high = float(w_low @ mu), float(w_high @ mu)
        tgt = float(np.mean(mu)) if target_return is None else float(target_return)
        slack = 1e-9 * max(1.0, abs(r_low), abs(r_high))
        if not r_low - slack <= tgt <= r_high + slack:
            raise ValueError(
                f"target_return={tgt:.6g} cannot be reached: annualized expected returns of "
                f"portfolios within the weight bounds run from {r_low:.6g} to {r_high:.6g}. Choose "
                "a target in that range or relax the bounds."
            )
        # The solver needs room on both sides of the constraint, hence the 1e-9.
        inside = float(np.clip(tgt, r_low + 1e-9, r_high - 1e-9)) if r_high - r_low > 2e-9 else tgt
        w = _solve_min_variance(cov_mat, lb_arr, ub_arr, mu=mu, target_return=inside,
                                method="target_return", diagnostics=solver)

    elif m == "max_sharpe":
        excess = mu - float(rf)
        w0 = np.clip(np.full(N, 1.0 / float(N)), lb_arr, ub_arr)
        w0 = w0 / float(np.sum(w0))

        def _neg_sharpe(x: np.ndarray) -> float:
            var = max(float(x @ cov_mat @ x), 1e-18)
            vol = np.sqrt(var)
            return -float(np.dot(x, excess)) / vol

        def _neg_sharpe_jac(x: np.ndarray) -> np.ndarray:
            var = max(float(x @ cov_mat @ x), 1e-18)
            vol = np.sqrt(var)
            ret_ex = float(np.dot(x, excess))
            return -(excess * vol - ret_ex * (cov_mat @ x) / vol) / var

        def _maximize_from(start: np.ndarray) -> Any:
            return minimize(
                fun=_neg_sharpe,
                x0=start,
                jac=_neg_sharpe_jac,
                bounds=bounds,
                constraints=[
                    {"type": "eq", "fun": lambda x: float(np.sum(x)) - 1.0, "jac": lambda x: np.ones(N)}
                ],
                method="SLSQP",
                options={"ftol": 1e-12, "maxiter": 500},
            )

        res = _maximize_from(w0)
        if _neg_sharpe(res.x) > 0.0:
            # A stationary point is the global optimum only where the ratio is positive.
            # Where it is negative the optimum tends to a corner, so start again from the
            # best portfolios that hold as much as possible of one asset. They include
            # the one with the highest return, which beats rf if any portfolio does.
            corners = []
            for i in range(N):
                cost = -excess
                cost[i] = -np.inf
                corners.append(_linear_minimizer(cost, lb_arr, ub_arr))
            corners.sort(key=_neg_sharpe)
            res = min([res, *map(_maximize_from, corners[:5])], key=lambda r: _neg_sharpe(r.x))
        w = _accept_weights(
            res, lb_arr, ub_arr, m,
            gradient=_neg_sharpe_jac,
            scale=lambda x: max(1.0, abs(_neg_sharpe(x))),
            diagnostics=solver,
        )

    elif m == "risk_parity":
        w_erc = _solve_risk_budgeting(cov_mat)
        target_rc = 1.0 / float(N)
        if np.all(w_erc >= lb_arr - 1e-9) and np.all(w_erc <= ub_arr + 1e-9):
            w = w_erc
            _check_risk_budgets(w, cov_mat, np.full(N, target_rc), m, solver)
        else:

            def _rc_obj(x: np.ndarray) -> float:
                var = max(float(x @ cov_mat @ x), 1e-18)
                rc = x * (cov_mat @ x) / var
                return float(np.sum((rc - target_rc) ** 2))

            def _rc_jac(x: np.ndarray) -> np.ndarray:
                marginal = cov_mat @ x
                var = max(float(x @ marginal), 1e-18)
                rc = x * marginal / var
                miss = rc - target_rc
                return 2.0 * (
                    miss * marginal + cov_mat @ (miss * x) - 2.0 * float(miss @ rc) * marginal
                ) / var

            w_init = np.clip(w_erc, lb_arr, ub_arr)
            w_init = w_init / float(np.sum(w_init))
            res = minimize(
                fun=_rc_obj,
                x0=w_init,
                jac=_rc_jac,
                bounds=bounds,
                constraints=[
                    {"type": "eq", "fun": lambda x: float(np.sum(x)) - 1.0, "jac": lambda x: np.ones(N)}
                ],
                method="SLSQP",
                options={"ftol": 1e-14, "maxiter": 600},
            )
            # The objective is a sum of squared shares, and equal shares have 1/N of it.
            w = _accept_weights(
                res, lb_arr, ub_arr, m,
                gradient=_rc_jac,
                scale=lambda x: target_rc,
                diagnostics=solver,
            )
        _warn_if_riskless(w, cov_mat, m)

    elif m == "min_cvar":
        alpha_tail = float(np.clip(cvar_alpha, 1e-4, 0.5))
        if scenario_returns is not None and scenario_returns.ndim == 2:
            T_scen = scenario_returns.shape[0]
            # Rockafellar-Uryasev LP: variables [w_1..w_N, zeta, u_1..u_T]
            c_lp = np.zeros(N + 1 + T_scen, dtype=float)
            c_lp[N] = 1.0
            c_lp[N + 1 :] = 1.0 / (alpha_tail * float(T_scen))

            # -R w - zeta - u <= 0
            A_ub = np.zeros((T_scen, N + 1 + T_scen), dtype=float)
            A_ub[:, :N] = -scenario_returns
            A_ub[:, N] = -1.0
            A_ub[:, N + 1 :] = -np.eye(T_scen)
            b_ub = np.zeros(T_scen, dtype=float)

            A_eq = np.zeros((1, N + 1 + T_scen), dtype=float)
            A_eq[0, :N] = 1.0
            b_eq = np.array([1.0], dtype=float)

            lp_bounds = bounds + [(None, None)] + [(0.0, None)] * T_scen
            lp_res = linprog(
                c_lp,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=lp_bounds,
                method="highs",
            )
            if not lp_res.success or lp_res.x is None:
                raise RuntimeError(
                    "optimize_portfolio: the minimum-CVaR linear program failed "
                    f"({lp_res.message}). Check the scale of the returns and the weight bounds."
                )
            solver.update(
                {"solver_success": True, "solver_message": str(lp_res.message), "converged": True}
            )
            w = np.clip(lp_res.x[:N], lb_arr, ub_arr)
            w = w / float(np.sum(w))
        else:
            z_a = float(norm.ppf(alpha_tail))
            es_mult = float(norm.pdf(z_a)) / alpha_tail
            w0 = np.clip(np.full(N, 1.0 / float(N)), lb_arr, ub_arr)
            w0 = w0 / float(np.sum(w0))
            res = minimize(
                fun=lambda x: -float(np.dot(x, mu)) / p_yr
                + es_mult * np.sqrt(max(float(x @ cov_mat @ x), 1e-18) / p_yr),
                x0=w0,
                bounds=bounds,
                constraints=[{"type": "eq", "fun": lambda x: float(np.sum(x)) - 1.0}],
                method="SLSQP",
                options={"ftol": 1e-12, "maxiter": 500},
            )

            def _cvar_jac(x: np.ndarray) -> np.ndarray:
                sd = np.sqrt(max(float(x @ cov_mat @ x), 1e-18) / p_yr)
                return -mu / p_yr + es_mult * (cov_mat @ x) / (p_yr * sd)

            w = _accept_weights(
                res, lb_arr, ub_arr, m,
                gradient=_cvar_jac,
                scale=lambda x: es_mult * np.sqrt(max(float(x @ cov_mat @ x), 1e-18) / p_yr),
                diagnostics=solver,
            )

    else:  # m == "kelly"
        kappa = max(float(kelly_fraction), 1e-4)
        excess = mu - float(rf)
        w0 = np.clip(np.full(N, 1.0 / float(N)), lb_arr, ub_arr)
        w0 = w0 / float(np.sum(w0))
        res = minimize(
            fun=lambda x: -float(np.dot(x, excess)) + (0.5 / kappa) * float(x @ cov_mat @ x),
            x0=w0,
            jac=lambda x: -excess + (1.0 / kappa) * (cov_mat @ x),
            bounds=bounds,
            constraints=[
                {"type": "eq", "fun": lambda x: float(np.sum(x)) - 1.0, "jac": lambda x: np.ones(N)}
            ],
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 500},
        )
        w = _accept_weights(
            res, lb_arr, ub_arr, m,
            gradient=lambda x: -excess + (1.0 / kappa) * (cov_mat @ x),
            scale=lambda x: max(abs(float(x @ excess)), float(x @ cov_mat @ x) / kappa),
            diagnostics=solver,
        )

    return _build_allocation_result(
        weights=w,
        mu=mu,
        cov=cov_mat,
        asset_names=names,
        method=m,
        rf=rf,
        cvar_alpha=cvar_alpha,
        periods_per_year=p_yr,
        scenario_returns=scenario_returns,
        metadata={
            "rf": rf,
            "long_only": long_only,
            "max_weight": max_weight,
            "min_weight": min_weight,
            "shrink": shrink,
            "periods_per_year": p_yr,
            "cvar_alpha": cvar_alpha,
            **({"target_return": tgt} if m == "target_return" else {}),
            **provenance,
            **solver,
        },
    )


def _hrp_weights(cov_mat: np.ndarray, linkage_method: str) -> tuple[np.ndarray, list[int], np.ndarray]:
    """Weights, leaf order and linkage matrix of the three HRP stages."""
    N = cov_mat.shape[0]
    if N == 1:
        return np.array([1.0]), [0], np.empty((0, 4))

    stds = np.sqrt(np.maximum(np.diag(cov_mat), 1e-12))
    corr = cov_mat / np.outer(stds, stds)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    # Stage 1: Tree clustering on correlation distance d_ij = sqrt(0.5 * (1 - rho_ij))
    dist_mat = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    dist_mat = 0.5 * (dist_mat + dist_mat.T)
    np.fill_diagonal(dist_mat, 0.0)
    condensed_dist = squareform(dist_mat, checks=False)
    link = linkage(condensed_dist, method=linkage_method)

    # Stage 2: Quasi-diagonalization (seriation of leaf nodes)
    sort_ix = [int(i) for i in leaves_list(link)]

    # Stage 3: Recursive bisection with inverse-variance cluster allocation
    weights = np.ones(N, dtype=float)
    clusters: list[list[int]] = [sort_ix]

    def _cluster_var(cov_sub: np.ndarray) -> float:
        ivp = 1.0 / np.maximum(np.diag(cov_sub), 1e-12)
        ivp = ivp / float(np.sum(ivp))
        return float(ivp @ cov_sub @ ivp)

    while clusters:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]
            var_left = _cluster_var(cov_mat[np.ix_(left, left)])
            var_right = _cluster_var(cov_mat[np.ix_(right, right)])
            denom = var_left + var_right
            alpha_split = 1.0 - var_left / denom if denom > 0 else 0.5
            weights[left] *= alpha_split
            weights[right] *= 1.0 - alpha_split
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    return weights / float(np.sum(weights)), sort_ix, link


def hierarchical_risk_parity(
    returns_or_cov: np.ndarray | pd.DataFrame,
    *,
    is_cov: bool = False,
    linkage_method: str = "single",
    periods_per_year: int | None = None,
    asset_names: Sequence[str] | None = None,
    cov_units: str | None = None,
) -> AllocationResult:
    """Compute López de Prado (2016) 3-stage Hierarchical Risk Parity (HRP) weights.

    Parameters
    ----------
    returns_or_cov : np.ndarray | pd.DataFrame
        Either a ``(T, N)`` matrix of periodic returns (when ``is_cov=False``)
        or an ``(N, N)`` covariance matrix (when ``is_cov=True``).
    is_cov : bool, default False
        Set ``True`` if ``returns_or_cov`` is already a covariance matrix.
    linkage_method : str, default ``"single"``
        Hierarchical clustering linkage method (``"single"``, ``"ward"``, ``"complete"``, ``"average"``).
    periods_per_year : int | None, optional
        Number of return periods per year. When ``None`` it is read off the
        dates of the returns, with a warning when that is not 12; undated input
        counts as monthly (12).
    asset_names : Sequence[str] | None, optional
        Asset names.
    cov_units : {"per_period", "annual"} | None, optional
        Time unit of the covariance when ``is_cov=True``; ``None`` means
        ``"annual"``. Pass ``"per_period"`` for the output of
        :func:`shrink_covariance`. The weights do not depend on it.

    Returns
    -------
    AllocationResult
        A covariance holds no expected returns, so with ``is_cov=True``
        ``expected_return`` and ``sharpe_ratio`` are 0 and ``cvar_95`` is that of
        a zero-mean normal return.
    """
    func = "hierarchical_risk_parity"
    arr, names = _extract_returns_and_names(returns_or_cov, asset_names)
    if arr.ndim != 2:
        raise ValueError(f"returns_or_cov must be 2D; got shape {arr.shape}")
    p_yr = resolve_periods_per_year(
        periods_per_year, None if is_cov else index_of(returns_or_cov), func
    )

    if is_cov:
        cov_in = _read_cov(returns_or_cov, arr.shape[1], None, func)
        factor, units = _cov_scale(cov_in, cov_units, p_yr, None, func)
        cov_mat = _ensure_psd(cov_in * factor, floor=1e-12)
        mu = np.zeros(cov_mat.shape[0], dtype=float)
        scenario_returns = None
        provenance = {"cov_source": "supplied", "cov_units": units}
    else:
        _check_returns(arr, names, func)
        scenario_returns = arr
        mu = np.mean(arr, axis=0) * float(p_yr)
        cov_mat = shrink_covariance(arr, method="ledoit_wolf") * float(p_yr)
        provenance = {"cov_source": "ledoit_wolf", "cov_units": "per_period"}

    weights, sort_ix, link = _hrp_weights(cov_mat, linkage_method)
    return _build_allocation_result(
        weights=weights,
        mu=mu,
        cov=cov_mat,
        asset_names=names,
        method="hrp",
        periods_per_year=p_yr,
        scenario_returns=scenario_returns,
        metadata={
            "sort_ix": sort_ix,
            "linkage": link,
            "linkage_method": linkage_method,
            "periods_per_year": p_yr,
            **provenance,
        },
    )


def markowitz_frontier(
    returns_or_mu: np.ndarray | pd.DataFrame | Sequence[float],
    cov: np.ndarray | pd.DataFrame | None = None,
    *,
    n_points: int = 30,
    rf: float = 0.0,
    long_only: bool = True,
    max_weight: float = 1.0,
    periods_per_year: int | None = None,
    asset_names: Sequence[str] | None = None,
    cov_units: str | None = None,
) -> AllocationResult:
    """Trace the Markowitz mean-variance efficient frontier and return the tangency portfolio.

    Parameters
    ----------
    returns_or_mu : np.ndarray | pd.DataFrame | Sequence[float]
        2D periodic return matrix or 1D annualized expected return vector.
    cov : np.ndarray | pd.DataFrame | None, optional
        Asset covariance matrix ``(N, N)`` in the units named by ``cov_units``.
        Required when ``returns_or_mu`` is a vector of expected returns.
    n_points : int, default 30
        Number of frontier grid points.
    rf : float, default 0.0
        Annualized risk-free rate.
    long_only : bool, default True
        Restrict weights to be non-negative.
    max_weight : float, default 1.0
        Maximum weight on a single asset.
    periods_per_year : int | None, optional
        Number of periods per year, inferred as in :func:`optimize_portfolio`
        when ``None``.
    asset_names : Sequence[str] | None, optional
        Asset names.
    cov_units : {"per_period", "annual"} | None, optional
        Time unit of ``cov``, with the defaults of :func:`optimize_portfolio`.

    Returns
    -------
    AllocationResult
        Tangency (Max-Sharpe) portfolio with ``frontier_returns``, ``frontier_vols``,
        and ``frontier_weights`` populated. The frontier starts at the global
        minimum-variance portfolio, whose return and volatility are also in
        ``metadata``.
    """
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2; got {n_points}")

    func = "markowitz_frontier"
    p_yr = resolve_periods_per_year(
        periods_per_year, index_of(returns_or_mu) if np.ndim(returns_or_mu) == 2 else None, func
    )
    mu, cov_mat, scenario_returns, names, provenance = _parse_mu_cov(
        returns_or_mu, cov, None, p_yr, asset_names, cov_units, func
    )
    N = len(mu)
    lb_arr, ub_arr = _weight_bounds(N, long_only, max_weight)

    w_gmv = _solve_min_variance(cov_mat, lb_arr, ub_arr, method=func)
    r_gmv = float(np.dot(w_gmv, mu))
    r_max = max(float(np.dot(_linear_minimizer(-mu, lb_arr, ub_arr), mu)), r_gmv)

    frontier_returns = np.linspace(r_gmv, r_max, n_points)
    frontier_vols = np.zeros(n_points, dtype=float)
    frontier_weights = np.zeros((n_points, N), dtype=float)

    for idx, r_tgt in enumerate(frontier_returns):
        if idx == 0 or abs(r_max - r_gmv) < 1e-12:
            w_pt = w_gmv
        else:
            w_pt = _solve_min_variance(
                cov_mat, lb_arr, ub_arr, mu=mu, target_return=float(r_tgt), method=func
            )
        frontier_weights[idx, :] = w_pt
        frontier_vols[idx] = float(np.sqrt(max(float(w_pt @ cov_mat @ w_pt), 1e-18)))

    tangency = optimize_portfolio(
        mu,
        cov_mat,
        method="max_sharpe",
        rf=rf,
        long_only=long_only,
        max_weight=max_weight,
        periods_per_year=p_yr,
        asset_names=names,
        cov_units="annual",
    )

    return _build_allocation_result(
        weights=tangency.weights,
        mu=mu,
        cov=cov_mat,
        asset_names=names,
        method="markowitz_frontier",
        rf=rf,
        periods_per_year=p_yr,
        scenario_returns=scenario_returns,
        frontier_returns=frontier_returns,
        frontier_vols=frontier_vols,
        frontier_weights=frontier_weights,
        metadata={
            "n_points": n_points,
            "rf": rf,
            "gmv_return": r_gmv,
            "gmv_vol": float(frontier_vols[0]),
            "periods_per_year": p_yr,
            **provenance,
        },
    )


def black_litterman(
    cov: np.ndarray | pd.DataFrame,
    market_weights: Sequence[float] | np.ndarray | pd.Series | Mapping[str, float],
    *,
    P: np.ndarray | pd.DataFrame | pd.Series,
    Q: Sequence[float] | np.ndarray,
    omega: np.ndarray | None = None,
    confidences: Sequence[float] | np.ndarray | None = None,
    tau: float = 0.05,
    delta: float = 2.5,
    rf: float = 0.0,
    long_only: bool = True,
    max_weight: float = 1.0,
    asset_names: Sequence[str] | None = None,
    periods_per_year: int | None = None,
) -> AllocationResult:
    """Compute Black-Litterman (1992) posterior returns and optimal portfolio weights.

    Supports both He-Litterman (1999) proportional view uncertainty
    ``Omega = diag(P (tau Sigma) P')`` and Idzorek (2005) user confidence levels
    ``c_k in [0, 1]``.

    ``cov``, ``Q``, ``omega`` and ``rf`` must be in one time unit: all per month,
    say, or all per year. Without ``periods_per_year`` every statistic of the
    result is in that same unit.

    Parameters
    ----------
    cov : np.ndarray | pd.DataFrame
        Asset return covariance matrix of shape ``(N, N)``.
    market_weights : Sequence[float] | np.ndarray | pd.Series | Mapping[str, float]
        Benchmark weights or market capitalizations of the ``N`` assets, rescaled
        to sum to one. Named weights are matched to the assets of ``cov`` by name,
        and name the assets when ``cov`` is a plain array.
    P : np.ndarray | pd.DataFrame | pd.Series
        View pick matrix of shape ``(K, N)`` (or 1D of length ``N`` for a single
        view). DataFrame columns, or the labels of a Series, are matched to the
        assets by name.
    Q : Sequence[float] | np.ndarray
        View expected excess returns of length ``K``.
    omega : np.ndarray | None, optional
        Explicit view uncertainty covariance matrix ``(K, K)`` (or diagonal vector of length ``K``).
    confidences : Sequence[float] | np.ndarray | None, optional
        Idzorek (2005) view confidence levels in ``[0, 1]`` of length ``K``.
    tau : float, default 0.05
        Scalar scaling factor for prior equilibrium return uncertainty.
    delta : float, default 2.5
        Market risk-aversion coefficient.
    rf : float, default 0.0
        Risk-free rate added to posterior excess returns, in the unit of ``cov``.
    long_only : bool, default True
        Restrict optimal weights to be non-negative.
    max_weight : float, default 1.0
        Upper bound on individual asset weights.
    asset_names : Sequence[str] | None, optional
        Asset names. An array such as the output of :func:`shrink_covariance`
        carries none, so pass ``asset_names=returns.columns`` to keep them.
    periods_per_year : int | None, optional
        Number of input periods per year. When given, ``expected_return``,
        ``volatility`` and ``sharpe_ratio`` are annualized, as in the other
        allocation functions; 1 states that the inputs are annual.

    Returns
    -------
    AllocationResult
        ``cvar_95`` is the normal expected shortfall over one input period, with
        or without ``periods_per_year``. The returns and covariance in
        ``metadata`` stay in the unit of the inputs.
    """
    func = "black_litterman"
    if periods_per_year is not None:
        resolve_periods_per_year(periods_per_year, None, func)
    if isinstance(P, pd.Series) and is_labelled(P.index):
        P = P.to_frame().T
    cov_arr, names = _extract_returns_and_names(cov, asset_names)
    if asset_names is None and _data_labels(cov) is None:
        if isinstance(market_weights, Mapping):
            names = tuple(str(k) for k in market_weights)
        elif isinstance(market_weights, pd.Series) and is_labelled(market_weights.index):
            names = tuple(str(k) for k in market_weights.index)
        elif isinstance(P, pd.DataFrame) and is_labelled(P.columns):
            names = tuple(str(c) for c in P.columns)
    Sigma = _ensure_psd(_read_cov(cov, cov_arr.shape[-1], None, func), floor=1e-12)
    N = Sigma.shape[0]

    if isinstance(market_weights, (pd.Series, Mapping)):
        w_mkt = named_vector(market_weights, names, func, "market_weights")
    else:
        w_mkt = np.asarray(market_weights, dtype=float).ravel()
    if len(w_mkt) != N:
        raise ValueError(f"market_weights length {len(w_mkt)} does not match cov dimension {N}")
    w_sum = float(np.sum(w_mkt))
    if abs(w_sum) > 1e-12:
        w_mkt = w_mkt / w_sum

    # Implied equilibrium excess returns Pi = delta * Sigma @ w_mkt
    pi_excess = float(delta) * (Sigma @ w_mkt)
    tau_sigma = float(tau) * Sigma

    q_vec = np.asarray(Q, dtype=float).ravel()
    K = len(q_vec)
    if isinstance(P, pd.DataFrame) and is_labelled(P.columns) and P.shape[1] == N:
        P = P.rename(columns=str)
        if set(P.columns) != set(names):
            raise ValueError(f"{func}: P has columns {list(P.columns)} but the assets are {list(names)}.")
        P = P[list(names)]
    if K == 0 or np.asarray(P).size == 0:
        mu_bl_excess = pi_excess.copy()
        sigma_bl = Sigma + tau_sigma
    else:
        p_mat = np.asarray(P, dtype=float)
        if p_mat.ndim == 1:
            p_mat = p_mat.reshape(1, -1)
        if p_mat.shape != (K, N):
            raise ValueError(f"P must have shape ({K}, {N}); got {p_mat.shape}")

        v_mat = p_mat @ tau_sigma @ p_mat.T
        v_diag = np.maximum(np.diag(v_mat), 1e-12)

        if confidences is not None:
            c_vec = np.clip(np.asarray(confidences, dtype=float).ravel(), 0.0, 1.0)
            if len(c_vec) != K:
                raise ValueError(f"confidences length {len(c_vec)} must match number of views {K}")
            # Exact Idzorek / Kalman-gain formulation stable on [0, 1] including c_k = 0
            sqrt_c = np.sqrt(c_vec)
            scaled_v = (v_mat * np.outer(sqrt_c, sqrt_c)) + np.diag((1.0 - c_vec) * v_diag)
            scaled_v = _ensure_psd(scaled_v, floor=1e-14)
            inv_term = np.diag(sqrt_c) @ np.linalg.solve(scaled_v, np.diag(sqrt_c))
            gain = tau_sigma @ p_mat.T @ inv_term
            mu_bl_excess = pi_excess + gain @ (q_vec - p_mat @ pi_excess)
            sigma_bl_mean = tau_sigma - gain @ p_mat @ tau_sigma
            sigma_bl = _ensure_psd(Sigma + sigma_bl_mean, floor=1e-12)
        else:
            if omega is None:
                omega_mat = np.diag(v_diag)
            else:
                om_arr = np.asarray(omega, dtype=float)
                omega_mat = np.diag(om_arr) if om_arr.ndim == 1 else om_arr
            total_v = _ensure_psd(v_mat + omega_mat, floor=1e-14)
            gain = tau_sigma @ p_mat.T @ np.linalg.inv(total_v)
            mu_bl_excess = pi_excess + gain @ (q_vec - p_mat @ pi_excess)
            sigma_bl_mean = tau_sigma - gain @ p_mat @ tau_sigma
            sigma_bl = _ensure_psd(Sigma + sigma_bl_mean, floor=1e-12)

    # Optimize Black-Litterman mean-variance utility: max_w w' mu_bl_excess - (delta / 2) w' Sigma w
    # Unconstrained solution when mu_bl_excess == pi_excess is identically w_mkt.
    lb_arr, ub_arr = _weight_bounds(N, long_only, max_weight)
    bounds = list(zip(lb_arr, ub_arr))

    w0 = np.clip(w_mkt, lb_arr, ub_arr)
    w0 = w0 / float(np.sum(w0))

    res = minimize(
        fun=lambda x: -float(np.dot(x, mu_bl_excess)) + 0.5 * float(delta) * float(x @ Sigma @ x),
        x0=w0,
        jac=lambda x: -mu_bl_excess + float(delta) * (Sigma @ x),
        bounds=bounds,
        constraints=[
            {"type": "eq", "fun": lambda x: float(np.sum(x)) - 1.0, "jac": lambda x: np.ones(N)}
        ],
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    solver: dict[str, Any] = {}
    w_opt = _accept_weights(
        res, lb_arr, ub_arr, func,
        gradient=lambda x: -mu_bl_excess + float(delta) * (Sigma @ x),
        scale=lambda x: max(abs(float(x @ mu_bl_excess)), float(delta) * float(x @ Sigma @ x)),
        diagnostics=solver,
    )

    mu_bl_total = mu_bl_excess + float(rf)
    p_yr = 1.0 if periods_per_year is None else float(periods_per_year)
    return _build_allocation_result(
        weights=w_opt,
        mu=mu_bl_total * p_yr,
        cov=Sigma * p_yr,
        asset_names=names,
        method="black_litterman",
        rf=float(rf) * p_yr,
        periods_per_year=p_yr,
        metadata={
            "equilibrium_returns": pi_excess + float(rf),
            "equilibrium_excess_returns": pi_excess,
            "posterior_returns": mu_bl_total,
            "posterior_excess_returns": mu_bl_excess,
            "posterior_cov": sigma_bl,
            "tau": tau,
            "delta": delta,
            "rf": rf,
            "periods_per_year": periods_per_year,
            "time_unit": "input period" if periods_per_year is None else "year",
            **solver,
        },
    )

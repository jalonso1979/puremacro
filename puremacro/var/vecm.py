"""Cointegration tests + Vector Error Correction Model.

- Engle-Granger (1987) two-step cointegration test.
- Johansen (1988, 1991) trace test for cointegrating rank.
- VECM fit via reduced-rank regression.

Critical values: MacKinnon-Haug-Michelis (1999) response-surface 5%
values for the trace statistic, **unrestricted-constant** case (Johansen's
Case III: a linear trend in the data, an intercept in the cointegrating
relation, no trend in the CE) — which is what :func:`johansen` actually
estimates, since its auxiliary regression carries an intercept.
For pedagogical use; for publication use a full critical-value table
(all significance levels and all five deterministic cases).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .._linalg import scaled_inv_xtx, scaled_lstsq
from .._unit_root_core import _fits_exactly, _require_finite_series, mackinnon_pvalue


# Johansen trace 5% critical values, keyed by n - r (the number of
# remaining common-stochastic-trend dimensions under H_0: rank <= r).
#
# Source: MacKinnon, J.G., Haug, A.A. and Michelis, L. (1999), "Numerical
# distribution functions of likelihood ratio tests for cointegration",
# Journal of Applied Econometrics 14(5), 563-577 — response-surface
# quantiles, as tabulated in ``statsmodels.tsa.coint_tables`` (verified
# against ``c_sjt(n - r, det_order)[1]``, statsmodels 0.14.6).
#
# TWO cases are kept because they are easy to confuse, and mixing them is
# exactly the bug this table used to have (it carried 3.84 from the
# constant case and 12.32, 24.28, ... from the no-deterministic case, so
# johansen() over-rejected H_0: r = 0 by ~3 points of the trace statistic):
#
#   "const"  — unrestricted constant (Johansen Case III, statsmodels
#              det_order=0). THIS IS WHAT :func:`johansen` ESTIMATES: its
#              auxiliary regression on lagged differences includes an
#              intercept (``row = [1.0]``), so the constant is concentrated
#              out unrestrictedly.
#   "none"   — no deterministic term at all (statsmodels det_order=-1).
#              Kept for reference / future use; NOT what johansen() fits.
_JOHANSEN_TRACE_CV_5PCT_BY_DET: dict[str, dict[int, float]] = {
    "const": {
        1: 3.8415,
        2: 15.4943,
        3: 29.7961,
        4: 47.8545,
        5: 69.8189,
        6: 95.7542,
        7: 125.6185,
        8: 159.5290,
        9: 197.3772,
        10: 239.2468,
        11: 285.1402,
        12: 334.9795,
    },
    "none": {
        1: 4.1296,
        2: 12.3212,
        3: 24.2761,
        4: 40.1749,
        5: 60.0627,
        6: 83.9383,
        7: 111.7797,
        8: 143.6691,
        9: 179.5199,
        10: 219.4051,
        11: 263.2603,
        12: 311.1288,
    },
}

# Default table used by johansen(): the deterministic case it truly fits.
_JOHANSEN_TRACE_CV_5PCT = _JOHANSEN_TRACE_CV_5PCT_BY_DET["const"]


def _adf_residual_test(u: np.ndarray, max_lag: int = 4) -> dict:
    """ADF regression with a constant on the residuals of a bivariate regression.

    The residuals are estimated, not observed, so the t statistic follows the
    two-variable cointegration law, not the ADF one: the p-value comes from the
    MacKinnon (1994) response surface for two I(1) series and a constant.
    """
    u = np.asarray(u, dtype=float).ravel()
    T = len(u)
    if T < 2 * max_lag + 4:  # no residual degrees of freedom
        return {"adf_t": np.nan, "adf_p": np.nan}
    du = np.diff(u)
    u_lag = u[:-1]
    # Build regressors: const, u_{t-1}, lagged Δu's
    X_cols = [np.ones(T - 1 - max_lag), u_lag[max_lag:]]
    for k in range(1, max_lag + 1):
        X_cols.append(du[max_lag - k: -k] if k < max_lag else du[:-max_lag])
    X = np.column_stack(X_cols)
    y = du[max_lag:]
    if X.shape[0] != y.shape[0]:
        # Trim to common length
        m = min(X.shape[0], y.shape[0])
        X = X[:m]
        y = y[:m]
    beta = scaled_lstsq(X, y)
    resid = y - X @ beta
    rss = float(np.sum(resid ** 2))
    df = X.shape[0] - X.shape[1]
    s2 = rss / df
    XtX_inv = scaled_inv_xtx(X, name="engle_granger_adf")
    se = np.sqrt(s2 * np.diag(XtX_inv))
    adf_t = beta[1] / se[1]
    return {
        "adf_t": float(adf_t),
        "adf_p": mackinnon_pvalue(float(adf_t), "c", n_series=2),
    }


def engle_granger(y, x) -> dict:
    """Engle-Granger (1987) two-step cointegration test.

    Step 1: y = α + β x + u  (OLS).
    Step 2: ADF test on the residuals.

    Returns
    -------
    dict with keys: cointegrating_beta, alpha_const, residuals, adf_t, adf_p.
    ``adf_p`` is the MacKinnon (1994) asymptotic p-value of the null of no
    cointegration. ``adf_t`` and ``adf_p`` are NaN with fewer than 12 observations.
    Missing values raise ``ValueError``.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    _require_finite_series(y, "engle_granger (y)")
    _require_finite_series(x, "engle_granger (x)")
    T = len(y)
    X = np.column_stack([np.ones(T), x])
    coefs = scaled_lstsq(X, y)
    alpha = float(coefs[0])
    beta = float(coefs[1])
    resid = y - X @ coefs
    if _fits_exactly(resid, y):
        raise np.linalg.LinAlgError(
            "engle_granger_adf: y is an exact combination of a constant and x, such as an accounting "
            "identity, so there is no cointegration to test.")
    adf = _adf_residual_test(resid, max_lag=4)
    return {
        "cointegrating_beta": beta,
        "alpha_const": alpha,
        "residuals": resid,
        **adf,
    }


def _reduced_rank_moments(Y, p: int, *, caller: str) -> dict:
    """Regressors, concentrated residuals and eigenvectors of the VECM of a VAR(p).

    ``dY`` and ``Y_{-1}`` are regressed on ``Z = [1, dY_{-1}, ..., dY_{-(p-1)}]``;
    the eigenvectors of ``S11^{-1} S10 S00^{-1} S01`` come in descending order.
    """
    if isinstance(p, bool) or not isinstance(p, (int, np.integer)) or p < 1:
        raise ValueError(
            f"{caller}: p must be an integer >= 1 (lags of the VAR in levels); got {p!r}")
    Y_arr = np.asarray(Y, dtype=float)
    if not np.isfinite(Y_arr).all():
        raise np.linalg.LinAlgError(
            f"{caller}: Y contains {int((~np.isfinite(Y_arr)).sum())} non-finite value(s). "
            "Drop or interpolate the missing observations first.")
    T, n = Y_arr.shape
    k = int(p) - 1  # number of lagged differences
    if T <= p + k + 5:
        raise ValueError(f"need T > p + k + 5; got T={T}, p={p}")

    dY = np.diff(Y_arr, axis=0)                # (T-1, n)
    target = dY[k:]                            # (T-p, n)
    level = Y_arr[k:-1]                        # Y_{t-1} for each target row
    T_eff = target.shape[0]
    Z = np.column_stack(
        [np.ones(T_eff)] + [dY[k - j : T - 1 - j] for j in range(1, k + 1)]
    )                                          # (T-p, 1 + n k)

    def _residualize(M: np.ndarray) -> np.ndarray:
        return M - Z @ scaled_lstsq(Z, M)

    R0 = _residualize(target)
    R1 = _residualize(level)
    S00 = R0.T @ R0 / T_eff
    S01 = R0.T @ R1 / T_eff
    S11 = R1.T @ R1 / T_eff

    # Generalized eigenvalue problem |λ S11 − S01' S00^{-1} S01| = 0
    eigvals, eigvecs = np.linalg.eig(np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01)))
    order = np.argsort(-eigvals.real)
    return {
        "target": target, "level": level, "Z": Z, "S01": S01, "S11": S11,
        "eigvals": eigvals[order].real, "eigvecs": eigvecs[:, order].real,
    }


def johansen(Y: pd.DataFrame, p: int = 2) -> dict:
    """Johansen (1988, 1991) trace test for cointegrating rank.

    Algorithm:
      1. Build ΔY_t and Y_{t-1}.
      2. Regress both on lagged ΔY (k = p-1 lags; none when p = 1) +
         constant; collect residuals R0 (from ΔY) and R1 (from Y_{t-1}).
      3. Form S_ij = R_i' R_j / T and solve generalized eigenvalue
         problem |λ S_11 − S_01' S_00^{-1} S_01| = 0.
      4. Trace statistic at rank r: −T Σ_{i=r+1}^{n} log(1 − λ_i).
      5. Compare against tabulated 5% critical values; report r̂.

    Deterministic specification: the auxiliary regression in step 2
    includes an **unrestricted constant** (Johansen's Case III, i.e.
    ``det_order=0`` in ``statsmodels.tsa.vector_ar.vecm.coint_johansen``),
    so the critical values used are the MacKinnon-Haug-Michelis (1999)
    5% quantiles for that case: 3.84, 15.49, 29.80, 47.85, 69.82, … for
    ``n − r = 1, 2, 3, 4, 5, …``.

    Parameters
    ----------
    Y : array-like, shape (T, n)
        Data in levels.
    p : int, default 2
        Lag order of the VAR **in levels**, ``>= 1``. The regression uses
        ``p - 1`` lagged differences (statsmodels' ``k_ar_diff``).

    Returns
    -------
    dict with keys:
        eigenvalues : array of n eigenvalues, descending
        trace_stats : array of n trace statistics (one per H_0: rank ≤ r)
        crit_values : array of 5% critical values
        r_hat       : estimated rank
        alpha       : (n, r̂) loadings
        beta        : (n, r̂) cointegrating vectors
    """
    mom = _reduced_rank_moments(Y, p, caller="johansen")
    S01, S11, eigvecs = mom["S01"], mom["S11"], mom["eigvecs"]
    T_eff, n = mom["target"].shape
    # Clip to [0, 1) to avoid numerical issues in log(1 - λ)
    eigvals = np.clip(mom["eigvals"], 0.0, 0.999999)

    # Trace statistic for each rank hypothesis
    trace_stats = np.array([
        -T_eff * np.sum(np.log(1.0 - eigvals[r:]))
        for r in range(n)
    ])

    # Critical values (5%, unrestricted-constant case = what we estimate,
    # since Z carries an intercept above). MacKinnon-Haug-Michelis (1999).
    cv_table = _JOHANSEN_TRACE_CV_5PCT_BY_DET["const"]
    crit = np.array([
        cv_table.get(n - r, 9999.0)
        for r in range(n)
    ])

    # r̂: smallest r where trace_stats[r] < crit[r]
    r_hat = n  # default — full rank if all rejected
    for r in range(n):
        if trace_stats[r] < crit[r]:
            r_hat = r
            break

    # Cointegrating vectors β are the top r̂ eigenvectors
    if r_hat == 0:
        beta_hat = np.zeros((n, 0))
        alpha_hat = np.zeros((n, 0))
    else:
        beta_hat = eigvecs[:, :r_hat]
        # α = S01 β (β' S11 β)^-1
        Sbb = beta_hat.T @ S11 @ beta_hat
        alpha_hat = S01 @ beta_hat @ np.linalg.inv(Sbb)

    return {
        "eigenvalues": eigvals,
        "trace_stats": trace_stats,
        "crit_values": crit,
        "r_hat": int(r_hat),
        "alpha": alpha_hat,
        "beta": beta_hat,
    }


def fit_vecm(Y: pd.DataFrame, p: int = 2, r: int = 1) -> dict:
    """Maximum-likelihood VECM with cointegrating rank ``r``.

    Estimates, by Johansen's reduced-rank regression,

        ``dY_t = const + alpha beta' Y_{t-1} + sum_j Gamma_j dY_{t-j} + u_t``,

    with ``p - 1`` lagged differences and an unrestricted constant
    (``deterministic="co"`` in ``statsmodels.tsa.vector_ar.vecm.VECM``).

    Parameters
    ----------
    Y : array-like, shape (T, n)
        Data in levels.
    p : int, default 2
        Lag order of the VAR **in levels**, ``>= 1``.
    r : int, default 1
        Cointegrating rank, ``0 <= r <= n``. ``r = n`` is the unrestricted VAR.

    Returns
    -------
    dict with keys:
        alpha     : (n, r) loadings
        beta      : (n, r) cointegrating vectors, each of unit length. Only
                    their span is identified; ``beta @ inv(beta[:r])`` gives the
                    usual normalization with an identity in the first r rows,
                    and ``alpha @ beta[:r].T`` the matching loadings.
        Pi        : (n, n) long-run matrix ``alpha @ beta.T``, of rank r
        residuals : (T - p, n) residuals of the rank-r model
        Gamma     : (p - 1, n, n) short-run coefficients, ``Gamma[j - 1]`` on lag j
        const     : (n,) intercept
        Sigma     : (n, n) residual covariance ``U'U / (T - p)``

    Notes
    -----
    No standard errors are computed.
    """
    mom = _reduced_rank_moments(Y, p, caller="fit_vecm")
    n = mom["target"].shape[1]
    if isinstance(r, bool) or not isinstance(r, (int, np.integer)) or not 0 <= r <= n:
        raise ValueError(f"fit_vecm: r must be an integer in [0, {n}]; got {r!r}")

    beta = mom["eigvecs"][:, :r]
    alpha = mom["S01"] @ beta @ np.linalg.inv(beta.T @ mom["S11"] @ beta)
    Pi = alpha @ beta.T

    # Given Pi, the constant and the short-run terms are plain least squares.
    remainder = mom["target"] - mom["level"] @ Pi.T
    coef = scaled_lstsq(mom["Z"], remainder)
    residuals = remainder - mom["Z"] @ coef
    Gamma = np.array(
        [coef[1 + j * n : 1 + (j + 1) * n].T for j in range(int(p) - 1)]
    ).reshape(int(p) - 1, n, n)

    return {
        "alpha": alpha,
        "beta": beta,
        "Pi": Pi,
        "residuals": residuals,
        "Gamma": Gamma,
        "const": coef[0],
        "Sigma": residuals.T @ residuals / residuals.shape[0],
    }


__all__ = ["engle_granger", "johansen", "fit_vecm"]

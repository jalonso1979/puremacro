"""Pyodide-clean core unit-root and stationarity test primitives.

Contains the ADF and KPSS test routines, the MacKinnon finite-sample critical
values and the MacKinnon (1994) p-value response surfaces, using only NumPy and
internal linear-algebra helpers so both :mod:`puremacro.data` (shippable under
Pyodide) and :mod:`puremacro.tests.unit_root` share a single implementation.

P-values of statistics that follow a Dickey-Fuller law come from MacKinnon's
asymptotic response surfaces and span (0, 1). Tests that are only tabulated at
a few levels (KPSS, Zivot-Andrews) report a p-value interpolated inside the
table and censored at its edges; the ``p_value_note`` key says which case
applies, e.g. ``"p > 0.10"``.
"""
from __future__ import annotations

import math

import numpy as np

from ._linalg import inv_xtx

# Residuals below this fraction of the largest value of a series are rounding error.
_ROUNDING_TOL = 1e-12
# Smallest number of residual degrees of freedom of a lag that the criterion may choose.
# With one or two the variance of a t statistic is infinite.
_MIN_RESIDUAL_DF = 3

# ADF / PP critical values — MacKinnon (1996), asymptotic intercepts (1%, 5%, 10%).
_DF_CV: dict[str, tuple[float, float, float]] = {
    "n": (-2.567, -1.941, -1.616),
    "c": (-3.430, -2.861, -2.567),
    "ct": (-3.958, -3.410, -3.127),
}

# MacKinnon (1996), J. Appl. Econometrics 11, Table 2 response-surface coefficients:
# CV(T) = beta_inf + beta_1 / T + beta_2 / T^2.
_DF_CV_RS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "n": ((-2.5658, -1.960, -10.04), (-1.9393, -0.398, 0.0), (-1.6156, -0.181, 0.0)),
    "c": ((-3.4336, -5.999, -29.25), (-2.8621, -2.738, -8.36), (-2.5671, -1.438, -4.48)),
    "ct": ((-3.9638, -8.353, -47.44), (-3.4126, -4.039, -17.83), (-3.1279, -2.418, -7.58)),
}

# KPSS critical values — Kwiatkowski et al. (1992), Table 1 (1%, 5%, 10%).
_KPSS_CV: dict[str, tuple[float, float, float]] = {
    "c": (0.739, 0.463, 0.347),
    "ct": (0.216, 0.146, 0.119),
}

# The same table with its 2.5% column, used to interpolate the p-value.
_KPSS_TABLE: dict[str, tuple[tuple[float, float], ...]] = {
    "c": ((0.01, 0.739), (0.025, 0.574), (0.05, 0.463), (0.10, 0.347)),
    "ct": ((0.01, 0.216), (0.025, 0.176), (0.05, 0.146), (0.10, 0.119)),
}

# Asymptotic p-value response surfaces for Dickey-Fuller t statistics:
#   p = Phi(g0 + g1 tau + g2 tau^2)               for tau_min <= tau <= tau_star
#   p = Phi(g0 + g1 tau + g2 tau^2 + g3 tau^3)    for tau_star < tau <= tau_max
# with p = 0 below tau_min and p = 1 above tau_max. MacKinnon (1994), "Approximate
# Asymptotic Distribution Functions for Unit-Root and Cointegration Tests",
# J. Business & Economic Statistics 12(2), 167-176, Tables 3 (left tail) and 4.
# Key: (deterministic terms, number of I(1) series); two series is Engle-Granger.
# Entry: (tau_min, tau_star, tau_max, left-tail coefficients, right coefficients).
_Surface = tuple[float, float, float, tuple[float, ...], tuple[float, ...]]
_DF_PVALUE_SURFACE: dict[tuple[str, int], _Surface] = {
    ("n", 1): (-19.04, -1.04, math.inf,
               (0.6344, 1.2378, 0.032496),
               (0.4797, 0.93557, -0.06999, 0.033066)),
    ("c", 1): (-18.83, -1.61, 2.74,
               (2.1659, 1.4412, 0.038269),
               (1.7339, 0.93202, -0.12745, -0.010368)),
    ("ct", 1): (-16.18, -2.89, 0.70,
                (3.2512, 1.6047, 0.049588),
                (2.5261, 0.61654, -0.37956, -0.060285)),
    ("c", 2): (-18.86, -2.62, 0.92,
               (2.9200, 1.5012, 0.039796),
               (2.1945, 0.64695, -0.29198, -0.042377)),
}

# DF-GLS with a linear trend has its own limiting law, which MacKinnon does not
# tabulate. Same functional form, coefficients computed with MacKinnon's method by
# K. Sheppard for the ``arch`` package (arch/unitroot/critical_values/dfgls.py).
_DFGLS_CT_PVALUE_SURFACE: _Surface = (
    -13.681153542634465, -2.1960404365401298, 8.73743383728356,
    (2.38767685, 1.57454737, 0.05754439),
    (2.60561421, 1.67850224, 0.0373599, -0.01017936),
)


def _mackinnon_cv(T: int, regression: str = "c") -> tuple[float, float, float]:
    """Return MacKinnon (1996) finite-sample CVs (1%, 5%, 10%) for given ``T``."""
    rs = _DF_CV_RS.get(regression)
    if rs is None:
        return _DF_CV.get(regression, _DF_CV["c"])
    out = [b_inf + b1 / T + b2 / (T ** 2) for b_inf, b1, b2 in rs]
    return (out[0], out[1], out[2])


def _surface_pvalue(stat: float, surface: _Surface) -> float:
    """Evaluate a MacKinnon (1994) p-value response surface at ``stat``."""
    if not np.isfinite(stat):
        return float("nan")
    tau_min, tau_star, tau_max, left, right = surface
    if stat < tau_min:
        return 0.0
    if stat > tau_max:
        return 1.0
    coefs = left if stat <= tau_star else right
    z = sum(c * stat ** j for j, c in enumerate(coefs))
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def mackinnon_pvalue(stat: float, regression: str = "c", n_series: int = 1) -> float:
    """Asymptotic p-value of a Dickey-Fuller t statistic (MacKinnon 1994).

    ``n_series=1`` is a unit-root test on an observed series (ADF, PP) with
    deterministic terms ``"n"``, ``"c"`` or ``"ct"``; ``n_series=2`` with ``"c"``
    is the Engle-Granger test on the residuals of a bivariate regression.
    """
    surface = _DF_PVALUE_SURFACE.get((regression, n_series))
    if surface is None:
        raise ValueError(
            f"no MacKinnon p-value surface for regression={regression!r} "
            f"with {n_series} series"
        )
    return _surface_pvalue(stat, surface)


def _censored_table_pvalue(
    stat: float,
    table: tuple[tuple[float, float], ...],
    reject_low: bool,
) -> tuple[float, str]:
    """P-value from tabulated ``(level, critical value)`` pairs, censored at the edges.

    Returns ``(p, note)``. Inside the table ``p`` is linear in the statistic;
    outside it ``p`` equals the nearest tabulated level and ``note`` states the
    inequality that the table supports.
    """
    if not np.isfinite(stat):
        return float("nan"), "undefined statistic"
    levels = np.array([lv for lv, _ in table])
    values = np.array([cv for _, cv in table])
    sign = 1.0 if reject_low else -1.0
    x, grid = sign * stat, sign * values  # grid ascends with the level
    if x < grid[0]:
        return float(levels[0]), f"p < {levels[0]:.2f}"
    if x > grid[-1]:
        return float(levels[-1]), f"p > {levels[-1]:.2f}"
    return float(np.interp(x, grid, levels)), "interpolated"


def _require_finite_series(y: np.ndarray, name: str) -> None:
    """Refuse a series with missing or infinite values, naming the count."""
    bad = int(np.count_nonzero(~np.isfinite(y)))
    if bad:
        raise ValueError(
            f"{name}: the series has {bad} missing or infinite value(s) out of "
            f"{len(y)}. Trim missing values at the ends, and interpolate or split "
            "the sample at interior gaps; dropping interior dates would misalign "
            "the lags."
        )


def _rounding_variance(y: np.ndarray) -> float:
    """Residual variance at or below which a regression on ``y`` fits exactly.

    It is relative to the size of ``y``, so that no test depends on its units.
    """
    return (_ROUNDING_TOL * float(np.max(np.abs(y), initial=0.0))) ** 2


def _fits_exactly(resid: np.ndarray, y: np.ndarray) -> bool:
    """Whether the residuals of a regression of ``y`` are only rounding error."""
    return float(np.abs(resid).max()) <= 1e-10 * float(np.abs(y).max())


def _unit_scale(y: np.ndarray) -> np.ndarray:
    """``y`` divided by the power of two that brings its largest value near one.

    Test statistics do not change, and a regression on a constant and ``y`` stays well
    conditioned for data in any unit.
    """
    largest = float(np.max(np.abs(y), initial=0.0))
    return y / 2.0 ** math.floor(math.log2(largest)) if largest > 0.0 else y


def _interpolate_pvalue(
    stat: float,
    cv_table: tuple[float, float, float],
    reject_low: bool = True,
) -> float:
    """Interpolate a p-value from a 3-point ``(1%, 5%, 10%)`` critical-value tuple.

    The value is floored at 0.005, capped at 0.5 and extrapolated above 10%, so it
    is only informative about the 1%, 5% and 10% decisions. The tests in this
    package report :func:`mackinnon_pvalue` or a censored table value instead.
    """
    if not np.isfinite(stat):
        return float("nan")
    cv1, cv5, cv10 = cv_table
    if reject_low:
        if stat <= cv1:
            return 0.005
        if stat <= cv5:
            return 0.01 + (stat - cv1) / (cv5 - cv1) * 0.04
        if stat <= cv10:
            return 0.05 + (stat - cv5) / (cv10 - cv5) * 0.05
        return float(min(0.5, 0.10 + (stat - cv10) / abs(cv10) * 0.40))
    if stat >= cv1:
        return 0.005
    if stat >= cv5:
        return 0.01 + (cv1 - stat) / (cv1 - cv5) * 0.04
    if stat >= cv10:
        return 0.05 + (cv5 - stat) / (cv5 - cv10) * 0.05
    return float(min(0.5, 0.10 + (cv10 - stat) / abs(cv10) * 0.40))


def _decision(stat: float, cv5: float, *, reject_low: bool) -> str:
    """5% decision; ``"undefined"`` when the statistic is not finite."""
    if not np.isfinite(stat):
        return "undefined"
    return "reject" if (stat < cv5 if reject_low else stat > cv5) else "accept"


def _build_adf_design(
    y: np.ndarray,
    k: int,
    regression: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(X, ydep)`` for an ADF(k) regression."""
    T = len(y)
    dy = np.diff(y)
    n = T - k - 1
    rhs: list[np.ndarray] = [y[k:T - 1]]
    if regression in ("c", "ct"):
        rhs = [np.ones(n)] + rhs
    if regression == "ct":
        rhs.append(np.arange(n, dtype=float))
    for j in range(1, k + 1):
        rhs.append(dy[k - j:T - 1 - j])
    X = np.column_stack(rhs)
    ydep = dy[k:]
    m = min(X.shape[0], ydep.shape[0])
    return X[:m], ydep[:m]


def _check_lag(name: str, T: int, k: int, terms: int) -> None:
    """Refuse a regression with ``k`` lags and ``terms`` deterministic terms that fits exactly."""
    most = (T - 3 - terms) // 2
    if k > most:
        raise ValueError(
            f"{name}: {k} lags leave no residual degrees of freedom with {T} observations; "
            f"use at most {max(most, 0)}."
        )


def _select_lag_sic(y: np.ndarray, max_lag: int, regression: str) -> int:
    """Auto-select ADF lag order by minimum Schwarz Information Criterion (SIC).

    Lags that leave fewer than ``_MIN_RESIDUAL_DF`` residual degrees of freedom are not
    candidates: their residuals are close to zero, so the criterion would choose them.
    """
    T = len(y)
    best_lag, best_sic = 0, np.inf
    exact = _rounding_variance(y)
    for k in range(0, max_lag + 1):
        if T - k - 2 < 5:
            break
        X, ydep = _build_adf_design(y, k, regression)
        if k > 0 and len(ydep) - X.shape[1] < _MIN_RESIDUAL_DF:
            break
        dof = max(1, len(ydep) - X.shape[1])
        try:
            beta, *_ = np.linalg.lstsq(X, ydep, rcond=None)
            resid = ydep - X @ beta
            rss = float(np.sum(resid ** 2))
            if not np.isfinite(rss) or rss / dof <= exact:
                continue
            sic = float(np.log(rss / len(ydep)) + np.log(len(ydep)) * X.shape[1] / len(ydep))
            if sic < best_sic:
                best_sic = sic
                best_lag = k
        except np.linalg.LinAlgError:
            continue
    return best_lag


def adf_test(
    y: np.ndarray,
    lags: str | int = "auto",
    regression: str = "c",
    max_lag: int = 8,
) -> dict:
    """Augmented Dickey-Fuller unit-root test.

    ``p_value`` is the MacKinnon (1994) asymptotic p-value. ``decision`` compares
    the statistic with the finite-sample 5% critical value, which is a little further
    from zero in small samples, so the two can disagree when the statistic lies
    between that value and the asymptotic one (-3.45 and -3.41 with a trend and 100
    observations). In short samples the automatic lag makes the test reject a true unit
    root too often at the 5% level: 20% of random walks with 20 observations and 10%
    with 30 (15% with a trend), against 5% with ``lags=1``. A series with missing values
    raises ``ValueError``, and so does a number of lags that leaves no residual degrees
    of freedom; a series without residual variation returns a NaN statistic and
    ``decision="undefined"``.
    """
    y_arr = np.asarray(y, dtype=float).ravel()
    _require_finite_series(y_arr, "adf_test")
    T = len(y_arr)
    if T < 6:
        raise ValueError(f"adf_test requires at least 6 observations, got {T}")
    if regression not in ("n", "c", "ct"):
        raise ValueError(f"regression must be 'n', 'c', or 'ct'; got {regression!r}")
    y_arr = _unit_scale(y_arr)
    if isinstance(lags, str) and lags == "auto":
        k = _select_lag_sic(y_arr, max_lag=max_lag, regression=regression)
    else:
        k = int(lags)
        _check_lag("adf_test", T, k, {"n": 0, "c": 1, "ct": 2}[regression])
    X, ydep = _build_adf_design(y_arr, k, regression)
    beta, *_ = np.linalg.lstsq(X, ydep, rcond=None)
    resid = ydep - X @ beta
    dof = max(1, len(ydep) - X.shape[1])
    rss = float(np.sum(resid ** 2))
    cv = _mackinnon_cv(T, regression=regression)
    if not np.isfinite(rss) or rss / dof <= _rounding_variance(y_arr):
        return {
            "stat": float("nan"),
            "p_value": float("nan"),
            "lag_used": int(k),
            "crit_values": {"1%": cv[0], "5%": cv[1], "10%": cv[2]},
            "decision": "undefined",
            "regression": regression,
        }
    sigma2 = rss / dof
    XtX_inv = inv_xtx(X, name="adf")
    se = np.sqrt(sigma2 * np.diag(XtX_inv))
    rho_idx = 1 if regression in ("c", "ct") else 0
    t_stat = float(beta[rho_idx] / se[rho_idx]) if se[rho_idx] > 0.0 else float("nan")
    p_value = mackinnon_pvalue(t_stat, regression)
    return {
        "stat": float(t_stat),
        "p_value": float(p_value),
        "lag_used": int(k),
        "crit_values": {"1%": cv[0], "5%": cv[1], "10%": cv[2]},
        "decision": _decision(t_stat, cv[1], reject_low=True),
        "regression": regression,
    }


def kpss_test(
    y: np.ndarray,
    regression: str = "c",
    lags: int | None = None,
) -> dict:
    """KPSS (1992) stationarity test (null: level- or trend-stationary).

    ``p_value`` is interpolated in Table 1 of Kwiatkowski, Phillips, Schmidt and
    Shin (1992), which covers 0.01 to 0.10, and is censored there: ``p_value`` is
    then 0.01 or 0.10 and ``p_value_note`` reads ``"p < 0.01"`` or ``"p > 0.10"``.
    A series with missing values raises ``ValueError``; a constant series returns
    a NaN statistic and ``decision="undefined"``.
    """
    y_arr = np.asarray(y, dtype=float).ravel()
    _require_finite_series(y_arr, "kpss_test")
    T = len(y_arr)
    if T < 4:
        raise ValueError(f"kpss_test requires at least 4 observations, got {T}")
    if regression == "c":
        e = y_arr - np.mean(y_arr)
    elif regression == "ct":
        X = np.column_stack([np.ones(T), np.arange(T, dtype=float)])
        beta, *_ = np.linalg.lstsq(X, y_arr, rcond=None)
        e = y_arr - X @ beta
    else:
        raise ValueError(f"regression must be 'c' or 'ct'; got {regression!r}")
    if lags is None:
        lags = int(np.ceil(12 * (T / 100) ** 0.25))
    g0 = float(np.sum(e ** 2) / T)
    cv = _KPSS_CV.get(regression, _KPSS_CV["c"])
    if g0 <= _rounding_variance(y_arr):
        return {
            "stat": float("nan"),
            "p_value": float("nan"),
            "p_value_note": "undefined statistic",
            "lag_used": int(lags),
            "crit_values": {"1%": cv[0], "5%": cv[1], "10%": cv[2]},
            "decision": "undefined",
            "regression": regression,
        }
    s2 = g0
    for ell in range(1, lags + 1):
        if ell >= T:
            break
        cov = float(np.sum(e[ell:] * e[:-ell]) / T)
        s2 += 2.0 * (1.0 - ell / (lags + 1.0)) * cov
    cum_e = np.cumsum(e)
    # The Bartlett estimate is non-negative; the floor is relative to g0 so that
    # the statistic does not depend on the units of y.
    eta = float(np.sum(cum_e ** 2) / (T ** 2 * max(s2, 1e-12 * g0)))
    p_value, note = _censored_table_pvalue(eta, _KPSS_TABLE[regression], reject_low=False)
    return {
        "stat": float(eta),
        "p_value": float(p_value),
        "p_value_note": note,
        "lag_used": int(lags),
        "crit_values": {"1%": cv[0], "5%": cv[1], "10%": cv[2]},
        "decision": _decision(eta, cv[1], reject_low=False),
        "regression": regression,
    }


__all__ = [
    "_DF_CV",
    "_DF_CV_RS",
    "_KPSS_CV",
    "_interpolate_pvalue",
    "_mackinnon_cv",
    "_select_lag_sic",
    "adf_test",
    "kpss_test",
]

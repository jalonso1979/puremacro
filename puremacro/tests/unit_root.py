"""Unit-root and stationarity tests.

- ADF (Said-Dickey 1984): augmented Dickey-Fuller; auto-lag via SIC.
- KPSS (1992): tests stationarity null.
- PP (Phillips-Perron 1988): non-parametric correction to DF.
- Zivot-Andrews (1992): ADF with single endogenous structural break.
- DF-GLS (Elliott, Rothenberg & Stock 1996): ADF on GLS-detrended data —
  higher power than ADF near the unit root.
- Ng-Perron (2001): M-tests (MZa, MZt, MSB, MPT) on GLS-detrended data,
  robust to the size distortions that afflict PP/ADF under MA errors.

ADF, PP, DF-GLS and the Ng-Perron MZt report asymptotic p-values from MacKinnon
(1994) response surfaces. KPSS and Zivot-Andrews are tabulated only between 1%
and 10%: their ``p_value`` is interpolated there and censored outside, and
``p_value_note`` says so (``"p < 0.01"``, ``"p > 0.10"``). Decisions always
compare the statistic with the 5% critical value in ``crit_values``.

Missing or infinite values raise ``ValueError``: dropping interior dates would
misalign the lags, so the caller has to choose how to treat them.
"""
from __future__ import annotations

import numpy as np

from .._linalg import inv_xtx
from .._unit_root_core import (
    _DF_CV,
    _DF_CV_RS,
    _DFGLS_CT_PVALUE_SURFACE,
    _KPSS_CV,
    _MIN_RESIDUAL_DF,
    _censored_table_pvalue,
    _check_lag,
    _decision,
    _interpolate_pvalue,
    _mackinnon_cv,
    _require_finite_series,
    _rounding_variance,
    _select_lag_sic,
    _surface_pvalue,
    _unit_scale,
    adf_test,
    kpss_test,
    mackinnon_pvalue,
)


# ERS (1996) GLS local-to-unity detrending constant c̄: -7 for the demeaned
# (constant) case, -13.5 for the detrended (linear-trend) case. Elliott,
# Rothenberg & Stock (1996), Econometrica 64(4), p. 824.
_ERS_CBAR = {"c": -7.0, "ct": -13.5}

# DF-GLS critical values with a trend: ERS (1996) Table 1, detrended panel, indexed by
# sample size and interpolated in 1/T. Rows: T -> (1%, 5%, 10%); T=None is the
# asymptotic row.
_DFGLS_CT_CV = {
    50:   (-3.77, -3.19, -2.89),
    100:  (-3.58, -3.03, -2.74),
    200:  (-3.46, -2.93, -2.64),
    None: (-3.48, -2.89, -2.57),  # T -> infinity
}

# Where ERS have no table (a constant, or a trend and fewer than 50 observations):
# b0 + b1/T + b2/T^2 + b3/T^3 at 1%, 5% and 10%, computed with MacKinnon's method by
# K. Sheppard for the ``arch`` package (arch/unitroot/critical_values/dfgls.py). With a
# constant the limit is the law of the Dickey-Fuller t without deterministic terms, but
# in a finite sample the statistic lies lower: 5% of the random walks of 40 observations
# give less than -2.33, not -1.95.
_DFGLS_CV_RS = {
    "c": ((-2.56781793, -20.5575392, 182.727674, -1778.66664),
          (-1.94363325, -21.7272746, 260.815068, -2269.14916),
          (-1.61998241, -23.2734708, 306.474378, -2574.83557)),
    "ct": ((-3.40689134, -21.69971242, 27.26295939, -816.84404772),
           (-2.84677178, -19.69109364, 84.7664136, -799.40722401),
           (-2.55890707, -19.42621991, 116.53759752, -840.31342847)),
}

# Ng-Perron (2001), Econometrica 69(6), Table 1 — asymptotic critical values
# (1%, 5%, 10%) for the four GLS-detrended M-tests. All four reject the unit
# root for SMALL statistic values (MZa, MZt negative; MSB, MPT positive).
_NGPERRON_CV = {
    "c": {
        "MZa": (-13.8, -8.1, -5.7),
        "MZt": (-2.58, -1.98, -1.62),
        "MSB": (0.174, 0.233, 0.275),
        "MPT": (1.78, 3.17, 4.45),
    },
    "ct": {
        "MZa": (-23.8, -17.3, -14.2),
        "MZt": (-3.42, -2.91, -2.62),
        "MSB": (0.143, 0.168, 0.185),
        "MPT": (4.03, 5.48, 6.67),
    },
}


# Zivot-Andrews (1992), JBES 10(3), Table 2A (break in the intercept, model with a
# linear trend), as (level, critical value).
_ZA_TABLE = ((0.01, -5.34), (0.05, -4.80), (0.10, -4.58))


def _dfgls_pvalue(stat: float, regression: str) -> float:
    """P-value of a statistic with the DF-GLS limiting law.

    After GLS demeaning the law is the Dickey-Fuller one without deterministic
    terms; GLS detrending has its own response surface.
    """
    if regression == "c":
        return mackinnon_pvalue(stat, "n")
    return _surface_pvalue(stat, _DFGLS_CT_PVALUE_SURFACE)


def _dfgls_ct_cv(T: int) -> tuple[float, float, float]:
    """DF-GLS trend-case CVs at sample size T, interpolated in 1/T.

    ERS tabulate T in {50, 100, 200, inf}; we linearly interpolate each CV in
    1/T (so inf maps to 0) between the two bracketing nodes, and clamp outside
    the tabulated range to the nearest node.
    """
    nodes = sorted((1.0 / t, cv) for t, cv in _DFGLS_CT_CV.items() if t is not None)
    nodes.append((0.0, _DFGLS_CT_CV[None]))  # asymptotic node at 1/T = 0
    nodes.sort(key=lambda z: z[0])
    x = 1.0 / T
    if x <= nodes[0][0]:
        return nodes[0][1]
    if x >= nodes[-1][0]:
        return nodes[-1][1]
    for (x0, cv0), (x1, cv1) in zip(nodes[:-1], nodes[1:]):
        if x0 <= x <= x1:
            w = (x - x0) / (x1 - x0)
            return tuple(c0 + w * (c1 - c0) for c0, c1 in zip(cv0, cv1))  # type: ignore[return-value]
    return nodes[-1][1]


def _dfgls_cv(T: int, regression: str) -> tuple[float, float, float]:
    """DF-GLS critical values (1%, 5%, 10%) for ``T`` observations."""
    if regression == "ct" and T >= min(t for t in _DFGLS_CT_CV if t is not None):
        return _dfgls_ct_cv(T)
    one, five, ten = (sum(b / T**j for j, b in enumerate(row)) for row in _DFGLS_CV_RS[regression])
    return one, five, ten


def _gls_detrend(y: np.ndarray, regression: str) -> tuple[np.ndarray, np.ndarray]:
    """ERS (1996) GLS local-to-unity detrending of ``y``.

    Quasi-differences y and the deterministic regressors z (z=[1] for "c",
    z=[1, t] for "ct") at ᾱ = 1 + c̄/T, regresses the quasi-differenced y on the
    quasi-differenced z, and returns ``(y_detrended, beta_gls)``. The detrended
    series carries essentially no deterministic component, which is what buys
    DF-GLS its extra power: the subsequent DF regression omits the intercept and
    trend entirely.
    """
    y = np.asarray(y, dtype=float).ravel()
    T = len(y)
    cbar = _ERS_CBAR.get(regression)
    if cbar is None:
        raise ValueError(f"regression must be 'c' or 'ct'; got {regression!r}")
    abar = 1.0 + cbar / T
    if regression == "c":
        Z = np.ones((T, 1))
    else:  # "ct" — trend indexed 1..T (level unaffected by the offset choice)
        Z = np.column_stack([np.ones(T), np.arange(1, T + 1, dtype=float)])
    # Quasi-difference: first row untouched, rows 2..T get x_t - ᾱ x_{t-1}.
    yq = np.empty(T); yq[0] = y[0]; yq[1:] = y[1:] - abar * y[:-1]
    Zq = np.empty_like(Z); Zq[0] = Z[0]; Zq[1:] = Z[1:] - abar * Z[:-1]
    beta, *_ = np.linalg.lstsq(Zq, yq, rcond=None)
    return y - Z @ beta, beta


def _adf_gls_regression(yd: np.ndarray, k: int) -> dict:
    """DF regression (NO deterministic terms) on GLS-detrended ``yd``:
        Δyd_t = ρ yd_{t-1} + Σ_{j=1}^k γ_j Δyd_{t-j} + e_t.

    Returns the t-stat on ρ, the summed augmenting-lag coefficient Σγ, the
    residual variance, and the effective sample size — the pieces both DF-GLS
    (t-stat) and Ng-Perron (Σγ, σ²) consume.
    """
    T = len(yd)
    dyd = np.diff(yd)
    n = T - k - 1
    rhs = [yd[k:T - 1]]  # yd_{t-1}
    for j in range(1, k + 1):
        rhs.append(dyd[k - j:T - 1 - j])
    X = np.column_stack(rhs)
    ydep = dyd[k:]
    m = min(X.shape[0], ydep.shape[0])
    X = X[:m]; ydep = ydep[:m]
    beta, *_ = np.linalg.lstsq(X, ydep, rcond=None)
    resid = ydep - X @ beta
    dof = max(1, len(ydep) - X.shape[1])
    sigma2 = float(np.sum(resid ** 2)) / dof
    XtX_inv = inv_xtx(X, name="dfgls")
    se_rho = np.sqrt(sigma2 * XtX_inv[0, 0])
    t_stat = beta[0] / se_rho if se_rho > 0 else np.nan
    sum_gamma = float(np.sum(beta[1:])) if k > 0 else 0.0
    return {
        "t_stat": float(t_stat),
        "sum_gamma": sum_gamma,
        "sigma2": sigma2,
        "n_eff": int(len(ydep)),
    }


def _select_lag_sic_gls(yd: np.ndarray, max_lag: int) -> int:
    """Auto-select the DF-GLS augmenting-lag order by minimum SIC on the
    detrended series (no deterministic terms in the regression), among the lags
    that leave at least ``_MIN_RESIDUAL_DF`` residual degrees of freedom."""
    T = len(yd)
    dyd = np.diff(yd)
    best_lag, best_sic = 0, np.inf
    for k in range(0, max_lag + 1):
        if T - k - 2 < 5:
            break
        n = T - k - 1
        rhs = [yd[k:T - 1]]
        for j in range(1, k + 1):
            rhs.append(dyd[k - j:T - 1 - j])
        X = np.column_stack(rhs)
        ydep = dyd[k:]
        m = min(X.shape[0], ydep.shape[0])
        X = X[:m]; ydep = ydep[:m]
        if k > 0 and len(ydep) - X.shape[1] < _MIN_RESIDUAL_DF:
            break
        try:
            beta, *_ = np.linalg.lstsq(X, ydep, rcond=None)
            resid = ydep - X @ beta
            rss = float(np.sum(resid ** 2))
            sic = np.log(rss / len(ydep)) + np.log(len(ydep)) * X.shape[1] / len(ydep)
            if sic < best_sic:
                best_sic = sic; best_lag = k
        except np.linalg.LinAlgError:
            continue
    return best_lag


def pp_test(y, regression: str = "c", lags: int | None = None) -> dict:
    """Phillips-Perron (1988) non-parametric unit-root test.

    Same null as ADF but corrects the t-statistic non-parametrically
    rather than including augmenting lags (Hamilton 1994, eq. 17.6.12)::

        Z_t = (g0 / lam2)^(1/2) t_rho - (lam2 - g0) / (2 lam) * n * se(rho) / s

    with ``g0`` the residual variance, ``lam2`` the Bartlett long-run variance
    with ``lags`` lags, ``s`` the regression standard error and ``n`` the number
    of observations in the regression. The statistic does not depend on the units
    of ``y``. ``p_value`` is the MacKinnon (1994) asymptotic p-value. A series that the
    regression fits exactly, such as a constant, gives a NaN statistic and
    ``decision="undefined"``.
    """
    if regression not in ("n", "c", "ct"):
        raise ValueError(f"regression must be 'n', 'c', or 'ct'; got {regression!r}")
    y = np.asarray(y, dtype=float).ravel()
    _require_finite_series(y, "pp_test")
    y = _unit_scale(y)
    T = len(y)
    dy = np.diff(y)
    n = T - 1
    rhs = [y[:-1]]
    if regression in ("c", "ct"):
        rhs = [np.ones(n)] + rhs
    if regression == "ct":
        rhs.append(np.arange(n).astype(float))
    X = np.column_stack(rhs)
    beta, *_ = np.linalg.lstsq(X, dy, rcond=None)
    resid = dy - X @ beta
    if lags is None:
        lags = int(np.ceil(4 * (T / 100) ** (1 / 4)))
    # PP correction: estimate long-run variance s²_L of residuals
    g0 = np.sum(resid ** 2) / n
    s2_L = g0
    for ell in range(1, lags + 1):
        if ell >= n: break
        cov = np.sum(resid[ell:] * resid[:-ell]) / n
        s2_L += 2.0 * (1.0 - ell / (lags + 1.0)) * cov
    cv = _mackinnon_cv(T, regression=regression)
    if g0 <= _rounding_variance(y) or s2_L <= 0.0:
        t_pp = float("nan")  # exact fit: the statistic is not defined
    else:
        sigma2 = float(np.sum(resid ** 2)) / max(1, n - X.shape[1])
        XtX_inv = inv_xtx(X, name="phillips_perron")
        rho_idx = 1 if regression in ("c", "ct") else 0
        t_dickey = beta[rho_idx] / np.sqrt(sigma2 * XtX_inv[rho_idx, rho_idx])
        # n * se(rho) / s equals n * sqrt((X'X)^{-1}_{rho,rho}).
        t_pp = np.sqrt(g0 / s2_L) * t_dickey - 0.5 * (s2_L - g0) / np.sqrt(s2_L) * (
            n * np.sqrt(XtX_inv[rho_idx, rho_idx])
        )
    p_value = mackinnon_pvalue(float(t_pp), regression)
    return {
        "stat": float(t_pp),
        "p_value": float(p_value),
        "lag_used": int(lags),
        "crit_values": {"1%": cv[0], "5%": cv[1], "10%": cv[2]},
        "decision": _decision(t_pp, cv[1], reject_low=True),
        "regression": regression,
    }


def zivot_andrews_test(y, regression: str = "c", trim: float = 0.15,
                        max_lag: int = 4) -> dict:
    """Zivot-Andrews (1992) unit-root test with one endogenous break.

    Searches for the break date that minimises the t-statistic on the
    lagged level coefficient ρ in
        Δy_t = α + δ DU_t(τ) + ρ y_{t-1} + Σ γ_j Δy_{t-j} + ε
    where DU_t(τ) = 1{t > τ T} (level shift). The test statistic is the
    minimum t. ``regression="ct"`` adds a linear trend and is Model A of
    Zivot and Andrews (1992), to which the reported critical values (their
    Table 2A, T=∞) apply. The default ``regression="c"`` omits the trend; the
    same critical values are then conservative.

    ``p_value`` is interpolated in that table and censored at 0.01 and 0.10;
    ``p_value_note`` states the bound. In short samples the test rejects too often: with
    a trend and four lags, 15% of random walks with 20 observations and 9% with 30, at
    the 5% level.
    """
    y = np.asarray(y, dtype=float).ravel()
    _require_finite_series(y, "zivot_andrews_test")
    y = _unit_scale(y)
    T = len(y)
    _check_lag("zivot_andrews_test", T, max_lag, 3 if regression == "ct" else 2)
    start = int(np.floor(trim * T)); end = int(np.floor((1 - trim) * T))
    best_t = np.inf; best_break = start
    dy = np.diff(y)
    exact = _rounding_variance(y)
    for tau in range(start, end + 1):
        DU = (np.arange(T) > tau).astype(float)
        n = T - max_lag - 1
        rhs = [np.ones(n), DU[max_lag + 1:], y[max_lag:T-1]]
        if regression == "ct":
            rhs.append(np.arange(n).astype(float))
        for j in range(1, max_lag + 1):
            rhs.append(dy[max_lag - j: T - 1 - j])
        X = np.column_stack(rhs)
        ydep = dy[max_lag:]
        m = min(X.shape[0], ydep.shape[0])
        X = X[:m]; ydep = ydep[:m]
        try:
            beta, *_ = np.linalg.lstsq(X, ydep, rcond=None)
            resid = ydep - X @ beta
            sigma2 = float(np.sum(resid ** 2)) / max(1, len(ydep) - X.shape[1])
            if sigma2 <= exact:
                continue
            XtX_inv = inv_xtx(X, name="zivot_andrews")
            se = np.sqrt(sigma2 * np.diag(XtX_inv))
            # Index 2 for lagged y (after const, DU)
            t_rho = beta[2] / se[2]
            if t_rho < best_t:
                best_t = t_rho; best_break = tau
        except np.linalg.LinAlgError:
            continue
    if not np.isfinite(best_t):
        best_t = float("nan")  # no candidate break gives a defined statistic
    crit_5pct = -4.80  # ZA 1992 Table 2 Model A constant case
    p_value, note = _censored_table_pvalue(best_t, _ZA_TABLE, reject_low=True)
    return {
        "stat": float(best_t),
        "p_value": float(p_value),
        "p_value_note": note,
        "break_date": int(best_break),
        "lag_used": int(max_lag),
        "crit_values": {"1%": -5.34, "5%": crit_5pct, "10%": -4.58},
        "decision": _decision(best_t, crit_5pct, reject_low=True),
        "regression": regression,
    }


def dfgls_test(y, lags: str | int = "auto", regression: str = "c",
               max_lag: int = 8) -> dict:
    """DF-GLS test (Elliott, Rothenberg & Stock 1996, Econometrica).

    H_0: y has a unit root. Same DF regression as ADF, but run on the
    GLS-locally-detrended series (with NO intercept/trend), which lifts power
    near the unit root relative to OLS-detrended ADF. The statistic is the
    t-statistic on ρ in Δỹ_t = ρ ỹ_{t-1} + Σ γ_j Δỹ_{t-j} + e_t, where ỹ is the
    ERS GLS-detrended series (c̄ = -7 for "c", -13.5 for "ct").

    ``p_value`` is asymptotic: the MacKinnon (1994) surface without deterministic
    terms for "c", and a surface of the same form for the detrended law for "ct".
    ``decision`` uses the finite-sample 5% critical value. The two differ clearly in
    small samples: for random walks without lags, ``p_value < 0.05`` rejects 12% of the
    time with 40 observations and a constant, and 10% with 50 and a trend, while
    ``decision`` rejects about 5%. Below about 200 observations use ``decision`` or
    ``crit_values``. A series without variation around the deterministic terms gives
    a NaN statistic and ``decision="undefined"``.
    """
    y = np.asarray(y, dtype=float).ravel()
    _require_finite_series(y, "dfgls_test")
    T = len(y)
    if regression not in ("c", "ct"):
        raise ValueError(f"regression must be 'c' or 'ct'; got {regression!r}")
    yd, beta_gls = _gls_detrend(y, regression)
    if float(np.mean(yd ** 2)) <= _rounding_variance(y):
        k, t_stat = 0 if isinstance(lags, str) else int(lags), float("nan")
    else:
        if isinstance(lags, str) and lags == "auto":
            k = _select_lag_sic_gls(yd, max_lag=max_lag)
        else:
            k = int(lags)
            _check_lag("dfgls_test", T, k, 0)
        t_stat = _adf_gls_regression(yd, k)["t_stat"]
    cv = _dfgls_cv(T, regression)
    p_value = _dfgls_pvalue(t_stat, regression)
    return {
        "stat": float(t_stat),
        "p_value": float(p_value),
        "lag_used": int(k),
        "crit_values": {"1%": cv[0], "5%": cv[1], "10%": cv[2]},
        "decision": _decision(t_stat, cv[1], reject_low=True),
        "regression": regression,
        "gls_coef": [float(b) for b in np.atleast_1d(beta_gls)],
    }


def ng_perron_test(y, lags: str | int = "auto", regression: str = "c",
                   max_lag: int = 8) -> dict:
    """Ng-Perron (2001, Econometrica) GLS-detrended M-tests.

    H_0: y has a unit root. Computes the four M-statistics on the ERS
    GLS-detrended series ỹ (T total, ỹ_{t-1} the lagged level):

        κ    = T^{-2} Σ ỹ_{t-1}²                     (normalised level energy)
        MZa  = (T^{-1} ỹ_T² − s²_AR) / (2 κ)
        MSB  = (κ / s²_AR)^{1/2}
        MZt  = MZa · MSB
        MPT  = (c̄² κ − c̄ T^{-1} ỹ_T²) / s²_AR       ("c")
             = (c̄² κ + (1−c̄) T^{-1} ỹ_T²) / s²_AR   ("ct")

    where s²_AR = σ̂²_e / (1 − Σγ)² is the autoregressive long-run variance from
    the DF-GLS regression. All four reject for SMALL values. MZt (asymptotically
    equal to the DF-GLS t) is the headline; fixed 1/5/10% critical values from
    Ng-Perron (2001) Table 1 are reported for each statistic. ``p_value`` refers
    to MZt and uses the DF-GLS limiting law, which MZt shares; like the critical
    values it is asymptotic. A series without variation around the deterministic terms
    gives NaN statistics and ``decision="undefined"``.
    """
    y = np.asarray(y, dtype=float).ravel()
    _require_finite_series(y, "ng_perron_test")
    T = len(y)
    if regression not in ("c", "ct"):
        raise ValueError(f"regression must be 'c' or 'ct'; got {regression!r}")
    cbar = _ERS_CBAR[regression]
    yd, _ = _gls_detrend(y, regression)
    MZa = MSB = MZt = MPT = float("nan")  # no residual variation
    k = 0 if isinstance(lags, str) else int(lags)
    if float(np.mean(yd ** 2)) > _rounding_variance(y):
        if isinstance(lags, str) and lags == "auto":
            k = _select_lag_sic_gls(yd, max_lag=max_lag)
        else:
            _check_lag("ng_perron_test", T, k, 0)
        reg = _adf_gls_regression(yd, k)
        # Autoregressive long-run variance (Ng-Perron 2001, eq. for s²_AR).
        denom = (1.0 - reg["sum_gamma"]) ** 2
        s2_ar = reg["sigma2"] / max(denom, 1e-12)
        kappa = float(np.sum(yd[:-1] ** 2)) / (T ** 2)       # T^{-2} Σ ỹ_{t-1}²
        last = (yd[-1] ** 2) / T                              # T^{-1} ỹ_T²
        if kappa > 0.0 and s2_ar > 1e-24 * kappa:
            MZa = (last - s2_ar) / (2.0 * kappa)
            MSB = np.sqrt(kappa / s2_ar)
            MZt = MZa * MSB
            if regression == "c":
                MPT = (cbar ** 2 * kappa - cbar * last) / s2_ar
            else:
                MPT = (cbar ** 2 * kappa + (1.0 - cbar) * last) / s2_ar
    stats = {"MZa": float(MZa), "MZt": float(MZt), "MSB": float(MSB), "MPT": float(MPT)}
    cvtab = _NGPERRON_CV[regression]
    cvs = {name: {"1%": c[0], "5%": c[1], "10%": c[2]} for name, c in cvtab.items()}
    # Every M-test rejects for a small statistic → compare against the 5% CV.
    decisions = {name: _decision(stats[name], cvtab[name][1], reject_low=True)
                 for name in stats}
    return {
        "stat": stats["MZt"],                      # headline = MZt
        "p_value": float(_dfgls_pvalue(stats["MZt"], regression)),
        "statistics": stats,
        "lag_used": int(k),
        "crit_values": cvs["MZt"],
        "crit_values_all": cvs,
        "decision": decisions["MZt"],
        "decisions": decisions,
        "regression": regression,
    }


__all__ = ["adf_test", "kpss_test", "pp_test", "zivot_andrews_test",
           "dfgls_test", "ng_perron_test"]

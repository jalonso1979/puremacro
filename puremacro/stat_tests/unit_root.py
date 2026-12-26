"""Unit-root and stationarity tests (promoted to :mod:`puremacro.stat_tests.unit_root` in v7.3.0).

Includes:
- ADF (Said-Dickey 1984): augmented Dickey-Fuller; auto-lag via SIC.
- KPSS (1992): tests stationarity null.
- PP (Phillips-Perron 1988): non-parametric correction to DF.
- Zivot-Andrews (1992): ADF with single endogenous structural break.
- DF-GLS (Elliott, Rothenberg & Stock 1996): ADF on GLS-detrended data.
- Ng-Perron (2001): M-tests (MZa, MZt, MSB, MPT) on GLS-detrended data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping

import numpy as np
import pandas as pd

from puremacro._linalg import inv_xtx
from puremacro._unit_root_core import (
    _DF_CV,
    _DF_CV_RS,
    _KPSS_CV,
    _interpolate_pvalue,
    _mackinnon_cv,
    _select_lag_sic,
    adf_test as _core_adf_test,
    kpss_test as _core_kpss_test,
)
from puremacro.core.results import _TabularResultMixin


@dataclass(frozen=True)
class UnitRootTestResult(_TabularResultMixin, Mapping[str, Any]):
    """Immutable result container for unit-root and stationarity tests."""

    test_name: str
    stat: float
    p_value: float
    lag_used: int
    crit_values: dict[str, float]
    decision: str
    regression: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "stat": float(self.stat),
            "p_value": float(self.p_value),
            "lag_used": int(self.lag_used),
            "crit_values": dict(self.crit_values),
            "decision": str(self.decision),
            "regression": str(self.regression),
        }
        base.update(self.extra)
        return base

    @classmethod
    def from_dict(cls, test_name: str, payload: Mapping[str, Any]) -> UnitRootTestResult:
        core_keys = {"stat", "p_value", "lag_used", "crit_values", "decision", "regression"}
        extra = {k: v for k, v in payload.items() if k not in core_keys}
        return cls(
            test_name=test_name,
            stat=float(payload["stat"]),
            p_value=float(payload["p_value"]),
            lag_used=int(payload["lag_used"]),
            crit_values=dict(payload["crit_values"]),
            decision=str(payload["decision"]),
            regression=str(payload["regression"]),
            extra=extra,
        )

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())

    def _as_summary_frame(self) -> pd.DataFrame:
        rows = [
            {"metric": "test", "value": self.test_name},
            {"metric": "stat", "value": self.stat},
            {"metric": "p_value", "value": self.p_value},
            {"metric": "decision", "value": self.decision},
            {"metric": "lag_used", "value": self.lag_used},
            {"metric": "regression", "value": self.regression},
        ]
        for lvl in ("1%", "5%", "10%"):
            if lvl in self.crit_values:
                rows.append({"metric": f"cv_{lvl}", "value": self.crit_values[lvl]})
        return pd.DataFrame(rows, columns=["metric", "value"])

    def summary(self) -> str:
        return (
            f"{self.test_name} (regression={self.regression!r}, stat={self.stat:.4f}, "
            f"p={self.p_value:.4f}, decision={self.decision})\n"
            + self.to_markdown()
        )


_ERS_CBAR = {"c": -7.0, "ct": -13.5}

_DFGLS_CT_CV: dict[int | None, tuple[float, float, float]] = {
    50: (-3.77, -3.19, -2.89),
    100: (-3.58, -3.03, -2.74),
    200: (-3.46, -2.93, -2.64),
    None: (-3.48, -2.89, -2.57),
}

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


def _dfgls_ct_cv(T: int) -> tuple[float, float, float]:
    """DF-GLS trend-case CVs at sample size T, interpolated in 1/T."""
    nodes = sorted((1.0 / t, cv) for t, cv in _DFGLS_CT_CV.items() if t is not None)
    nodes.append((0.0, _DFGLS_CT_CV[None]))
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


def _gls_detrend(y: np.ndarray, regression: str) -> tuple[np.ndarray, np.ndarray]:
    """ERS (1996) GLS local-to-unity detrending of ``y``."""
    y_arr = np.asarray(y, dtype=float).ravel()
    T = len(y_arr)
    cbar = _ERS_CBAR.get(regression)
    if cbar is None:
        raise ValueError(f"regression must be 'c' or 'ct'; got {regression!r}")
    abar = 1.0 + cbar / T
    if regression == "c":
        Z = np.ones((T, 1))
    else:
        Z = np.column_stack([np.ones(T), np.arange(1, T + 1, dtype=float)])
    yq = np.empty(T)
    yq[0] = y_arr[0]
    yq[1:] = y_arr[1:] - abar * y_arr[:-1]
    Zq = np.empty_like(Z)
    Zq[0] = Z[0]
    Zq[1:] = Z[1:] - abar * Z[:-1]
    beta, *_ = np.linalg.lstsq(Zq, yq, rcond=None)
    return y_arr - Z @ beta, beta


def _adf_gls_regression(yd: np.ndarray, k: int) -> dict[str, Any]:
    """DF regression (NO deterministic terms) on GLS-detrended ``yd``."""
    T = len(yd)
    dyd = np.diff(yd)
    rhs = [yd[k : T - 1]]
    for j in range(1, k + 1):
        rhs.append(dyd[k - j : T - 1 - j])
    X = np.column_stack(rhs)
    ydep = dyd[k:]
    m = min(X.shape[0], ydep.shape[0])
    X = X[:m]
    ydep = ydep[:m]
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
    """Auto-select the DF-GLS augmenting-lag order by minimum SIC on the detrended series."""
    T = len(yd)
    dyd = np.diff(yd)
    best_lag, best_sic = 0, np.inf
    for k in range(0, max_lag + 1):
        if T - k - 2 < 5:
            break
        rhs = [yd[k : T - 1]]
        for j in range(1, k + 1):
            rhs.append(dyd[k - j : T - 1 - j])
        X = np.column_stack(rhs)
        ydep = dyd[k:]
        m = min(X.shape[0], ydep.shape[0])
        X = X[:m]
        ydep = ydep[:m]
        try:
            beta, *_ = np.linalg.lstsq(X, ydep, rcond=None)
            resid = ydep - X @ beta
            rss = float(np.sum(resid ** 2))
            sic = np.log(rss / len(ydep)) + np.log(len(ydep)) * X.shape[1] / len(ydep)
            if sic < best_sic:
                best_sic = sic
                best_lag = k
        except np.linalg.LinAlgError:
            continue
    return best_lag


def adf_test(
    y: Any,
    lags: str | int = "auto",
    regression: str = "c",
    max_lag: int = 8,
    *,
    return_result: bool = False,
) -> dict[str, Any] | UnitRootTestResult:
    """Augmented Dickey-Fuller unit-root test."""
    out = _core_adf_test(np.asarray(y, dtype=float), lags=lags, regression=regression, max_lag=max_lag)
    return UnitRootTestResult.from_dict("ADF", out) if return_result else out


def kpss_test(
    y: Any,
    regression: str = "c",
    lags: int | None = None,
    *,
    return_result: bool = False,
) -> dict[str, Any] | UnitRootTestResult:
    """KPSS (1992) stationarity test."""
    out = _core_kpss_test(np.asarray(y, dtype=float), regression=regression, lags=lags)
    return UnitRootTestResult.from_dict("KPSS", out) if return_result else out


def pp_test(
    y: Any,
    regression: str = "c",
    lags: int | None = None,
    *,
    return_result: bool = False,
) -> dict[str, Any] | UnitRootTestResult:
    """Phillips-Perron (1988) non-parametric unit-root test."""
    y_arr = np.asarray(y, dtype=float).ravel()
    T = len(y_arr)
    dy = np.diff(y_arr)
    n = T - 1
    rhs = [y_arr[:-1]]
    if regression in ("c", "ct"):
        rhs = [np.ones(n)] + rhs
    if regression == "ct":
        rhs.append(np.arange(n).astype(float))
    X = np.column_stack(rhs)
    beta, *_ = np.linalg.lstsq(X, dy, rcond=None)
    resid = dy - X @ beta
    sigma2 = float(np.sum(resid ** 2)) / max(1, n - X.shape[1])
    XtX_inv = inv_xtx(X, name="phillips_perron")
    se = np.sqrt(sigma2 * np.diag(XtX_inv))
    rho_idx = 1 if regression in ("c", "ct") else 0
    t_dickey = beta[rho_idx] / se[rho_idx]
    if lags is None:
        lags = int(np.ceil(4 * (T / 100) ** (1 / 4)))
    g0 = np.sum(resid ** 2) / n
    s2_L = g0
    for ell in range(1, lags + 1):
        if ell >= n:
            break
        cov = np.sum(resid[ell:] * resid[:-ell]) / n
        s2_L += 2.0 * (1.0 - ell / (lags + 1.0)) * cov
    s2_L = max(s2_L, 1e-12)
    t_pp = (
        np.sqrt(g0 / s2_L) * t_dickey
        - 0.5 * (s2_L - g0) * np.sqrt(n) * np.sqrt(np.diag(XtX_inv)[rho_idx]) / s2_L
    )
    cv = _mackinnon_cv(T, regression=regression)
    p_value = _interpolate_pvalue(float(t_pp), cv, reject_low=True)
    out = {
        "stat": float(t_pp),
        "p_value": float(p_value),
        "lag_used": int(lags),
        "crit_values": {"1%": cv[0], "5%": cv[1], "10%": cv[2]},
        "decision": "reject" if t_pp < cv[1] else "accept",
        "regression": regression,
    }
    return UnitRootTestResult.from_dict("Phillips-Perron", out) if return_result else out


def zivot_andrews_test(
    y: Any,
    regression: str = "c",
    trim: float = 0.15,
    max_lag: int = 4,
    *,
    return_result: bool = False,
) -> dict[str, Any] | UnitRootTestResult:
    """Zivot-Andrews (1992) unit-root test with one endogenous break."""
    y_arr = np.asarray(y, dtype=float).ravel()
    T = len(y_arr)
    start = int(np.floor(trim * T))
    end = int(np.floor((1 - trim) * T))
    best_t = np.inf
    best_break = start
    dy = np.diff(y_arr)
    for tau in range(start, end + 1):
        DU = (np.arange(T) > tau).astype(float)
        n = T - max_lag - 1
        rhs = [np.ones(n), DU[max_lag + 1 :], y_arr[max_lag : T - 1]]
        if regression == "ct":
            rhs.append(np.arange(n).astype(float))
        for j in range(1, max_lag + 1):
            rhs.append(dy[max_lag - j : T - 1 - j])
        X = np.column_stack(rhs)
        ydep = dy[max_lag:]
        m = min(X.shape[0], ydep.shape[0])
        X = X[:m]
        ydep = ydep[:m]
        try:
            beta, *_ = np.linalg.lstsq(X, ydep, rcond=None)
            resid = ydep - X @ beta
            sigma2 = float(np.sum(resid ** 2)) / max(1, len(ydep) - X.shape[1])
            XtX_inv = inv_xtx(X, name="zivot_andrews")
            se = np.sqrt(sigma2 * np.diag(XtX_inv))
            t_rho = beta[2] / se[2]
            if t_rho < best_t:
                best_t = t_rho
                best_break = tau
        except np.linalg.LinAlgError:
            continue
    crit_5pct = -4.80
    p_value = _interpolate_pvalue(float(best_t), (-5.34, crit_5pct, -4.58), reject_low=True)
    out = {
        "stat": float(best_t),
        "p_value": float(p_value),
        "break_date": int(best_break),
        "lag_used": int(max_lag),
        "crit_values": {"1%": -5.34, "5%": crit_5pct, "10%": -4.58},
        "decision": "reject" if best_t < crit_5pct else "accept",
        "regression": regression,
    }
    return UnitRootTestResult.from_dict("Zivot-Andrews", out) if return_result else out


def dfgls_test(
    y: Any,
    lags: str | int = "auto",
    regression: str = "c",
    max_lag: int = 8,
    *,
    return_result: bool = False,
) -> dict[str, Any] | UnitRootTestResult:
    """DF-GLS test (Elliott, Rothenberg & Stock 1996, Econometrica)."""
    y_arr = np.asarray(y, dtype=float).ravel()
    T = len(y_arr)
    if regression not in ("c", "ct"):
        raise ValueError(f"regression must be 'c' or 'ct'; got {regression!r}")
    yd, beta_gls = _gls_detrend(y_arr, regression)
    if isinstance(lags, str) and lags == "auto":
        k = _select_lag_sic_gls(yd, max_lag=max_lag)
    else:
        k = int(lags)
    reg = _adf_gls_regression(yd, k)
    t_stat = reg["t_stat"]
    cv = _mackinnon_cv(T, "n") if regression == "c" else _dfgls_ct_cv(T)
    p_value = _interpolate_pvalue(t_stat, cv, reject_low=True)
    out = {
        "stat": float(t_stat),
        "p_value": float(p_value),
        "lag_used": int(k),
        "crit_values": {"1%": cv[0], "5%": cv[1], "10%": cv[2]},
        "decision": "reject" if t_stat < cv[1] else "accept",
        "regression": regression,
        "gls_coef": [float(b) for b in np.atleast_1d(beta_gls)],
    }
    return UnitRootTestResult.from_dict("DF-GLS", out) if return_result else out


def ng_perron_test(
    y: Any,
    lags: str | int = "auto",
    regression: str = "c",
    max_lag: int = 8,
    *,
    return_result: bool = False,
) -> dict[str, Any] | UnitRootTestResult:
    """Ng-Perron (2001, Econometrica) GLS-detrended M-tests."""
    y_arr = np.asarray(y, dtype=float).ravel()
    T = len(y_arr)
    if regression not in ("c", "ct"):
        raise ValueError(f"regression must be 'c' or 'ct'; got {regression!r}")
    cbar = _ERS_CBAR[regression]
    yd, _ = _gls_detrend(y_arr, regression)
    if isinstance(lags, str) and lags == "auto":
        k = _select_lag_sic_gls(yd, max_lag=max_lag)
    else:
        k = int(lags)
    reg = _adf_gls_regression(yd, k)
    denom = (1.0 - reg["sum_gamma"]) ** 2
    s2_ar = reg["sigma2"] / max(denom, 1e-12)
    kappa = float(np.sum(yd[:-1] ** 2)) / (T ** 2)
    last = (yd[-1] ** 2) / T
    kappa = max(kappa, 1e-12)
    MZa = (last - s2_ar) / (2.0 * kappa)
    MSB = np.sqrt(kappa / max(s2_ar, 1e-12))
    MZt = MZa * MSB
    if regression == "c":
        MPT = (cbar ** 2 * kappa - cbar * last) / max(s2_ar, 1e-12)
    else:
        MPT = (cbar ** 2 * kappa + (1.0 - cbar) * last) / max(s2_ar, 1e-12)
    stats = {"MZa": float(MZa), "MZt": float(MZt), "MSB": float(MSB), "MPT": float(MPT)}
    cvtab = _NGPERRON_CV[regression]
    cvs = {name: {"1%": c[0], "5%": c[1], "10%": c[2]} for name, c in cvtab.items()}
    decisions = {name: ("reject" if stats[name] < cvtab[name][1] else "accept") for name in stats}
    mzt_cv = cvtab["MZt"]
    out = {
        "stat": stats["MZt"],
        "p_value": float(_interpolate_pvalue(stats["MZt"], mzt_cv, reject_low=True)),
        "statistics": stats,
        "lag_used": int(k),
        "crit_values": cvs["MZt"],
        "crit_values_all": cvs,
        "decision": decisions["MZt"],
        "decisions": decisions,
        "regression": regression,
    }
    return UnitRootTestResult.from_dict("Ng-Perron", out) if return_result else out


__all__ = [
    "UnitRootTestResult",
    "adf_test",
    "kpss_test",
    "pp_test",
    "zivot_andrews_test",
    "dfgls_test",
    "ng_perron_test",
]

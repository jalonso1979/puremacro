"""Smooth-transition logistic & threshold state-dependent Panel LP and Panel LP-IV.

Extends Auerbach & Gorodnichenko (2012, 2013) cross-country smooth-transition
local projections and Ramey & Zubairy (2018) state-dependent LP-IV to two-way
fixed-effects ``(entity, time)`` panel specifications with entity-clustered,
two-way ``(entity, time)`` clustered, and Driscoll-Kraay (1998) standard errors,
plus panel Sanderson-Windmeijer (2016) conditional first-stage F-statistics.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from .._linalg import inv_xtx
from ..core.results import _TabularResultMixin
from ._common import (
    _DEFAULT_ALPHA_10,
    _DEFAULT_HORIZONS_21,
    _DEFAULT_N_LAGS_2,
    cumulative_windows,
    resolve_lp_kwargs,
    validate_lp_columns_finite,
)
from ._panel_helpers import as_panel_index
from ._results import LPResult
from .panel_iv import _VALID_PANEL_COV, _demean_two_way, _panel_cross_meat

__all__ = [
    "StateDepPanelLPResult",
    "panel_lp_state_dep",
    "panel_lp_state_dep_iv",
]

_VALID_TRANSITIONS = ("logistic", "threshold")
_VALID_STANDARDIZE = ("entity", "pooled")
_VALID_INTERACT = ("all", "intercept", "none")


def _freeze_vec(arr: Any) -> np.ndarray:
    out = np.array(arr, dtype=float, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True)
class StateDepPanelLPResult(_TabularResultMixin):
    """Frozen result container for :func:`panel_lp_state_dep` and :func:`panel_lp_state_dep_iv`.

    Conforms to :class:`~puremacro.core.results._TabularResultMixin` (providing
    ``.summary()``, ``.to_frame()``, ``.to_dataframe()``, ``.to_markdown()``,
    ``.to_latex()``, ``.to_typst()``, ``.to_json_dict()``, and ``.plot()``)
    while also supporting column access ``result['beta_H']`` and conversion to
    :class:`~puremacro.lp._results.LPResult` via :meth:`to_lp_result`.
    """

    table: pd.DataFrame
    horizons: np.ndarray
    beta_H: np.ndarray
    se_H: np.ndarray
    lo_H: np.ndarray
    hi_H: np.ndarray
    beta_L: np.ndarray
    se_L: np.ndarray
    lo_L: np.ndarray
    hi_L: np.ndarray
    diff_HL: np.ndarray
    se_diff_HL: np.ndarray
    p_diff_HL: np.ndarray
    n_eff_H: np.ndarray
    n_eff_L: np.ndarray
    y_name: str
    x_name: str
    state_name: str
    z_names: tuple[str, ...] = ()
    transition: str = "logistic"
    gamma: float = 3.0
    threshold: float | None = None
    standardize_by: str = "entity"
    interact: str = "all"
    cov_type: str = "driscoll_kraay"
    ci_level: float = 0.90
    is_iv: bool = False
    is_cumulative: bool = False
    first_stage_f_H: np.ndarray | None = None
    first_stage_f_L: np.ndarray | None = None
    cond_f_H: np.ndarray | None = None
    cond_f_L: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        h_arr = np.array(self.horizons, dtype=int, copy=True)
        h_arr.setflags(write=False)
        object.__setattr__(self, "horizons", h_arr)
        for attr in (
            "beta_H", "se_H", "lo_H", "hi_H",
            "beta_L", "se_L", "lo_L", "hi_L",
            "diff_HL", "se_diff_HL", "p_diff_HL",
            "n_eff_H", "n_eff_L",
        ):
            object.__setattr__(self, attr, _freeze_vec(getattr(self, attr)))
        for opt_attr in ("first_stage_f_H", "first_stage_f_L", "cond_f_H", "cond_f_L"):
            val = getattr(self, opt_attr)
            if val is not None:
                object.__setattr__(self, opt_attr, _freeze_vec(val))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def __getitem__(self, key: Any) -> Any:
        return self.table[key]

    def __len__(self) -> int:
        return int(len(self.table))

    def to_lp_result(self) -> LPResult:
        """Convert to a :class:`~puremacro.lp._results.LPResult` DataFrame."""
        res = LPResult(self.table.copy())
        if "h" in res.columns:
            res.index = res["h"]
        res.y_name = self.y_name
        res.x_name = self.x_name
        res.method = "panel_lp_state_dep_iv" if self.is_iv else "panel_lp_state_dep"
        res.is_cumulative = self.is_cumulative
        res.ci_level = self.ci_level
        res._set_specification(dict(self.metadata))
        return res

    def to_dataframe(self) -> pd.DataFrame:
        """Return a detached pandas DataFrame of per-horizon regime estimates."""
        if "h" in self.table.columns:
            return self.table.set_index("h", drop=True).copy()
        return self.table.copy()

    def to_frame(self) -> pd.DataFrame:
        """Return a detached pandas DataFrame indexed by horizon ``h`` for tabular export."""
        return self.to_dataframe()

    def summary(self) -> str:
        """Human-readable summary of high- and low-regime panel impulse responses."""
        kind = "Panel State-Dependent LP-IV" if self.is_iv else "Panel State-Dependent LP"
        lines = [
            f"{kind} ({self.transition}, gamma={self.gamma:g}, standardize_by={self.standardize_by!r})",
            f"  y={self.y_name}, x={self.x_name}, state={self.state_name}, cov_type={self.cov_type}, CI={self.ci_level:.0%}",
        ]
        if self.is_iv:
            lines.append(f"  instruments={list(self.z_names)}")
        lines.append("")
        header = "   h     beta_H     se_H     beta_L     se_L    diff_HL   p_diff"
        if self.is_iv:
            header += "   condF_H   condF_L"
        lines.append(header)
        lines.append("-" * len(header))
        for idx, h in enumerate(self.horizons):
            row_txt = (
                f"{int(h):4d}  {self.beta_H[idx]:+9.4f} {self.se_H[idx]:8.4f}  "
                f"{self.beta_L[idx]:+9.4f} {self.se_L[idx]:8.4f}  "
                f"{self.diff_HL[idx]:+9.4f} {self.p_diff_HL[idx]:8.4f}"
            )
            if self.is_iv and self.cond_f_H is not None and self.cond_f_L is not None:
                row_txt += f"  {self.cond_f_H[idx]:8.2f}  {self.cond_f_L[idx]:8.2f}"
            lines.append(row_txt)
        return "\n".join(lines)

    def plot(
        self,
        *,
        title: str = "",
        ylabel: str = "Response",
        ax: Any = None,
    ) -> Any:
        """Plot High- and Low-regime impulse responses with confidence bands."""
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(6.8, 3.8))
        else:
            fig = ax.figure

        h_arr = np.asarray(self.horizons, dtype=int)
        ax.axhline(0.0, color="0.4", lw=0.8, ls=":")
        ax.plot(h_arr, self.beta_H, color="#b22222", lw=1.8, label="High regime (F)")
        ax.fill_between(h_arr, self.lo_H, self.hi_H, color="#b22222", alpha=0.18)
        ax.plot(h_arr, self.beta_L, color="#1f4e79", lw=1.8, ls="--", label="Low regime (1 - F)")
        ax.fill_between(h_arr, self.lo_L, self.hi_L, color="#1f4e79", alpha=0.18)
        ax.set_xlabel("Horizon (h)")
        ax.set_ylabel(ylabel)
        ax.set_title(title or f"State-Dependent Panel LP: {self.y_name} <- {self.x_name} | {self.state_name}")
        ax.legend(loc="best", frameon=False, fontsize=8.5)
        fig.tight_layout()
        return fig


def _compute_panel_transition_weights(
    df: pd.DataFrame,
    state_col: str,
    entity_level: str,
    *,
    transition: str,
    gamma: float,
    threshold: float | None,
    standardize_by: str,
    func: str,
) -> pd.Series:
    """Compute smooth-transition logistic or threshold regime weights ``F_{i,t} in [0, 1]``."""
    s_raw = df[state_col].astype(float)
    valid = s_raw.dropna()
    if valid.empty:
        raise ValueError(f"{func}: state column {state_col!r} has no finite observations.")

    if standardize_by == "entity":
        ent_groups = s_raw.groupby(level=entity_level)
        means = ent_groups.transform("mean") if threshold is None else pd.Series(float(threshold), index=df.index)
        sds = ent_groups.transform(lambda v: float(np.nanstd(v.to_numpy(dtype=float), ddof=0)))
        sds = sds.where(sds > 1e-12, 1.0)
        z_scores = (s_raw - means) / sds
        raw_cut = means
    else:
        pooled_mean = float(valid.mean()) if threshold is None else float(threshold)
        pooled_sd = float(np.std(valid.to_numpy(dtype=float), ddof=0))
        if pooled_sd <= 1e-12:
            pooled_sd = 1.0
        z_scores = (s_raw - pooled_mean) / pooled_sd
        raw_cut = pd.Series(pooled_mean, index=df.index)

    if transition == "logistic":
        z_clipped = np.clip(gamma * z_scores.to_numpy(dtype=float), -500.0, 500.0)
        F_vals = 1.0 / (1.0 + np.exp(-z_clipped))
        F_vals = np.where(s_raw.notna().to_numpy(), F_vals, np.nan)
    else:
        F_vals = np.where(
            s_raw.notna().to_numpy(),
            (s_raw.to_numpy(dtype=float) > raw_cut.to_numpy(dtype=float)).astype(float),
            np.nan,
        )

    fin = F_vals[np.isfinite(F_vals)]
    eff_H = float(np.sum(fin))
    eff_L = float(np.sum(1.0 - fin))
    if fin.size == 0 or float(np.ptp(fin)) < 1e-6 or min(eff_H, eff_L) < 2.0:
        raise ValueError(
            f"{func}: transition parameters place virtually all panel observations in one regime "
            f"(eff_H={eff_H:.2f}, eff_L={eff_L:.2f}); adjust threshold or gamma."
        )
    return pd.Series(F_vals, index=df.index, name="__F_weight__")


def _build_panel_regime_exog(
    W_raw: np.ndarray,
    F: np.ndarray,
    interact: str,
) -> np.ndarray:
    """Build exogenous controls prior to two-way fixed-effects demeaning.

    Because two-way fixed effects absorb any pure constant ``1 = F + (1 - F)``,
    we include ``F`` (capturing the regime-specific intercept shift ``alpha_H - alpha_L``)
    without adding a redundant ``1 - F`` column that would be collinear after demeaning!
    """
    n = F.shape[0]
    if interact == "none":
        return W_raw
    if interact == "intercept":
        return np.column_stack([F, W_raw]) if W_raw.shape[1] > 0 else F[:, None]
    # interact == "all"
    if W_raw.shape[1] == 0:
        return F[:, None]
    Fc = F[:, None]
    return np.column_stack([F, Fc * W_raw, (1.0 - Fc) * W_raw])


def _panel_sanderson_windmeijer_f(
    xH_w: np.ndarray,
    xL_w: np.ndarray,
    ZH_w: np.ndarray,
    ZL_w: np.ndarray,
    E_w: np.ndarray,
    entity_idx: np.ndarray,
    time_idx: np.ndarray,
    cov_canon: str,
    dk_bw: int,
) -> tuple[float, float]:
    """Panel Sanderson-Windmeijer (2016) conditional first-stage F-statistics."""
    Z_all = np.column_stack([ZH_w, ZL_w])
    if E_w.shape[1] > 0:
        E_inv = np.linalg.pinv(E_w.T @ E_w)
        Z_t = Z_all - E_w @ (E_inv @ (E_w.T @ Z_all))
        xH_t = xH_w - E_w @ (E_inv @ (E_w.T @ xH_w))
        xL_t = xL_w - E_w @ (E_inv @ (E_w.T @ xL_w))
    else:
        Z_t, xH_t, xL_t = Z_all, xH_w, xL_w

    ZtZ_inv = np.linalg.pinv(Z_t.T @ Z_t)
    pi_H = ZtZ_inv @ (Z_t.T @ xH_t)
    pi_L = ZtZ_inv @ (Z_t.T @ xL_t)
    xH_hat = Z_t @ pi_H
    xL_hat = Z_t @ pi_L
    df_sw = max(1, Z_t.shape[1] - 1)

    def _cond_f_one(xj: np.ndarray, x_oth: np.ndarray, x_oth_hat: np.ndarray) -> float:
        den = float(x_oth_hat @ x_oth_hat)
        delta = float(x_oth_hat @ xj) / den if den > 1e-14 else 0.0
        u_j = xj - delta * x_oth
        kappa = ZtZ_inv @ (Z_t.T @ u_j)
        v_hat = u_j - Z_t @ kappa
        scores = Z_t * v_hat[:, None]
        Omega = _panel_cross_meat(scores, scores, entity_idx, time_idx, cov_canon, dk_bw)
        V_k = ZtZ_inv @ Omega @ ZtZ_inv
        active = np.diag(Omega) > 1e-20
        if not active.any():
            return float("nan")
        k_sub = kappa[active]
        V_sub = V_k[np.ix_(active, active)]
        try:
            wald = float(k_sub @ np.linalg.solve(V_sub, k_sub))
        except np.linalg.LinAlgError:
            wald = float(k_sub @ np.linalg.pinv(V_sub) @ k_sub)
        df_eff = max(1, int(np.sum(active)) - 1) if Z_t.shape[1] > 2 else 1
        return float(max(0.0, wald / max(df_eff, df_sw if Z_t.shape[1] > 2 else 1)))

    return _cond_f_one(xH_t, xL_t, xL_hat), _cond_f_one(xL_t, xH_t, xH_hat)


def panel_lp_state_dep(
    df_wide: pd.DataFrame,
    y: str,
    x: str,
    state: str,
    horizons: Iterable[int] = _DEFAULT_HORIZONS_21,
    n_lags: int = _DEFAULT_N_LAGS_2,
    *,
    transition: Literal["logistic", "threshold"] = "logistic",
    gamma: float = 3.0,
    threshold: float | None = None,
    standardize_by: Literal["entity", "pooled"] = "entity",
    interact: Literal["all", "intercept", "none"] = "all",
    state_lag: int = 0,
    controls: Sequence[str] = (),
    cov_type: str = "driscoll_kraay",
    dk_lags: int | None = None,
    cumulative: bool = False,
    alpha: float = _DEFAULT_ALPHA_10,
    entity_level: str = "code",
    time_level: str = "date",
    lags: int | None = None,
    horizon: int | None = None,
    ci: float | None = None,
    unit_col: str | None = None,
    time_col: str | None = None,
) -> StateDepPanelLPResult:
    """Smooth-transition logistic (or threshold) state-dependent two-way FE Panel LP."""
    horizons_list, n_lags_int, alpha_val = resolve_lp_kwargs(
        horizons, n_lags, alpha, lags=lags, horizon=horizon, ci=ci,
        name="panel_lp_state_dep", strict_aliases=True,
    )
    if transition not in _VALID_TRANSITIONS:
        raise ValueError(f"panel_lp_state_dep: transition must be in {_VALID_TRANSITIONS}; got {transition!r}")
    if standardize_by not in _VALID_STANDARDIZE:
        raise ValueError(f"panel_lp_state_dep: standardize_by must be in {_VALID_STANDARDIZE}; got {standardize_by!r}")
    if interact not in _VALID_INTERACT:
        raise ValueError(f"panel_lp_state_dep: interact must be in {_VALID_INTERACT}; got {interact!r}")
    if isinstance(state_lag, (bool, np.bool_)) or not isinstance(state_lag, (int, np.integer)) or int(state_lag) < 0:
        raise ValueError(f"panel_lp_state_dep: state_lag must be an integer >= 0; got {state_lag!r}")
    if not math.isfinite(float(gamma)) or float(gamma) <= 0.0:
        raise ValueError(f"panel_lp_state_dep: gamma must be finite and > 0; got {gamma!r}")

    cov_key = cov_type.strip().lower().replace("-", "_")
    if cov_key not in _VALID_PANEL_COV:
        raise ValueError(f"panel_lp_state_dep: unknown cov_type={cov_type!r}")
    cov_canon = _VALID_PANEL_COV[cov_key]

    ctl = [str(c) for c in controls]
    df_norm, entity_level, time_level = as_panel_index(
        df_wide, entity_level=entity_level, time_level=time_level,
        unit_col=unit_col, time_col=time_col, func="panel_lp_state_dep",
    )
    df = df_norm.copy()
    df.index = df.index.set_names([entity_level, time_level])
    if df.index.has_duplicates:
        raise ValueError("panel_lp_state_dep: duplicate (entity, time) rows detected.")
    validate_lp_columns_finite(df, [y, x, state, *ctl], "panel_lp_state_dep")
    df = df.sort_index()

    grouped = df.groupby(level=entity_level)
    state_col_eff = "__state_eff__"
    df[state_col_eff] = grouped[state].shift(int(state_lag)) if int(state_lag) > 0 else df[state]
    df["__F__"] = _compute_panel_transition_weights(
        df, state_col_eff, entity_level,
        transition=transition, gamma=float(gamma), threshold=threshold,
        standardize_by=standardize_by, func="panel_lp_state_dep",
    )

    for lag in range(1, n_lags_int + 1):
        df[f"__{x}_L{lag}__"] = grouped[x].shift(lag)
        df[f"__{y}_L{lag}__"] = grouped[y].shift(lag)
        for c in ctl:
            df[f"__{c}_L{lag}__"] = grouped[c].shift(lag)

    exog_cols: list[str] = []
    for lag in range(1, n_lags_int + 1):
        exog_cols += [f"__{x}_L{lag}__", f"__{y}_L{lag}__"]
        for c in ctl:
            exog_cols.append(f"__{c}_L{lag}__")
    exog_cols.extend(ctl)

    z_crit = float(norm.ppf(1.0 - alpha_val / 2.0))
    rows: list[dict[str, Any]] = []
    n_obs_by_h: dict[int, int] = {}

    for h in horizons_list:
        h_int = int(h)
        if cumulative:
            dy_parts = []
            xw_parts = []
            for _, g_df in df.groupby(level=entity_level, sort=False):
                dy_g, xw_g = cumulative_windows(g_df[y], g_df[x], h_int)
                dy_parts.append(dy_g)
                xw_parts.append(xw_g)
            df[f"__dy_h{h_int}__"] = pd.concat(dy_parts).reindex(df.index)
            df[f"__xw_h{h_int}__"] = pd.concat(xw_parts).reindex(df.index)
            x_col_h = f"__xw_h{h_int}__"
        else:
            df[f"__dy_h{h_int}__"] = grouped[y].shift(-h_int) - grouped[y].shift(1)
            x_col_h = x

        req = list(dict.fromkeys([f"__dy_h{h_int}__", x_col_h, "__F__", *exog_cols]))
        sub = df[req].dropna()
        n_obs = int(len(sub))
        n_obs_by_h[h_int] = n_obs
        if n_obs <= 4 + 2 * len(exog_cols):
            rows.append({
                "h": h_int,
                "beta_H": np.nan, "se_H": np.nan, "lo_H": np.nan, "hi_H": np.nan,
                "beta_L": np.nan, "se_L": np.nan, "lo_L": np.nan, "hi_L": np.nan,
                "diff_HL": np.nan, "se_diff_HL": np.nan, "p_diff_HL": np.nan,
                "n_eff_H": np.nan, "n_eff_L": np.nan,
            })
            continue

        ent_idx = sub.index.get_level_values(entity_level).to_numpy()
        tim_idx = sub.index.get_level_values(time_level).to_numpy()
        T_dk = int(len(np.unique(tim_idx)))
        dk_bw = int(dk_lags) if dk_lags is not None else max(1, int(np.floor(4.0 * (T_dk / 100.0) ** (2.0 / 9.0))))

        F_vec = sub["__F__"].to_numpy(dtype=float)
        xv = sub[x_col_h].to_numpy(dtype=float)
        yv = sub[f"__dy_h{h_int}__"].to_numpy(dtype=float)
        W_raw = sub[exog_cols].to_numpy(dtype=float) if exog_cols else np.empty((n_obs, 0), dtype=float)
        E_raw = _build_panel_regime_exog(W_raw, F_vec, interact)

        raw_stack = np.column_stack([yv, F_vec * xv, (1.0 - F_vec) * xv, E_raw])
        dm = _demean_two_way(raw_stack, ent_idx, tim_idx)
        y_w = dm[:, 0]
        X_w = dm[:, 1:]

        XtX_inv = inv_xtx(X_w, name=f"panel_lp_state_dep(h={h_int})")
        beta_vec = XtX_inv @ (X_w.T @ y_w)
        u_w = y_w - X_w @ beta_vec
        scores = X_w * u_w[:, None]
        S_meat = _panel_cross_meat(scores, scores, ent_idx, tim_idx, cov_canon, dk_bw)
        vcov = XtX_inv @ S_meat @ XtX_inv

        bH, bL = float(beta_vec[0]), float(beta_vec[1])
        seH = float(np.sqrt(max(0.0, vcov[0, 0])))
        seL = float(np.sqrt(max(0.0, vcov[1, 1])))
        diff = bH - bL
        var_diff = max(0.0, float(vcov[0, 0] + vcov[1, 1] - 2.0 * vcov[0, 1]))
        se_diff = math.sqrt(var_diff)
        p_diff = float(2.0 * norm.sf(abs(diff) / se_diff)) if se_diff > 0.0 else np.nan

        rows.append({
            "h": h_int,
            "beta_H": bH, "se_H": seH, "lo_H": bH - z_crit * seH, "hi_H": bH + z_crit * seH,
            "beta_L": bL, "se_L": seL, "lo_L": bL - z_crit * seL, "hi_L": bL + z_crit * seL,
            "diff_HL": diff, "se_diff_HL": se_diff, "p_diff_HL": p_diff,
            "n_eff_H": float(np.sum(F_vec)), "n_eff_L": float(np.sum(1.0 - F_vec)),
        })

    tbl = pd.DataFrame(rows)
    if "h" in tbl.columns:
        tbl.index = tbl["h"]
    meta = {
        "estimator": "panel_lp_state_dep",
        "y_name": str(y),
        "x_name": str(x),
        "state_name": str(state),
        "transition": transition,
        "gamma": float(gamma),
        "threshold": threshold,
        "standardize_by": standardize_by,
        "interact": interact,
        "state_lag": int(state_lag),
        "controls": ctl,
        "n_lags": n_lags_int,
        "horizons": [int(h) for h in horizons_list],
        "cov_type": cov_canon,
        "ci_level": 1.0 - alpha_val,
        "n_obs_by_horizon": n_obs_by_h,
    }
    return StateDepPanelLPResult(
        table=tbl,
        horizons=tbl["h"].to_numpy(dtype=int),
        beta_H=tbl["beta_H"].to_numpy(dtype=float),
        se_H=tbl["se_H"].to_numpy(dtype=float),
        lo_H=tbl["lo_H"].to_numpy(dtype=float),
        hi_H=tbl["hi_H"].to_numpy(dtype=float),
        beta_L=tbl["beta_L"].to_numpy(dtype=float),
        se_L=tbl["se_L"].to_numpy(dtype=float),
        lo_L=tbl["lo_L"].to_numpy(dtype=float),
        hi_L=tbl["hi_L"].to_numpy(dtype=float),
        diff_HL=tbl["diff_HL"].to_numpy(dtype=float),
        se_diff_HL=tbl["se_diff_HL"].to_numpy(dtype=float),
        p_diff_HL=tbl["p_diff_HL"].to_numpy(dtype=float),
        n_eff_H=tbl["n_eff_H"].to_numpy(dtype=float),
        n_eff_L=tbl["n_eff_L"].to_numpy(dtype=float),
        y_name=str(y),
        x_name=str(x),
        state_name=str(state),
        z_names=(),
        transition=transition,
        gamma=float(gamma),
        threshold=threshold,
        standardize_by=standardize_by,
        interact=interact,
        cov_type=cov_canon,
        ci_level=1.0 - alpha_val,
        is_iv=False,
        is_cumulative=bool(cumulative),
        metadata=meta,
    )


def panel_lp_state_dep_iv(
    df_wide: pd.DataFrame,
    y: str,
    x: str,
    z: str | Sequence[str],
    state: str,
    horizons: Iterable[int] = _DEFAULT_HORIZONS_21,
    n_lags: int = _DEFAULT_N_LAGS_2,
    *,
    transition: Literal["logistic", "threshold"] = "logistic",
    gamma: float = 3.0,
    threshold: float | None = None,
    standardize_by: Literal["entity", "pooled"] = "entity",
    interact: Literal["all", "intercept", "none"] = "all",
    state_lag: int = 0,
    controls: Sequence[str] = (),
    cov_type: str = "driscoll_kraay",
    dk_lags: int | None = None,
    cumulative: bool = False,
    alpha: float = _DEFAULT_ALPHA_10,
    entity_level: str = "code",
    time_level: str = "date",
    lags: int | None = None,
    horizon: int | None = None,
    ci: float | None = None,
    unit_col: str | None = None,
    time_col: str | None = None,
) -> StateDepPanelLPResult:
    """Smooth-transition logistic (or threshold) state-dependent two-way FE Panel LP-IV."""
    horizons_list, n_lags_int, alpha_val = resolve_lp_kwargs(
        horizons, n_lags, alpha, lags=lags, horizon=horizon, ci=ci,
        name="panel_lp_state_dep_iv", strict_aliases=True,
    )
    if transition not in _VALID_TRANSITIONS:
        raise ValueError(f"panel_lp_state_dep_iv: transition must be in {_VALID_TRANSITIONS}; got {transition!r}")
    if standardize_by not in _VALID_STANDARDIZE:
        raise ValueError(f"panel_lp_state_dep_iv: standardize_by must be in {_VALID_STANDARDIZE}; got {standardize_by!r}")
    if interact not in _VALID_INTERACT:
        raise ValueError(f"panel_lp_state_dep_iv: interact must be in {_VALID_INTERACT}; got {interact!r}")
    if isinstance(state_lag, (bool, np.bool_)) or not isinstance(state_lag, (int, np.integer)) or int(state_lag) < 0:
        raise ValueError(f"panel_lp_state_dep_iv: state_lag must be an integer >= 0; got {state_lag!r}")
    if not math.isfinite(float(gamma)) or float(gamma) <= 0.0:
        raise ValueError(f"panel_lp_state_dep_iv: gamma must be finite and > 0; got {gamma!r}")

    z_names = [z] if isinstance(z, str) else [str(col) for col in z]
    if not z_names:
        raise ValueError("panel_lp_state_dep_iv: at least one instrument column is required in z.")
    k_z = len(z_names)

    cov_key = cov_type.strip().lower().replace("-", "_")
    if cov_key not in _VALID_PANEL_COV:
        raise ValueError(f"panel_lp_state_dep_iv: unknown cov_type={cov_type!r}")
    cov_canon = _VALID_PANEL_COV[cov_key]

    ctl = [str(c) for c in controls]
    df_norm, entity_level, time_level = as_panel_index(
        df_wide, entity_level=entity_level, time_level=time_level,
        unit_col=unit_col, time_col=time_col, func="panel_lp_state_dep_iv",
    )
    df = df_norm.copy()
    df.index = df.index.set_names([entity_level, time_level])
    if df.index.has_duplicates:
        raise ValueError("panel_lp_state_dep_iv: duplicate (entity, time) rows detected.")
    validate_lp_columns_finite(df, [y, x, *z_names, state, *ctl], "panel_lp_state_dep_iv")
    df = df.sort_index()

    grouped = df.groupby(level=entity_level)
    state_col_eff = "__state_eff__"
    df[state_col_eff] = grouped[state].shift(int(state_lag)) if int(state_lag) > 0 else df[state]
    df["__F__"] = _compute_panel_transition_weights(
        df, state_col_eff, entity_level,
        transition=transition, gamma=float(gamma), threshold=threshold,
        standardize_by=standardize_by, func="panel_lp_state_dep_iv",
    )

    for lag in range(1, n_lags_int + 1):
        df[f"__{x}_L{lag}__"] = grouped[x].shift(lag)
        df[f"__{y}_L{lag}__"] = grouped[y].shift(lag)
        for c in ctl:
            df[f"__{c}_L{lag}__"] = grouped[c].shift(lag)

    exog_cols: list[str] = []
    for lag in range(1, n_lags_int + 1):
        exog_cols += [f"__{x}_L{lag}__", f"__{y}_L{lag}__"]
        for c in ctl:
            exog_cols.append(f"__{c}_L{lag}__")
    exog_cols.extend(ctl)

    z_crit = float(norm.ppf(1.0 - alpha_val / 2.0))
    rows: list[dict[str, Any]] = []
    n_obs_by_h: dict[int, int] = {}

    for h in horizons_list:
        h_int = int(h)
        if cumulative:
            dy_parts = []
            xw_parts = []
            for _, g_df in df.groupby(level=entity_level, sort=False):
                dy_g, xw_g = cumulative_windows(g_df[y], g_df[x], h_int)
                dy_parts.append(dy_g)
                xw_parts.append(xw_g)
            df[f"__dy_h{h_int}__"] = pd.concat(dy_parts).reindex(df.index)
            df[f"__xw_h{h_int}__"] = pd.concat(xw_parts).reindex(df.index)
            x_col_h = f"__xw_h{h_int}__"
        else:
            df[f"__dy_h{h_int}__"] = grouped[y].shift(-h_int) - grouped[y].shift(1)
            x_col_h = x

        req = list(dict.fromkeys([f"__dy_h{h_int}__", x_col_h, *z_names, "__F__", *exog_cols]))
        sub = df[req].dropna()
        n_obs = int(len(sub))
        n_obs_by_h[h_int] = n_obs
        if n_obs <= 4 + 2 * k_z + 2 * len(exog_cols):
            rows.append({
                "h": h_int,
                "beta_H": np.nan, "se_H": np.nan, "lo_H": np.nan, "hi_H": np.nan,
                "beta_L": np.nan, "se_L": np.nan, "lo_L": np.nan, "hi_L": np.nan,
                "first_stage_f_H": np.nan, "first_stage_f_L": np.nan,
                "cond_f_H": np.nan, "cond_f_L": np.nan,
                "diff_HL": np.nan, "se_diff_HL": np.nan, "p_diff_HL": np.nan,
                "n_eff_H": np.nan, "n_eff_L": np.nan,
            })
            continue

        ent_idx = sub.index.get_level_values(entity_level).to_numpy()
        tim_idx = sub.index.get_level_values(time_level).to_numpy()
        T_dk = int(len(np.unique(tim_idx)))
        dk_bw = int(dk_lags) if dk_lags is not None else max(1, int(np.floor(4.0 * (T_dk / 100.0) ** (2.0 / 9.0))))

        F_vec = sub["__F__"].to_numpy(dtype=float)
        Fc = F_vec[:, None]
        xv = sub[x_col_h].to_numpy(dtype=float)
        yv = sub[f"__dy_h{h_int}__"].to_numpy(dtype=float)
        Z_raw = np.column_stack([sub[zn].to_numpy(dtype=float) for zn in z_names])
        ZH_raw = Fc * Z_raw
        ZL_raw = (1.0 - Fc) * Z_raw
        W_raw = sub[exog_cols].to_numpy(dtype=float) if exog_cols else np.empty((n_obs, 0), dtype=float)
        E_raw = _build_panel_regime_exog(W_raw, F_vec, interact)

        raw_stack = np.column_stack([yv, F_vec * xv, (1.0 - F_vec) * xv, ZH_raw, ZL_raw, E_raw])
        dm = _demean_two_way(raw_stack, ent_idx, tim_idx)
        y_w = dm[:, 0]
        xH_w = dm[:, 1]
        xL_w = dm[:, 2]
        ZH_w = dm[:, 3 : 3 + k_z]
        ZL_w = dm[:, 3 + k_z : 3 + 2 * k_z]
        E_w = dm[:, 3 + 2 * k_z :]

        M_fs = np.column_stack([ZH_w, ZL_w, E_w])
        Mf_inv = inv_xtx(M_fs, name=f"panel_lp_state_dep_iv(first_stage, h={h_int})")
        pi_H = Mf_inv @ (M_fs.T @ xH_w)
        pi_L = Mf_inv @ (M_fs.T @ xL_w)
        xH_hat = M_fs @ pi_H
        xL_hat = M_fs @ pi_L

        cond_f_H, cond_f_L = _panel_sanderson_windmeijer_f(
            xH_w, xL_w, ZH_w, ZL_w, E_w, ent_idx, tim_idx, cov_canon, dk_bw
        )

        X_hat_w = np.column_stack([xH_hat, xL_hat, E_w])
        X_act_w = np.column_stack([xH_w, xL_w, E_w])
        Xh_inv = inv_xtx(X_hat_w, name=f"panel_lp_state_dep_iv(second_stage, h={h_int})")
        beta_vec = Xh_inv @ (X_hat_w.T @ y_w)
        u_2sls = y_w - X_act_w @ beta_vec

        scores_2sls = X_hat_w * u_2sls[:, None]
        S_2sls = _panel_cross_meat(scores_2sls, scores_2sls, ent_idx, tim_idx, cov_canon, dk_bw)
        vcov = Xh_inv @ S_2sls @ Xh_inv

        bH, bL = float(beta_vec[0]), float(beta_vec[1])
        seH = float(np.sqrt(max(0.0, vcov[0, 0])))
        seL = float(np.sqrt(max(0.0, vcov[1, 1])))
        diff = bH - bL
        var_diff = max(0.0, float(vcov[0, 0] + vcov[1, 1] - 2.0 * vcov[0, 1]))
        se_diff = math.sqrt(var_diff)
        p_diff = float(2.0 * norm.sf(abs(diff) / se_diff)) if se_diff > 0.0 else np.nan

        rows.append({
            "h": h_int,
            "beta_H": bH, "se_H": seH, "lo_H": bH - z_crit * seH, "hi_H": bH + z_crit * seH,
            "beta_L": bL, "se_L": seL, "lo_L": bL - z_crit * seL, "hi_L": bL + z_crit * seL,
            "first_stage_f_H": cond_f_H, "first_stage_f_L": cond_f_L,
            "cond_f_H": cond_f_H, "cond_f_L": cond_f_L,
            "diff_HL": diff, "se_diff_HL": se_diff, "p_diff_HL": p_diff,
            "n_eff_H": float(np.sum(F_vec)), "n_eff_L": float(np.sum(1.0 - F_vec)),
        })

    tbl = pd.DataFrame(rows)
    if "h" in tbl.columns:
        tbl.index = tbl["h"]
    meta = {
        "estimator": "panel_lp_state_dep_iv",
        "y_name": str(y),
        "x_name": str(x),
        "z_names": list(z_names),
        "state_name": str(state),
        "transition": transition,
        "gamma": float(gamma),
        "threshold": threshold,
        "standardize_by": standardize_by,
        "interact": interact,
        "state_lag": int(state_lag),
        "controls": ctl,
        "n_lags": n_lags_int,
        "horizons": [int(h) for h in horizons_list],
        "cov_type": cov_canon,
        "ci_level": 1.0 - alpha_val,
        "cumulative": bool(cumulative),
        "n_obs_by_horizon": n_obs_by_h,
    }
    return StateDepPanelLPResult(
        table=tbl,
        horizons=tbl["h"].to_numpy(dtype=int),
        beta_H=tbl["beta_H"].to_numpy(dtype=float),
        se_H=tbl["se_H"].to_numpy(dtype=float),
        lo_H=tbl["lo_H"].to_numpy(dtype=float),
        hi_H=tbl["hi_H"].to_numpy(dtype=float),
        beta_L=tbl["beta_L"].to_numpy(dtype=float),
        se_L=tbl["se_L"].to_numpy(dtype=float),
        lo_L=tbl["lo_L"].to_numpy(dtype=float),
        hi_L=tbl["hi_L"].to_numpy(dtype=float),
        diff_HL=tbl["diff_HL"].to_numpy(dtype=float),
        se_diff_HL=tbl["se_diff_HL"].to_numpy(dtype=float),
        p_diff_HL=tbl["p_diff_HL"].to_numpy(dtype=float),
        n_eff_H=tbl["n_eff_H"].to_numpy(dtype=float),
        n_eff_L=tbl["n_eff_L"].to_numpy(dtype=float),
        y_name=str(y),
        x_name=str(x),
        state_name=str(state),
        z_names=tuple(z_names),
        transition=transition,
        gamma=float(gamma),
        threshold=threshold,
        standardize_by=standardize_by,
        interact=interact,
        cov_type=cov_canon,
        ci_level=1.0 - alpha_val,
        is_iv=True,
        is_cumulative=bool(cumulative),
        first_stage_f_H=tbl["first_stage_f_H"].to_numpy(dtype=float),
        first_stage_f_L=tbl["first_stage_f_L"].to_numpy(dtype=float),
        cond_f_H=tbl["cond_f_H"].to_numpy(dtype=float),
        cond_f_L=tbl["cond_f_L"].to_numpy(dtype=float),
        metadata=meta,
    )

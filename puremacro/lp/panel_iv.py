"""Panel LP-IV: horizon-matched two-way fixed-effects 2SLS with entity-clustered,
two-way (entity, time) clustered, or Driscoll-Kraay SEs and weak-IV AR/KLM sets."""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from .._linalg import inv_xtx
from ._common import (
    _DEFAULT_ALPHA_10,
    _DEFAULT_HORIZONS_21,
    _DEFAULT_N_LAGS_2,
    format_sample_bounds,
    resolve_lp_kwargs,
    validate_lp_columns_finite,
)
from ._panel_helpers import as_panel_index
from ._results import LPResult
from .iv import (
    _eval_klm_statistic,
    _invert_ar_statistic,
    mop_critical_values,
    patnaik_effective_df,
)

__all__ = ["panel_lp_iv"]

_VALID_PANEL_COV: dict[str, str] = {
    "cluster": "cluster",
    "entity": "cluster",
    "one_way": "cluster",
    "twoway": "twoway",
    "two_way": "twoway",
    "entity_time": "twoway",
    "driscoll_kraay": "driscoll_kraay",
    "dk": "driscoll_kraay",
}


def _demean_two_way(
    arr: np.ndarray,
    entity_idx: np.ndarray,
    time_idx: np.ndarray,
    *,
    tol: float = 1e-11,
    max_iter: int = 500,
) -> np.ndarray:
    """Iteratively remove entity and time means on an exact estimation sample."""
    out = arr.astype(float, copy=True)
    for _ in range(max_iter):
        ent_means = pd.DataFrame(out).groupby(entity_idx).transform("mean").to_numpy()
        out = out - ent_means
        t_means = pd.DataFrame(out).groupby(time_idx).transform("mean").to_numpy()
        out_new = out - t_means
        if np.max(np.abs(out_new - out)) < tol:
            return out_new
        out = out_new
    return out


def _cluster_cross_meat(
    score_a: np.ndarray,
    score_b: np.ndarray,
    group_idx: np.ndarray,
) -> np.ndarray:
    """Clustered score cross-product meat ``sum_g (sum_{i in g} a_i)(sum_{i in g} b_i)'``."""
    ka = score_a.shape[1]
    kb = score_b.shape[1]
    if len(score_a) == 0:
        return np.zeros((ka, kb), dtype=float)
    df_a = pd.DataFrame(score_a)
    sum_a = df_a.groupby(group_idx, sort=False).sum().to_numpy(dtype=float)
    if score_b is score_a:
        return sum_a.T @ sum_a
    df_b = pd.DataFrame(score_b)
    sum_b = df_b.groupby(group_idx, sort=False).sum().to_numpy(dtype=float)
    return sum_a.T @ sum_b


def _cluster_meat(score: np.ndarray, entity_idx: np.ndarray) -> np.ndarray:
    """Entity-clustered score outer-product meat."""
    return _cluster_cross_meat(score, score, entity_idx)


def _psd_project(mat: np.ndarray) -> np.ndarray:
    """Project a symmetric Cameron-Gelbach-Miller two-way meat matrix onto the PSD cone."""
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    return (vecs * np.maximum(vals, 0.0)) @ vecs.T


def _dk_cross_meat(
    score_a: np.ndarray,
    score_b: np.ndarray,
    time_idx: np.ndarray,
    lags: int,
) -> np.ndarray:
    """Driscoll-Kraay (1998) cross-covariance meat between panel score matrices ``score_a`` and ``score_b``."""
    ka = score_a.shape[1]
    kb = score_b.shape[1]
    if len(score_a) == 0:
        return np.zeros((ka, kb), dtype=float)
    t_unique = np.unique(time_idx)
    by_t_a = pd.DataFrame(score_a).groupby(time_idx, sort=True).sum().reindex(t_unique).to_numpy(dtype=float)
    if score_b is score_a:
        by_t_b = by_t_a
    else:
        by_t_b = pd.DataFrame(score_b).groupby(time_idx, sort=True).sum().reindex(t_unique).to_numpy(dtype=float)

    S = by_t_a.T @ by_t_b
    T_len = len(by_t_a)
    for ell in range(1, lags + 1):
        if ell >= T_len:
            break
        w = 1.0 - ell / (lags + 1.0)
        S = S + w * (by_t_a[ell:].T @ by_t_b[:-ell] + by_t_a[:-ell].T @ by_t_b[ell:])
    return S


def _panel_cross_meat(
    score_a: np.ndarray,
    score_b: np.ndarray,
    entity_idx: np.ndarray,
    time_idx: np.ndarray,
    cov_canon: str,
    dk_bw: int,
) -> np.ndarray:
    """Compute symmetric or cross panel score meat under ``cluster``, ``twoway``, or ``driscoll_kraay``."""
    if cov_canon == "cluster":
        out = _cluster_cross_meat(score_a, score_b, entity_idx)
        return 0.5 * (out + out.T) if score_a is score_b else out
    if cov_canon == "twoway":
        s_ent = _cluster_cross_meat(score_a, score_b, entity_idx)
        s_tim = _cluster_cross_meat(score_a, score_b, time_idx)
        s_wht = score_a.T @ score_b
        raw = s_ent + s_tim - s_wht
        return _psd_project(raw) if score_a is score_b else raw
    # driscoll_kraay
    out = _dk_cross_meat(score_a, score_b, time_idx, lags=dk_bw)
    return 0.5 * (out + out.T) if score_a is score_b else out


def _solve_scalar_ar(
    delta_y: float,
    delta_x: float,
    v_yy: float,
    v_yx: float,
    v_xx: float,
    crit: float,
) -> tuple[float, float, str]:
    """Closed-form scalar AR quadratic solver matching ``lp_iv`` conventions."""
    A = delta_x * delta_x - crit * v_xx
    B = -2.0 * (delta_y * delta_x - crit * v_yx)
    C = delta_y * delta_y - crit * v_yy
    disc = math.fsum([B * B, -4.0 * A * C])
    if A > 0.0:
        if disc >= 0.0:
            sd = math.sqrt(disc)
            r1 = (-B - sd) / (2.0 * A)
            r2 = (-B + sd) / (2.0 * A)
            return float(min(r1, r2)), float(max(r1, r2)), "bounded"
        tol = 64.0 * float(np.finfo(float).eps) * (B * B + 4.0 * abs(A * C))
        if abs(disc) <= tol:
            r0 = float(-B / (2.0 * A))
            return r0, r0, "bounded"
        return np.nan, np.nan, "empty"
    if A < 0.0 and disc > 0.0:
        sd = math.sqrt(disc)
        r1 = (-B - sd) / (2.0 * A)
        r2 = (-B + sd) / (2.0 * A)
        return float(max(r1, r2)), float(min(r1, r2)), "unbounded_rays"
    return -np.inf, np.inf, "all_real"


def _panel_ar_and_klm_sets(
    y_w: np.ndarray,
    x_w: np.ndarray,
    Z_w: np.ndarray,
    W_w: np.ndarray,
    entity_idx: np.ndarray,
    time_idx: np.ndarray,
    cov_canon: str,
    dk_bw: int,
    alpha: float,
    beta_hat: float,
    se_hat: float,
    *,
    do_ar: bool,
    do_klm: bool,
) -> dict[str, Any]:
    """Compute panel MOP effective F, Patnaik ``K_eff``, and panel weak-IV AR / KLM sets."""
    k_z = Z_w.shape[1]
    if W_w.shape[1] > 0:
        W_inv = np.linalg.pinv(W_w.T @ W_w)
        y_t = y_w - W_w @ (W_inv @ (W_w.T @ y_w))
        x_t = x_w - W_w @ (W_inv @ (W_w.T @ x_w))
        Z_t = Z_w - W_w @ (W_inv @ (W_w.T @ Z_w))
    else:
        y_t, x_t, Z_t = y_w, x_w, Z_w

    ZtZ = 0.5 * (Z_t.T @ Z_t + (Z_t.T @ Z_t).T)
    ZtZ_inv = inv_xtx(Z_t, name="panel_lp_iv(reduced_form_Z)")
    delta_y = ZtZ_inv @ (Z_t.T @ y_t)
    delta_x = ZtZ_inv @ (Z_t.T @ x_t)
    S_y = Z_t * (y_t - Z_t @ delta_y)[:, None]
    S_x = Z_t * (x_t - Z_t @ delta_x)[:, None]

    # Joint 2*k_z panel meat guarantees PSD of [Om_yy, Om_yx; Om_yx', Om_xx] under twoway/DK!
    S_joint = np.hstack([S_y, S_x])
    Om_joint = _panel_cross_meat(S_joint, S_joint, entity_idx, time_idx, cov_canon, dk_bw)
    Om_yy = Om_joint[:k_z, :k_z]
    Om_yx = Om_joint[:k_z, k_z:]
    Om_xx = Om_joint[k_z:, k_z:]

    ew, ev = np.linalg.eigh(ZtZ)
    ZtZ_inv_sqrt = (ev * (1.0 / np.sqrt(np.maximum(ew, 1e-30)))) @ ev.T
    W_1 = 0.5 * (ZtZ_inv_sqrt @ Om_xx @ ZtZ_inv_sqrt + (ZtZ_inv_sqrt @ Om_xx @ ZtZ_inv_sqrt).T)
    num_f = float(delta_x @ ZtZ @ delta_x)
    denom_f = float(np.trace(W_1))
    mop_f = float(num_f / denom_f) if denom_f > 0.0 else float("inf")
    keff = patnaik_effective_df(W_1, tau=0.10)
    cv_10, cv_20 = mop_critical_values(k_z, W=W_1, tau=(0.10, 0.20))

    Sigma_yy = 0.5 * (ZtZ_inv @ Om_yy @ ZtZ_inv + (ZtZ_inv @ Om_yy @ ZtZ_inv).T)
    Sigma_xx = 0.5 * (ZtZ_inv @ Om_xx @ ZtZ_inv + (ZtZ_inv @ Om_xx @ ZtZ_inv).T)
    Sigma_yx = ZtZ_inv @ Om_yx @ ZtZ_inv

    out: dict[str, Any] = {
        "mop_f": mop_f,
        "mop_k_eff": keff,
        "mop_cv_10": cv_10,
        "mop_cv_20": cv_20,
    }

    if do_ar:
        crit_ar = float(chi2.ppf(1.0 - alpha, df=k_z))
        if k_z == 1:
            ar_lo, ar_hi, ar_kind = _solve_scalar_ar(
                float(delta_y[0]),
                float(delta_x[0]),
                float(Sigma_yy[0, 0]),
                float(Sigma_yx[0, 0]),
                float(Sigma_xx[0, 0]),
                crit_ar,
            )
        else:
            Scross = Sigma_yx + Sigma_yx.T
            try:
                stat_inf = float(delta_x @ np.linalg.solve(Sigma_xx, delta_x))
            except np.linalg.LinAlgError:
                stat_inf = float(delta_x @ np.linalg.pinv(Sigma_xx) @ delta_x)

            def _ar_stat(b: np.ndarray) -> np.ndarray:
                b_c = np.asarray(b, dtype=float)
                scale = np.hypot(1.0, b_c)
                u = 1.0 / scale
                v = np.where(np.isinf(b_c), np.sign(b_c), b_c / scale)
                d = u[:, None] * delta_y[None, :] - v[:, None] * delta_x[None, :]
                V = (
                    (u * u)[:, None, None] * Sigma_yy[None, :, :]
                    - (u * v)[:, None, None] * Scross[None, :, :]
                    + (v * v)[:, None, None] * Sigma_xx[None, :, :]
                )
                try:
                    sol = np.linalg.solve(V, d[:, :, None])[:, :, 0]
                except np.linalg.LinAlgError:
                    sol = np.stack([np.linalg.pinv(Vi) @ di for Vi, di in zip(V, d)])
                return np.maximum(0.0, np.einsum("ij,ij->i", d, sol))

            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = delta_y / delta_x
            ar_lo, ar_hi, ar_kind = _invert_ar_statistic(
                _ar_stat, crit_ar, stat_inf, beta_hat, se_hat, extra_seeds=ratios, max_roots=2 * k_z
            )
        out.update({"ar_lo": ar_lo, "ar_hi": ar_hi, "ar_set_type": ar_kind})

    if do_klm:
        crit_klm = float(chi2.ppf(1.0 - alpha, df=1))
        if k_z == 1:
            klm_lo, klm_hi, klm_kind = _solve_scalar_ar(
                float(delta_y[0]),
                float(delta_x[0]),
                float(Sigma_yy[0, 0]),
                float(Sigma_yx[0, 0]),
                float(Sigma_xx[0, 0]),
                crit_klm,
            )
        else:
            try:
                sxx_inv_dx = np.linalg.solve(Sigma_xx, delta_x)
            except np.linalg.LinAlgError:
                sxx_inv_dx = np.linalg.pinv(Sigma_xx) @ delta_x
            dy_orth = delta_y - Sigma_yx @ sxx_inv_dx
            try:
                sxx_inv_dyo = np.linalg.solve(Sigma_xx, dy_orth)
            except np.linalg.LinAlgError:
                sxx_inv_dyo = np.linalg.pinv(Sigma_xx) @ dy_orth
            denom_inf = float(dy_orth @ sxx_inv_dyo)
            stat_inf_klm = (
                float(((dy_orth @ sxx_inv_dx) ** 2) / denom_inf)
                if denom_inf > 1e-28
                else float(delta_x @ sxx_inv_dx)
            )

            def _klm_stat(b: np.ndarray) -> np.ndarray:
                return _eval_klm_statistic(b, delta_y, delta_x, Sigma_yy, Sigma_yx, Sigma_xx)

            with np.errstate(divide="ignore", invalid="ignore"):
                ratios = delta_y / delta_x
            klm_lo, klm_hi, klm_kind = _invert_ar_statistic(
                _klm_stat, crit_klm, stat_inf_klm, beta_hat, se_hat, extra_seeds=ratios, max_roots=4 * k_z
            )
        out.update({"klm_lo": klm_lo, "klm_hi": klm_hi, "klm_set_type": klm_kind})

    return out


def panel_lp_iv(
    df_wide: pd.DataFrame,
    y: str,
    x: str,
    z: str | Sequence[str],
    horizons: Iterable[int] = _DEFAULT_HORIZONS_21,
    n_lags: int = _DEFAULT_N_LAGS_2,
    controls: Sequence[str] = (),
    alpha: float = _DEFAULT_ALPHA_10,
    entity_level: str = "code",
    time_level: str = "date",
    *,
    cov_type: str = "cluster",
    dk_lags: int | None = None,
    anderson_rubin: bool = False,
    weak_iv_robust: bool = False,
    kleibergen_lm: bool = False,
    lags: int | None = None,
    horizon: int | None = None,
    ci: float | None = None,
    unit_col: str | None = None,
    time_col: str | None = None,
) -> LPResult:
    """Horizon-by-horizon two-way fixed-effects 2SLS panel local projection.

    Supports entity-clustered (``cov_type="cluster"``), Cameron-Gelbach-Miller
    two-way ``(entity, time)`` clustered (``cov_type="twoway"``), and
    Driscoll-Kraay cross-sectionally and serially robust
    (``cov_type="driscoll_kraay"``) 2SLS standard errors, plus weak-IV-robust
    panel Anderson-Rubin and Kleibergen KLM confidence sets.
    """
    horizons_list, n_lags, alpha = resolve_lp_kwargs(
        horizons,
        n_lags,
        alpha,
        lags=lags,
        horizon=horizon,
        ci=ci,
        name="panel_lp_iv",
        strict_aliases=True,
    )
    if not isinstance(cov_type, str):
        raise ValueError(f"panel_lp_iv: cov_type must be a string; got {cov_type!r}")
    cov_key = cov_type.strip().lower().replace("-", "_")
    if cov_key not in _VALID_PANEL_COV:
        raise ValueError(
            f"panel_lp_iv: unknown cov_type={cov_type!r}; choose 'cluster', 'twoway', or 'driscoll_kraay'."
        )
    cov_canon = _VALID_PANEL_COV[cov_key]
    if dk_lags is not None:
        if isinstance(dk_lags, (bool, np.bool_)) or not isinstance(dk_lags, (int, np.integer)) or int(dk_lags) < 0:
            raise ValueError(f"panel_lp_iv: dk_lags must be a non-negative integer; got {dk_lags!r}")

    z_names = [z] if isinstance(z, str) else [str(col) for col in z]
    if not z_names:
        raise ValueError("panel_lp_iv: at least one instrument column is required in z.")
    ctl = [str(c) for c in controls]

    df_norm, entity_level, time_level = as_panel_index(
        df_wide,
        entity_level=entity_level,
        time_level=time_level,
        unit_col=unit_col,
        time_col=time_col,
        func="panel_lp_iv",
    )
    df = df_norm.copy()
    df.index = df.index.set_names([entity_level, time_level])
    if df.index.has_duplicates:
        raise ValueError(
            "panel_lp_iv: panel MultiIndex contains duplicate (entity, time) observations; "
            "deduplicate or aggregate before estimation."
        )
    validate_lp_columns_finite(df, [y, x, *z_names, *ctl], "panel_lp_iv")
    df = df.sort_index()

    grouped = df.groupby(level=entity_level)
    for lag in range(1, n_lags + 1):
        df[f"__{x}_L{lag}__"] = grouped[x].shift(lag)
        df[f"__{y}_L{lag}__"] = grouped[y].shift(lag)
        for c in ctl:
            df[f"__{c}_L{lag}__"] = grouped[c].shift(lag)

    exog_cols: list[str] = []
    for lag in range(1, n_lags + 1):
        exog_cols += [f"__{x}_L{lag}__", f"__{y}_L{lag}__"]
        for c in ctl:
            exog_cols.append(f"__{c}_L{lag}__")
    for c in ctl:
        exog_cols.append(c)

    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    k_z = len(z_names)
    do_ar = bool(anderson_rubin or weak_iv_robust)
    do_klm = bool(kleibergen_lm)
    do_weak_diag = bool(do_ar or do_klm)

    rows: list[dict[str, Any]] = []
    n_obs_by_h: dict[int, int] = {}
    sample_start_by_h: dict[int, str | int | None] = {}
    sample_end_by_h: dict[int, str | int | None] = {}
    fs_f_by_h: dict[int, float] = {}
    mop_f_by_h: dict[int, float] = {}
    keff_by_h: dict[int, float] = {}
    ar_type_by_h: dict[int, str] = {}
    klm_type_by_h: dict[int, str] = {}

    for h in horizons_list:
        col_dy = f"__dy_h{h}__"
        df[col_dy] = grouped[y].shift(-h) - grouped[y].shift(1)
        unique_cols = list(dict.fromkeys([col_dy, x, *z_names, *exog_cols]))
        sub = df[unique_cols].dropna()
        n_obs = int(len(sub))
        n_obs_by_h[int(h)] = n_obs
        t_idx_index = sub.index.get_level_values(time_level)
        s_start, s_end = format_sample_bounds(t_idx_index)
        sample_start_by_h[int(h)] = s_start
        sample_end_by_h[int(h)] = s_end

        if n_obs <= k_z + len(exog_cols):
            fs_f_by_h[int(h)] = float("nan")
            row_na: dict[str, Any] = {
                "h": int(h),
                "beta": np.nan,
                "se": np.nan,
                "t": np.nan,
                "lo": np.nan,
                "hi": np.nan,
                "first_stage_f": np.nan,
            }
            if do_weak_diag:
                row_na.update({
                    "mop_f": np.nan,
                    "mop_k_eff": np.nan,
                    "mop_cv_10": np.nan,
                    "mop_cv_20": np.nan,
                })
            if do_ar:
                row_na.update({"ar_lo": np.nan, "ar_hi": np.nan, "ar_set_type": "empty"})
                ar_type_by_h[int(h)] = "empty"
            if do_klm:
                row_na.update({"klm_lo": np.nan, "klm_hi": np.nan, "klm_set_type": "empty"})
                klm_type_by_h[int(h)] = "empty"
            rows.append(row_na)
            continue

        entity_idx = sub.index.get_level_values(entity_level).to_numpy()
        time_idx = t_idx_index.to_numpy()
        T_dk = int(len(np.unique(time_idx)))
        dk_bw = (
            int(dk_lags)
            if dk_lags is not None
            else max(1, int(np.floor(4.0 * (T_dk / 100.0) ** (2.0 / 9.0))))
        )

        dm = _demean_two_way(sub.to_numpy(dtype=float), entity_idx, time_idx)
        col_pos = {c: idx for idx, c in enumerate(unique_cols)}

        y_w = dm[:, col_pos[col_dy]]
        x_w = dm[:, col_pos[x]]
        Z_w = np.column_stack([dm[:, col_pos[zn]] for zn in z_names])
        W_w = (
            np.column_stack([dm[:, col_pos[ec]] for ec in exog_cols])
            if exog_cols
            else np.empty((n_obs, 0), dtype=float)
        )

        M_fs = np.column_stack([Z_w, W_w])
        MfMf_inv = inv_xtx(M_fs, name=f"panel_lp_iv(first_stage, h={h})")
        pi_hat = MfMf_inv @ (M_fs.T @ x_w)
        x_hat_w = M_fs @ pi_hat
        v_fs = x_w - x_hat_w

        if float(np.max(np.abs(v_fs))) <= 1e-14 * max(1.0, float(np.std(x_w))):
            f_stat = float("inf")
        else:
            fs_scores = M_fs * v_fs[:, None]
            S_fs = _panel_cross_meat(fs_scores, fs_scores, entity_idx, time_idx, cov_canon, dk_bw)
            vcov_fs = MfMf_inv @ S_fs @ MfMf_inv
            pi_z = pi_hat[:k_z]
            V_zz = vcov_fs[:k_z, :k_z]
            if k_z == 1:
                var_z = float(V_zz[0, 0])
                f_stat = float((pi_z[0] ** 2) / var_z) if var_z > 0.0 else float("nan")
            else:
                try:
                    V_zz_inv = np.linalg.pinv(V_zz)
                    f_stat = float((pi_z @ V_zz_inv @ pi_z) / k_z)
                except np.linalg.LinAlgError:
                    f_stat = float("nan")

        X_hat_w = np.column_stack([x_hat_w, W_w])
        X_actual_w = np.column_stack([x_w, W_w])
        XhXh_inv = inv_xtx(X_hat_w, name=f"panel_lp_iv(second_stage, h={h})")
        beta_vec = XhXh_inv @ (X_hat_w.T @ y_w)
        beta_h = float(beta_vec[0])
        u_2sls = y_w - X_actual_w @ beta_vec

        scores_2sls = X_hat_w * u_2sls[:, None]
        S_2sls = _panel_cross_meat(scores_2sls, scores_2sls, entity_idx, time_idx, cov_canon, dk_bw)
        vcov_2sls = XhXh_inv @ S_2sls @ XhXh_inv
        se_h = float(np.sqrt(max(0.0, vcov_2sls[0, 0])))
        t_h = beta_h / se_h if se_h > 0.0 else float("nan")

        fs_f_by_h[int(h)] = f_stat
        row_h: dict[str, Any] = {
            "h": int(h),
            "beta": beta_h,
            "se": se_h,
            "t": t_h,
            "lo": beta_h - z_crit * se_h,
            "hi": beta_h + z_crit * se_h,
            "first_stage_f": f_stat,
        }

        if do_weak_diag:
            w_out = _panel_ar_and_klm_sets(
                y_w, x_w, Z_w, W_w, entity_idx, time_idx, cov_canon, dk_bw,
                alpha, beta_h, se_h if se_h > 0.0 else 1.0,
                do_ar=do_ar, do_klm=do_klm,
            )
            mop_f_by_h[int(h)] = float(w_out["mop_f"])
            keff_by_h[int(h)] = float(w_out["mop_k_eff"])
            row_h.update(w_out)
            if do_ar:
                ar_type_by_h[int(h)] = str(w_out["ar_set_type"])
            if do_klm:
                klm_type_by_h[int(h)] = str(w_out["klm_set_type"])

        rows.append(row_h)

    res = LPResult(rows)
    if "h" in res.columns:
        res.index = res["h"]
    res.y_name = str(y)
    res.x_name = str(x)
    res.method = "panel_lp_iv"
    res.ci_level = 1.0 - alpha
    weak_hs = [
        int(h) for h, fv in fs_f_by_h.items() if np.isfinite(fv) and float(fv) < 10.0
    ]
    if cov_canon == "cluster":
        cov_summary = f"entity-clustered ({entity_level})"
    elif cov_canon == "twoway":
        cov_summary = f"two-way clustered ({entity_level}, {time_level})"
    else:
        cov_summary = f"Driscoll-Kraay ({time_level})"

    spec: dict[str, Any] = {
        "estimator": "panel_lp_iv",
        "method": "panel_lp_iv",
        "y_name": str(y),
        "x_name": str(x),
        "z_names": list(z_names),
        "controls": list(ctl),
        "n_lags": int(n_lags),
        "horizons": [int(h) for h in horizons_list],
        "estimand": "diff_from_t_minus_1",
        "outcome_formula": "y_{i,t+h} - y_{i,t-1}",
        "fixed_effects": ["entity", "time"],
        "entity_level": str(entity_level),
        "time_level": str(time_level),
        "cov_type": cov_canon,
        "cov_summary": cov_summary,
        "small_sample_correction": False,
        "alpha": float(alpha),
        "ci_level": float(1.0 - alpha),
        "interval_method": "normal_wald_plus_anderson_rubin" if do_ar else "normal_wald",
        "anderson_rubin": bool(do_ar),
        "kleibergen_lm": bool(do_klm),
        "n_obs_by_horizon": n_obs_by_h,
        "sample_start_by_horizon": sample_start_by_h,
        "sample_end_by_horizon": sample_end_by_h,
        "first_stage_f_by_horizon": fs_f_by_h,
        "weak_iv_horizons_10": weak_hs,
    }
    if do_weak_diag:
        spec["mop_f_by_horizon"] = mop_f_by_h
        spec["mop_k_eff_by_horizon"] = keff_by_h
    if do_ar:
        spec["ar_set_type_by_horizon"] = ar_type_by_h
    if do_klm:
        spec["klm_set_type_by_horizon"] = klm_type_by_h
    res._set_specification(spec)
    return res

"""Local-projection targets with joint time-series, 2SLS, panel, and Helmert-distributional covariance."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import warnings

import numpy as np
import pandas as pd

from puremacro._linalg import inv_xtx
from puremacro.inference._ols_helpers import ols_hac
from puremacro.lp._panel_helpers import as_panel_index
from puremacro.lp.panel_iv import _VALID_PANEL_COV, _demean_two_way, _panel_cross_meat
from .bridge import MomentTargets

__all__ = ["helmert_basis", "lp_moment_targets"]

# pandas 2.2 renamed the period-end offset aliases and pandas 3 removed the old
# spellings for offsets (DatetimeIndex) while still requiring them for Period.
_OFFSET_RENAMES = {
    "A": "YE", "Y": "YE", "Q": "QE", "M": "ME",
    "BA": "BYE", "BY": "BYE", "BQ": "BQE", "BM": "BME",
}


def _pandas_has_end_aliases() -> bool:
    try:
        pd.tseries.frequencies.to_offset("QE")
    except ValueError:
        return False
    return True


_HAS_END_ALIASES = _pandas_has_end_aliases()


def _expected_grid(index: pd.Index, frequency: str) -> pd.Index:
    """Regular grid of ``len(index)`` points from ``index[0]`` at the declared frequency."""
    if isinstance(index, pd.PeriodIndex):
        try:
            return pd.period_range(index[0], periods=len(index), freq=frequency)
        except (ValueError, AttributeError):
            raise ValueError(
                f"frequency {frequency!r} is not a pandas period alias; a PeriodIndex declares "
                "its frequency as 'Q', 'M', 'Y', ... (not 'QE'/'QS')"
            ) from None
    base, dash, anchor = frequency.partition("-")
    candidates = [frequency]
    if base.upper() in _OFFSET_RENAMES:
        candidates.append(_OFFSET_RENAMES[base.upper()] + dash + anchor)
    for candidate in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                return pd.date_range(
                    index[0],
                    periods=len(index),
                    freq=candidate,
                    unit=getattr(index, "unit", None),
                )
        except ValueError:
            continue
    hint = (
        "quarterly: 'Q'/'QE' quarter-end or 'QS' quarter-start; monthly: 'M'/'ME' or 'MS'"
        if _HAS_END_ALIASES
        else "quarterly: 'Q' quarter-end or 'QS' quarter-start; monthly: 'M' or 'MS'; "
        "the 'QE'/'ME'/'YE' spellings need pandas 2.2 or later"
    )
    raise ValueError(
        f"frequency {frequency!r} is not a pandas offset alias for a DatetimeIndex ({hint})"
    )


def helmert_basis(
    n_bins: int,
    weights: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Construct an orthonormal ``(B, B - 1)`` weighted Helmert contrast matrix ``H_w``.

    For positive bin weights ``w`` (default ``np.ones(B)``), ``H_w`` satisfies:
      1. ``H_w.T @ w == 0`` (every contrast is orthogonal to the adding-up constraint ``w' beta = 0``),
      2. ``H_w.T @ H_w == I_{B-1}`` (orthonormal columns),
      3. ``H_w @ H_w.T == I_B - (w @ w.T) / (w.T @ w)`` (exact adding-up projection).

    When ``weights`` is ``None`` or uniform ones, ``H_w`` coincides identically
    with the standard zero-sum Helmert basis of :mod:`puremacro.var.functional`.
    """
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 2:
        raise ValueError(f"helmert_basis: n_bins must be an integer >= 2; got {n_bins!r}")
    B = int(n_bins)
    if weights is None:
        w = np.ones(B, dtype=float)
    else:
        w = np.asarray(weights, dtype=float).reshape(-1)
        if w.size != B or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError(f"helmert_basis: weights must be {B} finite strictly positive numbers")

    H = np.zeros((B, B - 1), dtype=float)
    for k in range(1, B):
        W_k = float(np.sum(w[:k] ** 2))
        v = np.zeros(B, dtype=float)
        v[:k] = w[:k]
        v[k] = -W_k / float(w[k])
        H[:, k - 1] = v / float(np.linalg.norm(v))
    return H


def _bartlett_cov(scores: np.ndarray, bw: int) -> np.ndarray:
    cov = scores.T @ scores
    for lag in range(1, int(bw) + 1):
        if lag >= len(scores):
            break
        cross = scores[lag:].T @ scores[:-lag]
        cov = cov + (1.0 - lag / (bw + 1.0)) * (cross + cross.T)
    return 0.5 * (cov + cov.T)


def _parse_iv_arg(iv: str | Sequence[str] | None) -> tuple[str, ...]:
    if iv is None:
        return ()
    if isinstance(iv, str):
        if not iv.strip():
            raise ValueError("iv instrument name must be a nonempty string")
        return (iv,)
    if isinstance(iv, Sequence):
        out = tuple(iv)
        if not out or any(not isinstance(z, str) or not z.strip() for z in out):
            raise ValueError("iv must name at least one nonempty instrument column")
        if len(set(out)) != len(out):
            raise ValueError("iv instrument names must be distinct")
        return out
    raise ValueError("iv must be a column name or sequence of column names")


def _parse_panel_arg(panel: bool | Mapping[str, Any] | None) -> dict[str, Any] | None:
    if panel is None or panel is False:
        return None
    if panel is True:
        return {
            "entity_level": "code",
            "time_level": "date",
            "unit_col": None,
            "time_col": None,
            "cov_type": "driscoll_kraay",
        }
    if not isinstance(panel, Mapping):
        raise ValueError("panel must be bool or a configuration mapping")
    allowed = {"entity_level", "time_level", "unit_col", "time_col", "cov_type"}
    unknown = set(panel) - allowed
    if unknown:
        raise ValueError(f"unknown panel option(s): {sorted(unknown)}")
    cov_raw = str(panel.get("cov_type", "driscoll_kraay")).strip().lower().replace("-", "_")
    if cov_raw not in _VALID_PANEL_COV:
        raise ValueError(
            f"panel cov_type {panel.get('cov_type')!r} must be 'driscoll_kraay', 'cluster', or 'twoway'"
        )
    return {
        "entity_level": str(panel.get("entity_level", "code")),
        "time_level": str(panel.get("time_level", "date")),
        "unit_col": panel.get("unit_col"),
        "time_col": panel.get("time_col"),
        "cov_type": _VALID_PANEL_COV[cov_raw],
    }


def _parse_distributional_arg(
    distributional: bool | Mapping[str, Any] | None,
    n_responses: int,
) -> dict[str, Any] | None:
    if distributional is None or distributional is False:
        return None
    if n_responses < 2:
        raise ValueError("distributional lp_moment_targets requires at least 2 bin response columns")
    if distributional is True:
        cfg: Mapping[str, Any] = {}
    elif isinstance(distributional, Mapping):
        allowed = {"distribution_type", "bin_weights", "enforce_adding_up", "rank_rtol"}
        unknown = set(distributional) - allowed
        if unknown:
            raise ValueError(f"unknown distributional option(s): {sorted(unknown)}")
        cfg = distributional
    else:
        raise ValueError("distributional must be bool or a configuration mapping")

    dtype = str(cfg.get("distribution_type", "shares")).strip().lower()
    if dtype not in ("shares", "density", "quantiles"):
        raise ValueError("distribution_type must be 'shares', 'density', or 'quantiles'")
    enforce = bool(cfg.get("enforce_adding_up", dtype in ("shares", "density")))
    w_raw = cfg.get("bin_weights")
    if w_raw is None:
        w = np.ones(n_responses, dtype=float)
    else:
        w = np.asarray(w_raw, dtype=float).reshape(-1)
        if w.size != n_responses or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError(f"bin_weights must contain {n_responses} finite positive weights")
    rank_rtol = float(cfg.get("rank_rtol", 1e-10))
    if not np.isfinite(rank_rtol) or not (0.0 < rank_rtol < 1.0):
        raise ValueError("rank_rtol must lie in (0, 1)")
    return {
        "distribution_type": dtype,
        "bin_weights": w,
        "enforce_adding_up": enforce,
        "rank_rtol": rank_rtol,
    }


def _apply_helmert_projection(
    raw_estimates: np.ndarray,
    raw_covariance: np.ndarray,
    responses: tuple[str, ...],
    horizons: tuple[int, ...],
    shock: str,
    shock_sz: float,
    shock_unit: str,
    response_units: Mapping[str, str],
    dist_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...], dict[str, Any]]:
    """Project stacked ``(response-major or horizon-major)`` distributional LP moments onto full-rank SPD Helmert contrasts.

    ``raw_estimates`` is ordered response-major ``[b_0(h_0..h_{K-1}), ..., b_{B-1}(h_0..h_{K-1})]``
    of length ``B * K``. At each horizon ``h_m``, the ``B`` bin responses satisfy the adding-up
    identity ``w' beta_{h_m} = 0``, giving rank ``B - 1``. Projecting each horizon's ``B``-vector
    through the orthonormal weighted Helmert contrast matrix ``H_w`` of shape ``(B, B - 1)`` yields
    ``K * (B - 1)`` unconstrained full-rank SPD moments for :func:`fit_structural`.
    """
    B = len(responses)
    K = len(horizons)
    w = dist_cfg["bin_weights"]
    dtype = dist_cfg["distribution_type"]
    enforce = dist_cfg["enforce_adding_up"] and dtype in ("shares", "density")
    rank_rtol = dist_cfg["rank_rtol"]

    # Reorder raw response-major (B, K) -> horizon-major (K, B) so each horizon block is contiguous
    perm: list[int] = []
    for m_idx in range(K):
        for b_idx in range(B):
            perm.append(b_idx * K + m_idx)
    est_hm = raw_estimates[perm]
    cov_hm = raw_covariance[np.ix_(perm, perm)]

    if not enforce:
        labels_raw = tuple(f"{responses[b]}:{shock}:h={horizons[m]}" for m in range(K) for b in range(B))
        units_raw = tuple(
            f"{response_units[responses[b]]} per {shock_sz:g} {shock_unit} innovation"
            for m in range(K)
            for b in range(B)
        )
        return est_hm, cov_hm, labels_raw, units_raw, {
            "distributional_projection": "identity",
            "distribution_type": dtype,
            "bin_names": responses,
            "bin_weights": w,
            "full_bin_estimates": est_hm,
            "full_bin_covariance": cov_hm,
            "projection_matrix": np.eye(K * B, dtype=float),
        }

    H_w = helmert_basis(B, weights=w)  # (B, B - 1)
    M_w = H_w @ H_w.T                  # (B, B) exact adding-up projector

    # Adding-up-projected full B-bin estimates & singular PSD covariance (stored in metadata)
    P_add_full = np.kron(np.eye(K, dtype=float), M_w)
    full_bin_est = P_add_full @ est_hm
    full_bin_cov = 0.5 * (P_add_full @ cov_hm @ P_add_full.T + (P_add_full @ cov_hm @ P_add_full.T).T)

    # Orthonormal Helmert contrast reduction: P_helm has shape (K * (B - 1), K * B)
    P_helm = np.kron(np.eye(K, dtype=float), H_w.T)
    contrast_est = P_helm @ est_hm
    contrast_cov = 0.5 * (P_helm @ cov_hm @ P_helm.T + (P_helm @ cov_hm @ P_helm.T).T)

    unit_first = response_units[responses[0]]
    contrast_labels_list: list[str] = []
    contrast_units_list: list[str] = []
    for h_val in horizons:
        for c_idx in range(1, B):
            contrast_labels_list.append(f"helmert_{c_idx}:{shock}:h={h_val}")
            contrast_units_list.append(f"{unit_first} contrast per {shock_sz:g} {shock_unit} innovation")

    # Rank-awareness check: if additional empirical collinearity exists beyond adding-up,
    # project onto active orthonormal eigenspace above rank_rtol (when full rank K*(B-1) holds,
    # keeps the exact canonical Helmert basis untouched!).
    eigvals, eigvecs = np.linalg.eigh(contrast_cov)
    max_eig = float(np.max(eigvals)) if eigvals.size else 0.0
    if max_eig <= 0.0:
        raise np.linalg.LinAlgError("distributional lp_moment_targets covariance is identically zero")
    active = eigvals > rank_rtol * max_eig
    n_active = int(np.sum(active))
    if n_active < contrast_est.size:
        U_act = eigvecs[:, active]  # (K*(B-1), n_active)
        P_total = U_act.T @ P_helm
        red_est = U_act.T @ contrast_est
        red_cov = 0.5 * (U_act.T @ contrast_cov @ U_act + (U_act.T @ contrast_cov @ U_act).T)
        red_labels = tuple(f"helmert_pc_{r + 1}:{shock}" for r in range(n_active))
        red_units = tuple(
            f"{unit_first} contrast per {shock_sz:g} {shock_unit} innovation"
            for _ in range(n_active)
        )
        return red_est, red_cov, red_labels, red_units, {
            "distributional_projection": "helmert_rank_reduced",
            "distribution_type": dtype,
            "bin_names": responses,
            "bin_weights": w,
            "helmert_basis": H_w,
            "projection_matrix": P_total,
            "response_major_to_horizon_major_perm": tuple(perm),
            "full_bin_estimates": full_bin_est,
            "full_bin_covariance": full_bin_cov,
            "retained_rank": n_active,
        }

    return contrast_est, contrast_cov, tuple(contrast_labels_list), tuple(contrast_units_list), {
        "distributional_projection": "helmert",
        "distribution_type": dtype,
        "bin_names": responses,
        "bin_weights": w,
        "helmert_basis": H_w,
        "projection_matrix": P_helm,
        "response_major_to_horizon_major_perm": tuple(perm),
        "full_bin_estimates": full_bin_est,
        "full_bin_covariance": full_bin_cov,
        "retained_rank": int(contrast_est.size),
    }


def lp_moment_targets(
    data: pd.DataFrame,
    *,
    responses: Sequence[str],
    shock: str,
    horizons: Sequence[int],
    response_units: Mapping[str, str],
    shock_unit: str,
    frequency: str,
    lags: int = 2,
    controls: Sequence[str] = (),
    bandwidth: int | None = None,
    shock_size: float = 1.0,
    iv: str | Sequence[str] | None = None,
    panel: bool | Mapping[str, Any] | None = None,
    distributional: bool | Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> MomentTargets:
    """Estimate LP responses and their full cross-response/horizon covariance.

    Supports four composable empirical specifications:
      1. **Baseline Time-Series OLS-HAC LP** (``iv=None, panel=None, distributional=None``).
      2. **Instrumental-Variables 2SLS LP** (``iv="z"`` or ``iv=["z1", "z2"]``):
         uses exact 2SLS influence-function scores aligned across responses and horizons.
      3. **Two-Way Fixed-Effects Panel LP / Panel LP-IV** (``panel=True`` or
         ``panel={"entity_level": ..., "time_level": ..., "cov_type": "driscoll_kraay" | "cluster" | "twoway"}``).
      4. **Distributional Adding-Up Bin LPs** (``distributional=True`` or mapping):
         projects ``B``-bin adding-up share/density responses onto an orthonormal
         ``(B - 1)``-dimensional weighted Helmert contrast basis per horizon so
         the resulting :class:`MomentTargets` covariance is strictly full-rank SPD
         for :func:`~puremacro.structural.bridge.fit_structural`.
    """
    if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
        raise ValueError("data must be a nonempty DataFrame with unique columns")
    if isinstance(responses, str) or isinstance(controls, str):
        raise ValueError("responses and controls must be sequences of column names")
    responses_tup = tuple(responses)
    controls_tup = tuple(controls)
    iv_tup = _parse_iv_arg(iv)
    panel_cfg = _parse_panel_arg(panel)
    dist_cfg = _parse_distributional_arg(distributional, len(responses_tup) if responses_tup else 2)

    names = responses_tup + (shock,) + controls_tup + iv_tup
    if not responses_tup or any(not isinstance(x, str) or not x.strip() for x in names):
        raise ValueError("responses, shock, controls and iv require nonempty column names")
    if len(set(names)) != len(names):
        raise ValueError("responses, shock, controls and iv must be distinct")
    if not isinstance(response_units, Mapping) or set(response_units) != set(responses_tup):
        raise ValueError("response_units must specify exactly the response columns")
    if any(
        not isinstance(x, str) or not x.strip()
        for x in (*response_units.values(), shock_unit, frequency)
    ):
        raise ValueError("response units, shock_unit and frequency must be explicit nonempty strings")
    if not isinstance(lags, (int, np.integer)) or isinstance(lags, (bool, np.bool_)) or lags < 0:
        raise ValueError("lags must be a nonnegative integer")
    horizons_tup = tuple(int(h) for h in horizons) if all(
        isinstance(h, (int, np.integer)) and not isinstance(h, (bool, np.bool_)) for h in horizons
    ) else ()
    if (
        not horizons
        or not horizons_tup
        or any(h < 0 for h in horizons_tup)
    ):
        raise ValueError("horizons must contain nonnegative integers")
    if len(set(horizons_tup)) != len(horizons_tup):
        raise ValueError("horizons must be unique")

    if not np.isscalar(shock_size) or np.iscomplexobj(shock_size) or isinstance(shock_size, (str, bytes)):
        raise ValueError("shock_size must be a finite nonzero real scalar")
    try:
        shock_sz = float(shock_size)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("shock_size must be a finite nonzero real scalar") from None
    if not np.isfinite(shock_sz) or shock_sz == 0.0:
        raise ValueError("shock_size must be a finite nonzero real scalar")

    # ------------------------------------------------------------------
    # Branch A: Panel LP / Panel LP-IV (and optional Distributional)
    # ------------------------------------------------------------------
    if panel_cfg is not None:
        df_panel, ent_lvl, tim_lvl = as_panel_index(
            data,
            entity_level=panel_cfg["entity_level"],
            time_level=panel_cfg["time_level"],
            unit_col=panel_cfg["unit_col"],
            time_col=panel_cfg["time_col"],
            func="lp_moment_targets",
        )
        missing_p = set(names) - set(df_panel.columns)
        if missing_p:
            raise ValueError(f"data lack required columns: {sorted(missing_p)}")
        if df_panel.index.has_duplicates:
            raise ValueError("panel index contains duplicate (entity, time) observations")
        if np.iscomplexobj(df_panel.loc[:, list(names)].to_numpy()):
            raise ValueError("LP inputs must be real")
        vals_p = df_panel.loc[:, list(names)].to_numpy(dtype=float)
        if not np.isfinite(vals_p).all():
            raise ValueError("LP inputs must be finite; do not silently drop or compress missing periods")

        df_work = df_panel.loc[:, list(names)].copy().sort_index()
        df_work.index = df_work.index.set_names([ent_lvl, tim_lvl])
        unique_times = pd.Index(df_work.index.get_level_values(tim_lvl).unique()).sort_values()
        n_periods = len(unique_times)
        if isinstance(unique_times, (pd.PeriodIndex, pd.DatetimeIndex)) and n_periods > 1:
            if not unique_times.equals(_expected_grid(unique_times, frequency)):
                raise ValueError(f"{type(unique_times).__name__} must be consecutive at the declared frequency")

        bw = max(horizons_tup) + 1 if bandwidth is None else bandwidth
        if not isinstance(bw, (int, np.integer)) or isinstance(bw, (bool, np.bool_)) or bw < 0 or bw >= n_periods:
            raise ValueError("bandwidth must be a nonnegative integer less than the time dimension")

        grouped = df_work.groupby(level=ent_lvl)
        for lag in range(1, int(lags) + 1):
            df_work[f"__shock_L{lag}__"] = grouped[shock].shift(lag)
            for c in controls_tup:
                df_work[f"__ctl_{c}_L{lag}__"] = grouped[c].shift(lag)
            if dist_cfg is None:
                for resp in responses_tup:
                    df_work[f"__resp_{resp}_L{lag}__"] = grouped[resp].shift(lag)

        n_rows_total = len(df_work)
        row_pos_map = {idx_key: pos for pos, idx_key in enumerate(df_work.index)}
        n_raw_moments = len(responses_tup) * len(horizons_tup)
        panel_scores = np.zeros((n_rows_total, n_raw_moments), dtype=float)
        estimates_p: list[float] = []
        labels_p: list[str] = []
        units_p: list[str] = []
        n_obs_p: list[int] = []

        for resp in responses_tup:
            exog_cols_p: list[str] = []
            for lag in range(1, int(lags) + 1):
                exog_cols_p.append(f"__shock_L{lag}__")
                if dist_cfg is None:
                    exog_cols_p.append(f"__resp_{resp}_L{lag}__")
                for c in controls_tup:
                    exog_cols_p.append(f"__ctl_{c}_L{lag}__")
            exog_cols_p.extend(controls_tup)

            for h in horizons_tup:
                dy_col = f"__dy_{resp}_h{h}__"
                df_work[dy_col] = grouped[resp].shift(-h) - grouped[resp].shift(1)
                sub_cols = list(dict.fromkeys([dy_col, shock, *iv_tup, *exog_cols_p]))
                sub = df_work[sub_cols].dropna()
                n_sub = len(sub)
                if n_sub <= max(1, len(iv_tup)) + len(exog_cols_p):
                    raise ValueError("not enough observations for the requested panel LP design/horizon")

                ent_sub = sub.index.get_level_values(ent_lvl).to_numpy()
                tim_sub = sub.index.get_level_values(tim_lvl).to_numpy()
                dm = _demean_two_way(sub.to_numpy(dtype=float), ent_sub, tim_sub)
                cpos = {c: idx for idx, c in enumerate(sub_cols)}
                y_w = dm[:, cpos[dy_col]]
                x_w = dm[:, cpos[shock]]
                W_w = (
                    np.column_stack([dm[:, cpos[ec]] for ec in exog_cols_p])
                    if exog_cols_p
                    else np.empty((n_sub, 0), dtype=float)
                )

                if iv_tup:
                    Z_w = np.column_stack([dm[:, cpos[zn]] for zn in iv_tup])
                    M_fs = np.column_stack([Z_w, W_w])
                    Mf_inv = inv_xtx(M_fs, name="lp_moment_targets (panel first stage)")
                    x_hat_w = M_fs @ (Mf_inv @ (M_fs.T @ x_w))
                    X_hat = np.column_stack([x_hat_w, W_w])
                    X_act = np.column_stack([x_w, W_w])
                    bread_p = inv_xtx(X_hat, name="lp_moment_targets (panel 2SLS)")
                    beta_vec = bread_p @ (X_hat.T @ y_w)
                    resid_w = y_w - X_act @ beta_vec
                    score_vec = (X_hat @ bread_p[:, 0]) * resid_w * shock_sz
                else:
                    X_ols = np.column_stack([x_w, W_w])
                    bread_p = inv_xtx(X_ols, name="lp_moment_targets (panel OLS)")
                    beta_vec = bread_p @ (X_ols.T @ y_w)
                    resid_w = y_w - X_ols @ beta_vec
                    score_vec = (X_ols @ bread_p[:, 0]) * resid_w * shock_sz

                j_idx = len(estimates_p)
                r_positions = np.array([row_pos_map[k] for k in sub.index], dtype=int)
                panel_scores[r_positions, j_idx] = score_vec
                estimates_p.append(float(beta_vec[0]) * shock_sz)
                labels_p.append(f"{resp}:{shock}:h={h}")
                units_p.append(f"{response_units[resp]} per {shock_sz:g} {shock_unit} innovation")
                n_obs_p.append(n_sub)

        all_ent = df_work.index.get_level_values(ent_lvl).to_numpy()
        all_tim = df_work.index.get_level_values(tim_lvl).to_numpy()
        cov_p = _panel_cross_meat(
            panel_scores, panel_scores, all_ent, all_tim, panel_cfg["cov_type"], int(bw)
        )
        est_arr_p = np.asarray(estimates_p, dtype=float)
        final_labels_p = tuple(labels_p)
        final_units_p = tuple(units_p)

        meta_p = dict(metadata or {})
        est_tag = "panel_lp_iv_joint" if iv_tup else "panel_lp_joint"
        id_note = (
            f"2SLS panel IV using excluded instruments {iv_tup}"
            if iv_tup
            else "shock exogenous conditional on two-way fixed effects and declared regressors"
        )
        if dist_cfg is not None:
            est_arr_p, cov_p, final_labels_p, final_units_p, d_meta = _apply_helmert_projection(
                est_arr_p, cov_p, responses_tup, horizons_tup, shock, shock_sz, shock_unit, response_units, dist_cfg
            )
            meta_p.update(d_meta)
            est_tag += "_helmert_distributional"

        meta_p.update({
            "estimator": est_tag,
            "responses": responses_tup,
            "shock": shock,
            "iv": iv_tup if iv_tup else None,
            "horizons": horizons_tup,
            "lags": int(lags),
            "controls": controls_tup,
            "bandwidth": int(bw),
            "panel_cov_type": panel_cfg["cov_type"],
            "entity_level": ent_lvl,
            "time_level": tim_lvl,
            "small_sample_correction": False,
            "frequency": frequency,
            "shock_unit": shock_unit,
            "shock_size": float(shock_sz),
            "response_units": dict(response_units),
            "n_observations": tuple(n_obs_p),
            "sample_start": str(unique_times[0]),
            "sample_end": str(unique_times[-1]),
            "dependent_variable": "y[i, t+h] - y[i, t-1]",
            "covariance_scale": "empirical_estimator",
            "identification_assumption": id_note,
        })
        return MomentTargets(est_arr_p, cov_p, final_labels_p, units=final_units_p, metadata=meta_p)

    # ------------------------------------------------------------------
    # Branch B: Time-Series OLS / 2SLS (and optional Distributional)
    # ------------------------------------------------------------------
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("data index must be unique and increasing")
    if isinstance(data.index, (pd.PeriodIndex, pd.DatetimeIndex)) and len(data) > 1:
        if not data.index.equals(_expected_grid(data.index, frequency)):
            raise ValueError(f"{type(data.index).__name__} must be consecutive at the declared frequency")
    bw = max(horizons_tup) + 1 if bandwidth is None else bandwidth
    if not isinstance(bw, (int, np.integer)) or isinstance(bw, (bool, np.bool_)) or bw < 0 or bw >= len(data):
        raise ValueError("bandwidth must be a nonnegative integer less than the sample length")
    missing = set(names) - set(data.columns)
    if missing:
        raise ValueError(f"data lack required columns: {sorted(missing)}")
    if np.iscomplexobj(data.loc[:, list(names)].to_numpy()):
        raise ValueError("LP inputs must be real")
    values = data.loc[:, list(names)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("LP inputs must be finite; do not silently drop or compress missing periods")

    n = len(data)
    scores = np.zeros((n, len(responses_tup) * len(horizons_tup)), dtype=float)
    estimates: list[float] = []
    labels: list[str] = []
    units: list[str] = []
    n_obs: list[int] = []
    shock_values = data[shock].to_numpy(dtype=float)
    first = max(1, int(lags))

    for response in responses_tup:
        y = data[response].to_numpy(dtype=float)
        for h in horizons_tup:
            t = np.arange(first, n - h)
            ctl_cols_list: list[np.ndarray] = [np.ones(len(t), dtype=float)]
            for lag in range(1, int(lags) + 1):
                ctl_cols_list.append(shock_values[t - lag])
                # In distributional LP (estimate_distributional_lp), all bins share a
                # common RHS matrix without bin-specific own-lags so adding-up holds exactly!
                if dist_cfg is None:
                    ctl_cols_list.append(y[t - lag])
                for c in controls_tup:
                    ctl_cols_list.append(data[c].to_numpy(dtype=float)[t - lag])
            for c in controls_tup:
                ctl_cols_list.append(data[c].to_numpy(dtype=float)[t])

            dy = y[t + h] - y[t - 1]

            if iv_tup:
                W_ctl = np.column_stack(ctl_cols_list)
                Z_mat = np.column_stack([data[zn].to_numpy(dtype=float)[t] for zn in iv_tup])
                M_fs = np.column_stack([W_ctl, Z_mat])
                if len(t) <= M_fs.shape[1] or int(bw) >= len(t):
                    raise ValueError("not enough observations for the requested LP-IV design/horizon/bandwidth")
                Mf_inv = inv_xtx(M_fs, name="lp_moment_targets (first stage)")
                x_hat = M_fs @ (Mf_inv @ (M_fs.T @ shock_values[t]))
                X_hat = np.column_stack([ctl_cols_list[0], x_hat, *ctl_cols_list[1:]])
                X_act = np.column_stack([ctl_cols_list[0], shock_values[t], *ctl_cols_list[1:]])
                bread = inv_xtx(X_hat, name="lp_moment_targets (2SLS)")
                beta_2sls = bread @ (X_hat.T @ dy)
                resid_2sls = dy - X_act @ beta_2sls
                j = len(estimates)
                scores[t, j] = (X_hat @ bread[:, 1]) * resid_2sls * shock_sz
                estimates.append(float(beta_2sls[1]) * shock_sz)
            else:
                x = np.column_stack([ctl_cols_list[0], shock_values[t], *ctl_cols_list[1:]])
                if len(t) <= x.shape[1] or int(bw) >= len(t):
                    raise ValueError("not enough observations for the requested LP design/horizon/bandwidth")
                fit = ols_hac(dy, x, lags=int(bw))
                bread = inv_xtx(x, name="lp_moment_targets")
                j = len(estimates)
                scores[t, j] = (x @ bread[:, 1]) * fit["residuals"] * shock_sz
                estimates.append(float(fit["beta"][1]) * shock_sz)

            labels.append(f"{response}:{shock}:h={h}")
            units.append(f"{response_units[response]} per {shock_sz:g} {shock_unit} innovation")
            n_obs.append(len(t))

    covariance = _bartlett_cov(scores, int(bw))
    est_arr = np.asarray(estimates, dtype=float)
    final_labels = tuple(labels)
    final_units = tuple(units)

    meta = dict(metadata or {})
    est_name = "local_projection_iv_joint_hac" if iv_tup else "local_projection_joint_hac"
    id_assum = (
        f"2SLS instrumental-variables identification using excluded instruments {iv_tup}"
        if iv_tup
        else "shock exogenous conditional on the declared regressors"
    )
    if dist_cfg is not None:
        est_arr, covariance, final_labels, final_units, d_meta = _apply_helmert_projection(
            est_arr, covariance, responses_tup, horizons_tup, shock, shock_sz, shock_unit, response_units, dist_cfg
        )
        meta.update(d_meta)
        est_name += "_helmert_distributional"

    meta.update({
        "estimator": est_name,
        "responses": responses_tup,
        "shock": shock,
        "horizons": horizons_tup,
        "lags": int(lags),
        "controls": controls_tup,
        "bandwidth": int(bw),
        "kernel": "Bartlett",
        "small_sample_correction": False,
        "frequency": frequency,
        "shock_unit": shock_unit,
        "shock_size": float(shock_sz),
        "response_units": dict(response_units),
        "n_observations": tuple(n_obs),
        "sample_start": str(data.index[0]),
        "sample_end": str(data.index[-1]),
        "dependent_variable": "y[t+h] - y[t-1]",
        "covariance_scale": "empirical_estimator",
        "identification_assumption": id_assum,
        "scope": "stationary/equally-spaced time-series LP; HAC asymptotic covariance, not weak-IV or uniform-inference correction",
    })
    if iv_tup:
        meta["iv"] = iv_tup
    return MomentTargets(est_arr, covariance, final_labels, units=final_units, metadata=meta)

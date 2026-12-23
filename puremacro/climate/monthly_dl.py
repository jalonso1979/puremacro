"""Monthly distributed-lag estimator for climate-shock analysis.

Two modes:
- Single-region (``region_col=None``): OLS with HC1 SE.
- Panel (``region_col`` set): OLS with cluster-robust SE by region.

Model:
    y_t = α + Σ_k Σ_s β_k^s · shock_s_{t-k}
          + month_FE (optional) + year_FE (optional)
          + region_FE (panel mode) + ε_t

The wide kwarg set lets country pipelines parameterise shock and
response columns without rewriting the estimator.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .._linalg import scaled_pinv_xtx
from ..lp._panel_helpers import _numbered_by_steps, period_numbers


def _month_numbers(year: pd.Series, month: pd.Series) -> np.ndarray:
    """Consecutive numbers for (year, month) pairs; months may be 1-12 or quarters 1-4."""
    y, m = year.to_numpy(dtype=float), month.to_numpy(dtype=float)
    per_year = 4 if m.size and m.max() <= 4 and len(np.unique(y)) > 1 else 12
    values, inverse = np.unique(per_year * y + m, return_inverse=True)
    return _numbered_by_steps(values)[inverse]


def _add_period_lags(
    df: pd.DataFrame,
    *,
    cols: Sequence[str],
    n_lags: int,
    group: pd.Series | None,
    numbers: np.ndarray,
) -> pd.DataFrame:
    """Add lag columns to ``df`` by looking up the period ``k`` steps earlier."""
    units = np.zeros(len(df), dtype=int) if group is None else pd.factorize(group)[0]
    here = pd.MultiIndex.from_arrays([units, numbers])
    if here.has_duplicates:
        raise ValueError(
            "monthly lags: duplicated rows for the same period (and group); "
            "aggregate them before building lags"
        )
    for k in range(1, n_lags + 1):
        pos = here.get_indexer(pd.MultiIndex.from_arrays([units, numbers - k]))
        for col in cols:
            lagged = df[col].to_numpy(dtype=float)[pos]
            df[f"{col}_lag{k}"] = np.where(pos >= 0, lagged, np.nan)
    return df


def make_dl_lags(
    df: pd.DataFrame,
    *,
    cols: Sequence[str],
    n_lags: int,
    sort_by: Sequence[str],
) -> pd.DataFrame:
    """Add ``{col}_lag1..{col}_lag{n_lags}`` columns to a copy of df.

    ``sort_by`` names the time column, ``[group, time]`` or ``[group, year, month]``.
    With two or more names the first one is the group key and lags are taken within
    each group. A lag is one period, not one row: when the period ``k`` steps earlier
    is absent, the lag is NaN. The usual step between the dates of the whole frame is
    one period. A row without a time label raises ``ValueError``, and so do two rows
    for the same period of a group.

    Returns a copy of df, sorted by ``sort_by``, with the lag columns added.
    """
    keys = list(sort_by)
    if not 1 <= len(keys) <= 3:
        raise ValueError(
            "make_dl_lags: sort_by must be [time], [group, time] or [group, year, month]; "
            f"got {keys!r}"
        )
    out = df.sort_values(keys).copy()
    if len(keys) == 3:
        if out[keys[1:]].isna().any(axis=None):
            raise ValueError("make_dl_lags: the year or month column has missing values")
        numbers = _month_numbers(out[keys[1]], out[keys[2]])
    else:
        numbers = period_numbers(out[keys[-1]])
    return _add_period_lags(
        out, cols=cols, n_lags=n_lags, group=out[keys[0]] if len(keys) > 1 else None,
        numbers=numbers)


def _hc1_sandwich(X: np.ndarray, residuals: np.ndarray, XtX_inv: np.ndarray) -> np.ndarray:
    """HC1 heteroskedasticity-robust covariance."""
    n, k = X.shape
    Xe = X * residuals[:, None]
    meat = Xe.T @ Xe
    return (n / max(n - k, 1)) * XtX_inv @ meat @ XtX_inv


def _design_matrix(
    df: pd.DataFrame,
    *,
    shock_cols: Sequence[str],
    n_lags: int,
    add_month_fe: bool,
    add_year_fe: bool,
    region_col: str | None,
    panel_fe: str,
    month_col: str,
    year_col: str,
) -> tuple[np.ndarray, dict[str, slice]]:
    """Build the regression design matrix and a mapping
    ``{shock_col: slice_into_beta}`` so the estimator can extract each
    shock's coefficient block.
    """
    n = len(df)
    blocks: list[np.ndarray] = [np.ones((n, 1))]  # intercept
    col_slices: dict[str, slice] = {}
    offset = 1  # start past intercept
    for shock in shock_cols:
        cols_for_shock = [shock] + [f"{shock}_lag{k}" for k in range(1, n_lags + 1)]
        block = df[cols_for_shock].to_numpy(dtype=float)
        blocks.append(block)
        col_slices[shock] = slice(offset, offset + block.shape[1])
        offset += block.shape[1]
    # Fixed effects
    if region_col is not None:
        if panel_fe == "region_month":
            rm_key = (
                df[region_col].astype(str) + "_" + df[month_col].astype(int).astype(str)
            )
            rm = pd.get_dummies(rm_key, drop_first=True, dtype=float).to_numpy()
            blocks.append(rm)
        elif panel_fe == "region":
            r = pd.get_dummies(df[region_col], drop_first=True, dtype=float).to_numpy()
            blocks.append(r)
        else:
            raise ValueError(
                f"monthly_dl: panel_fe must be 'region_month' or 'region', got {panel_fe!r}"
            )
        if add_month_fe and panel_fe == "region":
            md = pd.get_dummies(df[month_col].astype(int), prefix="m",
                                drop_first=True, dtype=float).to_numpy()
            blocks.append(md)
    else:
        if add_month_fe:
            md = pd.get_dummies(df[month_col].astype(int), prefix="m",
                                drop_first=True, dtype=float).to_numpy()
            blocks.append(md)
    if add_year_fe:
        yd = pd.get_dummies(df[year_col].astype(int), prefix="y",
                            drop_first=True, dtype=float).to_numpy()
        blocks.append(yd)
    X = np.hstack(blocks)
    return X, col_slices


def monthly_dl(
    df: pd.DataFrame,
    *,
    shock_cols: Sequence[str] = ("cdd", "hdd"),
    response_col: str = "log_births",
    n_lags: int = 12,
    add_month_fe: bool = True,
    add_year_fe: bool = True,
    region_col: str | None = None,
    panel_fe: str = "region_month",
    month_col: str = "calendar_month",
    year_col: str = "year",
) -> dict:
    """Estimate the distributed-lag model.

    A lag is one month (or the usual step between the dates, if the data are not
    monthly). An observation whose lags are absent or NaN is dropped.

    Returns dict with per-shock coefficient arrays + SEs, R², n_obs,
    and a ``biological_benchmark`` field (sum of first shock's betas),
    kept for backward compatibility.
    """
    # 1. Build lags within regions if panel; else globally. Lags are in periods.
    sort_by = [region_col, year_col, month_col] if region_col else [year_col, month_col]
    dated = df.dropna(subset=sort_by).sort_values(sort_by).copy()
    df_lagged = _add_period_lags(
        dated, cols=list(shock_cols), n_lags=n_lags,
        group=dated[region_col] if region_col else None,
        numbers=_month_numbers(dated[year_col], dated[month_col]))
    needed_cols = [response_col, month_col, year_col]
    if region_col is not None:
        needed_cols.append(region_col)
    for shock in shock_cols:
        needed_cols.append(shock)
        for k in range(1, n_lags + 1):
            needed_cols.append(f"{shock}_lag{k}")
    data = df_lagged[needed_cols].dropna()
    if data.empty:
        raise ValueError("monthly_dl: no observations after dropna")
    if n_lags >= len(data):
        raise ValueError(
            f"monthly_dl: n_lags={n_lags} exceeds usable T={len(data)} after lag construction"
        )
    # 2. Design matrix.
    X, col_slices = _design_matrix(
        data, shock_cols=shock_cols, n_lags=n_lags,
        add_month_fe=add_month_fe, add_year_fe=add_year_fe,
        region_col=region_col, panel_fe=panel_fe,
        month_col=month_col, year_col=year_col,
    )
    y = data[response_col].to_numpy(dtype=float)
    n, k = X.shape
    # 3. OLS via pinv (rank-tolerant).
    XtX_inv = scaled_pinv_xtx(X)
    beta = XtX_inv @ X.T @ y
    residuals = y - X @ beta
    # 4. SE: HC1 for single-region; cluster-by-region for panel.
    if region_col is None:
        V = _hc1_sandwich(X, residuals, XtX_inv)
    else:
        regions = data[region_col].to_numpy()
        unique_regions = np.unique(regions)
        G = len(unique_regions)
        meat = np.zeros((k, k))
        for region in unique_regions:
            mask = regions == region
            score_g = X[mask].T @ residuals[mask]
            meat += np.outer(score_g, score_g)
        correction = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
        V = correction * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    # 5. Compose return dict.
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    out: dict = {
        "r_squared": float(r_squared),
        "n_obs": int(n),
    }
    if region_col is not None:
        out["n_regions"] = int(len(np.unique(data[region_col])))
    first_shock_sum: float | None = None
    for shock in shock_cols:
        sl = col_slices[shock]
        out[f"{shock}_betas"] = beta[sl].tolist()
        out[f"{shock}_ses"] = se[sl].tolist()
        if first_shock_sum is None:
            first_shock_sum = float(sum(beta[sl]))
    out["biological_benchmark"] = float(first_shock_sum) if first_shock_sum is not None else 0.0
    return out


__all__ = ["monthly_dl", "make_dl_lags"]

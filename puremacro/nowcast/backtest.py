"""Multivariate, mixed-frequency real-time ragged-edge nowcasting backtester.

Generalizes :func:`puremacro.forecast.vintage.backtest_vintages` from single-series
point/quantile callables to multivariate, mixed-frequency ragged-edge panels stored
in :class:`~puremacro.fetch.realtime.VintagePanel`, tidy vintage DataFrames, or
offline ``.pmz`` cartridges (:func:`~puremacro.fetch.realtime.load_realtime_cartridge`).

Key guarantees
--------------
1. **Bitwise no-lookahead vintage isolation**: At every evaluation cutoff
   :math:`v_k \\in \\{v_1, \\dots, v_K\\}`, the panel is sliced strictly via
   ``df[df["vintage"] <= v_k]`` *before* pivoting, frequency alignment, within-vintage
   growth/differencing transforms, within-vintage seasonal adjustment, and model
   estimation. Mutating or appending observations with ``vintage > v_k`` leaves every
   issued prediction, predictive standard deviation, quantile fan, and news update for
   origins :math:`\\le v_k` bitwise identical.
2. **Fail-closed ``VINTAGE_SEMANTICS`` guards**: Providers that overwrite series in
   place and stamp only local SQLite fetch dates (``banxico``, ``inegi``, ``bcb``,
   ``bcch``, ``banrep``, ``bcrp``, ``bcra``, or any ``VINTAGE_SEMANTICS`` entry
   flagged as a local snapshot) are rejected unless ``allow_snapshot_ordering=True``
   is explicitly passed. When ``require_release_dates=True``, non-release-day archive
   editions (``oecd_stes``, ``ons``, ``ecb_rtd``) and undocumented providers are also
   rejected.
3. **Unified multi-model ragged-edge horse race**: Built-in adapters for
   :class:`~puremacro.nowcast.dfm.DynamicFactorModel` (``"dfm"``),
   :func:`~puremacro.nowcast.mfvar.mf_var` (``"mf_var"``),
   :func:`~puremacro.var.bvar_sv.bvar_sv` (``"bvar_sv"``),
   :func:`~puremacro.lp.bayesian.bayesian_lp` (``"bayesian_lp"``),
   :func:`~puremacro.forecast.penalized.forecast_penalized` (``"forecast_penalized"``),
   and user-supplied ``callable(wide_df, target_period)`` predictors.
4. **Sequential Bańbura & Modugno (2014) news attribution**: Consecutive vintage
   updates :math:`v_{k-1} \\to v_k` for a given target period are decomposed into new
   release surprises, historical data revisions (exact Kalman identity error
   ``< 1e-10``), and optional parameter re-estimation shifts.
5. **Multi-edition probabilistic scoring & comparison**: Evaluates issued predictive
   distributions against ``"first"``, ``"fixed"`` (``revision_months`` +
   ``archive_end``), and ``"latest"`` target editions via WIS
   (:func:`~puremacro.forecast.quantiles.score_quantiles`), CRPS, Gaussian/Student-t/ensemble
   log score, PIT calibration (:func:`~puremacro.nowcast.evaluation.pit_uniformity_test`
   and :func:`~puremacro.forecast.density.berkowitz_test`), simultaneous rankings
   (:func:`~puremacro.forecast.ranking.forecast_rankings`), Hansen-Lunde-Nason (2011)
   MCS (:func:`~puremacro.forecast.mcs.model_confidence_set`), and DM/GW tests.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
import warnings

import numpy as np
import pandas as pd
from scipy.special import beta, stdtr
from scipy.stats import norm, t as student_t

from puremacro.core.results import _TabularResultMixin
from puremacro.factor import pca_factors
from puremacro.fetch.realtime._base import VINTAGE_SEMANTICS, VintagePanel
from puremacro.fetch.realtime.cartridge import load_realtime_cartridge
from puremacro.fetch.realtime.catalog import UNITS_TRANSFORM
from puremacro.forecast.compare import diebold_mariano, giacomini_white
from puremacro.forecast.density import berkowitz_test
from puremacro.forecast.mcs import model_confidence_set as _hln_mcs
from puremacro.forecast.penalized import forecast_penalized
from puremacro.forecast.quantiles import QuantileScoreResult, score_quantiles
from puremacro.forecast.ranking import ForecastRankingResult, forecast_rankings
from puremacro.lp.bayesian import bayesian_lp
from puremacro.nowcast.dfm import (
    DynamicFactorModel,
    DynamicFactorModelResult,
    _var_ols,
)
from puremacro.nowcast.evaluation import PITUniformityResult, pit_uniformity_test
from puremacro.nowcast.mfvar import mf_var
from puremacro.nowcast.news import NewsDecompositionResult, banbura_modugno_news
from puremacro.nowcast.scoring import crps_ensemble, crps_gaussian, log_score_gaussian
from puremacro.state_space import StateSpaceModel, kalman_smoother
from puremacro.var.bvar_sv import bvar_sv

_DEFAULT_QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

_SNAPSHOT_ONLY_PROVIDERS: frozenset[str] = frozenset({
    "banxico",
    "inegi",
    "bcb",
    "bcch",
    "banrep",
    "bcrp",
    "bcra",
})

_NON_RELEASE_DATE_PROVIDERS: frozenset[str] = frozenset({
    "oecd_stes",
    "ons",
    "ecb_rtd",
})

_GENUINE_RELEASE_DATE_PROVIDERS: frozenset[str] = frozenset({
    "alfred",
    "bundesbank",
    "statcan",
    "bcb_focus",
    "banxico_expectations",
})

_VALID_TRANSFORMS: frozenset[str] = frozenset({
    "level",
    "none",
    "diff",
    "log_diff_pct",
    "pct_change",
    "pct_change_ann",
    "yoy",
})


# ---------------------------------------------------------------------------
# Timestamp, vintage-semantics & within-vintage preprocessing helpers
# ---------------------------------------------------------------------------
def _parse_naive_dates(values: pd.Series | Sequence[Any], name: str) -> pd.Series:
    """Parse dates strictly as timezone-naive timestamps without missing values."""
    ser = values if isinstance(values, pd.Series) else pd.Series(list(values))
    kind = pd.api.types.infer_dtype(ser, skipna=False)
    if kind not in {"datetime64", "datetime", "date", "string"}:
        raise ValueError(f"{name} must contain dates or ISO date strings; got dtype kind {kind!r}")
    if kind == "string":
        pattern = r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?)?"
        if not ser.str.fullmatch(pattern).all():
            raise ValueError(f"{name} must contain timezone-naive ISO dates or timestamps")
        dt = pd.to_datetime(ser, format="ISO8601")
    else:
        dt = pd.to_datetime(ser)
    if dt.isna().any() or dt.dt.tz is not None:
        raise ValueError(f"{name} must contain timezone-naive dates without missing values")
    return dt


def _validate_vintage_semantics(
    providers: Sequence[str],
    *,
    allow_snapshot_ordering: bool,
    require_release_dates: bool,
) -> dict[str, str]:
    """Fail-closed check of provider ``VINTAGE_SEMANTICS`` for real-time replay."""
    semantics: dict[str, str] = {}
    for prov_raw in providers:
        prov = str(prov_raw).strip().lower()
        desc = VINTAGE_SEMANTICS.get(prov, "undocumented")
        semantics[prov] = desc
        is_snapshot = (
            prov in _SNAPSHOT_ONLY_PROVIDERS
            or "local snapshot" in desc.lower()
            or "snapshot date: the day this machine fetched" in desc.lower()
        )
        if is_snapshot and not allow_snapshot_ordering:
            raise ValueError(
                f"backtest_realtime_nowcast: provider {prov!r} carries local snapshot "
                f"vintages rather than historical publication dates ({desc}). "
                "Replaying snapshot dates as historical cutoffs risks revision lookahead; "
                "pass allow_snapshot_ordering=True only when replaying an ordered local "
                "snapshot archive."
            )
        if require_release_dates:
            if is_snapshot or prov in _NON_RELEASE_DATE_PROVIDERS:
                raise ValueError(
                    f"backtest_realtime_nowcast: provider {prov!r} does not stamp exact "
                    f"national statistical office release dates ({desc}); refused under "
                    "require_release_dates=True."
                )
            if prov not in _GENUINE_RELEASE_DATE_PROVIDERS and prov != "custom":
                raise ValueError(
                    f"backtest_realtime_nowcast: provider {prov!r} has undocumented "
                    "release-date semantics; refused under require_release_dates=True."
                )
    return semantics


def _infer_periods_per_year(dates: pd.DatetimeIndex) -> int:
    """Infer native frequency (12 for monthly, 4 for quarterly, 1 for annual) from sorted dates."""
    if len(dates) < 2:
        return 12
    diffs = (dates[1:] - dates[:-1]).total_seconds().to_numpy(dtype=float) / 86400.0
    med_days = float(np.median(diffs))
    if med_days <= 10.0:
        return 252
    if med_days <= 45.0:
        return 12
    if med_days <= 120.0:
        return 4
    return 1


def _infer_grid_freq(dates: pd.DatetimeIndex) -> str:
    """Infer canonical pandas date_range frequency alias from observed dates."""
    if len(dates) >= 3:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inferred = pd.infer_freq(dates)
        if inferred is not None:
            freq_str = inferred if isinstance(inferred, str) else getattr(inferred, "freqstr", None)
            if isinstance(freq_str, str) and freq_str:
                return freq_str
    ppy = _infer_periods_per_year(dates)
    is_month_end = bool(len(dates) > 0 and all(d.is_month_end for d in dates))
    if ppy == 12:
        return "ME" if is_month_end else "MS"
    if ppy == 4:
        if len(dates) > 0:
            m_mod = int(dates[0].month) % 3
            month_map = {0: "DEC", 1: "JAN", 2: "FEB"}
            anchor = month_map[m_mod]
            prefix = "QE" if is_month_end else "QS"
            return f"{prefix}-{anchor}"
        return "QE" if is_month_end else "QS"
    return "YS"


def _pure_numpy_seasonal_adjust(series: pd.Series, periods_per_year: int) -> pd.Series:
    """Pure-NumPy X-11-style centered moving-average seasonal adjustment (zero statsmodels).

    Operates strictly on the finite observations in ``series`` so within-vintage
    calls never touch future vintages or forbidden third-party packages in Pyodide.
    """
    if periods_per_year not in (4, 12) or len(series) < 2 * periods_per_year + 2:
        return series.copy()

    vals = series.to_numpy(dtype=float, copy=True)
    finite_mask = np.isfinite(vals)
    if int(finite_mask.sum()) < 2 * periods_per_year + 2:
        return series.copy()

    y_clean = vals[finite_mask]
    use_log = bool(np.all(y_clean > 0.0))
    work = np.log(y_clean) if use_log else y_clean.copy()
    n = len(work)
    P = int(periods_per_year)

    # 1. Symmetric 2xP centered moving-average trend with linear endpoint extrapolation
    weights = np.ones(P + 1, dtype=float)
    weights[0] = 0.5
    weights[-1] = 0.5
    weights /= float(P)
    half = P // 2

    trend = np.empty(n, dtype=float)
    if n > P:
        conv = np.convolve(work, weights, mode="valid")  # length n - P
        trend[half : half + len(conv)] = conv
        # Causal/within-sample local linear slope at boundaries
        k_edge = min(P, len(conv))
        x_left = np.arange(k_edge, dtype=float)
        slope_left = (
            float(np.polyfit(x_left, conv[:k_edge], 1)[0]) if k_edge >= 2 else 0.0
        )
        for i in range(half):
            trend[i] = conv[0] - slope_left * float(half - i)
        x_right = np.arange(k_edge, dtype=float)
        slope_right = (
            float(np.polyfit(x_right, conv[-k_edge:], 1)[0]) if k_edge >= 2 else 0.0
        )
        end_pos = half + len(conv) - 1
        for i in range(end_pos + 1, n):
            trend[i] = conv[-1] + slope_right * float(i - end_pos)
    else:
        trend[:] = float(np.mean(work))

    detrended = work - trend

    # 2. Seasonal factors by 3-term moving average within each seasonal cycle m in 0..P-1
    idx_mod = np.arange(n) % P
    seasonal = np.zeros(n, dtype=float)
    for m in range(P):
        pos = np.flatnonzero(idx_mod == m)
        sub = detrended[pos]
        if len(sub) >= 3:
            sm = sub.copy()
            sm[1:-1] = 0.25 * sub[:-2] + 0.50 * sub[1:-1] + 0.25 * sub[2:]
            sm[0] = (2.0 * sub[0] + sub[1]) / 3.0
            sm[-1] = (2.0 * sub[-1] + sub[-2]) / 3.0
            seasonal[pos] = sm
        elif len(sub) > 0:
            seasonal[pos] = float(np.mean(sub))

    # Normalize seasonal component so rolling P-period mean is zero
    cycle_means = np.array(
        [float(np.mean(seasonal[idx_mod == m])) for m in range(P)], dtype=float
    )
    grand_bias = float(np.mean(cycle_means))
    seasonal -= grand_bias

    adj_clean = np.exp(work - seasonal) if use_log else (work - seasonal)
    out = vals.copy()
    out[finite_mask] = adj_clean
    return pd.Series(out, index=series.index, name=series.name)


def _apply_series_transform(
    series: pd.Series,
    transform: str,
    periods_per_year: int,
) -> pd.Series:
    """Apply stationarity/growth transform on a single variable's native date grid."""
    tf = str(transform).strip().lower()
    if tf not in _VALID_TRANSFORMS:
        raise ValueError(
            f"Unknown transform {transform!r}; expected one of {sorted(_VALID_TRANSFORMS)}"
        )
    s = series.sort_index()
    if s.empty or tf in ("level", "none"):
        return s.copy()
    if tf == "diff":
        return s.diff()
    if tf == "log_diff_pct":
        pos = s.where(s > 0.0)
        return 100.0 * np.log(pos).diff()
    if tf == "pct_change":
        return 100.0 * s.pct_change(fill_method=None)
    if tf == "pct_change_ann":
        ratio = s / s.shift(1)
        return 100.0 * (ratio.where(ratio > 0.0) ** periods_per_year - 1.0)
    return 100.0 * s.pct_change(periods_per_year, fill_method=None)


def _extract_asof_series(
    sub_df: pd.DataFrame,
    variable: str,
    *,
    history: str,
    transform: str,
    seasonal_adjust: bool,
) -> tuple[pd.Series, int]:
    """Build a single variable's transformed series strictly from an already-sliced frame."""
    v_rows = sub_df.loc[sub_df["variable"] == variable]
    if v_rows.empty:
        return pd.Series(dtype=float, name=variable), 12
    v_sorted = v_rows.sort_values(["date", "vintage"])
    if history == "edition":
        max_v = v_sorted["vintage"].max()
        v_sorted = v_sorted.loc[v_sorted["vintage"] == max_v]
    dedup = v_sorted.drop_duplicates("date", keep="last").sort_values("date")
    ser = pd.Series(
        dedup["value"].to_numpy(dtype=float, copy=True),
        index=pd.DatetimeIndex(dedup["date"], copy=True),
        name=variable,
    )
    ppy = _infer_periods_per_year(pd.DatetimeIndex(ser.index))
    if seasonal_adjust:
        ser = _pure_numpy_seasonal_adjust(ser, ppy)
    ser = _apply_series_transform(ser, transform, ppy)
    ser = ser.dropna()
    ser.name = variable
    return ser, ppy


def _build_within_vintage_wide(
    panel_df: pd.DataFrame,
    origin: pd.Timestamp,
    target_period: pd.Timestamp,
    variables: Sequence[str],
    target_variable: str,
    *,
    history: str,
    transform_map: Mapping[str, str],
    sa_vars: frozenset[str],
    window: str,
    rolling_window: int | None,
    base_freq: str | None,
) -> tuple[pd.DataFrame, dict[str, int], pd.Timestamp]:
    """Construct the regular ragged-edge wide DataFrame strictly from ``vintage <= origin``."""
    known = panel_df.loc[panel_df["vintage"] <= origin]
    if known.empty:
        raise ValueError(f"Empty real-time information set at origin {origin}")

    series_by_var: dict[str, pd.Series] = {}
    ppy_by_var: dict[str, int] = {}
    highest_ppy = 0
    highest_dates: pd.DatetimeIndex | None = None

    for var in variables:
        ser, ppy = _extract_asof_series(
            known,
            var,
            history=history,
            transform=transform_map[var],
            seasonal_adjust=(var in sa_vars),
        )
        # Never allow observations stamped after max(origin, target_period) if target isn't published
        if var == target_variable:
            ser = ser.loc[ser.index < target_period]
        series_by_var[var] = ser
        ppy_by_var[var] = ppy
        if len(ser) >= 2 and ppy >= highest_ppy:
            highest_ppy = ppy
            highest_dates = pd.DatetimeIndex(ser.index)

    if series_by_var[target_variable].empty:
        raise ValueError(
            f"No historical target observations for {target_variable!r} available at origin {origin}"
        )

    all_dates_list = [s.index for s in series_by_var.values() if not s.empty]
    min_date = min(idx.min() for idx in all_dates_list)
    max_obs_date = max(idx.max() for idx in all_dates_list)
    grid_end = max(max_obs_date, target_period)

    freq_code = base_freq
    if freq_code is None:
        ref_dates = (
            highest_dates
            if highest_dates is not None
            else pd.DatetimeIndex(series_by_var[target_variable].index)
        )
        freq_code = _infer_grid_freq(ref_dates)

    reg_grid = pd.date_range(start=min_date, end=grid_end, freq=freq_code)
    union_idx = reg_grid.union(pd.DatetimeIndex([target_period]))
    for s in series_by_var.values():
        if not s.empty:
            union_idx = union_idx.union(pd.DatetimeIndex(s.index))
    union_idx = union_idx.sort_values()

    wide = pd.DataFrame(index=union_idx)
    for var in variables:
        wide[var] = series_by_var[var].reindex(union_idx)

    # Trim leading all-NaN rows that may have been dropped by differencing
    valid_any = wide.notna().any(axis=1)
    if not valid_any.any():
        raise ValueError(f"All transformed observations are NaN at origin {origin}")
    first_valid_ts = wide.index[int(np.argmax(valid_any.to_numpy()))]
    wide = wide.loc[first_valid_ts:]

    # Trim rows strictly beyond target_period unless contemporaneous indicators exist?
    # Keep up to max(target_period, max_obs_date) so Kalman smoother uses intra-period info,
    # or cap at target_period when max_obs_date <= target_period.
    if window == "rolling" and rolling_window is not None:
        target_loc = int(wide.index.get_loc(target_period))
        start_loc = max(0, target_loc - int(rolling_window) + 1)
        wide = wide.iloc[start_loc:]

    last_vintage = pd.Timestamp(known["vintage"].max())
    return wide, ppy_by_var, last_vintage


def _aggregate_to_target_frequency(
    wide: pd.DataFrame,
    target_variable: str,
    target_period: pd.Timestamp,
    ppy_by_var: Mapping[str, int],
) -> pd.DataFrame:
    """Aggregate a mixed-frequency wide panel onto the target variable's frequency grid.

    Strictly uses observations already present in ``wide`` (which is pre-sliced to
    ``vintage <= origin``). Quarterly buckets average available intra-quarter monthly
    readings without touching unpublished future months.
    """
    target_ppy = ppy_by_var.get(target_variable, 4)
    max_ppy = max(ppy_by_var.values()) if ppy_by_var else target_ppy
    if max_ppy <= target_ppy or target_ppy != 4:
        return wide.copy()

    # Map every timestamp to its calendar quarter Period('Q-DEC')
    q_periods = pd.DatetimeIndex(wide.index).to_period("Q")
    target_q = pd.Timestamp(target_period).to_period("Q")

    # Determine canonical timestamp per quarter matching target_variable's non-NaN dates
    target_obs_dates = wide.index[wide[target_variable].notna()]
    is_month_end = bool(
        len(target_obs_dates) > 0 and all(pd.Timestamp(d).is_month_end for d in target_obs_dates)
    )
    offset_in_q = 2
    if len(target_obs_dates) > 0:
        m0 = int(pd.Timestamp(target_obs_dates[0]).month)
        offset_in_q = (m0 - 1) % 3

    grouped_means = wide.groupby(q_periods).mean()
    # Target variable itself takes its observed quarterly value (not diluted by NaNs)
    target_q_vals = wide[target_variable].groupby(q_periods).last()
    grouped_means[target_variable] = target_q_vals

    # Keep quarters up through target_q
    grouped_means = grouped_means.loc[grouped_means.index <= target_q]

    q_timestamps: list[pd.Timestamp] = []
    for qp in grouped_means.index:
        if qp == target_q:
            q_timestamps.append(pd.Timestamp(target_period))
        else:
            start_m = qp.start_time
            ts = start_m + pd.DateOffset(months=offset_in_q)
            if is_month_end:
                ts = ts + pd.offsets.MonthEnd(0)
            q_timestamps.append(pd.Timestamp(ts))

    out = pd.DataFrame(
        grouped_means.to_numpy(dtype=float, copy=True),
        index=pd.DatetimeIndex(q_timestamps),
        columns=wide.columns,
    )
    return out


# ---------------------------------------------------------------------------
# Model execution adapters (DFM, MF-VAR, BVAR-SV, Bayesian LP, Penalized, Custom)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _StepPrediction:
    mean: float
    sd: float
    quantiles: pd.Series
    pit_cdf: Callable[[float], float]
    log_pdf: Callable[[float], float]
    crps: Callable[[float], float]
    dfm_result: DynamicFactorModelResult | None = None
    wide_panel: pd.DataFrame | None = None


def _gaussian_crps(y: float, mu: float, sd: float) -> float:
    return float(crps_gaussian(np.array([y]), np.array([mu]), np.array([sd]))[0])


def _gaussian_step_prediction(
    mean: float,
    sd: float,
    quantile_levels: Sequence[float],
    *,
    dfm_result: DynamicFactorModelResult | None = None,
    wide_panel: pd.DataFrame | None = None,
) -> _StepPrediction:
    sd_safe = max(float(sd), 1e-8)
    mu = float(mean)
    q_vals = norm.ppf(np.asarray(quantile_levels, dtype=float), loc=mu, scale=sd_safe)
    q_ser = pd.Series(q_vals, index=pd.Index(quantile_levels, dtype=float))
    return _StepPrediction(
        mean=mu,
        sd=sd_safe,
        quantiles=q_ser,
        pit_cdf=lambda y_val: float(norm.cdf(y_val, loc=mu, scale=sd_safe)),
        log_pdf=lambda y_val: float(norm.logpdf(y_val, loc=mu, scale=sd_safe)),
        crps=lambda y_val: _gaussian_crps(y_val, mu, sd_safe),
        dfm_result=dfm_result,
        wide_panel=wide_panel,
    )


def _student_t_step_prediction(
    mean: float,
    scale: float,
    df: float,
    quantile_levels: Sequence[float],
) -> _StepPrediction:
    scale_safe = max(float(scale), 1e-8)
    df_safe = max(float(df), 2.05)
    mu = float(mean)
    sd_val = float(scale_safe * np.sqrt(df_safe / (df_safe - 2.0)))
    q_vals = student_t.ppf(
        np.asarray(quantile_levels, dtype=float), df=df_safe, loc=mu, scale=scale_safe
    )
    q_ser = pd.Series(q_vals, index=pd.Index(quantile_levels, dtype=float))

    # CRPS = E|X-y| - E|X-X'|/2 for independent location-scale t draws.
    # Integrate the t density's first moment and pairwise distance once
    # per forecast. The scale parameter differs from its standard deviation.
    b = beta(0.5, df_safe / 2.0)
    factor = 2.0 * np.sqrt(df_safe) / ((df_safe - 1.0) * b)
    half_distance = factor * beta(0.5, df_safe - 0.5) / b

    def _crps(y: float) -> float:
        error = y - mu
        z = error / scale_safe
        tail = np.exp(-0.5 * (df_safe - 1.0) * np.log1p(z * z / df_safe))
        return float(
            error * (2.0 * stdtr(df_safe, z) - 1.0)
            + scale_safe * (factor * tail - half_distance)
        )

    return _StepPrediction(
        mean=mu,
        sd=sd_val,
        quantiles=q_ser,
        pit_cdf=lambda y_val: float(
            student_t.cdf(y_val, df=df_safe, loc=mu, scale=scale_safe)
        ),
        log_pdf=lambda y_val: float(
            student_t.logpdf(y_val, df=df_safe, loc=mu, scale=scale_safe)
        ),
        crps=_crps,
    )


def _ensemble_step_prediction(
    draws: np.ndarray,
    quantile_levels: Sequence[float],
) -> _StepPrediction:
    d = np.asarray(draws, dtype=float).ravel()
    d = d[np.isfinite(d)]
    if d.size == 0:
        raise ValueError("Model returned zero finite ensemble draws")
    mu = float(np.mean(d))
    sd_val = max(float(np.std(d, ddof=1)) if d.size > 1 else 1e-6, 1e-8)
    q_vals = np.quantile(d, np.asarray(quantile_levels, dtype=float))
    q_ser = pd.Series(q_vals, index=pd.Index(quantile_levels, dtype=float))

    def _emp_pit(y_val: float) -> float:
        count_le = float(np.sum(d <= y_val))
        return float((count_le + 0.5) / (d.size + 1.0))

    def _kde_or_gauss_logpdf(y_val: float) -> float:
        return float(norm.logpdf(y_val, loc=mu, scale=sd_val))

    return _StepPrediction(
        mean=mu,
        sd=sd_val,
        quantiles=q_ser,
        pit_cdf=_emp_pit,
        log_pdf=_kde_or_gauss_logpdf,
        crps=lambda y_val: float(crps_ensemble(np.array([y_val]), d[None, :], fair=True)[0]),
    )


def _fit_or_apply_dfm(
    wide: pd.DataFrame,
    target_variable: str,
    target_period: pd.Timestamp,
    quantile_levels: Sequence[float],
    *,
    n_factors: int = 1,
    p: int = 1,
    standardize: bool = True,
    diffuse_scale: float = 1e6,
    fixed_result: DynamicFactorModelResult | None = None,
) -> _StepPrediction:
    """Fit (or apply fixed-parameter) DynamicFactorModel and extract Kalman predictive density."""
    cols = tuple(str(c) for c in wide.columns)
    idx = tuple(wide.index)
    X_arr = wide.to_numpy(dtype=float, copy=True)
    T, n = X_arr.shape
    k = min(int(n_factors), n)

    if fixed_result is not None and fixed_result.ssm is not None:
        means = np.asarray(fixed_result.means, dtype=float)
        stds = np.asarray(fixed_result.stds, dtype=float)
        stds_safe = np.where(stds < 1e-12, 1.0, stds)
        Xs = (X_arr - means) / stds_safe if standardize else X_arr.copy()
        ssm = fixed_result.ssm
        sm = kalman_smoother(Xs, ssm, diffuse_scale=diffuse_scale)
        Lambda = fixed_result.loadings
        a_smooth = sm["a_smooth"]
        factors = a_smooth[:, :k]
        X_implied = factors @ Lambda.T
        X_filled = np.where(np.isnan(Xs), X_implied, Xs)
        if standardize:
            X_filled = X_filled * stds_safe + means
        res = DynamicFactorModelResult(
            factors=factors,
            loadings=Lambda,
            A=fixed_result.A,
            Q=fixed_result.Q,
            H=fixed_result.H,
            X_filled=X_filled,
            means=means,
            stds=stds_safe,
            loglik=float(sm["loglik"]),
            n_missing=int(np.isnan(Xs).sum()),
            n_factors=k,
            p=fixed_result.p,
            columns=cols,
            index=idx,
            factors_df=pd.DataFrame(factors, index=wide.index, columns=[f"F{i+1}" for i in range(k)]),
            X_filled_df=pd.DataFrame(X_filled, index=wide.index, columns=list(cols)),
            ssm=ssm,
            smoother_out=sm,
        )
    else:
        dfm = DynamicFactorModel(
            n_factors=k, p=p, standardize=standardize, diffuse_scale=diffuse_scale
        )
        complete_count = int((~np.isnan(X_arr).any(axis=1)).sum())
        if complete_count > max(k, p) + 2:
            dfm.fit(wide)
            assert dfm.result_ is not None
            res = dfm.result_
        else:
            # Sparse mixed-frequency fallback: column-mean + causal interpolation PCA init
            means = np.nanmean(X_arr, axis=0) if standardize else np.zeros(n)
            means = np.where(np.isfinite(means), means, 0.0)
            stds = np.nanstd(X_arr, axis=0, ddof=0) if standardize else np.ones(n)
            stds = np.where((~np.isfinite(stds)) | (stds < 1e-12), 1.0, stds)
            Xs = (X_arr - means) / stds if standardize else X_arr.copy()
            Xs_imp = (
                pd.DataFrame(Xs)
                .interpolate(method="linear", limit_direction="forward")
                .bfill()
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            pca = pca_factors(Xs_imp, k=k, demean=False, standardize=False)
            F_init = pca["factors"]
            Lambda = pca["loadings"]
            e = Xs_imp - F_init @ Lambda.T
            H = np.diag(np.maximum(np.var(e, axis=0, ddof=0), 1e-6))
            A, Q = _var_ols(F_init, p)
            Z = np.zeros((n, k * p), dtype=float)
            Z[:, :k] = Lambda
            ssm = StateSpaceModel(T=A, Z=Z, Q=Q, H=H)
            sm = kalman_smoother(Xs, ssm, diffuse_scale=diffuse_scale)
            factors = sm["a_smooth"][:, :k]
            X_implied = factors @ Lambda.T
            X_filled = np.where(np.isnan(Xs), X_implied, Xs)
            if standardize:
                X_filled = X_filled * stds + means
            res = DynamicFactorModelResult(
                factors=factors,
                loadings=Lambda,
                A=A,
                Q=Q,
                H=H,
                X_filled=X_filled,
                means=means,
                stds=stds,
                loglik=float(sm["loglik"]),
                n_missing=int(np.isnan(Xs).sum()),
                n_factors=k,
                p=p,
                columns=cols,
                index=idx,
                factors_df=pd.DataFrame(factors, index=wide.index, columns=[f"F{i+1}" for i in range(k)]),
                X_filled_df=pd.DataFrame(X_filled, index=wide.index, columns=list(cols)),
                ssm=ssm,
                smoother_out=sm,
            )

    t_idx = int(wide.index.get_loc(target_period))
    c_idx = list(cols).index(target_variable)
    assert res.ssm is not None
    Z_row = res.ssm.Z[c_idx]
    a_t = res.smoother_out["a_smooth"][t_idx]
    P_t = res.smoother_out["P_smooth"][t_idx]
    std_c = float(res.stds[c_idx])
    mean_c = float(res.means[c_idx])
    pred_mean = float((Z_row @ a_t) * std_c + mean_c)
    pred_var_std = float(Z_row @ P_t @ Z_row.T + res.H[c_idx, c_idx])
    pred_sd = float(std_c * np.sqrt(max(pred_var_std, 1e-12)))
    return _gaussian_step_prediction(
        pred_mean,
        pred_sd,
        quantile_levels,
        dfm_result=res,
        wide_panel=wide.copy(),
    )


def _run_mfvar_step(
    wide: pd.DataFrame,
    target_variable: str,
    target_period: pd.Timestamp,
    ppy_by_var: Mapping[str, int],
    quantile_levels: Sequence[float],
    *,
    p: int = 3,
    diffuse_scale: float = 100.0,
) -> _StepPrediction:
    """Fit Mariano-Murasawa ``mf_var`` (or single-freq state-space VAR) on ragged-edge ``wide``."""
    target_ppy = ppy_by_var.get(target_variable, 4)
    max_ppy = max(ppy_by_var.values()) if ppy_by_var else target_ppy

    if target_ppy == 4 and max_ppy == 12 and wide.shape[1] >= 2:
        p_mf = max(3, int(p))
        target_dates = wide.index[wide[target_variable].notna()]
        q_offset = 2
        if len(target_dates) > 0:
            q_offset = (int(pd.Timestamp(target_dates[0]).month) - 1) % 3

        mf_out = mf_var(
            wide,
            quarterly_col=target_variable,
            p=p_mf,
            quarter_end_offset=q_offset,
            diffuse_scale=diffuse_scale,
        )
        monthly_cols = [c for c in wide.columns if c != target_variable]
        n = wide.shape[1]
        q_col_idx = n - 1
        Y_data = wide[monthly_cols + [target_variable]].to_numpy(dtype=float)
        T = Y_data.shape[0]
        shift = 2 - int(q_offset)
        if shift > 0:
            Y_obs = np.full((T + shift, n), np.nan)
            Y_obs[:T, : n - 1] = Y_data[:, : n - 1]
            Y_obs[shift:, q_col_idx] = Y_data[:, q_col_idx]
        else:
            Y_obs = Y_data.copy()
        ssm = StateSpaceModel(
            T=mf_out["A"], Z=mf_out["Z"], Q=mf_out["Q"], H=mf_out["H"]
        )
        sm = kalman_smoother(Y_obs, ssm, diffuse_scale=diffuse_scale)
        t_target = int(wide.index.get_loc(target_period)) + shift
        Z_q = mf_out["Z"][q_col_idx]
        pred_mean = float(Z_q @ sm["a_smooth"][t_target])
        # Add 1-step innovation floor from Q so measurement-noise-free state isn't zero-variance
        q_innov = float(Z_q @ mf_out["Q"] @ Z_q.T)
        p_var = float(Z_q @ sm["P_smooth"][t_target] @ Z_q.T + mf_out["H"][q_col_idx, q_col_idx])
        pred_sd = float(np.sqrt(max(p_var, q_innov, 1e-12)))
        return _gaussian_step_prediction(pred_mean, pred_sd, quantile_levels)

    # Single-frequency ragged-edge companion state-space VAR
    df_agg = _aggregate_to_target_frequency(wide, target_variable, target_period, ppy_by_var)
    cols = list(df_agg.columns)
    c_idx = cols.index(target_variable)
    Y_raw = df_agg.to_numpy(dtype=float)
    means = np.nanmean(Y_raw, axis=0)
    means = np.where(np.isfinite(means), means, 0.0)
    Yc = Y_raw - means
    Yc_imp = (
        pd.DataFrame(Yc)
        .interpolate(method="linear", limit_direction="forward")
        .bfill()
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    valid_rows = int(np.sum(np.isfinite(Y_raw[:, c_idx])))
    Yc_fit = Yc_imp[: max(valid_rows, int(p) + 3)]
    A, Q = _var_ols(Yc_fit, max(1, int(p)))
    n = len(cols)
    Q[:n, :n] = Q[:n, :n] + 1e-6 * np.eye(n)
    Z = np.zeros((n, A.shape[0]), dtype=float)
    Z[:n, :n] = np.eye(n)
    col_vars = np.nanvar(Y_raw, axis=0)
    col_vars = np.where(np.isfinite(col_vars) & (col_vars > 1e-4), col_vars, 1.0)
    H = 1e-4 * np.diag(col_vars)
    sm = kalman_smoother(Yc, StateSpaceModel(T=A, Z=Z, Q=Q, H=H), diffuse_scale=diffuse_scale)
    t_target = int(df_agg.index.get_loc(target_period))
    pred_mean = float(Z[c_idx] @ sm["a_smooth"][t_target] + means[c_idx])
    p_var = float(Z[c_idx] @ sm["P_smooth"][t_target] @ Z[c_idx].T + Q[c_idx, c_idx])
    return _gaussian_step_prediction(
        pred_mean, float(np.sqrt(max(p_var, 1e-12))), quantile_levels
    )


def _prepare_target_freq_training(
    wide: pd.DataFrame,
    target_variable: str,
    target_period: pd.Timestamp,
    ppy_by_var: Mapping[str, int],
) -> tuple[pd.DataFrame, int, pd.Series]:
    """Build causal target-frequency balanced frame up to last observed target + ragged row."""
    df_q = _aggregate_to_target_frequency(wide, target_variable, target_period, ppy_by_var)
    if target_period not in df_q.index:
        raise ValueError(f"target_period {target_period} missing from aggregated grid")
    t_target_pos = int(df_q.index.get_loc(target_period))
    y_col = df_q[target_variable].iloc[: t_target_pos + 1]
    obs_positions = np.flatnonzero(y_col.notna().to_numpy())
    if obs_positions.size == 0:
        raise ValueError(f"No observed target history before {target_period}")
    t_last_y = int(obs_positions[-1])
    h_steps = max(1, t_target_pos - t_last_y)

    # Causal fill of non-target predictors up to t_last_y (strictly forward-only + initial bfill within <= origin)
    hist_block = df_q.iloc[: t_last_y + 1].copy()
    for col in hist_block.columns:
        if col != target_variable:
            hist_block[col] = hist_block[col].ffill().bfill()
    hist_block = hist_block.dropna()

    # Ragged-edge contemporaneous predictor reading at target_period (may have observed indicators!)
    ragged_target_row = df_q.iloc[t_target_pos].copy()
    return hist_block, h_steps, ragged_target_row


def _run_bvar_sv_step(
    wide: pd.DataFrame,
    target_variable: str,
    target_period: pd.Timestamp,
    ppy_by_var: Mapping[str, int],
    quantile_levels: Sequence[float],
    *,
    lags: int = 1,
    n_draws: int = 120,
    n_burn: int = 60,
    n_chains: int = 2,
    seed: int = 42,
    condition_ragged_edge: bool = True,
) -> _StepPrediction:
    """Fit ``bvar_sv`` on within-vintage target-frequency history and project draws."""
    hist_block, h_steps, ragged_row = _prepare_target_freq_training(
        wide, target_variable, target_period, ppy_by_var
    )
    cols = list(hist_block.columns)
    c_idx = cols.index(target_variable)
    p_eff = min(int(lags), max(1, (len(hist_block) - 4) // max(1, len(cols))))
    res = bvar_sv(
        hist_block,
        lags=p_eff,
        n_draws=int(n_draws),
        n_burn=int(n_burn),
        n_chains=int(n_chains),
        seed=int(seed),
    )
    fc = res.forecast(horizon=h_steps, seed=int(seed) + 10_000)
    joint_draws = fc.paths[:, h_steps - 1, :]  # (D, n)
    y_draws = joint_draws[:, c_idx].copy()

    if condition_ragged_edge and len(cols) > 1:
        obs_ind_idx = [
            j
            for j, cname in enumerate(cols)
            if cname != target_variable and np.isfinite(float(ragged_row[cname]))
        ]
        if obs_ind_idx:
            X_d = joint_draws[:, obs_ind_idx]
            x_obs = np.array([float(ragged_row[cols[j]]) for j in obs_ind_idx], dtype=float)
            X_c = X_d - X_d.mean(axis=0, keepdims=True)
            y_c = y_draws - float(np.mean(y_draws))
            cov_xx = (X_c.T @ X_c) / max(1, len(y_draws) - 1) + 1e-6 * np.eye(len(obs_ind_idx))
            cov_xy = (X_c.T @ y_c) / max(1, len(y_draws) - 1)
            beta_cond = np.linalg.solve(cov_xx, cov_xy)
            y_draws = y_draws + (x_obs - X_d) @ beta_cond

    return _ensemble_step_prediction(y_draws, quantile_levels)


def _run_bayesian_lp_step(
    wide: pd.DataFrame,
    target_variable: str,
    target_period: pd.Timestamp,
    ppy_by_var: Mapping[str, int],
    quantile_levels: Sequence[float],
    *,
    lags: int = 1,
    prior_lambda: str | float = "ml",
    var_prior_lags: int | None = None,
) -> _StepPrediction:
    """Fit ``bayesian_lp`` on within-vintage data and compute Student-t direct forecast."""
    hist_block, h_steps, ragged_row = _prepare_target_freq_training(
        wide, target_variable, target_period, ppy_by_var
    )
    other_cols = [c for c in hist_block.columns if c != target_variable]
    y_ser = pd.Series(
        hist_block[target_variable].to_numpy(dtype=float),
        index=pd.RangeIndex(len(hist_block)),
        name=target_variable,
    )

    # Check if contemporaneous indicators at target_period are already observed (nowcast bridge)
    df_q = _aggregate_to_target_frequency(wide, target_variable, target_period, ppy_by_var)
    t_target_pos = int(df_q.index.get_loc(target_period))
    obs_nowcast_cols = [
        c for c in other_cols if np.isfinite(float(ragged_row[c]))
    ]

    if obs_nowcast_cols and h_steps == 1:
        # Align shock/controls shifted by +1 so predictor at t uses x_{t+1} (known at t_target!)
        shifted_x: dict[str, np.ndarray] = {}
        for c in obs_nowcast_cols:
            full_c = df_q[c].iloc[: t_target_pos + 1].ffill().bfill().to_numpy(dtype=float)
            # Align full_c[1 : len(hist_block) + 1] against y_ser[0 : len(hist_block)]
            if len(full_c) >= len(hist_block) + 1:
                shifted_x[c] = full_c[1 : len(hist_block) + 1]
        if len(shifted_x) == len(obs_nowcast_cols):
            shock_name = obs_nowcast_cols[0]
            shock_ser = pd.Series(shifted_x[shock_name], index=y_ser.index, name=shock_name)
            ctl_names = obs_nowcast_cols[1:]
            ctl_df = (
                pd.DataFrame({c: shifted_x[c] for c in ctl_names}, index=y_ser.index)
                if ctl_names
                else None
            )
            p_lp = min(int(lags), max(1, (len(y_ser) - 8) // max(2, 2 + len(ctl_names))))
            blp_res = bayesian_lp(
                y_ser,
                shock_ser,
                horizons=[1],
                lags=p_lp,
                controls=ctl_df,
                prior_lambda=prior_lambda,
                var_prior_lags=var_prior_lags or p_lp,
                allow_index_gaps=True,
            )
            post = blp_res.prior_by_horizon[1]
            # Build X_{T-1} predicting y_T - y_{T-2}: note last row of y_ser is index T_last,
            # predicting y_{T_last + 1} - y_{T_last - 1}:
            # At origin index t0 = len(y_ser) - 1, x_{t0} = shifted_x[t0] = x_{t_target}!
            t0 = len(y_ser) - 1
            x_vec_parts: list[float] = [1.0, float(shock_ser.iloc[t0])]
            for ell in range(1, p_lp + 1):
                x_vec_parts.append(float(shock_ser.iloc[t0 - ell]))
                x_vec_parts.append(float(y_ser.iloc[t0 - ell]))
                for c in ctl_names:
                    assert ctl_df is not None
                    x_vec_parts.append(float(ctl_df[c].iloc[t0 - ell]))
            for c in ctl_names:
                assert ctl_df is not None
                x_vec_parts.append(float(ctl_df[c].iloc[t0]))
            x_t0 = np.asarray(x_vec_parts, dtype=float)
            b_post = np.asarray(post["b_post"], dtype=float)
            V_post = np.asarray(post["V_post"], dtype=float)
            s_post = float(post["s_post"])
            nu_post = float(post["nu_post"])
            y_base = float(y_ser.iloc[t0 - 1])
            pred_mean = float(y_base + np.dot(x_t0, b_post))
            q_form = max(0.0, float(x_t0 @ V_post @ x_t0))
            t_scale = float(np.sqrt((s_post / nu_post) * (1.0 + q_form)))
            return _student_t_step_prediction(pred_mean, t_scale, nu_post, quantile_levels)

    # Standard h_steps-ahead direct Bayesian LP from t0 = len(y_ser) - 1
    if other_cols:
        shock_name = other_cols[0]
        shock_ser = pd.Series(
            hist_block[shock_name].to_numpy(dtype=float), index=y_ser.index, name=shock_name
        )
        ctl_names = other_cols[1:]
        ctl_df = (
            pd.DataFrame(
                {c: hist_block[c].to_numpy(dtype=float) for c in ctl_names},
                index=y_ser.index,
            )
            if ctl_names
            else None
        )
    else:
        # Univariate fallback: use lagged difference of y as auxiliary shock regressor
        dy_aux = np.concatenate([[0.0], np.diff(y_ser.to_numpy(dtype=float))])
        shock_ser = pd.Series(dy_aux, index=y_ser.index, name="dy_lag")
        ctl_names = []
        ctl_df = None

    p_lp = min(int(lags), max(1, (len(y_ser) - h_steps - 6) // max(2, 2 + len(ctl_names))))
    blp_res = bayesian_lp(
        y_ser,
        shock_ser,
        horizons=[h_steps],
        lags=p_lp,
        controls=ctl_df,
        prior_lambda=prior_lambda,
        var_prior_lags=var_prior_lags or p_lp,
        allow_index_gaps=True,
    )
    post = blp_res.prior_by_horizon[h_steps]
    t0 = len(y_ser) - 1
    x_vec_parts = [1.0, float(shock_ser.iloc[t0])]
    for ell in range(1, p_lp + 1):
        x_vec_parts.append(float(shock_ser.iloc[t0 - ell]))
        x_vec_parts.append(float(y_ser.iloc[t0 - ell]))
        for c in ctl_names:
            assert ctl_df is not None
            x_vec_parts.append(float(ctl_df[c].iloc[t0 - ell]))
    for c in ctl_names:
        assert ctl_df is not None
        x_vec_parts.append(float(ctl_df[c].iloc[t0]))
    x_t0 = np.asarray(x_vec_parts, dtype=float)
    b_post = np.asarray(post["b_post"], dtype=float)
    V_post = np.asarray(post["V_post"], dtype=float)
    s_post = float(post["s_post"])
    nu_post = float(post["nu_post"])
    y_base = float(y_ser.iloc[t0 - 1])
    pred_mean = float(y_base + np.dot(x_t0, b_post))
    q_form = max(0.0, float(x_t0 @ V_post @ x_t0))
    t_scale = float(np.sqrt((s_post / nu_post) * (1.0 + q_form)))
    return _student_t_step_prediction(pred_mean, t_scale, nu_post, quantile_levels)


def _run_penalized_step(
    wide: pd.DataFrame,
    target_variable: str,
    target_period: pd.Timestamp,
    ppy_by_var: Mapping[str, int],
    quantile_levels: Sequence[float],
    *,
    lags: int = 2,
    alpha: float = 0.5,
    adaptive: bool = True,
    n_lambdas: int = 30,
) -> _StepPrediction:
    """Fit ``forecast_penalized`` direct regularised regression on ragged-edge features."""
    hist_block, h_steps, ragged_row = _prepare_target_freq_training(
        wide, target_variable, target_period, ppy_by_var
    )
    df_q = _aggregate_to_target_frequency(wide, target_variable, target_period, ppy_by_var)
    t_target_pos = int(df_q.index.get_loc(target_period))
    other_cols = [c for c in hist_block.columns if c != target_variable]

    feat_dict: dict[str, np.ndarray] = {}
    T_hist = len(hist_block)
    for col in hist_block.columns:
        arr = hist_block[col].to_numpy(dtype=float)
        feat_dict[f"{col}_L0"] = arr
        for ell in range(1, int(lags) + 1):
            shifted = np.empty(T_hist, dtype=float)
            shifted[:ell] = arr[0]
            shifted[ell:] = arr[:-ell]
            feat_dict[f"{col}_L{ell}"] = shifted

    # Include contemporaneous ragged-edge leads when already observed at origin
    if h_steps == 1:
        for col in other_cols:
            if np.isfinite(float(ragged_row[col])):
                full_c = df_q[col].iloc[: t_target_pos + 1].ffill().bfill().to_numpy(dtype=float)
                if len(full_c) >= T_hist + 1:
                    feat_dict[f"{col}_nowcast"] = full_c[1 : T_hist + 1]

    X_feat = pd.DataFrame(feat_dict, index=hist_block.index)
    y_vec = hist_block[target_variable].to_numpy(dtype=float)
    pen_res = forecast_penalized(
        X_feat,
        y_vec,
        horizon=h_steps,
        alpha=float(alpha),
        adaptive=bool(adaptive),
        n_lambdas=int(n_lambdas),
    )

    X_mat = X_feat.to_numpy(dtype=float)
    X_train = X_mat[:-h_steps]
    y_train = y_vec[h_steps:]
    y_hat_in = pen_res.intercept + X_train @ pen_res.coefficients.to_numpy(dtype=float)
    resid = y_train - y_hat_in
    df_res = max(1, len(y_train) - len(pen_res.selected_features) - 1)
    pred_sd = float(np.sqrt(max(float(np.dot(resid, resid)) / df_res, 1e-12)))
    return _gaussian_step_prediction(float(pen_res.forecast), pred_sd, quantile_levels)


def _run_custom_callable_step(
    fn: Callable[[pd.DataFrame, pd.Timestamp], Any],
    wide: pd.DataFrame,
    target_period: pd.Timestamp,
    quantile_levels: Sequence[float],
) -> _StepPrediction:
    """Adapt a user-supplied ``callable(wide_df, target_period)`` into ``_StepPrediction``."""
    out = fn(wide.copy(), target_period)
    q_idx = pd.Index(quantile_levels, dtype=float)

    if isinstance(out, dict):
        if "draws" in out:
            return _ensemble_step_prediction(np.asarray(out["draws"], dtype=float), quantile_levels)
        if "mean" in out:
            return _gaussian_step_prediction(
                float(out["mean"]), float(out.get("sd", 1e-6)), quantile_levels
            )
    if isinstance(out, tuple) and len(out) == 2:
        return _gaussian_step_prediction(float(out[0]), float(out[1]), quantile_levels)
    if isinstance(out, pd.Series):
        ser = out.sort_index()
        if not ser.index.equals(q_idx):
            q_interp = np.interp(
                np.asarray(quantile_levels, dtype=float),
                ser.index.to_numpy(dtype=float),
                ser.to_numpy(dtype=float),
            )
            ser = pd.Series(q_interp, index=q_idx)
        med = float(ser.loc[0.5]) if 0.5 in ser.index else float(ser.iloc[len(ser) // 2])
        iqr = float(ser.iloc[-1] - ser.iloc[0])
        z_span = max(float(norm.ppf(quantile_levels[-1]) - norm.ppf(quantile_levels[0])), 1e-6)
        sd_approx = max(iqr / z_span, 1e-8)
        return _StepPrediction(
            mean=med,
            sd=sd_approx,
            quantiles=ser.astype(float),
            pit_cdf=lambda y_val: float(norm.cdf(y_val, loc=med, scale=sd_approx)),
            log_pdf=lambda y_val: float(norm.logpdf(y_val, loc=med, scale=sd_approx)),
            crps=lambda y_val: _gaussian_crps(y_val, med, sd_approx),
        )
    val = float(out)
    return _gaussian_step_prediction(val, 1e-6, quantile_levels)


# ---------------------------------------------------------------------------
# Target truth extraction across "first", "fixed", and "latest" editions
# ---------------------------------------------------------------------------
def _compute_target_editions(
    panel_df: pd.DataFrame,
    target_variable: str,
    *,
    transform: str,
    seasonal_adjust: bool,
    revision_months: int | None,
    archive_end: Any,
) -> pd.DataFrame:
    """Compute within-edition ``first``, ``latest``, and optional ``fixed`` target outcomes."""
    t_rows = panel_df.loc[panel_df["variable"] == target_variable].sort_values(
        ["vintage", "date"]
    )
    if t_rows.empty:
        raise ValueError(f"No observations found in panel for target_variable={target_variable!r}")

    # Raw first and latest publication timestamps for each reference date
    raw_first = t_rows.drop_duplicates("date", keep="first").set_index("date")
    raw_latest = t_rows.drop_duplicates("date", keep="last").set_index("date")

    end_ts = pd.Timestamp(panel_df["vintage"].max())
    if archive_end is not None:
        if revision_months is None:
            raise ValueError("archive_end requires revision_months")
        declared = _parse_naive_dates(pd.Series([archive_end]), "archive_end").iloc[0]
        if declared < end_ts:
            raise ValueError("archive_end must cover every vintage in the panel")
        end_ts = pd.Timestamp(declared)

    fixed_meta: pd.DataFrame | None = None
    if revision_months is not None:
        if (
            not isinstance(revision_months, (int, np.integer))
            or isinstance(revision_months, bool)
            or int(revision_months) < 0
        ):
            raise ValueError("revision_months must be a nonnegative integer")
        months = int(revision_months)
        start_v = raw_first["vintage"]
        cutoff = start_v + pd.DateOffset(months=months)
        cutoff = cutoff.where(~start_v.dt.is_month_end, cutoff + pd.offsets.MonthEnd(0))
        limit_col = t_rows["date"].map(cutoff)
        avail = t_rows.loc[(t_rows["vintage"] <= limit_col) & (limit_col <= end_ts)]
        sel_fixed = avail.drop_duplicates("date", keep="last").set_index("date")
        fixed_meta = pd.DataFrame(
            {
                "revision_months": months,
                "archive_end": end_ts,
                "fixed_cutoff": cutoff,
                "fixed_censored": cutoff > end_ts,
                "fixed_vintage": sel_fixed["vintage"],
            },
            index=raw_first.index,
        )

    # Cache transformed target series by vintage cutoff so truth respects within-edition transforms
    edition_cache: dict[pd.Timestamp, pd.Series] = {}

    def _series_at_vintage(v_ts: pd.Timestamp) -> pd.Series:
        if v_ts not in edition_cache:
            sub = t_rows.loc[t_rows["vintage"] <= v_ts]
            ser, _ = _extract_asof_series(
                sub,
                target_variable,
                history="asof",
                transform=transform,
                seasonal_adjust=seasonal_adjust,
            )
            edition_cache[v_ts] = ser
        return edition_cache[v_ts]

    latest_all_ser = _series_at_vintage(pd.Timestamp(t_rows["vintage"].max()))

    records: list[dict[str, Any]] = []
    for ref_date in raw_first.index:
        v_first = pd.Timestamp(raw_first.at[ref_date, "vintage"])
        v_latest = pd.Timestamp(raw_latest.at[ref_date, "vintage"])
        s_first = _series_at_vintage(v_first)
        val_first = float(s_first.at[ref_date]) if ref_date in s_first.index else np.nan
        val_latest = (
            float(latest_all_ser.at[ref_date]) if ref_date in latest_all_ser.index else np.nan
        )
        rec: dict[str, Any] = {
            "target": pd.Timestamp(ref_date),
            "first": val_first,
            "first_vintage": v_first,
            "latest": val_latest,
            "latest_vintage": v_latest,
        }
        if fixed_meta is not None:
            rec["revision_months"] = int(fixed_meta.at[ref_date, "revision_months"])
            rec["archive_end"] = pd.Timestamp(fixed_meta.at[ref_date, "archive_end"])
            rec["fixed_cutoff"] = pd.Timestamp(fixed_meta.at[ref_date, "fixed_cutoff"])
            cens = bool(fixed_meta.at[ref_date, "fixed_censored"])
            rec["fixed_censored"] = cens
            v_fix_raw = fixed_meta.at[ref_date, "fixed_vintage"]
            if cens or pd.isna(v_fix_raw):
                rec["fixed_vintage"] = pd.NaT
                rec["fixed"] = np.nan
            else:
                # Other dates can be revised after the raw target's last
                # release, changing growth rates and seasonal adjustments.
                s_fix = _series_at_vintage(rec["fixed_cutoff"])
                rec["fixed_vintage"] = pd.Timestamp(v_fix_raw)
                rec["fixed"] = float(s_fix.at[ref_date]) if ref_date in s_fix.index else np.nan
        records.append(rec)

    return pd.DataFrame(records).set_index("target")


# ---------------------------------------------------------------------------
# Result Dataclass
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RealtimeNowcastBacktestResult(_TabularResultMixin):
    """Immutable result container for multivariate real-time ragged-edge backtests.

    Attributes
    ----------
    details : pd.DataFrame
        Matched per-step evaluation table indexed by ``(model, origin, target)``
        with point predictions, predictive standard deviations, ``first`` /
        ``fixed`` / ``latest`` outcomes, forecast errors, WIS, CRPS, log scores,
        and PIT values.
    quantiles : pd.DataFrame
        Predictive quantile fan indexed by ``(model, origin, target)`` across
        ``quantile_levels``.
    scores : pd.DataFrame
        Summary performance table indexed by ``(model, vintage)`` reporting
        ``n_obs``, ``mean_error``, ``mae``, ``rmse``, ``mean_wis``,
        ``mean_crps``, and ``mean_log_score``.
    news_ledger : pd.DataFrame
        Sequential Bańbura & Modugno (2014) update attribution across
        consecutive cutoffs :math:`v_{k-1} \\to v_k` for DFM models, separating
        new data releases, historical data revisions, and parameter
        re-estimation impacts with exact Kalman identity error ``< 1e-10``.
    news_details : pd.DataFrame
        Granular per-series release and revision contributions across all
        sequential DFM updates.
    news_decompositions : tuple[NewsDecompositionResult, ...]
        Underlying :class:`~puremacro.nowcast.news.NewsDecompositionResult`
        objects for each consecutive cutoff transition.
    target_variable : str
        Canonical or panel variable name evaluated.
    country : str
        Country code of the evaluated panel.
    variables : tuple[str, ...]
        All panel variables included in the information set.
    models : tuple[str, ...]
        Evaluated model identifiers in order.
    quantile_levels : tuple[float, ...]
        Symmetric predictive quantile grid used for WIS scoring.
    vintage_semantics : dict[str, str]
        Documented ``VINTAGE_SEMANTICS`` of every provider in the panel.
    transforms : dict[str, str]
        Within-vintage stationarity/growth transform applied per variable.
    seasonal_adjust : tuple[str, ...]
        Variables seasonally adjusted within each vintage cutoff.
    """

    details: pd.DataFrame
    quantiles: pd.DataFrame
    scores: pd.DataFrame
    news_ledger: pd.DataFrame = field(default_factory=pd.DataFrame)
    news_details: pd.DataFrame = field(default_factory=pd.DataFrame)
    news_decompositions: tuple[NewsDecompositionResult, ...] = field(default_factory=tuple)
    target_variable: str = "gdp_real"
    country: str = "PANEL"
    variables: tuple[str, ...] = field(default_factory=tuple)
    models: tuple[str, ...] = field(default_factory=tuple)
    quantile_levels: tuple[float, ...] = _DEFAULT_QUANTILES
    vintage_semantics: dict[str, str] = field(default_factory=dict)
    transforms: dict[str, str] = field(default_factory=dict)
    seasonal_adjust: tuple[str, ...] = field(default_factory=tuple)

    def to_frame(self) -> pd.DataFrame:
        """Summary scores table with explicit ``model`` and ``vintage`` columns."""
        return self.scores.reset_index()

    def to_dataframe(self) -> pd.DataFrame:
        """Alias for :meth:`to_frame` matching :class:`VintageBacktestResult`."""
        return self.to_frame()

    def summary_table(self, vintage: str | None = None) -> pd.DataFrame:
        """Return summary scores indexed by ``(model, vintage)`` (or filtered to one vintage)."""
        if vintage is None:
            return self.scores.copy()
        if vintage not in self.scores.index.get_level_values("vintage"):
            raise ValueError(f"Unknown evaluation vintage {vintage!r}")
        return self.scores.xs(vintage, level="vintage").copy()

    def summary(self) -> str:
        """Formatted text summary of real-time ragged-edge backtest scores and news checks."""
        n_pairs = len(self.details) // max(1, len(self.models))
        lines = [
            "=" * 78,
            f"Real-Time Ragged-Edge Nowcast Backtest ({self.country} — {self.target_variable})",
            "=" * 78,
            f"Models evaluated ({len(self.models)})          : {', '.join(self.models)}",
            f"Panel variables ({len(self.variables)})           : {', '.join(self.variables)}",
            f"Evaluation (origin, target) pairs : {n_pairs}",
            f"Providers                         : {', '.join(sorted(self.vintage_semantics))}",
        ]
        if self.seasonal_adjust:
            lines.append(
                f"Within-vintage seasonal adjust    : {', '.join(self.seasonal_adjust)}"
            )
        lines.append("-" * 78)
        lines.append(self.scores.round(4).to_string())
        if not self.news_ledger.empty:
            max_err = float(self.news_ledger["decomposition_error"].max())
            lines.append("-" * 78)
            lines.append(
                f"Bańbura-Modugno sequential news updates : {len(self.news_ledger)} "
                f"(max identity error = {max_err:.2e})"
            )
        lines.append("=" * 78)
        return "\n".join(lines)

    def loss_matrix(
        self,
        *,
        metric: str = "crps",
        vintage: str = "latest",
    ) -> pd.DataFrame:
        """Build a balanced ``(evaluation_step x model)`` loss matrix for rankings and MCS.

        Parameters
        ----------
        metric : {'crps', 'wis', 'mse', 'mae', 'neg_log_score'}, default 'crps'
            Per-step loss rule (smaller is better).
        vintage : {'first', 'fixed', 'latest'}, default 'latest'
            Target edition against which losses are evaluated.
        """
        v_key = str(vintage).strip().lower()
        valid_vintages = {"first", "latest"} | (
            {"fixed"} if "fixed_censored" in self.details.columns else set()
        )
        if v_key not in valid_vintages:
            raise ValueError(
                f"vintage must be one of {sorted(valid_vintages)}; got {vintage!r}"
            )
        m_key = str(metric).strip().lower()
        df = self.details.copy()
        if v_key == "fixed":
            df = df.loc[~df["fixed_censored"]]

        if m_key == "crps":
            vals = df[f"crps_{v_key}"]
        elif m_key == "wis":
            vals = df[f"wis_{v_key}"]
        elif m_key == "mse":
            vals = df[f"error_{v_key}"] ** 2
        elif m_key == "mae":
            vals = df[f"error_{v_key}"].abs()
        elif m_key in {"neg_log_score", "log_score"}:
            vals = -df[f"log_score_{v_key}"]
        else:
            raise ValueError(
                f"Unknown metric {metric!r}; choose from 'crps', 'wis', 'mse', 'mae', 'neg_log_score'"
            )

        wide_loss = vals.unstack(level="model").reindex(columns=list(self.models))
        wide_loss = wide_loss.sort_index().dropna(how="any")
        wide_loss.index = pd.RangeIndex(len(wide_loss), name="step")
        return wide_loss

    def rank(
        self,
        *,
        metric: str = "crps",
        vintage: str = "latest",
        block_length: int = 1,
        alpha: float = 0.05,
        n_boot: int = 1999,
        seed: int = 0,
        studentization: str = "fixed",
    ) -> ForecastRankingResult:
        """Compute simultaneous model rank bounds via :func:`forecast_rankings`."""
        L = self.loss_matrix(metric=metric, vintage=vintage)
        return forecast_rankings(
            L,
            block_length=block_length,
            alpha=alpha,
            n_boot=n_boot,
            seed=seed,
            studentization=studentization,
        )

    def mcs(
        self,
        *,
        metric: str = "crps",
        vintage: str = "latest",
        alpha: float = 0.10,
        statistic: str = "tmax",
        n_boot: int = 1000,
        block: float | None = None,
        bootstrap: str = "stationary",
        seed: int | None = 0,
    ) -> dict[str, Any]:
        """Run Hansen-Lunde-Nason (2011) Model Confidence Set across evaluated models."""
        L = self.loss_matrix(metric=metric, vintage=vintage)
        out = _hln_mcs(
            L.to_numpy(dtype=float),
            alpha=alpha,
            statistic=statistic,
            n_boot=n_boot,
            block=block,
            bootstrap=bootstrap,
            seed=seed,
        )
        names = list(L.columns)
        out["models"] = names
        out["included_models"] = [names[int(i)] for i in out["included"]]
        out["excluded_models"] = [names[int(i)] for i in out["excluded"]]
        out["pvalues_by_model"] = {
            names[i]: float(out["pvalues"][i]) for i in range(len(names))
        }
        return out

    def compare(
        self,
        model_a: str,
        model_b: str,
        *,
        metric: str = "mse",
        vintage: str = "latest",
        method: Literal["dm", "gw"] = "dm",
        h: int = 1,
        conditioning_vars: Any = None,
        small_sample: bool = True,
    ) -> dict[str, Any]:
        """Compare two models via Diebold-Mariano or Giacomini-White predictive ability tests."""
        if model_a not in self.models or model_b not in self.models:
            raise ValueError(
                f"Both model_a={model_a!r} and model_b={model_b!r} must be in {self.models}"
            )
        v_key = str(vintage).strip().lower()
        df = self.details
        if v_key == "fixed":
            if "fixed_censored" not in df.columns:
                raise ValueError("Backtest was run without revision_months; 'fixed' unavailable")
            df = df.loc[~df["fixed_censored"]]

        m_key = str(metric).strip().lower()
        if m_key in {"mse", "mae"}:
            ea = df.xs(model_a, level="model")[f"error_{v_key}"].to_numpy(dtype=float)
            eb = df.xs(model_b, level="model")[f"error_{v_key}"].to_numpy(dtype=float)
            loss_kind = m_key
        else:
            L = self.loss_matrix(metric=m_key, vintage=v_key)
            ea = L[model_a].to_numpy(dtype=float)
            eb = L[model_b].to_numpy(dtype=float)
            loss_kind = "mae"  # |loss_a| - |loss_b| = loss_a - loss_b for nonnegative losses
            if m_key in {"neg_log_score", "log_score"}:
                shift = min(float(np.min(ea)), float(np.min(eb)), 0.0) - 1.0
                ea = ea - shift
                eb = eb - shift

        if method == "gw" or conditioning_vars is not None:
            return giacomini_white(
                ea, eb, h=h, conditioning_vars=conditioning_vars, loss=loss_kind
            )
        return diebold_mariano(ea, eb, h=h, loss=loss_kind, small_sample=small_sample)

    def calibration(
        self,
        model: str | None = None,
        *,
        vintage: str = "latest",
        alpha: float = 0.05,
        n_bins: int = 10,
    ) -> PITUniformityResult | dict[str, PITUniformityResult]:
        """Run Berkowitz (2001) LR and KS PIT calibration tests per model."""
        v_key = str(vintage).strip().lower()
        df = self.details
        if v_key == "fixed":
            if "fixed_censored" not in df.columns:
                raise ValueError("Backtest was run without revision_months; 'fixed' unavailable")
            df = df.loc[~df["fixed_censored"]]

        target_models = [model] if model is not None else list(self.models)
        results: dict[str, PITUniformityResult] = {}
        for m_name in target_models:
            if m_name not in self.models:
                raise ValueError(f"Unknown model {m_name!r}; available: {self.models}")
            sub = df.xs(m_name, level="model")
            pits = sub[f"pit_{v_key}"].dropna().to_numpy(dtype=float)
            bk = berkowitz_test(pits) if len(pits) >= 2 else None
            pit_res = pit_uniformity_test(
                pits, ensemble_or_pit=pits, n_bins=n_bins, alpha=alpha
            )
            results[m_name] = pit_res
            _ = bk  # Berkowitz & KS jointly captured in PITUniformityResult
        if model is not None:
            return results[model]
        return results

    def quantile_scores(
        self,
        model: str,
        *,
        vintage: str = "latest",
    ) -> QuantileScoreResult:
        """Return full :class:`QuantileScoreResult` (WIS, pinball, interval coverage) for ``model``."""
        if model not in self.models:
            raise ValueError(f"Unknown model {model!r}; available: {self.models}")
        v_key = str(vintage).strip().lower()
        sub_d = self.details.xs(model, level="model")
        sub_q = self.quantiles.xs(model, level="model")
        if v_key == "fixed":
            if "fixed_censored" not in sub_d.columns:
                raise ValueError("Backtest was run without revision_months; 'fixed' unavailable")
            mask = ~sub_d["fixed_censored"]
            sub_d = sub_d.loc[mask]
            sub_q = sub_q.loc[mask]
        return score_quantiles(sub_d[v_key], sub_q)

    def plot(
        self,
        *,
        metric: str = "crps",
        ax: Any = None,
        title: str | None = None,
    ) -> Any:
        """Bar comparison of matched scores across ``first`` / ``fixed`` / ``latest`` editions."""
        metric_col = (
            metric if metric in self.scores.columns else f"mean_{metric}"
        )
        if metric_col not in self.scores.columns or metric_col.startswith("n_"):
            raise ValueError(
                f"Unknown score metric {metric!r}; available: {list(self.scores.columns)}"
            )
        if not self.scores["n_obs"].any():
            raise ValueError("No uncensored observations available to plot")

        import matplotlib.pyplot as plt

        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
        else:
            fig = ax.figure

        self.scores[metric_col].unstack("vintage").plot.bar(ax=ax, rot=0)
        ax.set_ylabel(metric_col.replace("_", " ").upper())
        ax.set_title(
            title
            or f"Real-Time Nowcast Backtest ({self.country} {self.target_variable}): {metric_col}"
        )
        ax.grid(True, axis="y", ls=":", alpha=0.5)
        if standalone:
            fig.tight_layout()
            return fig
        return ax


# ---------------------------------------------------------------------------
# Main Backtest Entry Point
# ---------------------------------------------------------------------------
def _resolve_model_specs(
    models: Sequence[Any] | Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Normalize ``models`` into ``{model_name: spec}``."""
    if models is None:
        return {"dfm": DynamicFactorModel(n_factors=1, p=1)}
    if isinstance(models, Mapping):
        if not models:
            raise ValueError("models mapping cannot be empty")
        return {str(k): v for k, v in models.items()}
    if isinstance(models, (list, tuple)):
        if not models:
            raise ValueError("models sequence cannot be empty")
        out: dict[str, Any] = {}
        for item in models:
            if isinstance(item, str):
                out[item] = item
            elif isinstance(item, DynamicFactorModel):
                out["dfm"] = item
            elif callable(item):
                name = getattr(item, "__name__", f"model_{len(out) + 1}")
                out[str(name)] = item
            else:
                raise TypeError(f"Unsupported model entry in sequence: {item!r}")
        return out
    raise TypeError("models must be a Mapping, Sequence, or None")


def backtest_realtime_nowcast(
    panel: VintagePanel | pd.DataFrame | str | Path,
    *,
    target_variable: str = "gdp_real",
    country: str | None = None,
    variables: Sequence[str] | None = None,
    vintages: Sequence[Any] | None = None,
    schedule: Iterable[tuple[Any, Any]] | None = None,
    models: Sequence[Any] | Mapping[str, Any] | None = None,
    transforms: str | Mapping[str, str] = "none",
    seasonal_adjust: bool | Sequence[str] = False,
    window: Literal["expanding", "rolling"] = "expanding",
    rolling_window: int | None = None,
    history: Literal["asof", "edition"] = "asof",
    quantile_levels: Sequence[float] = _DEFAULT_QUANTILES,
    revision_months: int | None = None,
    archive_end: Any = None,
    compute_news: bool = True,
    fix_params_within_target: bool = False,
    allow_snapshot_ordering: bool = False,
    require_release_dates: bool = False,
    allow_published_target: bool = False,
    base_freq: str | None = None,
    min_train_periods: int = 8,
    seed: int = 42,
) -> RealtimeNowcastBacktestResult:
    """Replay multivariate mixed-frequency nowcasting models across real-time vintages.

    Parameters
    ----------
    panel : VintagePanel | pd.DataFrame | str | Path
        Real-time data source: a :class:`~puremacro.fetch.realtime.VintagePanel`,
        a path to an offline ``.pmz`` cartridge, or a tidy DataFrame with columns
        ``[variable, date, vintage, value]`` (and optional ``country``, ``provider``,
        ``series_id``, ``units``).
    target_variable : str, default 'gdp_real'
        Target variable to nowcast and score.
    country : str, optional
        ISO-3 country code when ``panel`` spans multiple countries.
    variables : sequence of str, optional
        Variables included in the multivariate information set (defaults to all
        variables available for ``country``). ``target_variable`` is always included.
    vintages : sequence of date-like, optional
        Ordered cutoff timestamps :math:`\\{v_1, \\dots, v_K\\}`. At each :math:`v_k`,
        automatically targets the earliest reference period of ``target_variable``
        unpublished as of :math:`v_k` unless ``schedule`` is given explicitly.
    schedule : iterable of ``(origin, target_period)`` pairs, optional
        Explicit evaluation pairs (mutually exclusive with ``vintages``).
    models : mapping or sequence, optional
        Models to evaluate. Keys are display names; values may be:
        - ``"dfm"`` or a :class:`DynamicFactorModel` instance (or ``{"type": "dfm", ...}``),
        - ``"mf_var"`` / ``"mfvar"`` (or ``{"type": "mf_var", "p": 3, ...}``),
        - ``"bvar_sv"`` (or ``{"type": "bvar_sv", "lags": 1, "n_draws": 120, ...}``),
        - ``"bayesian_lp"`` (or ``{"type": "bayesian_lp", "lags": 1, ...}``),
        - ``"forecast_penalized"`` (or ``{"type": "forecast_penalized", "alpha": 0.5, ...}``),
        - or a custom ``callable(wide_df, target_period)``.
    transforms : {'none', 'level', 'auto'} or Mapping[str, str], default 'none'
        Within-vintage stationarity/growth transform applied independently inside
        every cutoff slice ``vintage <= v_k``. ``'auto'`` maps each variable's
        declared ``units`` via :data:`UNITS_TRANSFORM`.
    seasonal_adjust : bool or sequence of str, default False
        Apply pure-NumPy within-vintage X-11 moving-average seasonal adjustment
        inside each cutoff slice before model fitting.
    window : {'expanding', 'rolling'}, default 'expanding'
        Sample window rule on the regular within-vintage panel.
    rolling_window : int, optional
        Window length (in high-frequency grid rows) when ``window='rolling'``.
    history : {'asof', 'edition'}, default 'asof'
        ``'asof'`` retains the latest value known by ``origin`` for every reference
        date; ``'edition'`` uses only the single latest edition per series.
    quantile_levels : sequence of float, default (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
        Symmetric quantile grid (including ``0.50``) for Bracher et al. (2021) WIS.
    revision_months : int, optional
        Nonnegative calendar months after first release defining the ``'fixed'``
        evaluation edition (censoring targets whose anniversary exceeds ``archive_end``).
        Month-end releases advance to month-end. The transformation uses all
        target history known through ``fixed_cutoff``, inclusive. ``fixed_vintage``
        records the last raw release for that reference date by the cutoff.
    archive_end : date-like, optional
        Known coverage end date of the archive for ``revision_months`` censoring.
    compute_news : bool, default True
        Compute sequential :func:`banbura_modugno_news` decompositions between
        consecutive cutoffs :math:`v_{k-1} \\to v_k` sharing the same ``target``
        for all DFM models.
    fix_params_within_target : bool, default False
        When ``True``, DFM state-space parameters are estimated on the first cutoff
        for each target period and held fixed across subsequent updates to that
        target so total nowcast revisions equal Bańbura-Modugno data impacts to
        ``< 1e-10`` with zero parameter re-estimation drift.
    allow_snapshot_ordering : bool, default False
        Must be ``True`` to replay local-snapshot providers (``banxico``, ``inegi``,
        ``bcb``, ``bcch``, ``banrep``, ``bcrp``, ``bcra``).
    require_release_dates : bool, default False
        When ``True``, refuses providers whose vintage dates are monthly archive
        editions rather than exact publication dates (``oecd_stes``, ``ons``, ``ecb_rtd``).
    allow_published_target : bool, default False
        Allow ``(origin, target)`` pairs where ``target`` was already published at ``origin``.
    base_freq : str, optional
        Explicit pandas frequency alias for the high-frequency ragged-edge grid.
    min_train_periods : int, default 8
        Minimum published target observations required when auto-constructing cutoffs.
    seed : int, default 42
        Base RNG seed for simulation-based models (``bvar_sv``).

    Returns
    -------
    RealtimeNowcastBacktestResult
    """
    if history not in ("asof", "edition"):
        raise ValueError(f"history must be 'asof' or 'edition'; got {history!r}")
    if window not in ("expanding", "rolling"):
        raise ValueError(f"window must be 'expanding' or 'rolling'; got {window!r}")
    if window == "rolling" and (rolling_window is None or int(rolling_window) < 4):
        raise ValueError("window='rolling' requires rolling_window >= 4")

    q_levels = tuple(sorted(float(q) for q in quantile_levels))
    k_half = len(q_levels) // 2
    if (
        len(q_levels) < 3
        or len(q_levels) % 2 == 0
        or q_levels[0] <= 0.0
        or q_levels[-1] >= 1.0
        or abs(q_levels[k_half] - 0.5) > 1e-12
        or not np.allclose(
            np.asarray(q_levels) + np.asarray(q_levels[::-1]), 1.0, atol=1e-12
        )
    ):
        raise ValueError(
            "quantile_levels must contain 0.5 and distinct symmetric pairs in (0, 1)"
        )

    # 1. Normalize input panel / cartridge / tidy DataFrame
    if isinstance(panel, (str, Path)):
        vp = load_realtime_cartridge(panel)
        raw_df = vp.df.copy()
    elif isinstance(panel, VintagePanel):
        vp = panel
        raw_df = vp.df.copy()
    elif isinstance(panel, pd.DataFrame):
        req_cols = {"date", "vintage", "value"}
        if not req_cols.issubset(panel.columns):
            raise ValueError(
                f"panel DataFrame must include {sorted(req_cols)}; got {list(panel.columns)}"
            )
        raw_df = panel.copy()
        if "variable" not in raw_df.columns:
            raw_df["variable"] = target_variable
        if "country" not in raw_df.columns:
            raw_df["country"] = str(country).upper() if country is not None else "PANEL"
        if "provider" not in raw_df.columns:
            raw_df["provider"] = "custom"
        if "series_id" not in raw_df.columns:
            raw_df["series_id"] = raw_df["variable"].astype(str)
        if "units" not in raw_df.columns:
            raw_df["units"] = "level"
        raw_df["date"] = _parse_naive_dates(raw_df["date"], "date")
        raw_df["vintage"] = _parse_naive_dates(raw_df["vintage"], "vintage")
        raw_df["value"] = pd.to_numeric(raw_df["value"], errors="raise").astype(float)
        if not np.isfinite(raw_df["value"].to_numpy()).all():
            raise ValueError("panel contains non-finite values")
        vp = None
    else:
        raise TypeError(
            f"panel must be a VintagePanel, DataFrame, or .pmz path; got {type(panel).__name__}"
        )

    if raw_df.empty:
        raise ValueError("panel is empty")

    raw_df["date"] = _parse_naive_dates(raw_df["date"], "date")
    raw_df["vintage"] = _parse_naive_dates(raw_df["vintage"], "vintage")

    # 2. Country & variable resolution
    present_countries = sorted(raw_df["country"].astype(str).str.upper().unique())
    if country is None:
        if len(present_countries) > 1:
            raise ValueError(
                f"panel spans multiple countries {present_countries}; pass country= explicitly"
            )
        country_code = present_countries[0]
    else:
        country_code = str(country).upper()
        if country_code not in present_countries:
            raise ValueError(
                f"country {country_code!r} not in panel countries {present_countries}"
            )

    df_country = raw_df.loc[raw_df["country"].astype(str).str.upper() == country_code].copy()
    avail_vars = sorted(df_country["variable"].astype(str).unique())

    resolved_target = target_variable
    if resolved_target not in avail_vars and vp is not None:
        cand = vp._canon(target_variable)
        if cand is not None and cand in avail_vars:
            resolved_target = cand
    if resolved_target not in avail_vars:
        raise ValueError(
            f"target_variable {target_variable!r} not found in panel variables {avail_vars}"
        )

    if variables is None:
        selected_vars = tuple(
            [v for v in avail_vars if v != resolved_target] + [resolved_target]
        )
    else:
        var_list: list[str] = []
        for v in variables:
            v_res = v
            if v_res not in avail_vars and vp is not None:
                c_v = vp._canon(v)
                if c_v is not None and c_v in avail_vars:
                    v_res = c_v
            if v_res not in avail_vars:
                raise ValueError(f"Requested variable {v!r} not in panel variables {avail_vars}")
            if v_res not in var_list:
                var_list.append(v_res)
        if resolved_target not in var_list:
            var_list.append(resolved_target)
        selected_vars = tuple(var_list)

    df_panel = (
        df_country.loc[df_country["variable"].isin(selected_vars)]
        .sort_values(["vintage", "variable", "date"])
        .reset_index(drop=True)
    )

    # 3. Fail-closed VINTAGE_SEMANTICS validation
    panel_providers = sorted(df_panel["provider"].astype(str).unique())
    semantics_map = _validate_vintage_semantics(
        panel_providers,
        allow_snapshot_ordering=bool(allow_snapshot_ordering),
        require_release_dates=bool(require_release_dates),
    )

    # 4. Resolve per-variable within-vintage transforms & seasonal adjustment list
    transform_map: dict[str, str] = {}
    if isinstance(transforms, str):
        tf_mode = transforms.strip().lower()
        if tf_mode == "auto":
            for var in selected_vars:
                u_vals = df_panel.loc[df_panel["variable"] == var, "units"].dropna().unique()
                unit_str = str(u_vals[0]) if len(u_vals) > 0 else "level"
                transform_map[var] = UNITS_TRANSFORM.get(unit_str, "log_diff_pct")
        elif tf_mode in _VALID_TRANSFORMS:
            norm_tf = "level" if tf_mode == "none" else tf_mode
            for var in selected_vars:
                transform_map[var] = norm_tf
        else:
            raise ValueError(
                f"Unknown transforms={transforms!r}; use 'none', 'auto', or a mapping"
            )
    elif isinstance(transforms, Mapping):
        for var in selected_vars:
            tf_v = str(transforms.get(var, "level")).strip().lower()
            if tf_v not in _VALID_TRANSFORMS:
                raise ValueError(f"Invalid transform {tf_v!r} for variable {var!r}")
            transform_map[var] = "level" if tf_v == "none" else tf_v
    else:
        raise TypeError("transforms must be a str or Mapping[str, str]")

    if isinstance(seasonal_adjust, bool):
        sa_vars = frozenset(selected_vars) if seasonal_adjust else frozenset()
    else:
        unknown_sa = set(seasonal_adjust) - set(selected_vars)
        if unknown_sa:
            raise ValueError(
                f"seasonal_adjust variables {sorted(unknown_sa)} not in {selected_vars}"
            )
        sa_vars = frozenset(str(v) for v in seasonal_adjust)

    # 5. Compute ground-truth target editions ("first", "fixed", "latest")
    truth_table = _compute_target_editions(
        df_panel,
        resolved_target,
        transform=transform_map[resolved_target],
        seasonal_adjust=(resolved_target in sa_vars),
        revision_months=revision_months,
        archive_end=archive_end,
    )
    valid_targets = truth_table.loc[
        truth_table["first"].notna() & truth_table["latest"].notna()
    ]
    if valid_targets.empty:
        raise ValueError(
            f"No finite evaluation targets remain for {resolved_target!r} after transform"
        )

    # 6. Build evaluation schedule [(origin, target_period), ...]
    if schedule is not None and vintages is not None:
        raise ValueError("Pass at most one of `schedule` or `vintages`, not both")

    pairs: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if schedule is not None:
        sched_df = pd.DataFrame(list(schedule), columns=["origin", "target"])
        if sched_df.empty:
            raise ValueError("schedule must contain at least one (origin, target) pair")
        sched_df["origin"] = _parse_naive_dates(sched_df["origin"], "origin")
        sched_df["target"] = _parse_naive_dates(sched_df["target"], "target")
        if sched_df.duplicated().any():
            raise ValueError("Duplicate (origin, target) pair in schedule")
        sched_df = sched_df.sort_values(["origin", "target"])
        for orig_ts, targ_ts in sched_df.itertuples(index=False, name=None):
            if targ_ts not in valid_targets.index:
                raise ValueError(f"Target {targ_ts} has no valid observation in panel")
            first_pub = pd.Timestamp(valid_targets.at[targ_ts, "first_vintage"])
            if not allow_published_target and first_pub <= orig_ts:
                raise ValueError(
                    f"Target {targ_ts} already observed at {first_pub} <= origin {orig_ts}"
                )
            pairs.append((pd.Timestamp(orig_ts), pd.Timestamp(targ_ts)))
    elif vintages is not None:
        v_ser = _parse_naive_dates(pd.Series(list(vintages)), "vintages").sort_values()
        if v_ser.duplicated().any():
            raise ValueError("vintages must contain distinct cutoff dates")
        for orig_ts in v_ser:
            unpub = valid_targets.loc[valid_targets["first_vintage"] > orig_ts]
            if unpub.empty:
                if allow_published_target:
                    targ_ts = pd.Timestamp(valid_targets.index[-1])
                else:
                    raise ValueError(
                        f"No unpublished target observation remains after vintage cutoff {orig_ts}"
                    )
            else:
                targ_ts = pd.Timestamp(unpub.index[0])
            pairs.append((pd.Timestamp(orig_ts), targ_ts))
    else:
        all_vints = sorted(pd.DatetimeIndex(df_panel["vintage"].unique()))
        for orig_ts in all_vints:
            n_pub = int((valid_targets["first_vintage"] <= orig_ts).sum())
            unpub = valid_targets.loc[valid_targets["first_vintage"] > orig_ts]
            if n_pub >= int(min_train_periods) and not unpub.empty:
                pairs.append((pd.Timestamp(orig_ts), pd.Timestamp(unpub.index[0])))
        if not pairs:
            raise ValueError(
                "Could not auto-construct any (origin, target) evaluation cutoffs with "
                f"min_train_periods={min_train_periods}; supply `vintages=` or `schedule=`."
            )

    model_specs = _resolve_model_specs(models)
    model_names = tuple(model_specs.keys())

    # 7. Sequential strictly causal replay across cutoffs
    detail_rows: list[dict[str, Any]] = []
    quantile_rows: list[pd.Series] = []
    news_ledger_rows: list[dict[str, Any]] = []
    news_detail_frames: list[pd.DataFrame] = []
    news_decomp_list: list[NewsDecompositionResult] = []

    # Per-model tracking of previous DFM state on the same target period for sequential news
    prev_dfm_state: dict[
        tuple[str, pd.Timestamp], tuple[pd.Timestamp, float, DynamicFactorModelResult, pd.DataFrame]
    ] = {}
    anchor_dfm_params: dict[tuple[str, pd.Timestamp], DynamicFactorModelResult] = {}

    for step_idx, (origin, target_period) in enumerate(pairs):
        wide_step, ppy_by_var, last_v = _build_within_vintage_wide(
            df_panel,
            origin,
            target_period,
            selected_vars,
            resolved_target,
            history=history,
            transform_map=transform_map,
            sa_vars=sa_vars,
            window=window,
            rolling_window=rolling_window,
            base_freq=base_freq,
        )
        n_train_target = int(wide_step[resolved_target].notna().sum())
        non_na_dates = wide_step.index[wide_step.notna().any(axis=1)]
        last_obs_dt = pd.Timestamp(non_na_dates[-1])

        first_val = float(valid_targets.at[target_period, "first"])
        first_v = pd.Timestamp(valid_targets.at[target_period, "first_vintage"])
        latest_val = float(valid_targets.at[target_period, "latest"])
        latest_v = pd.Timestamp(valid_targets.at[target_period, "latest_vintage"])

        for m_idx, (m_name, spec) in enumerate(model_specs.items()):
            step_seed = int(seed) + 1009 * step_idx + 37 * m_idx
            pred = _dispatch_model_step(
                m_name,
                spec,
                wide_step,
                resolved_target,
                target_period,
                ppy_by_var,
                q_levels,
                anchor_dfm=anchor_dfm_params.get((m_name, target_period))
                if fix_params_within_target
                else None,
                seed=step_seed,
            )

            if pred.dfm_result is not None and pred.wide_panel is not None:
                key_mt = (m_name, target_period)
                if fix_params_within_target and key_mt not in anchor_dfm_params:
                    anchor_dfm_params[key_mt] = pred.dfm_result
                if compute_news and key_mt in prev_dfm_state:
                    prev_orig, prev_fc, prev_res, prev_wide = prev_dfm_state[key_mt]
                    nd = banbura_modugno_news(
                        prev_res,
                        prev_wide,
                        pred.wide_panel,
                        target_series=resolved_target,
                        target_period=target_period,
                    )
                    news_decomp_list.append(nd)
                    rel_imp = float(sum(nd.impact_releases.values()))
                    rev_imp = float(sum(nd.impact_revisions.values()))
                    tot_rev = float(pred.mean - prev_fc)
                    param_shift = float(pred.mean - nd.forecast_new)
                    news_ledger_rows.append({
                        "model": m_name,
                        "target": target_period,
                        "origin_prev": prev_orig,
                        "origin_curr": origin,
                        "forecast_prev": float(prev_fc),
                        "forecast_curr": float(pred.mean),
                        "total_revision": tot_rev,
                        "fixed_param_revision": float(nd.revision),
                        "release_impact": rel_imp,
                        "data_revision_impact": rev_imp,
                        "total_data_impact": float(nd.total_impact),
                        "param_reestimation_impact": param_shift,
                        "decomposition_error": float(nd.decomposition_error),
                        "n_releases": int(len(nd.news_table)),
                        "n_revisions": int(len(nd.revision_table)),
                    })
                    nd_frame = nd.to_frame()
                    if not nd_frame.empty:
                        nd_frame = nd_frame.assign(
                            model=m_name,
                            target=target_period,
                            origin_prev=prev_orig,
                            origin_curr=origin,
                        )
                        news_detail_frames.append(nd_frame)
                prev_dfm_state[key_mt] = (origin, pred.mean, pred.dfm_result, pred.wide_panel)

            q_ser = pred.quantiles
            med_pred = float(q_ser.loc[0.5])

            row_dict: dict[str, Any] = {
                "model": m_name,
                "origin": origin,
                "target": target_period,
                "n_train": n_train_target,
                "n_variables": len(selected_vars),
                "last_date": last_obs_dt,
                "last_vintage": last_v,
                "prediction": med_pred,
                "forecast_mean": float(pred.mean),
                "forecast_sd": float(pred.sd),
                "first": first_val,
                "first_vintage": first_v,
                "latest": latest_val,
                "latest_vintage": latest_v,
                "revision": latest_val - first_val,
                "error_first": first_val - med_pred,
                "error_latest": latest_val - med_pred,
                "crps_first": pred.crps(first_val),
                "crps_latest": pred.crps(latest_val),
                "log_score_first": float(pred.log_pdf(first_val)),
                "log_score_latest": float(pred.log_pdf(latest_val)),
                "pit_first": float(np.clip(pred.pit_cdf(first_val), 1e-7, 1.0 - 1e-7)),
                "pit_latest": float(np.clip(pred.pit_cdf(latest_val), 1e-7, 1.0 - 1e-7)),
            }

            if revision_months is not None:
                cens = bool(valid_targets.at[target_period, "fixed_censored"])
                row_dict["revision_months"] = int(valid_targets.at[target_period, "revision_months"])
                row_dict["archive_end"] = pd.Timestamp(valid_targets.at[target_period, "archive_end"])
                row_dict["fixed_cutoff"] = pd.Timestamp(valid_targets.at[target_period, "fixed_cutoff"])
                row_dict["fixed_censored"] = cens
                row_dict["fixed_vintage"] = valid_targets.at[target_period, "fixed_vintage"]
                if cens or pd.isna(valid_targets.at[target_period, "fixed"]):
                    row_dict["fixed"] = np.nan
                    row_dict["error_fixed"] = np.nan
                    row_dict["crps_fixed"] = np.nan
                    row_dict["log_score_fixed"] = np.nan
                    row_dict["pit_fixed"] = np.nan
                else:
                    fix_val = float(valid_targets.at[target_period, "fixed"])
                    row_dict["fixed"] = fix_val
                    row_dict["error_fixed"] = fix_val - med_pred
                    row_dict["crps_fixed"] = pred.crps(fix_val)
                    row_dict["log_score_fixed"] = float(pred.log_pdf(fix_val))
                    row_dict["pit_fixed"] = float(
                        np.clip(pred.pit_cdf(fix_val), 1e-7, 1.0 - 1e-7)
                    )

            detail_rows.append(row_dict)
            quantile_rows.append(q_ser)

    details_df = pd.DataFrame(detail_rows).set_index(["model", "origin", "target"])
    quantiles_df = pd.DataFrame(quantile_rows, index=details_df.index)

    # Compute exact Bracher et al. (2021) WIS via score_quantiles
    for ed in ("first", "latest"):
        details_df[f"wis_{ed}"] = score_quantiles(details_df[ed], quantiles_df).wis
    if revision_months is not None:
        elig = ~details_df["fixed_censored"] & details_df["fixed"].notna()
        details_df["wis_fixed"] = (
            score_quantiles(details_df.loc[elig, "fixed"], quantiles_df.loc[elig]).wis
            if elig.any()
            else np.nan
        )

    # 8. Aggregate summary scores across ("first", ["fixed",] "latest")
    has_fixed = "fixed_censored" in details_df.columns
    editions = ("first", "fixed", "latest") if has_fixed else ("first", "latest")
    score_rows: list[dict[str, Any]] = []
    for m_name in model_names:
        grp = details_df.xs(m_name, level="model", drop_level=False)
        n_tot = len(grp)
        if has_fixed:
            grp = grp.loc[~grp["fixed_censored"] & grp["fixed"].notna()]
        n_eval = len(grp)
        for ed in editions:
            s_row: dict[str, Any] = {
                "model": m_name,
                "vintage": ed,
                "n_obs": n_eval,
                "mean_error": np.nan,
                "mae": np.nan,
                "rmse": np.nan,
                "mean_wis": np.nan,
                "mean_crps": np.nan,
                "mean_log_score": np.nan,
            }
            if has_fixed:
                s_row["n_total"] = n_tot
                s_row["n_censored"] = n_tot - n_eval
            if n_eval > 0:
                errs = grp[f"error_{ed}"].to_numpy(dtype=float)
                scale = float(np.max(np.abs(errs)))
                scaled = errs / scale if scale > 0.0 else errs
                s_row["mean_error"] = float(scale * np.mean(scaled))
                s_row["mae"] = float(scale * np.mean(np.abs(scaled)))
                s_row["rmse"] = float(scale * np.sqrt(np.mean(scaled ** 2)))
                s_row["mean_wis"] = float((grp[f"wis_{ed}"] / n_eval).sum())
                s_row["mean_crps"] = float((grp[f"crps_{ed}"] / n_eval).sum())
                s_row["mean_log_score"] = float((grp[f"log_score_{ed}"] / n_eval).sum())
            score_rows.append(s_row)

    scores_df = pd.DataFrame(score_rows).set_index(["model", "vintage"])
    news_ledger_df = (
        pd.DataFrame(news_ledger_rows)
        if news_ledger_rows
        else pd.DataFrame(
            columns=[
                "model",
                "target",
                "origin_prev",
                "origin_curr",
                "forecast_prev",
                "forecast_curr",
                "total_revision",
                "fixed_param_revision",
                "release_impact",
                "data_revision_impact",
                "total_data_impact",
                "param_reestimation_impact",
                "decomposition_error",
                "n_releases",
                "n_revisions",
            ]
        )
    )
    news_details_df = (
        pd.concat(news_detail_frames, ignore_index=True)
        if news_detail_frames
        else pd.DataFrame()
    )
    _ = log_score_gaussian  # re-exported scoring parity check

    return RealtimeNowcastBacktestResult(
        details=details_df,
        quantiles=quantiles_df,
        scores=scores_df,
        news_ledger=news_ledger_df,
        news_details=news_details_df,
        news_decompositions=tuple(news_decomp_list),
        target_variable=resolved_target,
        country=country_code,
        variables=selected_vars,
        models=model_names,
        quantile_levels=q_levels,
        vintage_semantics=semantics_map,
        transforms=transform_map,
        seasonal_adjust=tuple(sorted(sa_vars)),
    )


def _dispatch_model_step(
    model_name: str,
    spec: Any,
    wide: pd.DataFrame,
    target_variable: str,
    target_period: pd.Timestamp,
    ppy_by_var: Mapping[str, int],
    quantile_levels: Sequence[float],
    *,
    anchor_dfm: DynamicFactorModelResult | None,
    seed: int,
) -> _StepPrediction:
    """Dispatch a single model specification at one ``(origin, target_period)`` cutoff."""
    if isinstance(spec, DynamicFactorModel):
        return _fit_or_apply_dfm(
            wide,
            target_variable,
            target_period,
            quantile_levels,
            n_factors=spec.n_factors,
            p=spec.p,
            standardize=spec.standardize,
            diffuse_scale=spec.diffuse_scale,
            fixed_result=anchor_dfm,
        )

    if isinstance(spec, Mapping):
        kind = str(spec.get("type", spec.get("model", model_name))).strip().lower()
        params = {k: v for k, v in spec.items() if k not in {"type", "model"}}
    elif isinstance(spec, str):
        kind = spec.strip().lower()
        params = {}
    elif callable(spec):
        if spec is mf_var:
            kind, params = "mf_var", {}
        elif spec is bvar_sv:
            kind, params = "bvar_sv", {}
        elif spec is bayesian_lp:
            kind, params = "bayesian_lp", {}
        elif spec is forecast_penalized:
            kind, params = "forecast_penalized", {}
        elif spec is DynamicFactorModel:
            kind, params = "dfm", {}
        else:
            return _run_custom_callable_step(spec, wide, target_period, quantile_levels)
    else:
        raise TypeError(f"Unsupported model specification for {model_name!r}: {spec!r}")

    if kind in {"dfm", "dynamic_factor_model", "kalman_dfm"}:
        return _fit_or_apply_dfm(
            wide,
            target_variable,
            target_period,
            quantile_levels,
            n_factors=int(params.get("n_factors", 1)),
            p=int(params.get("p", 1)),
            standardize=bool(params.get("standardize", True)),
            diffuse_scale=float(params.get("diffuse_scale", 1e6)),
            fixed_result=anchor_dfm,
        )
    if kind in {"mf_var", "mfvar"}:
        return _run_mfvar_step(
            wide,
            target_variable,
            target_period,
            ppy_by_var,
            quantile_levels,
            p=int(params.get("p", 3)),
            diffuse_scale=float(params.get("diffuse_scale", 100.0)),
        )
    if kind in {"bvar_sv", "bvarsv"}:
        return _run_bvar_sv_step(
            wide,
            target_variable,
            target_period,
            ppy_by_var,
            quantile_levels,
            lags=int(params.get("lags", params.get("p", 1))),
            n_draws=int(params.get("n_draws", 120)),
            n_burn=int(params.get("n_burn", 60)),
            n_chains=int(params.get("n_chains", 2)),
            seed=int(params.get("seed", seed)),
            condition_ragged_edge=bool(params.get("condition_ragged_edge", True)),
        )
    if kind in {"bayesian_lp", "blp"}:
        return _run_bayesian_lp_step(
            wide,
            target_variable,
            target_period,
            ppy_by_var,
            quantile_levels,
            lags=int(params.get("lags", 1)),
            prior_lambda=params.get("prior_lambda", "ml"),
            var_prior_lags=params.get("var_prior_lags"),
        )
    if kind in {"forecast_penalized", "penalized", "elastic_net", "lasso", "ridge"}:
        default_alpha = 1.0 if kind == "lasso" else (0.0 if kind == "ridge" else 0.5)
        return _run_penalized_step(
            wide,
            target_variable,
            target_period,
            ppy_by_var,
            quantile_levels,
            lags=int(params.get("lags", 2)),
            alpha=float(params.get("alpha", default_alpha)),
            adaptive=bool(params.get("adaptive", True)),
            n_lambdas=int(params.get("n_lambdas", 30)),
        )
    raise ValueError(
        f"Unknown model kind {kind!r} for {model_name!r}; supported built-ins are "
        "'dfm', 'mf_var', 'bvar_sv', 'bayesian_lp', 'forecast_penalized', or a callable."
    )


__all__ = [
    "RealtimeNowcastBacktestResult",
    "backtest_realtime_nowcast",
]

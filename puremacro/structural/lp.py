"""Local-projection targets with joint time-series sampling covariance."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import warnings

import numpy as np
import pandas as pd

from puremacro._linalg import scaled_inv_xtx
from puremacro.inference._ols_helpers import ols_hac
from .bridge import MomentTargets

# pandas 2.2 renamed the period-end offset aliases and pandas 3 removed the old
# spellings for offsets (DatetimeIndex) while still requiring them for Period.
_OFFSET_RENAMES = {"A": "YE", "Y": "YE", "Q": "QE", "M": "ME",
                   "BA": "BYE", "BY": "BYE", "BQ": "BQE", "BM": "BME"}


def _pandas_has_end_aliases() -> bool:
    try:
        pd.tseries.frequencies.to_offset("QE")
    except ValueError:  # pandas < 2.2
        return False
    return True


_HAS_END_ALIASES = _pandas_has_end_aliases()


def _expected_grid(index: pd.Index, frequency: str) -> pd.Index:
    """Regular grid of ``len(index)`` points from ``index[0]`` at the declared frequency."""
    if isinstance(index, pd.PeriodIndex):
        try:
            return pd.period_range(index[0], periods=len(index), freq=frequency)
        except (ValueError, AttributeError):
            # pandas < 2.2 reaches Period(start, freq) with a non-period offset such as
            # 'QS'/'MS' and fails on _period_dtype_code (AttributeError) instead of ValueError.
            raise ValueError(
                f"frequency {frequency!r} is not a pandas period alias; a PeriodIndex declares "
                "its frequency as 'Q', 'M', 'Y', ... (not 'QE'/'QS')") from None
    base, dash, anchor = frequency.partition("-")
    candidates = [frequency]
    if base.upper() in _OFFSET_RENAMES:
        candidates.append(_OFFSET_RENAMES[base.upper()] + dash + anchor)
    for candidate in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)  # pandas 2.2 alias deprecation
                # Build the grid at the index's own resolution: pandas 2.x date_range is
                # always datetime64[ns] and DatetimeIndex.equals compares dtypes.
                return pd.date_range(index[0], periods=len(index), freq=candidate,
                                     unit=getattr(index, "unit", None))
        except ValueError:
            continue
    hint = ("quarterly: 'Q'/'QE' quarter-end or 'QS' quarter-start; monthly: 'M'/'ME' or 'MS'"
            if _HAS_END_ALIASES else
            "quarterly: 'Q' quarter-end or 'QS' quarter-start; monthly: 'M' or 'MS'; "
            "the 'QE'/'ME'/'YE' spellings need pandas 2.2 or later")
    raise ValueError(f"frequency {frequency!r} is not a pandas offset alias for a DatetimeIndex ({hint})")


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
    metadata: Mapping[str, Any] | None = None,
) -> MomentTargets:
    """Estimate LP responses and their full cross-response/horizon covariance.

    As in ``lp_hac``, each regression explains ``y[t+h] - y[t-1]`` with
    a constant, ``shock[t]``, lags of that response and the shock, and both
    contemporaneous and lagged controls. Coefficients are rescaled to an
    innovation of ``shock_size`` in the explicitly declared ``shock_unit``.
    This assumes an exogenous shock conditional on those regressors; it is
    not an instrumental-variable estimator or an identification test.

    The coefficient influence contributions are aligned on the original
    time index, zero outside each horizon's estimation window. A single
    Bartlett HAC kernel is applied to their joint matrix, preserving
    covariance across horizons and responses. ``bandwidth`` defaults to
    max(horizons)+1, a transparent heuristic rather than an optimal rule.
    The returned covariance is Cov(the estimators), with no extra n scaling.
    No small-sample correction is applied.

    Rows must represent consecutive, equally spaced observations at
    ``frequency``. For DatetimeIndex/PeriodIndex a regular grid is checked;
    other ordered indices use the caller's explicit frequency declaration.
    ``frequency`` uses pandas aliases: period aliases ('Q', 'M', 'Y') for a
    PeriodIndex; for a DatetimeIndex both the pandas-2 ('Q', 'M', 'Y') and
    pandas-3 ('QE', 'ME', 'YE', which need pandas 2.2 or later, or 'QS'/'MS'/'YS')
    offset spellings are accepted, and the grid is compared at the index's own
    resolution.
    Missing/nonfinite data are refused, rather than silently collapsing time.
    All quantities are in supplied units; no name-based percent conversion.
    """
    if not isinstance(data, pd.DataFrame) or data.empty or not data.columns.is_unique:
        raise ValueError("data must be a nonempty DataFrame with unique columns")
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("data index must be unique and increasing")
    if isinstance(responses, str) or isinstance(controls, str):
        raise ValueError("responses and controls must be sequences of column names")
    responses, controls = tuple(responses), tuple(controls)
    names = responses + (shock,) + controls
    if not responses or any(not isinstance(x, str) or not x.strip() for x in names):
        raise ValueError("responses, shock and controls require nonempty column names")
    if len(set(names)) != len(names):
        raise ValueError("responses, shock and controls must be distinct")
    if not isinstance(response_units, Mapping) or set(response_units) != set(responses):
        raise ValueError("response_units must specify exactly the response columns")
    if any(not isinstance(x, str) or not x.strip() for x in (*response_units.values(), shock_unit, frequency)):
        raise ValueError("response units, shock_unit and frequency must be explicit nonempty strings")
    if isinstance(data.index, (pd.PeriodIndex, pd.DatetimeIndex)) and len(data) > 1:
        if not data.index.equals(_expected_grid(data.index, frequency)):
            raise ValueError(f"{type(data.index).__name__} must be consecutive at the declared frequency")
    if not isinstance(lags, (int, np.integer)) or isinstance(lags, (bool, np.bool_)) or lags < 0:
        raise ValueError("lags must be a nonnegative integer")
    horizons = tuple(horizons)
    if not horizons or any(not isinstance(h, (int, np.integer)) or isinstance(h, (bool, np.bool_)) or h < 0 for h in horizons):
        raise ValueError("horizons must contain nonnegative integers")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons must be unique")
    bw = max(horizons) + 1 if bandwidth is None else bandwidth
    if not isinstance(bw, (int, np.integer)) or isinstance(bw, (bool, np.bool_)) or bw < 0 or bw >= len(data):
        raise ValueError("bandwidth must be a nonnegative integer less than the sample length")
    if not np.isscalar(shock_size) or np.iscomplexobj(shock_size) or isinstance(shock_size, (str, bytes)):
        raise ValueError("shock_size must be a finite nonzero real scalar")
    try:
        shock_sz = float(shock_size)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("shock_size must be a finite nonzero real scalar") from None
    if not np.isfinite(shock_sz) or shock_sz == 0:
        raise ValueError("shock_size must be a finite nonzero real scalar")
    missing = set(names) - set(data.columns)
    if missing:
        raise ValueError(f"data lack required columns: {sorted(missing)}")
    if np.iscomplexobj(data.loc[:, list(names)].to_numpy()):
        raise ValueError("LP inputs must be real")
    values = data.loc[:, list(names)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("LP inputs must be finite; do not silently drop or compress missing periods")
    n = len(data)
    scores = np.zeros((n, len(responses) * len(horizons)))
    estimates: list[float] = []
    labels: list[str] = []
    units: list[str] = []
    n_obs: list[int] = []
    shock_values = data[shock].to_numpy(dtype=float)
    first = max(1, lags)
    for response in responses:
        y = data[response].to_numpy(dtype=float)
        for h in horizons:
            t = np.arange(first, n - h)
            columns = [np.ones(len(t)), shock_values[t]]
            for lag in range(1, lags + 1):
                columns.extend((shock_values[t - lag], y[t - lag]))
                columns.extend(data[c].to_numpy(dtype=float)[t - lag] for c in controls)
            columns.extend(data[c].to_numpy(dtype=float)[t] for c in controls)
            x = np.column_stack(columns)
            if len(t) <= x.shape[1] or bw >= len(t):
                raise ValueError("not enough observations for the requested LP design/horizon/bandwidth")
            fit = ols_hac(y[t + h] - y[t - 1], x, lags=int(bw))
            bread = scaled_inv_xtx(x, name="lp_moment_targets")
            j = len(estimates)
            scores[t, j] = (x @ bread[:, 1]) * fit["residuals"] * shock_sz
            estimates.append(fit["beta"][1] * shock_sz)
            labels.append(f"{response}:{shock}:h={h}")
            units.append(f"{response_units[response]} per {shock_sz:g} {shock_unit} innovation")
            n_obs.append(len(t))
    covariance = scores.T @ scores
    for lag in range(1, int(bw) + 1):
        cross = scores[lag:].T @ scores[:-lag]
        covariance += (1 - lag / (bw + 1)) * (cross + cross.T)
    meta = dict(metadata or {})
    meta.update({
        "estimator": "local_projection_joint_hac", "responses": responses, "shock": shock,
        "horizons": horizons, "lags": int(lags), "controls": controls,
        "bandwidth": int(bw), "kernel": "Bartlett", "small_sample_correction": False,
        "frequency": frequency, "shock_unit": shock_unit, "shock_size": float(shock_sz),
        "response_units": dict(response_units), "n_observations": n_obs,
        "sample_start": str(data.index[0]), "sample_end": str(data.index[-1]),
        "dependent_variable": "y[t+h] - y[t-1]", "covariance_scale": "empirical_estimator",
        "identification_assumption": "shock exogenous conditional on the declared regressors",
        "scope": "stationary/equally-spaced time-series LP; HAC asymptotic covariance, not weak-IV or uniform-inference correction",
    })
    return MomentTargets(np.asarray(estimates, dtype=float), covariance, tuple(labels), units=tuple(units), metadata=meta)


__all__ = ["lp_moment_targets"]

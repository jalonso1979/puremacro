"""Kalman smoothing and forecasting at calibrated parameters.

This is Dynare's ``calib_smoother`` plus ``forecast``: run the existing
:func:`~puremacro.state_space.kalman_smoother` over the measurement equation
:func:`~puremacro.dsge.observation.make_state_space_from_varobs` builds, and
report the smoothed states, the smoothed structural innovations and the fitted
observables.

The innovations come free. Because the filter state is ``alpha_t = [x_t; u_t]``,
``E[u_t | y_{1:T}]`` is the last ``n_e`` rows of the smoothed state; no
disturbance smoother is needed.

``observation_trends`` is handled by detrending the data before filtering and
adding the trend back to the fitted observables and the forecast, exactly as
Dynare does. ``StateSpaceModel`` is time-invariant by construction, so a
time-varying measurement intercept cannot live inside the filter.

Carrying the innovation in the state makes ``P_pred`` structurally
rank-deficient: the augmented state has ``n_states + n_shocks`` dimensions
driven by ``n_shocks`` innovations. :func:`~puremacro.state_space.kalman_smoother`
therefore uses the Durbin-Koopman backward recursion, which never inverts
``P_pred``. The Rauch-Tung-Striebel gain it replaced was built from
``pinv(P_pred)``, whose rank decision on a small RBC flipped between LAPACK
builds and left the first smoothed period platform-dependent by ~3e-06.
"""
from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from puremacro.dsge._results import DSGEForecastResult, SmootherResult
from puremacro.dsge.observation import make_state_space_from_varobs
from puremacro.state_space import (
    StateSpaceModel,
    _kalman_filter,
    _kalman_smoother,
    _singular_innovation_message,
)

__all__ = ["smooth_model", "forecast_model"]


def _resolve_varobs(model: Any, varobs: Sequence[str] | None) -> list[str]:
    if varobs is not None:
        return list(varobs)
    declared = getattr(model, "_varobs", None)
    if declared:
        return list(declared)
    raise ValueError(
        "no observables: pass varobs=[...] or load a .mod file that declares "
        "`varobs`. The model carries no varobs declaration."
    )


def _aligned_data(data: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(np.asarray(data))
    missing = [v for v in names if v not in data.columns]
    if missing:
        raise ValueError(
            f"data is missing column(s) {missing} for observable(s) {list(names)}; "
            f"it has {list(data.columns)}"
        )
    return data[list(names)]


def _trend_matrix(
    trends: Mapping[str, float] | None, names: Sequence[str], n_t: int, offset: int = 0
) -> np.ndarray:
    """``(n_t, n_obs)`` of ``slope * t``, ``t`` counted from ``offset``."""
    out = np.zeros((n_t, len(names)))
    if not trends:
        return out
    stray = [k for k in trends if k not in names]
    if stray:
        raise ValueError(
            f"observation_trends names {sorted(stray)}, which are not among the "
            f"observables {list(names)}."
        )
    t = np.arange(offset, offset + n_t, dtype=float)
    for i, v in enumerate(names):
        if v in trends:
            out[:, i] = float(trends[v]) * t
    return out


def _initial_condition(ssm, a0, P0):
    """``(a0, P0)``, defaulting to the model's unconditional distribution.

    The same choice ``estimate_dsge`` makes: a solved linear DSGE is stationary
    by construction, so the Lyapunov solution is its prior, and a diffuse
    ``1e6 * I`` would add an arbitrary scale-dependent constant to the
    log-likelihood.
    """
    if a0 is not None or P0 is not None:
        return a0, P0
    from puremacro.dsge.estimate import _stationary_init

    return _stationary_init(ssm)


#: Largest misfit, relative to the standard deviation of a series, at which data
#: are taken to satisfy the exact relations of a stochastically singular model.
_EXACT_FIT_TOL = 1e-4


def _check_generated_by_model(
    caller: str, y: np.ndarray, ssm: StateSpaceModel, states: np.ndarray,
    singular_periods: np.ndarray, names: Sequence[str],
) -> None:
    """Refuse, or qualify, a filter pass through a stochastically singular model.

    With more observables than shocks and measurement errors, some combination of the
    observables is an exact identity of the model. Data that violate it have zero
    density and no smoothed shocks; data that satisfy it (simulated from the model, for
    instance) are fitted exactly, and only the log-likelihood is undefined.
    """
    if not len(singular_periods):
        return
    assert ssm.R is not None and ssm.d is not None
    generated = ssm.Z @ ssm.R @ ssm.Q @ ssm.R.T @ ssm.Z.T + ssm.H
    rank = int(np.linalg.matrix_rank(generated))
    if rank == len(names):
        # Singular in some periods only, because of the initial condition supplied.
        warnings.warn(_singular_innovation_message(caller, singular_periods, len(y)),
                      UserWarning, stacklevel=4)
        return
    seen = np.isfinite(y)
    misfit = np.where(seen, np.abs(y - (ssm.d + states @ ssm.Z.T)), 0.0).max(axis=0)
    # The second term is for a series that does not move: its deviation is rounding.
    level = np.where(seen, np.abs(y), 0.0).max(axis=0)
    spread = np.array([np.std(y[seen[:, k], k]) if seen[:, k].any() else 0.0
                       for k in range(y.shape[1])])
    worst = misfit / np.maximum(np.maximum(spread, 1e-8 * level), np.finfo(float).tiny)
    where = (
        f"{caller}: the model is stochastically singular: {len(names)} observables "
        f"({', '.join(names)}) are driven by shocks and measurement errors of rank {rank}"
    )
    remedy = (
        "Drop observables until their number is at most the number of shocks, add shocks, "
        "or pass measurement_error={name: standard deviation}."
    )
    if np.max(worst) > _EXACT_FIT_TOL:
        k = int(np.argmax(worst))
        raise ValueError(
            f"{where}, and the data are not on the exact relation this implies (the best "
            f"fit misses {names[k]!r} by up to {worst[k]:.2g} standard deviations). The model "
            f"cannot generate these data, so they have no smoothed shocks, no filtered state "
            f"and no likelihood. {remedy}"
        )
    warnings.warn(
        f"{where}. The data satisfy the exact relation this implies, so the smoothed states "
        "and shocks are valid, but the log-likelihood is not defined and the value reported "
        f"only reflects a numerical regularisation. {remedy}",
        UserWarning,
        stacklevel=4,
    )


def smooth_model(
    model: Any,
    data: pd.DataFrame,
    *,
    varobs: Sequence[str] | None = None,
    shock_cov: np.ndarray | None = None,
    measurement_error: Mapping[str, float] | None = None,
    prefilter: bool = False,
    observation_trends: Mapping[str, float] | None = None,
    ridge: float = 0.0,
    a0: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> SmootherResult:
    """Smooth ``data`` through ``model`` at its calibrated parameters.

    ``measurement_error`` defaults to the standard deviations the model's
    ``shocks`` block calibrates for its observables; pass ``{}`` for none.

    Raises
    ------
    ValueError
        If the model is stochastically singular (more observables than shocks and
        measurement errors) and the data violate the exact relation between the
        observables that this implies. When the data satisfy it, a ``UserWarning``
        says that only the log-likelihood is undefined.
    """
    names = _resolve_varobs(model, varobs)
    frame = _aligned_data(data, names)
    ssm = make_state_space_from_varobs(
        model, names, shock_cov=shock_cov, measurement_error=measurement_error,
        prefilter=prefilter, ridge=ridge,
    )

    trend = _trend_matrix(observation_trends, names, len(frame))
    y = frame.to_numpy(dtype=float) - trend

    a_init, P_init = _initial_condition(ssm, a0, P0)
    out = _kalman_smoother(y, ssm, a0=a_init, P0=P_init)

    n_s = len(model.states)
    a_sm = out["a_smooth"]
    _check_generated_by_model("smoother", y, ssm, a_sm, out["singular_periods"], names)
    fitted = (ssm.d + a_sm @ ssm.Z.T) + trend
    idx = frame.index

    return SmootherResult(
        states=pd.DataFrame(a_sm[:, :n_s], columns=list(model.states), index=idx),
        shocks=pd.DataFrame(a_sm[:, n_s:], columns=list(model.shocks), index=idx),
        smoothed_obs=pd.DataFrame(fitted, columns=names, index=idx),
        filtered_states=pd.DataFrame(
            out["a_filt"][:, :n_s], columns=list(model.states), index=idx),
        loglik=float(out["loglik"]),
        varobs=tuple(names),
        _model=model,
        _data=frame,
    )


def forecast_model(
    model: Any,
    horizon: int = 8,
    *,
    data: pd.DataFrame | None = None,
    variables: Sequence[str] | None = None,
    ci: float = 0.90,
    varobs: Sequence[str] | None = None,
    shock_cov: np.ndarray | None = None,
    measurement_error: Mapping[str, float] | None = None,
    prefilter: bool = False,
    observation_trends: Mapping[str, float] | None = None,
    ridge: float = 0.0,
    a0: np.ndarray | None = None,
    P0: np.ndarray | None = None,
) -> DSGEForecastResult:
    """Forecast ``variables`` (default: the observables) ``horizon`` periods.

    With ``data``, the forecast starts from the terminal filtered state and its
    covariance; without it, from the steady state with no state uncertainty.
    The band of an observable includes its measurement error, which defaults to
    the one the model's ``shocks`` block calibrates, whatever other
    ``variables`` are requested.

    Raises ``ValueError`` when ``data`` cannot come from the model because it has more
    observables than shocks and measurement errors; see :func:`smooth_model`.
    """
    from scipy.stats import norm

    if not isinstance(horizon, (int, np.integer)) or int(horizon) < 1:
        raise ValueError(f"horizon must be an integer >= 1, got {horizon!r}")
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must lie strictly inside (0, 1), got {ci!r}")
    horizon = int(horizon)

    names = _resolve_varobs(model, varobs)
    ssm = make_state_space_from_varobs(
        model, names, shock_cov=shock_cov, measurement_error=measurement_error,
        prefilter=prefilter, ridge=ridge,
    )
    # Reporting rows: the observables unless the caller widens the request.
    report = list(names) if variables is None else list(variables)
    ssm_out = ssm if report == list(names) else make_state_space_from_varobs(
        model, report, shock_cov=shock_cov, measurement_error={}, prefilter=prefilter,
    )
    # An observable is forecast with its measurement error whatever else is
    # requested next to it.
    noise = np.array([
        ssm.H[names.index(v), names.index(v)] if v in names else 0.0 for v in report
    ])

    m = ssm.T.shape[0]
    if data is not None:
        frame = _aligned_data(data, names)
        trend = _trend_matrix(observation_trends, names, len(frame))
        y = frame.to_numpy(dtype=float) - trend
        a_init, P_init = _initial_condition(ssm, a0, P0)
        filt = _kalman_filter(y, ssm, a_init, P_init, 1e6, None)
        _check_generated_by_model(
            "forecast", y, ssm, filt["a_filt"], filt["singular_periods"], names)
        a, P = filt["a_filt"][-1].copy(), filt["P_filt"][-1].copy()
        t0 = len(frame)
    else:
        a = np.zeros(m) if a0 is None else np.asarray(a0, dtype=float).copy()
        P = np.zeros((m, m)) if P0 is None else np.asarray(P0, dtype=float).copy()
        t0 = 0

    RQR = ssm.Q if ssm.R is None else ssm.R @ ssm.Q @ ssm.R.T
    z = float(norm.ppf(0.5 * (1.0 + ci)))
    mean = np.zeros((horizon, len(report)))
    sd = np.zeros((horizon, len(report)))
    for h in range(horizon):
        a = ssm.T @ a
        P = ssm.T @ P @ ssm.T.T + RQR
        mean[h] = ssm_out.d + ssm_out.Z @ a
        var = np.diag(ssm_out.Z @ P @ ssm_out.Z.T) + noise
        sd[h] = np.sqrt(np.maximum(var, 0.0))

    if observation_trends:
        stray = [k for k in observation_trends if k not in names]
        if stray:
            raise ValueError(
                f"observation_trends names {sorted(stray)}, which are not among the "
                f"observables {list(names)}."
            )
        t = np.arange(t0, t0 + horizon, dtype=float)
        for i, v in enumerate(report):
            if v in observation_trends:
                mean[:, i] += float(observation_trends[v]) * t

    idx = pd.RangeIndex(1, horizon + 1, name="horizon")
    return DSGEForecastResult(
        mean=pd.DataFrame(mean, columns=report, index=idx),
        lower=pd.DataFrame(mean - z * sd, columns=report, index=idx),
        upper=pd.DataFrame(mean + z * sd, columns=report, index=idx),
        ci=float(ci),
        horizon=horizon,
    )

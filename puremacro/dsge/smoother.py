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
adding the trend back to the fitted observables and the forecast, as Dynare
does (with the trend starting at 0 here and at 1 there). ``StateSpaceModel`` is time-invariant by construction, so a
time-varying measurement intercept cannot live inside the filter.

Carrying the innovation in the state makes ``P_pred`` structurally
rank-deficient: the augmented state has ``n_states + n_shocks`` dimensions
driven by ``n_shocks`` innovations. :func:`~puremacro.state_space.kalman_smoother`
therefore uses the Durbin-Koopman backward recursion, which never inverts
``P_pred``. The Rauch-Tung-Striebel gain it replaced was built from
``pinv(P_pred)``, whose rank decision on a small RBC flipped between LAPACK
builds and left the first smoothed period platform-dependent by ~3e-06.

**Initial state.** A stationary model starts from its unconditional
distribution (the Lyapunov solution). A model with unit roots has none: the
directions that carry the unit roots are started with the exact diffuse prior
of :func:`~puremacro.state_space.kalman_filter` and the remaining, stationary
directions from their own Lyapunov solution, which is what Dynare does under
``diffuse_filter``. No large but finite variance is involved, so the results do
not depend on the units of the data.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy.linalg

from puremacro._warnings import _caller_stacklevel
from puremacro.dsge._results import DSGEForecastResult, SmootherResult
from puremacro.dsge.observation import make_state_space_from_varobs
from puremacro.state_space import (
    StateSpaceModel,
    _covariance_rank,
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

    The same choice ``estimate_dsge`` makes: the Lyapunov solution is the
    prior of a stationary state, and a diffuse ``1e6 * I`` would add an
    arbitrary scale-dependent constant to the log-likelihood. Returns
    ``(None, None)`` when the model has no unconditional distribution (a unit
    root); :func:`_filter_start` handles that case.
    """
    if a0 is not None or P0 is not None:
        return a0, P0
    from puremacro.dsge.estimate import _stationary_init

    return _stationary_init(ssm)


# Eigenvalues above 1 - _UNIT_ROOT_TOL count as unit roots once the model has
# been found to have no unconditional distribution (Dynare's threshold:
# ``2 - qz_criterium`` with its default ``qz_criterium = 1 + 1e-6``).
_UNIT_ROOT_TOL = 1e-6


@dataclass(frozen=True)
class _FilterStart:
    """The system the filter runs on, with its initial distribution.

    ``basis`` is None when the filter runs on the model's own state. With
    unit roots it is the orthogonal ``U`` of an ordered real Schur form, the
    filter runs on ``beta = U' alpha`` and the first ``n_diffuse`` entries of
    ``beta`` are diffuse.
    """

    ssm: StateSpaceModel
    a0: np.ndarray | None
    P0: np.ndarray | None
    n_diffuse: int = 0
    basis: np.ndarray | None = None

    @property
    def diffuse_states(self) -> list[int] | None:
        return list(range(self.n_diffuse)) if self.n_diffuse else None


def _filter_start(ssm: StateSpaceModel, a0=None, P0=None) -> _FilterStart:
    """Initial distribution of the filter; exact diffuse on unit roots.

    An explicit ``P0`` is used as given (``a0`` defaults to zero). An explicit
    ``a0`` alone replaces the mean and keeps the model's own covariance.
    """
    if P0 is not None:
        return _FilterStart(ssm, a0, np.asarray(P0, dtype=float))
    a_model, P_model = _initial_condition(ssm, None, None)
    if P_model is not None:
        return _FilterStart(ssm, a_model if a0 is None else a0, P_model)
    return _diffuse_start(ssm, a0)


def _diffuse_start(ssm: StateSpaceModel, a0=None) -> _FilterStart:
    """Split the state into unit-root and stationary directions.

    ``T = U S U'`` with the unit roots ordered first makes
    ``beta = U' alpha`` block recursive: its last entries follow a stationary
    law of motion of their own and get the Lyapunov covariance, its first
    entries get the diffuse prior. A flat prior on the first block leaves its
    finite covariance with the second one without effect.
    """
    m = ssm.T.shape[0]
    S = U = None
    for tol in (_UNIT_ROOT_TOL, 10 * _UNIT_ROOT_TOL, 0.1 * _UNIT_ROOT_TOL):
        cut = 1.0 - tol
        try:
            S, U, n_d = scipy.linalg.schur(
                ssm.T, output="real", sort=lambda re, im=0.0: abs(complex(re, im)) > cut,
            )
            break
        except np.linalg.LinAlgError:
            # Reordering moved an eigenvalue across the cut; shift the cut.
            continue
    if S is None or U is None:
        raise np.linalg.LinAlgError(
            "the unit-root directions of the state could not be separated from "
            "the stationary ones, so the filter has no initial distribution; "
            "pass a0= and P0= explicitly."
        )

    # A diffuse direction the data do not load on must show exact zeros in Z:
    # rounding left by the solver would read as (infinite) information.
    Z = ssm.Z @ U
    Z[:, :n_d][~_loadings(ssm, ssm.Z, U[:, :n_d])] = 0.0
    R = U.T @ ssm.R
    c = U.T @ ssm.c
    rotated = StateSpaceModel(T=S, Z=Z, Q=ssm.Q, H=ssm.H, R=R, c=c, d=ssm.d)

    P = np.zeros((m, m))
    mean = np.zeros(m)
    if n_d < m:
        S22 = S[n_d:, n_d:]
        RQR = (R @ ssm.Q @ R.T)[n_d:, n_d:]
        P22 = scipy.linalg.solve_discrete_lyapunov(S22, RQR)
        P[n_d:, n_d:] = 0.5 * (P22 + P22.T)
        mean[n_d:] = np.linalg.solve(np.eye(m - n_d) - S22, c[n_d:])
    if a0 is not None:
        mean = U.T @ np.asarray(a0, dtype=float)
    return _FilterStart(rotated, mean, P, n_diffuse=int(n_d), basis=U)


def _run_filter(y: np.ndarray, ssm: StateSpaceModel, a0=None, P0=None) -> dict:
    """:func:`kalman_filter` from :func:`_filter_start`, in the model's state.

    Adds ``n_diffuse`` (unit-root directions started diffuse) and ``A_inf_next``:
    one column per direction that the sample leaves without information, as it
    enters the period after the last observation (``P_*`` holds only the finite
    part of the covariance along those columns). ``singular_periods`` lists the
    periods whose innovation covariance is singular; see
    :func:`_check_generated_by_model`.
    """
    return _filter_pass(y, _filter_start(ssm, a0, P0))


def _run_smoother(y: np.ndarray, ssm: StateSpaceModel, a0=None, P0=None) -> dict:
    """:func:`kalman_smoother` from :func:`_filter_start`, in the model's state.

    Same extra keys as :func:`_run_filter`.
    """
    return _smoother_pass(y, _filter_start(ssm, a0, P0))


def _filter_pass(y: np.ndarray, start: _FilterStart) -> dict:
    m = start.ssm.T.shape[0]
    if start.basis is None:
        out = _kalman_filter(y, start.ssm, start.a0, start.P0, 1e6, None)
        return {**out, "A_inf_next": np.zeros((m, 0)), "n_diffuse": 0}
    # One period with nothing observed appended to the sample: if the diffuse
    # phase is still on when the filter reaches it, its record there is the
    # part of the state the data did not pin down.
    n_t = y.shape[0]
    record: list = []
    y_ext = np.vstack([y, np.full((1, y.shape[1]), np.nan)])
    out = _kalman_filter(y_ext, start.ssm, start.a0, start.P0, 1e6,
                         start.diffuse_states, record)
    U = start.basis
    A_inf = record[n_t][0] if len(record) > n_t else np.zeros((m, 0))
    return {
        "a_filt": out["a_filt"][:n_t] @ U.T,
        "P_filt": U @ out["P_filt"][:n_t] @ U.T,
        "loglik": out["loglik"],
        "A_inf_next": U @ A_inf,
        "n_diffuse": start.n_diffuse,
        "singular_periods": out["singular_periods"],
    }


def _smoother_pass(y: np.ndarray, start: _FilterStart) -> dict:
    out = _kalman_smoother(y, start.ssm, a0=start.a0, P0=start.P0,
                           diffuse_states=start.diffuse_states)
    if start.basis is None:
        return {**out, "A_inf_next": np.zeros((start.ssm.T.shape[0], 0)), "n_diffuse": 0}
    U = start.basis
    # The filter pass has the remaining diffuse directions.
    return {**_filter_pass(y, start), "a_smooth": out["a_smooth"] @ U.T}


def _loadings(ssm: StateSpaceModel, Z: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Which rows of ``Z`` load on which columns of ``A``, above rounding.

    The decision rules carry rounding of order ``eps * s_j / s_k`` in the
    effect of state ``k`` on state ``j``, with ``s`` the size of each state's
    ordinary movements (three periods of shocks). A loading is real when it
    moves the row by more than 1e-10 of what those movements do; the test does
    not depend on the units of the states.
    """
    assert ssm.R is not None
    V = np.zeros_like(ssm.T)
    for _ in range(3):
        V = ssm.T @ V @ ssm.T.T + ssm.R @ ssm.Q @ ssm.R.T
    size = np.sqrt(np.maximum(np.diag(V), 0.0))
    size[size == 0.0] = 1.0
    row = np.abs(Z) @ size
    column = (np.abs(A) / size[:, None]).max(axis=0, initial=0.0)
    return np.abs(Z @ A) > 1e-10 * np.outer(row, column)


#: Largest misfit, relative to the standard deviation of a series, at which data
#: are taken to satisfy the exact relations of a stochastically singular model.
_EXACT_FIT_TOL = 1e-4


def _misfit(y: np.ndarray, ssm: StateSpaceModel, states: np.ndarray) -> np.ndarray:
    """Largest distance of each series from the fit, in its own standard deviations."""
    seen = np.isfinite(y)
    gap = np.where(seen, np.abs(y - (ssm.d + states @ ssm.Z.T)), 0.0).max(axis=0)
    # The second term is for a series that does not move: its deviation is rounding.
    level = np.where(seen, np.abs(y), 0.0).max(axis=0)
    spread = np.array([np.std(y[seen[:, k], k]) if seen[:, k].any() else 0.0
                       for k in range(y.shape[1])])
    return gap / np.maximum(np.maximum(spread, 1e-8 * level), np.finfo(float).tiny)


def _run_compromise(y: np.ndarray, ssm: StateSpaceModel, a0=None, P0=None) -> dict:
    """:func:`_run_smoother`, or a least-squares fit for data the model cannot generate.

    When some observable is an identity of others and the data contradict it, every
    series gets a measurement error of 1e-8 of the variance that two periods of shocks
    give it. The disagreement is then shared in proportion to the size of the series,
    whatever their units and the order of the columns.
    """
    out = _run_smoother(y, ssm, a0, P0)
    if not out["singular_periods"].size or np.max(
            _misfit(y, ssm, out["a_smooth"]), initial=0.0) <= _EXACT_FIT_TOL:
        return out
    assert ssm.R is not None and ssm.H is not None
    V = ssm.R @ ssm.Q @ ssm.R.T
    V = ssm.T @ V @ ssm.T.T + V
    variance = np.diag(ssm.Z @ V @ ssm.Z.T) + np.diag(ssm.H)
    shared = StateSpaceModel(
        T=ssm.T, Z=ssm.Z, Q=ssm.Q, H=ssm.H + np.diag(1e-8 * np.where(variance > 0.0, variance, 1.0)),
        R=ssm.R, c=ssm.c, d=ssm.d)
    return _run_smoother(y, shared, a0, P0)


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
    rank = _covariance_rank(generated)
    if rank == len(names):
        # Singular in some periods only, because of the initial condition supplied.
        warnings.warn(_singular_innovation_message(caller, singular_periods, len(y)),
                      UserWarning, stacklevel=_caller_stacklevel())
        return
    worst = _misfit(y, ssm, states)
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
        stacklevel=_caller_stacklevel(),
    )


def _warn_unpinned(caller: str, names: Sequence[str]) -> None:
    if names:
        warnings.warn(
            f"{caller}: the observables carry no information on the level of "
            f"{list(names)}, which has a unit root. The level reported starts "
            "from zero deviation at the beginning of the sample; only its "
            "changes are estimated. Observe a series that depends on the level "
            "to pin it down.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )


def _warn_not_demeaned(
    caller: str, names: Sequence[str], y: np.ndarray, prefilter: bool,
    trends: Mapping[str, float] | None = None,
) -> None:
    """Flag raw data under ``prefilter=True``, whose equation has no constant.

    ``y`` is the data minus ``trends``. That difference is what must have mean
    zero: a trend that starts at zero has a mean of its own.
    """
    if not prefilter:
        return
    raw = [
        v for i, v in enumerate(names)
        if np.isfinite(y[:, i]).any()
        and abs(np.nanmean(y[:, i])) > 0.1 * np.nanstd(y[:, i])
    ]
    if raw and not trends:
        warnings.warn(
            f"{caller}: prefilter=True drops the constant of the measurement "
            f"equation and expects demeaned data, but {raw} have a mean of more "
            "than a tenth of their standard deviation. Pass `data - data.mean()`.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )
    elif raw:
        warnings.warn(
            f"{caller}: prefilter=True drops the constant of the measurement "
            "equation and expects data that are demeaned around their "
            f"observation trend, but {raw}, less the trend, have a mean of more "
            "than a tenth of their standard deviation. With trend = slope * t for "
            "t = 0, 1, ... (0 for a series without a trend), pass "
            "`(data - trend) - (data - trend).mean() + trend`. Subtracting only "
            "data.mean() leaves the mean of the trend in the data.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )


def _warn_levels_for_logs(
    caller: str, model: Any, names: Sequence[str], y: np.ndarray, prefilter: bool,
) -> None:
    """Flag level data handed to a variable the model carries in logs.

    The two intercepts ``ss`` and ``log(ss)`` are at least 1 apart for every
    ``ss > 0``, so a column nearer to ``ss`` is more than half a log point
    away from where the measurement equation expects it.
    """
    units = getattr(model, "units", None) or {}
    if prefilter or not units:
        return
    levels = getattr(model, "steady_state", None)
    if levels is None:                   # a DynareDR
        levels = model.ys
    suspect = []
    for i, v in enumerate(names):
        if units.get(v, "level") != "log":
            continue
        ss = float(levels[v])
        if ss <= 0.0 or not np.isfinite(y[:, i]).any():
            continue
        centre = float(np.nanmedian(y[:, i]))
        if abs(centre - ss) < abs(centre - np.log(ss)):
            suspect.append(v)
    if suspect:
        warnings.warn(
            f"{caller}: the model is log-linear in {suspect}, so those data "
            "columns must hold the log of the series, but they are closer to "
            "the steady state in levels than to its log. Pass np.log(series), "
            "or build the model with linearize='level'.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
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

    Parameters
    ----------
    model : LinearModel
        Solved first-order model.
    data : pandas.DataFrame
        One column per observable, in the units of the measurement equation:
        levels for ``units[name] == "level"``, logs for ``"log"`` (the default
        of :func:`~puremacro.dsge.build`). NaN marks a missing observation.
    varobs : Sequence[str], optional
        Observables. Defaults to the ``varobs`` declaration of the model.
    shock_cov, measurement_error, ridge
        See :func:`~puremacro.dsge.make_state_space_from_varobs`. ``measurement_error``
        defaults to the standard deviations the model's ``shocks`` block calibrates
        for its observables; pass ``{}`` for none.
    prefilter : bool, default False
        The measurement equation has no constant and ``data`` must be demeaned:
        pass ``data - data.mean()``. With ``observation_trends``, demean around
        the trend instead, ``(data - trend) - (data - trend).mean() + trend``.
        Dynare's ``prefilter`` removes the mean of the data and of the trend
        itself; this function removes neither.
    observation_trends : Mapping[str, float], optional
        Slope per period of a deterministic trend in an observable. The trend
        is zero at the first observation. Dynare counts from 1, so its constant
        is one slope lower: subtract the slope from the data column to
        reproduce its numbers.
    a0, P0 : ndarray, optional
        Mean and covariance of the initial ``[state; innovation]`` vector.
        The default is the model's unconditional distribution; along unit
        roots, where there is none, the exact diffuse prior (Durbin and
        Koopman 2012, ch. 5; Dynare's ``diffuse_filter``). With ``a0`` alone,
        the covariance is still the model's.

    Notes
    -----
    When the observables are redundant (more series than shocks, or a series
    that is an identity of others) the model gives the data no density. If the
    data satisfy the identity, the smoothed shocks are those of the model
    without the redundant series and a ``UserWarning`` says that ``loglik`` is
    not defined. If they contradict it, no shocks can have produced them and a
    ``ValueError`` names the series; ``measurement_error=`` then gives the
    least-squares compromise, with the weight of each series stated.

    Raises
    ------
    ValueError
        If the model has more observables than shocks and measurement errors and
        the data violate the exact relation this implies.
    """
    names = _resolve_varobs(model, varobs)
    frame = _aligned_data(data, names)
    ssm = make_state_space_from_varobs(
        model, names, shock_cov=shock_cov, measurement_error=measurement_error,
        prefilter=prefilter, ridge=ridge,
    )

    trend = _trend_matrix(observation_trends, names, len(frame))
    y = frame.to_numpy(dtype=float) - trend
    _warn_levels_for_logs("smoother", model, names, y, prefilter)
    _warn_not_demeaned("smoother", names, y, prefilter, observation_trends)

    out = _run_smoother(y, ssm, a0, P0)

    n_s = len(model.states)
    a_sm, a_ft = out["a_smooth"], out["a_filt"]
    _check_generated_by_model("smoother", y, ssm, a_sm, out["singular_periods"], names)
    fitted = (ssm.d + a_sm @ ssm.Z.T) + trend
    idx = frame.index

    # Every model variable at its own date, from the same smoothed state.
    every = list(model.variables)
    ssm_all = make_state_space_from_varobs(
        model, every, shock_cov=shock_cov, prefilter=prefilter,
    )
    trend_all = np.zeros((len(frame), len(every)))
    for i, v in enumerate(names):
        trend_all[:, every.index(v)] = trend[:, i]
    _warn_unpinned("smoother", [
        v for v, hit in zip(
            every, _loadings(ssm, ssm_all.Z, out["A_inf_next"]).any(axis=1)) if hit
    ])

    return SmootherResult(
        states=pd.DataFrame(a_sm[:, :n_s], columns=list(model.states), index=idx),
        shocks=pd.DataFrame(a_sm[:, n_s:], columns=list(model.shocks), index=idx),
        smoothed_obs=pd.DataFrame(fitted, columns=names, index=idx),
        filtered_states=pd.DataFrame(
            a_ft[:, :n_s], columns=list(model.states), index=idx),
        loglik=float(out["loglik"]),
        varobs=tuple(names),
        _model=model,
        _data=frame,
        smoothed_variables=pd.DataFrame(
            (ssm_all.d + a_sm @ ssm_all.Z.T) + trend_all, columns=every, index=idx),
        updated_variables=pd.DataFrame(
            (ssm_all.d + a_ft @ ssm_all.Z.T) + trend_all, columns=every, index=idx),
        terminal_state=pd.Series(
            (ssm.T @ a_sm[-1])[:n_s], index=list(model.states), name=idx[-1]),
        n_diffuse=int(out["n_diffuse"]),
        # What shock_decomposition() needs of this run. Kept apart from the
        # frames above, which a caller may narrow to a selection of columns.
        _settings={
            "ssm": ssm, "varobs": tuple(names), "trend": trend,
            "prefilter": bool(prefilter), "a0": a0, "P0": P0,
            "x0": a_sm[0, :n_s].copy(), "u": a_sm[:, n_s:].copy(),
        },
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

    The band covers the future shocks, the uncertainty about the terminal state
    given ``data``, and, for an observable, its measurement error; it is the
    same whether or not other ``variables`` are requested. Dynare's
    ``forecast`` command holds the terminal state fixed, so its band is
    narrower for variables the data do not pin down. Parameter uncertainty is
    not included. A variable with a unit root whose level the data do not
    determine has an infinite forecast variance and gets an infinite band.

    Forecasts are in the units of the measurement equation: logs for a
    variable with ``units[name] == "log"``.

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
    A_inf = np.zeros((m, 0))
    if data is not None:
        frame = _aligned_data(data, names)
        trend = _trend_matrix(observation_trends, names, len(frame))
        y = frame.to_numpy(dtype=float) - trend
        _warn_levels_for_logs("forecast", model, names, y, prefilter)
        _warn_not_demeaned("forecast", names, y, prefilter, observation_trends)
        filt = _run_filter(y, ssm, a0, P0)
        _check_generated_by_model(
            "forecast", y, ssm, filt["a_filt"], filt["singular_periods"], names)
        a, P = filt["a_filt"][-1].copy(), filt["P_filt"][-1].copy()
        A_inf = filt["A_inf_next"]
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
        if A_inf.shape[1]:
            sd[h, _loadings(ssm, ssm_out.Z, A_inf).any(axis=1)] = np.inf
            A_inf = ssm.T @ A_inf
    unbounded = [v for v, hit in zip(report, np.isinf(sd).any(axis=0)) if hit]
    if unbounded:
        warnings.warn(
            f"forecast: the level of {unbounded} has a unit root and the "
            "observables carry no information on it, so its forecast variance "
            "is infinite and its band is (-inf, inf). The mean is relative to "
            "a zero deviation at the start of the sample.",
            UserWarning,
            stacklevel=_caller_stacklevel(),
        )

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

    parts = ["future shocks"]
    if data is not None or P0 is not None:
        parts.append("the uncertainty about the state at the forecast origin")
    if np.any(noise > 0.0):
        parts.append("measurement error in the observables")
    covers = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]

    idx = pd.RangeIndex(1, horizon + 1, name="horizon")
    return DSGEForecastResult(
        mean=pd.DataFrame(mean, columns=report, index=idx),
        lower=pd.DataFrame(mean - z * sd, columns=report, index=idx),
        upper=pd.DataFrame(mean + z * sd, columns=report, index=idx),
        ci=float(ci),
        horizon=horizon,
        _band_note=(
            f"The band reflects {covers}: parameters are held fixed at the "
            "values the model was solved with."
        ),
    )

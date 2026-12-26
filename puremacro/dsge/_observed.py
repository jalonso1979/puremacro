"""Fixed-calibration checks on supplied observations, without executing a sample request."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import schur

from ..state_space import StateSpaceModel, kalman_filter
from ._theoretical import TheoreticalStudy
from .estimate import _STATIONARITY_TOL, _stationary_init
from .observation import make_state_space_from_varobs


@dataclass(frozen=True)
class ObservedStudy:
    """Forecast errors, Gaussian scores and covariance in the caller's units."""
    theory: TheoreticalStudy
    innovations: pd.DataFrame
    forecasts: pd.DataFrame
    contributions: pd.Series
    model_covariance: pd.DataFrame
    sample_covariance: pd.DataFrame
    excluded_states: int

    @property
    def loglik(self) -> float:
        return float(self.contributions.sum())


def _observable_system(system):
    # With unstable eigenvalues ordered first, the lower Schur block evolves
    # autonomously. Discard the upper block only if every loading on it vanishes.
    def nonstationary(real, imag):
        return np.hypot(real, imag) > 1.0 - _STATIONARITY_TOL

    t, u, n = schur(system.T, output="real", sort=nonstationary)
    if not n:
        return system, 0
    z = system.Z @ u
    tol = 100 * np.finfo(float).eps * len(t) * np.linalg.norm(z, axis=1)
    if np.any(np.linalg.norm(z[:, :n], axis=1) > tol) or n == len(t):
        raise ValueError("Nonstationary observable. Use a stationary transformation in the model.")
    return StateSpaceModel(T=t[n:, n:], Z=z[:, n:], R=u[:, n:].T @ system.R,
                           Q=system.Q, H=system.H, c=u[:, n:].T @ system.c, d=system.d), n


def observed(
    study: TheoreticalStudy,
    data: pd.DataFrame,
    *,
    allow_single: bool = False,
    diffuse: bool = False,
) -> ObservedStudy:
    """Apply the measurement equation to every supplied row, in date order."""
    if study.route != "stoch_simul" or study.order != 1:
        raise ValueError("Expected a first-order stoch_simul study")
    if not isinstance(data, pd.DataFrame) or data.empty or (not allow_single and len(data) < 2):
        raise ValueError("Provide a DataFrame with at least two observations")
    index = data.index
    if (isinstance(index, pd.MultiIndex) or index.hasnans or not index.is_unique
            or not index.is_monotonic_increasing):
        raise ValueError("Observation dates must be unique and increasing")
    if isinstance(index, pd.PeriodIndex) and not index.equals(
        pd.period_range(index[0], periods=len(index), freq=index.freq)
    ):
        raise ValueError("Use consecutive observation dates")
    if isinstance(index, pd.DatetimeIndex) and len(index) >= 3 and pd.infer_freq(index) is None:
        raise ValueError("Use regularly spaced observation dates")
    names = list(data.columns)
    if not data.columns.is_unique or any(not isinstance(v, str) for v in names):
        raise ValueError("Use unique endogenous variable names as columns")
    if any(getattr(d, "kind", "") not in "iuf" for d in data.dtypes):
        raise ValueError("Observed series must contain real numbers")
    y = data.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(y).all():
        raise ValueError("Observed series must be finite")
    raw_ssm = make_state_space_from_varobs(study.solution, names)
    if diffuse:
        from ._ordered_unit_roots import _run_diffuse_dsge_filter
        result = _run_diffuse_dsge_filter(y, raw_ssm, lik_init="exact_diffuse")
        scores = result["period_loglik"]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite observation likelihood")
        residual = result["innov"]
        excluded = len(result["diffuse_states"])
        p_term = result["P_pred"][-1]
        covariance = raw_ssm.Z @ p_term @ raw_ssm.Z.T + raw_ssm.H
        return ObservedStudy(
            study, pd.DataFrame(residual, index=data.index, columns=names),
            pd.DataFrame(y - residual, index=data.index, columns=names),
            pd.Series(scores, index=data.index, name="loglik"),
            pd.DataFrame(covariance, index=names, columns=names),
            data.cov() if len(data) > 1 else pd.DataFrame(), excluded,
        )
    system, excluded = _observable_system(raw_ssm)
    a, p = _stationary_init(system)
    if a is None or p is None:
        raise ValueError("No reliable stationary distribution for the observed system")
    covariance = system.Z @ p @ system.Z.T + system.H
    error = "Singular forecast covariance. Check redundant observations and active shocks."
    try:
        result = kalman_filter(y, system, a0=a, P0=p)
        # The general filter may regularize a singular innovation. A calibration
        # score must use the original covariance, without any added noise.
        f = system.Z @ result["P_pred"][:-1] @ system.Z.T + system.H
        if np.any(np.linalg.matrix_rank(f, hermitian=True) < len(names)):
            raise ValueError(error)
        chol = np.linalg.cholesky(f)
        if not np.allclose(f, result["F"], rtol=1e-12, atol=0.0):
            raise ValueError(error)
        residual = result["innov"]
        scaled = np.linalg.solve(chol, residual[..., None])[..., 0]
    except np.linalg.LinAlgError as exc:
        raise ValueError(error) from exc
    logdet = 2 * np.log(chol.diagonal(axis1=1, axis2=2)).sum(axis=1)
    scores = -0.5 * (len(names) * np.log(2 * np.pi) + logdet + (scaled**2).sum(axis=1))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite observation likelihood")
    return ObservedStudy(
        study, pd.DataFrame(residual, index=data.index, columns=names),
        pd.DataFrame(y - residual, index=data.index, columns=names),
        pd.Series(scores, index=data.index, name="loglik"),
        pd.DataFrame(covariance, index=names, columns=names), data.cov() if len(data) > 1 else pd.DataFrame(), excluded,
    )

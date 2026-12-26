"""One-step predictive densities at a fixed ordered-estimation parameter vector."""

from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass
from hashlib import sha256
import re
from typing import Any, Mapping, NamedTuple

import numpy as np
import pandas as pd


class _FilterState(NamedTuple):
    """State prediction for the first period after the estimation sample."""

    model: Any
    mean: np.ndarray
    covariance: np.ndarray
    dates: pd.Index
    observables: tuple[str, ...]
    fingerprint: str
    loglinear: bool = False
    logdata: bool = False
    prefilter_means: np.ndarray | None = None


class _ForecastDiagnostics:
    observations: pd.DataFrame
    forecasts: pd.DataFrame
    forecast_covariance: pd.DataFrame
    log_scores: pd.Series
    metadata: dict[str, Any]

    @property
    def forecast_errors(self) -> pd.DataFrame:
        """Observations minus one-step forecasts, including any conditioning rows."""
        return self.observations - self.forecasts

    def _covariance_blocks(self):
        y = self.observations
        cov = self.forecast_covariance
        if (not y.index.equals(self.forecasts.index)
                or not y.columns.equals(self.forecasts.columns)
                or not y.columns.equals(cov.columns)
                or not cov.index.equals(pd.MultiIndex.from_product([y.index, y.columns]))):
            raise ValueError("forecast covariance is unavailable or misaligned with observations")
        blocks = cov.to_numpy().reshape(len(y), len(y.columns), len(y.columns))
        # Cholesky reads just the lower triangle. Check both triangles
        # before changing order and allow only roundoff in correlation units.
        if blocks.dtype.kind not in "iuf" or not np.isfinite(blocks).all():
            raise ValueError("forecast covariance must be finite and real")
        variance = blocks.diagonal(axis1=1, axis2=2)
        if np.any(variance <= 0):
            raise ValueError("forecast variances must be strictly positive")
        sd = np.sqrt(variance)
        if np.any(np.abs(blocks - blocks.swapaxes(1, 2)) > 1e-12 * sd[:, :, None] * sd[:, None, :]):
            raise ValueError("forecast covariance must be symmetric")
        return blocks

    @property
    def standardized_errors(self) -> pd.DataFrame:
        """Marginal errors in own predictive standard deviations, possibly correlated."""
        variance = self._covariance_blocks().diagonal(axis1=1, axis2=2)
        return self.forecast_errors / np.sqrt(variance)

    def conditional_log_scores(
        self, order: list[str] | tuple[str, ...] | pd.Index | None = None,
    ) -> pd.DataFrame:
        """Factor each scored joint log density by the Gaussian chain rule.

        Each column conditions on all past observations and the preceding
        columns at the same date. `order` must permute the observables. Its
        default is `varobs` order. The sum across columns is invariant to
        order. Individual components generally depend on it and do not
        identify structural shocks. Presample rows are excluded.
        """
        columns = self.observations.columns
        if order is not None and not isinstance(order, (list, tuple, pd.Index)):
            raise ValueError("order must be an ordered list, tuple or Index of observable names")
        keys = list(columns if order is None else order)
        if (len(keys) != len(columns) or any(not isinstance(k, str) for k in keys)
                or set(keys) != set(columns)):
            raise ValueError("order must be a permutation of all observable names")
        burn = 0 if isinstance(self, OrderedForecastResult) else int(self.metadata["options"]["presample"])
        if not self.log_scores.index.equals(self.observations.index[burn:]):
            raise ValueError("joint log scores must cover every scored observation in date order")
        positions = columns.get_indexer(keys)
        cov = self._covariance_blocks()[:, positions][:, :, positions]
        errors = self.forecast_errors[keys].to_numpy(dtype=float)
        contributions = _conditional_densities(errors, np.linalg.cholesky(cov))
        frame = pd.DataFrame(contributions, columns=keys, index=self.observations.index)
        frame = frame.iloc[burn:]
        if (not np.isfinite(contributions).all() or not np.allclose(
                frame.to_numpy().sum(axis=1), self.log_scores, rtol=1e-9, atol=1e-9)):
            raise ValueError("conditional densities disagree with the joint log scores")
        return frame


@dataclass(frozen=True)
class OrderedForecastResult(_ForecastDiagnostics, _TabularResultMixin):
    """One-step holdout forecasts and joint scores at fixed fitted parameters.

    The observed history updates the filter after each prediction. Every
    holdout date is scored. `forecast_covariance.loc[date]` gives the full
    covariance of the observable forecast errors before that date's update.
    These predictions condition on the estimates and omit parameter uncertainty.
    """

    observations: pd.DataFrame
    forecasts: pd.DataFrame
    forecast_covariance: pd.DataFrame
    log_scores: pd.Series
    metadata: dict[str, Any]


def _conditional_densities(errors, chol):
    white = np.linalg.solve(chol, errors[..., None])[..., 0]
    scales = chol.diagonal(axis1=-2, axis2=-1)
    return -.5 * (np.log(2 * np.pi) + 2 * np.log(scales) + white**2)


def _covariance_table(frame, blocks):
    return pd.DataFrame(
        blocks.reshape(-1, len(frame.columns)), columns=frame.columns,
        index=pd.MultiIndex.from_product([frame.index, frame.columns], names=["date", "observable"]),
    )


def _forecast_cholesky(ssm, out):
    """Check raw model covariance before using any of the filter's scores."""
    # P_pred[t] is the prior for y[t]. The extra last row predicts beyond
    # the sample. The general filter can add a numerical ridge to singular
    # innovations. That fallback changes the Gaussian model and is forbidden.
    raw = np.stack([ssm.Z @ prior @ ssm.Z.T + ssm.H for prior in out["P_pred"][:-1]])
    if not np.isfinite(raw).all() or not np.array_equal(raw, out["F"]):
        raise ValueError("forecast covariance is nonfinite or regularized by the filter")
    eigenvalues = np.linalg.eigvalsh((raw + raw.swapaxes(-1, -2)) / 2)
    floor = np.finfo(float).eps * raw.shape[-1] * eigenvalues[:, -1]
    if np.any(eigenvalues[:, 0] <= floor):
        raise ValueError("unregularized forecast covariance is singular or not positive definite")
    return np.linalg.cholesky(raw)


def _filter(ssm, y, a0, P0, *, smooth=False, diffuse_states=None):
    eff_diffuse = list(diffuse_states) if diffuse_states else list(getattr(ssm, "_diffuse_states", ()) or ())
    if eff_diffuse:
        from ..state_space import _kalman_filter, kalman_smoother
        from ._ordered_unit_roots import _period_loglikes

        diffuse_record: list = []
        out = _kalman_filter(y, ssm, a0, P0, 1e6, eff_diffuse, diffuse_record)
        if smooth:
            sm_out = kalman_smoother(y, ssm, a0=a0, P0=P0, diffuse_states=eff_diffuse)
            out["a_smooth"] = sm_out["a_smooth"]
            out["P_smooth"] = sm_out["P_smooth"]
        scores = _period_loglikes(out, y, diffuse_record)
        if (not np.isfinite(scores).all()
                or not np.isclose(scores.sum(), out["loglik"], rtol=1e-11, atol=1e-9)):
            raise RuntimeError("invalid or inconsistent diffuse Kalman log scores")

        n_diff = len(diffuse_record)
        F_blocks = np.array(out["F"], dtype=float, copy=True)
        if n_diff < len(y):
            raw_post = np.stack([ssm.Z @ prior @ ssm.Z.T + ssm.H for prior in out["P_pred"][n_diff:-1]])
            if not np.isfinite(raw_post).all() or not np.array_equal(raw_post, F_blocks[n_diff:]):
                raise ValueError("forecast covariance is nonfinite or regularized by the filter")
            eigenvalues = np.linalg.eigvalsh((raw_post + raw_post.swapaxes(-1, -2)) / 2)
            floor = np.finfo(float).eps * raw_post.shape[-1] * eigenvalues[:, -1]
            if np.any(eigenvalues[:, 0] <= floor):
                raise ValueError("unregularized forecast covariance is singular or not positive definite")
        for t_idx in range(n_diff):
            A_inf_t, _ = diffuse_record[t_idx]
            P_inf_t = A_inf_t @ A_inf_t.T
            F_t = ssm.Z @ out["P_pred"][t_idx] @ ssm.Z.T + ssm.H + 1e7 * (ssm.Z @ P_inf_t @ ssm.Z.T)
            F_t = 0.5 * (F_t + F_t.T)
            eigs_t = np.linalg.eigvalsh(F_t)
            if eigs_t[0] <= 0.0:
                F_t = F_t + (abs(float(eigs_t[0])) + 1e-6) * np.eye(F_t.shape[0])
            F_blocks[t_idx] = F_t
        out["F"] = F_blocks
        out["diffuse_record"] = diffuse_record
        return scores, y - out["innov"], out

    method = ssm.smooth if smooth else ssm.filter
    out = method(y, a0=a0, P0=P0)
    chol = _forecast_cholesky(ssm, out)
    white = np.linalg.solve(chol, out["innov"][..., None])[..., 0]
    logdet = 2 * np.log(chol.diagonal(axis1=-2, axis2=-1)).sum(axis=1)
    scores = -0.5 * (y.shape[1] * np.log(2 * np.pi) + logdet + (white**2).sum(axis=1))
    if (not np.isfinite(scores).all()
            or not np.isclose(scores.sum(), out["loglik"], rtol=1e-11, atol=1e-9)):
        raise RuntimeError("invalid or inconsistent Kalman log scores")
    return scores, y - out["innov"], out


def _apply_xls_range(data: pd.DataFrame, xls_range: str | None) -> pd.DataFrame:
    if not xls_range or not isinstance(xls_range, str):
        return data
    m = re.fullmatch(r"\s*[A-Za-z]*(\d+)\s*:\s*[A-Za-z]*(\d+)\s*", xls_range)
    if not m:
        return data
    r1, r2 = int(m.group(1)), int(m.group(2))
    if r1 < 1 or r2 < r1:
        raise ValueError(f"Invalid xls_range {xls_range!r}")
    # Row 1 in spreadsheets is commonly header when r1 >= 2; adjust 1-based data row slice safely
    start_idx = max(0, r1 - 2) if r1 >= 2 and r2 - 1 <= len(data) + 1 else max(0, r1 - 1)
    stop_idx = min(len(data), start_idx + (r2 - r1 + 1))
    return data.iloc[start_idx:stop_idx]


def _sample(data, varobs, options, *, history=None):
    """Select one-based positions without sorting, padding or imputing rows."""
    from ._ordered_datafile import DataSchemaError, _lookup_mapping_frame

    if isinstance(data, Mapping):
        _, data = _lookup_mapping_frame(data, options.get("datafile"))
    if not isinstance(data, pd.DataFrame):
        raise ValueError("estimation requires a pandas DataFrame of observations")
    if data.columns.has_duplicates or not varobs:
        raise DataSchemaError("estimation requires unique columns containing all varobs")
    missing_cols = sorted(set(varobs) - set(data.columns))
    if missing_cols:
        raise DataSchemaError(
            f"estimation requires unique columns containing all varobs; missing: {missing_cols}"
        )
    if options.get("xls_range"):
        data = _apply_xls_range(data, options.get("xls_range"))
    if (isinstance(data.index, pd.MultiIndex) or data.index.hasnans
            or not data.index.is_unique or not data.index.is_monotonic_increasing):
        raise ValueError("estimation requires unique, increasing observation dates or row labels")
    start = int(options["first_obs"]) - 1
    stop = len(data) if options["nobs"] is None else start + int(options["nobs"])
    if start < 0 or stop > len(data) or start >= stop:
        raise ValueError("requested first_obs/nobs sample lies outside supplied data")
    window = data.iloc[start:stop].loc[:, list(varobs)].copy()
    # first_obs counts rows. A missing earlier date would move the selected
    # sample, even if every date inside the extracted window were present.
    dates = data.index[:stop]
    missing = "estimation window or first_obs prefix contains a missing period"
    if history is not None:
        missing = "holdout must continue the training index without overlap or missing periods"
        if isinstance(history, pd.DatetimeIndex):
            freq = history.freq
            if freq is None:
                raise ValueError("holdout requires a known training date frequency")
            expected = pd.date_range(history[-1], freq=freq, periods=len(dates) + 1)[1:]
            if not isinstance(dates, pd.DatetimeIndex) or not expected.equals(dates):
                raise ValueError(missing)
            dates = expected
        elif isinstance(history, pd.PeriodIndex):
            if (not isinstance(dates, pd.PeriodIndex) or history.freq != dates.freq
                    or history[-1] + 1 != dates[0]):
                raise ValueError(missing)
        elif history.dtype.kind in "iu":
            if dates.dtype.kind not in "iu" or int(dates[0]) != int(history[-1]) + 1:
                raise ValueError(missing)
        else:
            if isinstance(dates, (pd.DatetimeIndex, pd.PeriodIndex)):
                raise ValueError(missing)
            dates = history[-1:].append(dates)
    if isinstance(dates, pd.PeriodIndex):
        if not dates.equals(pd.period_range(dates[0], periods=len(dates), freq=dates.freq)):
            raise ValueError(missing)
    elif isinstance(dates, pd.DatetimeIndex):
        if len(dates) > 1 and dates.freq is None:
            freq = pd.DatetimeIndex(dates, freq="infer").freq if len(dates) >= 3 else None
            if freq is None:
                raise ValueError(missing + " or irregular dates. Use a regular PeriodIndex.")
            # A short estimation window cannot recover the frequency on
            # its own. Retain the calendar inferred from the checked prefix.
            window.index = pd.DatetimeIndex(window.index, freq=freq)
    elif dates.dtype.kind in "iu":
        if any(int(b) - int(a) != 1 for a, b in zip(dates, dates[1:])):
            raise ValueError(missing)
    else:
        labels = [str(label).strip() for label in dates]
        if not all(re.fullmatch(r"[0-9]{4}-?[Qq][1-4]", x) for x in labels):
            raise ValueError("use a PeriodIndex, regular DatetimeIndex, YYYYQn or consecutive integer rows")
        quarters = pd.PeriodIndex([x.upper().replace("-", "") for x in labels], freq="Q")
        if not quarters.equals(pd.period_range(quarters[0], periods=len(quarters), freq="Q")):
            raise ValueError(missing)
    if len(window) <= options["presample"]:
        raise ValueError("presample leaves no scored observations")
    if (any(dtype.kind not in "iuf" for dtype in window.dtypes)
            or not np.isfinite(window.to_numpy(dtype=float, na_value=np.nan)).all()):
        raise ValueError("estimation requires finite, real numeric observations in the selected window")
    if options.get("loglinear") and not options.get("logdata"):
        values = window.to_numpy(dtype=float)
        if np.any(values <= 0):
            raise ValueError("loglinear needs positive observations. Use logdata for already logged series.")
        window = pd.DataFrame(np.log(values), index=window.index, columns=window.columns)
    return window


def _score_holdout(state: _FilterState | None, data: pd.DataFrame) -> OrderedForecastResult:
    if state is None:
        raise ValueError("holdout scoring requires the terminal filter state from ordered estimation")
    frame = _sample(data, state.observables,
                    dict(first_obs=1, nobs=None, presample=0, loglinear=state.loglinear,
                         logdata=state.logdata), history=state.dates)
    y_hold = frame.to_numpy(dtype=float)
    if state.prefilter_means is not None:
        y_in = y_hold - state.prefilter_means[None, :]
        scores, forecasts_centered, out = _filter(
            state.model, y_in, state.mean, state.covariance
        )
        forecasts = forecasts_centered + state.prefilter_means[None, :]
    else:
        scores, forecasts, out = _filter(
            state.model, y_hold, state.mean, state.covariance
        )
    digest = sha256(state.fingerprint.encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return OrderedForecastResult(
        observations=frame,
        forecasts=pd.DataFrame(forecasts, index=frame.index, columns=frame.columns),
        forecast_covariance=_covariance_table(frame, out["F"]),
        log_scores=pd.Series(scores, index=frame.index, name="log_score"),
        metadata=dict(fit_fingerprint=state.fingerprint, input_fingerprint=digest.hexdigest(),
                      last_training_observation=str(state.dates[-1]), observables=list(state.observables),
                      first_scored=str(frame.index[0]), last_scored=str(frame.index[-1]),
                      observation_units="natural logs" if state.loglinear else "model units",
                      refitted=False, parameter_uncertainty=False),
    )

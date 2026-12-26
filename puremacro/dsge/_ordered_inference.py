"""Endogenous estimates and conditional forecasts from an ordered estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._ordered_forecast import _filter
from .observation import make_state_space_from_varobs


def _observation_system(solved, names, covariance, options, errors=None):
    """Represent the log-linear rule in the original level state coordinates.

    If v = v_bar + Z alpha, its first-order log is log(v_bar) + Z alpha/v_bar.
    The latent state transition and structural shocks therefore stay in their
    original coordinates. Observation noise is already specified in data units.
    """
    prefilter = bool(options.get("prefilter", False))
    rules = make_state_space_from_varobs(
        solved, names, shock_cov=covariance, measurement_error=errors, prefilter=False,
    )
    if options.get("loglinear"):
        invalid = [k for k in solved.variables if not np.isfinite(solved.steady_state[k])
                   or solved.steady_state[k] <= 0]
        if invalid:
            raise ValueError(f"loglinear requires positive finite steady states for all variables: {invalid}")
        rules.Z = rules.Z / rules.d[:, None]
        rules.d = np.zeros_like(rules.d) if prefilter else np.log(rules.d)
        if not np.isfinite(rules.Z).all():
            raise ValueError("nonfinite loglinear observation loading")
    elif prefilter:
        rules.d = np.zeros_like(rules.d)
    return rules


def _project(horizon, model, rules, first):
    """Compute no-new-data forecasts from the last smoothed endpoint.

    To match Dynare's first-order forecast bands, condition on the fitted
    terminal state. Only future innovations enter the variance recursion.
    The one-step holdout density in score_holdout instead integrates over
    remaining state uncertainty and conditions on new data as they arrive.
    """
    mean = first
    process = model.R @ model.Q @ model.R.T
    covariance = process.copy()
    predictions = np.empty((horizon, len(rules.d)))
    variances = np.empty_like(predictions)
    for step in range(horizon):
        predictions[step] = rules.d + rules.Z @ mean
        variances[step] = np.sum((rules.Z @ covariance) * rules.Z, axis=1)
        mean = model.T @ mean
        covariance = model.T @ covariance @ model.T.T + process
        covariance = (covariance + covariance.T) * .5
    if (variances < -1e-12 * max(1., float(np.max(variances)))).any():
        raise RuntimeError("negative forecast variance")
    return predictions, np.maximum(variances, 0.)


def _paths(point, system, y, options):
    """Conditional expectations at a single fitted parameter vector."""
    sys_out = system(point)
    if len(sys_out) == 5:
        solved, ssm, a0, P0, diff_states = sys_out
    else:
        solved, ssm, a0, P0 = sys_out
        diff_states = getattr(ssm, "_diffuse_states", None)

    orig_ssm = getattr(ssm, "_orig_ssm", ssm)
    S_rot = getattr(ssm, "_S", None)

    prefilter = bool(options.get("prefilter", False))
    y_in = y - y.mean(axis=0, keepdims=True) if prefilter else y

    rules = _observation_system(
        solved, solved.variables, orig_ssm.Q,
        {**options, "prefilter": False},
    )
    _, _, out = _filter(ssm, y_in, a0, P0, smooth=options["smoother"], diffuse_states=diff_states)

    a_pred = out["a_pred"]
    a_filt = out["a_filt"]
    a_smooth = out.get("a_smooth")
    if S_rot is not None and not np.array_equal(S_rot, np.eye(S_rot.shape[0])):
        a_pred = a_pred @ S_rot.T
        a_filt = a_filt @ S_rot.T
        if a_smooth is not None:
            a_smooth = a_smooth @ S_rot.T

    estimates = {}
    if options["filtered_vars"]:
        # Dynare's FilteredVariables rows are indexed by forecast origin.
        estimates["filtered_variables"] = a_pred[1:] @ rules.Z.T + rules.d
    if options["smoother"] or options["filtered_vars"]:
        estimates["updated_variables"] = a_filt @ rules.Z.T + rules.d
    if options["smoother"]:
        assert a_smooth is not None
        estimates["smoothed_variables"] = a_smooth @ rules.Z.T + rules.d
        estimates["smoothed_shocks"] = a_smooth[:, -len(solved.shocks):]
        if np.any(orig_ssm.H):
            estimates["smoothed_measurement_errors"] = y_in - (a_smooth @ orig_ssm.Z.T + orig_ssm.d)
    if options["forecast"]:
        estimates["forecast_mean"], estimates["variance"] = _project(
            int(options["forecast"]), orig_ssm, rules, a_pred[-1]
        )
        if np.any(orig_ssm.H):
            estimates["measurement_variance"] = np.diag(orig_ssm.H)
    if any(not np.all(np.isfinite(arr)) for arr in estimates.values()):
        raise RuntimeError("nonfinite conditional path at a fitted parameter vector")
    return estimates


def _inference(model, system, frame, parameters, draws, options):
    """Average conditional means and combine forecast variances across draws.

    Integrating Gaussian moments analytically avoids random forecast paths.
    Welford updates keep the between-draw term stable with large constants.
    Rejections repeat the previous parameter vector with its full weight.
    """
    y = frame.to_numpy(dtype=float)
    points = parameters[None, :] if draws is None else draws.to_numpy()
    mean = {}
    previous = None
    between = 0.
    for count, point in enumerate(points, 1):
        if previous is None or not np.array_equal(point, previous):
            paths = _paths(point, system, y, options)
            previous = point
        if not mean:
            mean = {name: values.copy() for name, values in paths.items()}
            continue
        for name, values in paths.items():
            delta = values - mean[name]
            mean[name] += delta / count
            if name == "forecast_mean":
                between = between + delta * (values - mean[name]) / len(points)
    if "variance" in mean:
        variance = mean.pop("variance") + between
        mean["forecast_std"] = np.sqrt(variance)
        if "measurement_variance" in mean:
            obs = [model.variables.index(key) for key in frame.columns]
            mean["forecast_std_me"] = np.sqrt(variance[:, obs] + mean.pop("measurement_variance"))
    if any(not np.all(np.isfinite(arr)) for arr in mean.values()):
        raise RuntimeError("nonfinite aggregate path over posterior draws")
    frames = {}
    for name, values in mean.items():
        columns = list(model.variables)
        if name == "smoothed_shocks":
            columns = list(model.shocks)
        elif name in {"smoothed_measurement_errors", "forecast_std_me"}:
            columns = list(frame.columns)
        index = (pd.RangeIndex(1, len(values) + 1, name="horizon")
                 if name.startswith("forecast_") else frame.index)
        frames[name] = pd.DataFrame(values, index=index, columns=columns)
    return frames

"""Backward polynomial adjustment costs with a calibrated VAR or trend forecasts."""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ._mod_execution import ModCompatibilityError, ModExecutionError
from ._pac_parse import (
    CONSTANT,
    EXPECTATION,
    TARGET,
    PACParser,
    PACTargetComponent,
    PACTargetInfo,
    inspect_pac,
    level,
    raw,
    undiff,
)
from ._results import DynareCommandInvocation, DynareCommandResults
from .inspection import ModInspectionReport, inspect_mod
from .model import _evaluate_covariance


def _value(expr, params):
    value = float(expr.eval({}, params))
    if not np.isfinite(value):
        raise ValueError("PAC coefficients must be finite")
    return value


def _calibrate(spec, overrides):
    values = {}
    overrides = dict(overrides or {})
    unknown = overrides.keys() - set(spec.parameters)
    if unknown:
        raise ValueError(f"Unknown PAC parameter overrides: {sorted(unknown)}")
    for name, expr in spec.param_assignments.items():
        values[name] = float(overrides[name]) if name in overrides else _value(expr, values)
    values.update({name: float(value) for name, value in overrides.items()})
    missing = set(spec.parameters) - values.keys()
    if missing:
        # A declaration that occurs nowhere in this structural study (e.g.
        # an unused share or unused script parameter) needs no imputed value.
        expressions = [*spec.equations, spec.pac["discount"]]
        if "growth" in spec.pac:
            expressions.append(spec.pac["growth"])
        for part_opts in spec.parts.values():
            if isinstance(part_opts, Mapping) and "growth" in part_opts:
                expressions.append(part_opts["growth"])
        for key in ("variances", "stderrs", "covariances", "correlations"):
            expressions.extend(spec.shocks_config[key].values())
        missing.intersection_update({p for expr in expressions for p in expr.parameters()})
    if missing or (values and not np.isfinite(list(values.values())).all()):
        raise ValueError("Supply a finite calibration for every active PAC parameter")
    return values


def _coordinates(names, n):
    return [(name, k) for k in range(1, n + 1) for name in names]


def _label(coord):
    name, lag = coord
    if not name:
        return "constant"
    if lag:
        return f"{name}(-{lag})"
    return name


def _companion(spec, params):
    """Solve contemporaneous VAR restrictions before stacking lags."""
    names = spec.companion_series
    n, offset = len(names), int(spec.intercept)
    coords = ([CONSTANT] if offset else []) + _coordinates(names, spec.order)
    h = np.zeros((len(coords), len(coords)))
    if offset:
        h[0, 0] = 1.0
    h[n + offset :, offset:-n] = np.eye(n * (spec.order - 1))
    system = np.eye(n)
    rhs = np.zeros((n, len(coords)))
    for i, name in enumerate(spec.series):
        # A trend model forecasts lagged levels, including the random walks.
        # Integrate each error-correction equation once before stacking lags.
        if spec.trend:
            row = _level_equation(spec, params, name, {}, {}, basis=names)
        else:
            row = {coord: _value(expr, params) for coord, expr in spec.rows[name].items()}
        for coord, value in row.items():
            var, lag = coord
            if var in spec.shocks:
                continue
            if var and not lag:
                system[i, names.index(var)] -= value
            else:
                rhs[i, coords.index(coord)] = value
    h[offset : n + offset] = np.linalg.solve(system, rhs)
    if not np.isfinite(h).all():
        raise ValueError("Nonfinite VAR companion")
    labels = list(map(_label, coords))
    return pd.DataFrame(h, index=labels, columns=labels), coords


def _polynomial(coefficients, matrix):
    """Horner evaluation of an ascending scalar polynomial at a matrix."""
    identity = np.eye(len(matrix))
    value = coefficients[-1] * identity
    for coefficient in coefficients[-2::-1]:
        value = value @ matrix + coefficient * identity
    return value


def _kernels(h, coefficients, beta):
    """Sum both infinite forecast filters without a Kronecker system.

    P(z) = A(beta*z). If 1/P(z) = sum q_j z^j, level forecasts use
    q_j and differenced forecasts use the tails sum_{k>=j} q_k.
    The tail generating function is Q(z)/(P(1) P(z)), with
    Q(z) = [P(z) - z P(1)] / (1-z). Polynomial division avoids ever
    inverting I-H at a unit root, including an intercept state.
    """
    if not 0.0 < beta < 1.0:
        raise ValueError("The PAC discount must lie strictly between zero and one")
    a = np.asarray(coefficients, dtype=float)
    alpha = -np.diff(np.r_[a, 0.0])
    alpha[0] -= 1.0
    p = np.r_[1.0, alpha * beta ** np.arange(1, len(a) + 1)]
    roots = np.roots(p)
    radius = float(np.max(np.abs(roots))) if roots.size else 0.0
    if radius * max(1.0, float(np.max(np.abs(np.linalg.eigvals(h))))) >= 1.0:
        raise ValueError("PAC discounted forecast sums do not converge")
    q = np.r_[1.0, -np.cumsum(p[:1:-1])[::-1]]
    den = _polynomial(p, h)
    levels = a[0] * p.sum() * np.linalg.solve(den, h)
    tails = a[0] * np.linalg.solve(den, _polynomial(q, h))
    neutral = 1.0 - a[1:].sum() - a[0] * q.sum() / p.sum()
    return {"ll": levels, "dd": tails @ h, "dl": tails @ (h - np.eye(len(h)))}, neutral


def _add(row, coord, value):
    row[coord] = row.get(coord, 0.0) + value


def _expectation(spec, params, companion, coords):
    if spec.share and not 0.0 <= params[spec.share] <= 1.0:
        raise ValueError("The optimizing share must lie between zero and one")
    coef = [params[name] for name in spec.adjustments]
    kernels, neutral = _kernels(companion.to_numpy(), coef, _value(spec.pac["discount"], params))
    weights, corrections = {}, {}
    expectation = {}
    target = {CONSTANT: _value(spec.offset, params)}
    for component in spec.components:
        multiplier = _value(component.coefficient, params)
        if component.kind != "ll":
            target[component.name, 1] = multiplier
        # Dynare's trend-component model uses its dd filter on the
        # integrated companion. Applying it to differenced states changes h.
        var = spec.forecast_names.get(
            component.name, f"diff({component.name})" if component.kind == "dd" else component.name
        )
        weights[component.auxname] = row = kernels[component.kind][coords.index((var, 1))]
        for coord, value in zip(coords, row):
            _add(expectation, coord, multiplier * value)
        if component.growth:
            corrections[component.auxname] = neutral
            for coord, expr in component.growth.items():
                _add(expectation, coord, multiplier * neutral * _value(expr, params))
    frame = pd.DataFrame.from_dict(weights, orient="index", columns=companion.columns)
    return expectation, target, frame, pd.Series(corrections, dtype=float, name="growth")


def _expand(name, lag, basis):
    """Expand differences into the requested coordinates, preserving timing."""
    if name in basis or undiff(name) == name:
        yield (name, lag), 1.0
    else:
        yield from _expand(undiff(name), lag, basis)
        for coord, value in _expand(undiff(name), lag + 1, basis):
            yield coord, -value


def _level_equation(spec, params, lhs, expectation, target, *, basis=None):
    """Return coefficients on the RHS of y_t = c + B y + D eps."""
    row = {}
    if basis is None:
        basis = spec.levels
    name = lhs
    while name not in basis:
        if undiff(name) == name:
            raise ValueError(f"Unknown PAC projection for {lhs}")
        name = undiff(name)
        row[name, 1] = 1.0
    for coord, expr in spec.rows[lhs].items():
        coef = _value(expr, params)
        if coord in (EXPECTATION, TARGET):
            for key, value in (expectation if coord == EXPECTATION else target).items():
                _add(row, key, coef * value)
        else:
            _add(row, coord, coef)
    out = {}
    for (vname, lag), value in row.items():
        for key, scale in _expand(vname, lag, basis):
            _add(out, key, scale * value)
    if not np.isfinite(list(out.values())).all():
        raise ValueError("Nonfinite PAC equation")
    return out


def _transition(spec, params, expectation, target):
    """Reduce the full backward model to levels, retaining each shock column."""
    names = spec.levels
    rows = {level(lhs): _level_equation(spec, params, lhs, expectation, target) for lhs in spec.rows}
    n = len(names)
    order = max(lag for row in rows.values() for _, lag in row)
    if n * order > 1024:
        raise ValueError("At most 1024 coordinates in the PAC level transition")
    lags = _coordinates(names, order)
    inputs = [CONSTANT] + lags + [(e, 0) for e in spec.shocks]
    system = np.eye(n)
    rhs = np.zeros((n, len(inputs)))
    for i, name in enumerate(names):
        for key, value in rows[name].items():
            if key[0] in names and key[1] == 0:
                system[i, names.index(key[0])] -= value
            else:
                rhs[i, inputs.index(key)] = value
    solution = np.linalg.solve(system, rhs)
    if not np.isfinite(solution).all():
        raise ValueError("Nonfinite PAC level transition")
    return (
        pd.Series(solution[:, 0], index=names, name="constant"),
        pd.DataFrame(solution[:, 1 : 1 + len(lags)], index=names, columns=list(map(_label, lags))),
        pd.DataFrame(solution[:, 1 + len(lags) :], index=names, columns=spec.shocks),
    )


@dataclass(frozen=True)
class PACFit:
    """Conditional estimation result (NLS or Iterative OLS) for one PAC equation."""

    estimates: pd.Series
    standard_errors: pd.Series
    residuals: pd.Series
    ssr: float
    solution: PACSolution
    evaluations: int
    lhs: pd.Series
    covariance: pd.DataFrame
    bandwidth: int
    homoskedastic_standard_errors: pd.Series
    method: str = "nls"

    @property
    def fitted(self) -> pd.Series:
        return (self.lhs - self.residuals).rename("fit")

    @property
    def s2(self) -> float:
        return self.ssr / self.nobs

    @property
    def r_squared(self) -> float:
        variance = self.lhs.var()
        return float(1 - self.residuals.var() / variance) if variance else np.nan

    @property
    def dw(self) -> float:
        """Durbin-Watson residual autocorrelation statistic."""
        r = self.residuals.to_numpy(dtype=float)
        if len(r) < 2 or self.ssr <= 0.0:
            return float("nan")
        return float(np.sum(np.diff(r) ** 2) / self.ssr)

    @property
    def student(self) -> pd.Series:
        return (self.estimates / self.standard_errors.replace(0.0, np.nan)).rename("t")

    @property
    def nobs(self) -> int:
        return len(self.residuals)


@dataclass(frozen=True)
class PACSolution(_TabularResultMixin):
    """Structural solution with forecast weights and the backward level equations.

    Each row of weights multiplies lagged companion coordinates, before
    component aggregation and growth corrections. The full model obeys
    y(t) = intercept + transition @ stacked_lags + impact @ shocks(t).
    Log-transformed variables are labeled explicitly in these equations.
    """

    name: str
    equation: str
    parameters: dict[str, float]
    companion: pd.DataFrame
    weights: pd.DataFrame
    growth_corrections: pd.Series
    intercept: pd.Series
    transition: pd.DataFrame
    impact: pd.DataFrame
    shock_covariance: pd.DataFrame
    inspection: ModInspectionReport
    _spec: PACParser = field(repr=False)
    target_info: PACTargetInfo | None = None

    def fit(
        self, data: pd.DataFrame, *, initial: Mapping[str, float], first=None, last=None
    ) -> PACFit:
        """Estimate named PAC coefficients via NLS conditional on the forecast system."""
        return _fit(self, data, initial, first, last)

    def fit_iterative_ols(
        self,
        data: pd.DataFrame,
        *,
        initial: Mapping[str, float],
        first=None,
        last=None,
        max_iter: int = 100,
        tol: float = 1e-10,
    ) -> PACFit:
        """Estimate named PAC coefficients via fixed-point iterative OLS."""
        return _fit_iterative_ols(self, data, initial, first, last, max_iter=max_iter, tol=tol)


def _build_target_info(spec: PACParser, params: Mapping[str, float]) -> PACTargetInfo:
    comps = tuple(
        PACTargetComponent(
            name=c.name,
            kind=c.kind,
            auxname=c.auxname,
            weight=_value(c.coefficient, params),
            has_growth=bool(c.growth),
        )
        for c in spec.components
    )
    return PACTargetInfo(
        model_name=str(spec.pac["model_name"]),
        target=spec.target,
        auxname_target_nonstationary=spec.nonstationary,
        offset=_value(spec.offset, params),
        components=comps,
    )


def _solve(spec, params, report, auxiliary):
    companion, coords = auxiliary
    expectation, target, weights, growth = _expectation(spec, params, companion, coords)
    intercept, transition, impact = _transition(spec, params, expectation, target)
    config = spec.shocks_config
    if any(_value(expr, params) < 0 for expr in config["stderrs"].values()) or any(
        abs(_value(expr, params)) > 1 for expr in config["correlations"].values()
    ):
        raise ValueError("Invalid PAC shock standard deviation or correlation")
    sigma = _evaluate_covariance(config, spec.shocks, params)
    if sigma.size and np.linalg.eigvalsh(sigma).min() < -1.0e-12:
        raise ValueError("PAC shock covariance must be positive semidefinite")
    covariance = pd.DataFrame(sigma, index=spec.shocks, columns=spec.shocks)
    t_info = _build_target_info(spec, params)
    return PACSolution(
        spec.pac["model_name"],
        spec.tag,
        dict(params),
        companion,
        weights,
        growth,
        intercept,
        transition,
        impact,
        covariance,
        report,
        spec,
        target_info=t_info,
    )


def read_pac(
    path_or_text: str | Path,
    *,
    params: Mapping[str, float] | None = None,
    defines: Mapping[str, int | float | bool] | None = None,
) -> PACSolution:
    """Solve a declared VAR or trend-based PAC model without running its script.

    The returned inspection records any unexecuted script following the
    initialization and update. Unrecognized model syntax always fails.
    """
    report = inspect_mod(path_or_text, ordered=True, defines=defines)
    if report.entry_point != "pac":
        raise ValueError("Expected a pac_model declaration")
    if any(
        issue.code not in {"PAC_COMMANDS", "PAC_SCRIPT", "DATA_REQUIRED"}
        for issue in report.issues
    ):
        raise ModCompatibilityError(report)
    spec: PACParser = getattr(report, "_pac_reader")
    values = _calibrate(spec, params)
    return _solve(spec, values, report, _companion(spec, values))


def run_pac(path_or_text, *, data=None, params=None, defines=None, sigma=None):
    """Execute supported PAC commands with independent ordered snapshots."""
    report = inspect_mod(path_or_text, ordered=True, defines=defines, data=data)
    if report.entry_point != "pac" or report.exit_code:
        raise ModCompatibilityError(report)
    if sigma is not None:
        raise ValueError("Declare shock moments inside the PAC model")
    spec: PACParser = getattr(report, "_pac_reader")
    values = _calibrate(spec, params)
    digest = hashlib.sha256(
        json.dumps([report.source_hashes, report.defines, values], sort_keys=True).encode()
    ).hexdigest()
    invocations = []
    estimate = None
    auxiliary = None
    solution = None

    def snapshots():
        return DynareCommandResults(
            estimation=estimate,
            commands_executed=tuple(x.command for x in invocations if x.status == "success"),
            invocations=tuple(invocations),
        )

    for command in (s for s in report.statements if s.category == "command"):
        if command.name in {"pac.estimate.nls", "pac.estimate.iterative_ols"}:
            digest = hashlib.sha256(
                digest.encode()
                + pd.util.hash_pandas_object(data, index=True).to_numpy().tobytes()
                + repr(tuple(data.columns)).encode()
            ).hexdigest()
        meta = dict(
            index=len(invocations),
            command=command.name,
            source=command.location,
            requested_variables=(),
            explicit_options=dict(command.options),
            effective_options=dict(command.effective_options),
            input_fingerprint=digest,
        )
        try:
            if command.name == "pac.initialize":
                auxiliary = _companion(spec, values)
                result = auxiliary[0].copy()
            elif command.name == "pac.update.expectation":
                if auxiliary is None:
                    auxiliary = _companion(spec, values)
                result = solution = _solve(spec, values, report, auxiliary)
            elif command.name == "pac.estimate.nls":
                if solution is None:
                    if auxiliary is None:
                        auxiliary = _companion(spec, values)
                    solution = _solve(spec, values, report, auxiliary)
                fit_kw = {k: v for k, v in spec.fit_options.items() if k != "method"}
                result = estimate = solution.fit(_observations(spec, data), **fit_kw)
            elif command.name == "pac.estimate.iterative_ols":
                if solution is None:
                    if auxiliary is None:
                        auxiliary = _companion(spec, values)
                    solution = _solve(spec, values, report, auxiliary)
                fit_kw = {k: v for k, v in spec.fit_options.items() if k != "method"}
                result = estimate = solution.fit_iterative_ols(_observations(spec, data), **fit_kw)
            elif command.name == "pac.print":
                if solution is None:
                    if auxiliary is None:
                        auxiliary = _companion(spec, values)
                    solution = _solve(spec, values, report, auxiliary)
                result = solution.weights.join(solution.growth_corrections)
            else:
                raise ValueError(f"Unknown PAC command {command.name!r}")
            invocations.append(
                DynareCommandInvocation(**meta, status="success", result=result, selected_result=result)
            )
        except Exception as exc:
            invocations.append(DynareCommandInvocation(**meta, status="failed", error=str(exc)))
            raise ModExecutionError(f"{command.name} failed: {exc}", snapshots(), report) from exc
    return snapshots()


def _sample(data, spec, keys, first, last, nparams):
    """Build a lagged design from supplied levels, with no implicit gaps or fills."""
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("Supply observations as a DataFrame with unique columns")
    index = data.index
    if not index.is_unique or not index.is_monotonic_increasing or index.hasnans:
        raise ValueError("PAC dates must be unique and increasing")
    if isinstance(index, pd.PeriodIndex):
        contiguous = len(index) <= 1 or bool((np.diff(index.asi8) == 1).all())
    elif isinstance(index, pd.DatetimeIndex):
        contiguous = index.freq is not None or (len(index) >= 3 and pd.infer_freq(index) is not None)
    elif pd.api.types.is_integer_dtype(index.dtype):
        contiguous = len(index) <= 1 or bool((np.diff(index.to_numpy()) == 1).all())
    else:
        raise ValueError("Use a regular integer, period or datetime index")
    if not contiguous:
        raise ValueError("PAC requires consecutive observations without gaps")

    def position(label):
        try:
            if isinstance(index, pd.PeriodIndex) and isinstance(label, str):
                label_key: Any = pd.Period(label, freq=index.freq)
            elif isinstance(index, pd.DatetimeIndex) and isinstance(label, str) and "Q" in label.upper():
                p_q = pd.Period(label, freq="Q")
                matches = np.flatnonzero(index.to_period("Q") == p_q)
                if len(matches) == 1:
                    return int(matches[0])
                label_key = label
            else:
                label_key = label
            loc = index.get_loc(label_key)
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"Unknown PAC sample date {label!r}") from exc
        if not isinstance(loc, (int, np.integer)):
            raise ValueError(f"Expected one exact PAC sample date for {label!r}")
        return int(loc)

    history = max(lag for _, lag in keys)
    start = history if first is None else position(first)
    stop = len(data) if last is None else position(last) + 1
    if start < history or stop - start <= nparams:
        raise ValueError(f"Need {history} presample rows and more observations than parameters")
    if spec.residual in data and data[spec.residual].iloc[start:stop].notna().any():
        raise ValueError(f"Omit the PAC innovation {spec.residual} or mark it missing")
    columns = []
    for name, lag in keys:
        if not name:
            columns.append(np.ones(stop - start))
            continue
        column = raw(name)
        if column not in data:
            raise ValueError(f"Missing PAC series {column!r}")
        series = data[column].iloc[start - lag : stop - lag]
        if (
            not pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)
            or pd.api.types.is_complex_dtype(series)
        ):
            raise ValueError(f"Expected real observations for {column!r}")
        values = series.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite PAC observations in {column!r}")
        if column != name:
            if (values <= 0).any():
                raise ValueError(f"Expected positive levels for {name}")
            values = np.log(values)
        columns.append(values)
    return index[start:stop], np.column_stack(columns)


def _observations(spec, data):
    # Replacing the entire innovation dseries with a missing series makes
    # the column unobserved in the equation, without modifying caller data.
    if spec.binding and spec.residual in data:
        return data.drop(columns=spec.residual)
    return data


def _observed_keys(spec):
    """Resolve the exact observed coordinates without evaluating the calibration."""
    coords = (
        set(_coordinates(spec.companion_series, spec.order))
        | set(spec.rows[spec.dep])
        | {(spec.dep, 0)}
    )
    for part in spec.components:
        coords.update(part.growth)
        if part.kind != "ll":
            coords.add((part.name, 1))
    keys = set()
    for name, lag in coords:
        if name and not name.startswith("@") and name != spec.residual:
            keys.update(coord for coord, _ in _expand(name, lag, spec.levels))
    return sorted(keys)


def _requirements(spec):
    keys = _observed_keys(spec)
    history = max(lag for _, lag in keys)
    columns = ", ".join(sorted({raw(name) for name, _ in keys}))
    first = pd.Period(spec.fit_options["first"], freq="Q")
    last = pd.Period(spec.fit_options["last"], freq="Q")
    count = last.ordinal - first.ordinal + 1
    return (
        f"PAC estimation requires observed {columns} for {count} quarters from {first} "
        f"through {last} inclusive, plus {history} presample quarters from {first - history}."
    )


def _check_data(spec, data):
    if (
        not isinstance(data, pd.DataFrame)
        or not isinstance(data.index, pd.PeriodIndex)
        or (data.index.freqstr != "Q-DEC")
    ):
        raise ValueError("A quarterly calendar PeriodIndex is required for PAC command samples")
    if not data.columns.is_unique:
        raise ValueError("Supply observations with unique columns")
    keys = _observed_keys(spec)
    options = spec.fit_options
    first = pd.Period(options["first"], freq="Q")
    last = pd.Period(options["last"], freq="Q")
    history = max(lag for _, lag in keys)
    if data.empty:
        raise ValueError("The observed PAC panel is empty")
    if data.index.min() > first - history or data.index.max() < last:
        raise ValueError(
            f"Observed panel covers {data.index.min()} through {data.index.max()}. "
            "PAC never shortens, extends or shifts the requested sample."
        )
    _sample(_observations(spec, data), spec, keys, first, last, len(options["initial"]))


def _hac_inference(
    jac: np.ndarray,
    fun: np.ndarray,
    n_obs: int,
    n_params: int,
    at_boundary: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute Bartlett HAC covariance and standard errors matching Dynare PAC."""
    ssr = float(fun @ fun)
    bandwidth = int(np.floor(n_obs**0.25 + 0.5))
    if at_boundary:
        covariance = np.full((n_params, n_params), np.nan)
        conventional = np.full(n_params, np.nan)
    else:
        inverse = np.linalg.pinv(jac)
        conventional = np.linalg.norm(inverse, axis=1) * np.sqrt(ssr / max(1, n_obs - n_params))
        scores = inverse * fun
        covariance = scores @ scores.T
        for lag in range(1, bandwidth + 1):
            cross = scores[:, lag:] @ scores[:, :-lag].T
            covariance += (1.0 - lag / (bandwidth + 1)) * (cross + cross.T)
    errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    return covariance, errors, conventional, bandwidth


def _prepare_estimation_problem(solution: PACSolution, data: pd.DataFrame, initial: Mapping[str, float], first, last):
    spec = solution._spec
    names = list(initial)
    if not names or set(names) - set(spec.adjustments):
        raise ValueError(f"Estimate one or more PAC parameters from {spec.adjustments}")
    fixed = {p for name in spec.series for expr in spec.rows[name].values() for p in expr.parameters()}
    if set(names) & (fixed | spec.pac["discount"].parameters()):
        raise ValueError("Conditional PAC estimation requires fixed forecast coefficients and discount")
    base = dict(solution.parameters)
    auxiliary = _companion(spec, base)

    def coefficients(values):
        params = {**base, **dict(zip(names, values))}
        expectation, target, _, _ = _expectation(spec, params, *auxiliary)
        row = _level_equation(spec, params, spec.dep, expectation, target)
        if spec.residual and (spec.residual, 0) in row:
            del row[spec.residual, 0]
        _add(row, (level(spec.dep), 0), -1.0)
        return row

    x = np.array([initial[name] for name in names], dtype=float)
    lower = np.full(len(names), -np.inf)
    upper = np.full(len(names), np.inf)
    if spec.adjustments[0] in names:
        i = names.index(spec.adjustments[0])
        lower[i], upper[i] = 0.0, 1.0
    if x.ndim != 1 or not np.isfinite(x).all() or np.any(x < lower) or np.any(x > upper):
        raise ValueError("Use finite scalar starts with error correction in [0, 1]")
    keys = list(coefficients(x))
    index, design = _sample(data, spec, keys, first, last, len(names))
    return spec, names, base, auxiliary, coefficients, x, lower, upper, keys, index, design


def _fit(solution: PACSolution, data: pd.DataFrame, initial: Mapping[str, float], first, last) -> PACFit:
    from scipy.optimize import least_squares

    (
        spec,
        names,
        base,
        auxiliary,
        coefficients,
        x,
        lower,
        upper,
        keys,
        index,
        design,
    ) = _prepare_estimation_problem(solution, data, initial, first, last)

    def residuals(values):
        try:
            row = coefficients(values)
        except (ValueError, np.linalg.LinAlgError):
            return np.full(len(index), 1.0e50)
        return -(design @ np.array([row.get(key, 0.0) for key in keys]))

    result = least_squares(residuals, x, bounds=(lower, upper), jac="3-point")
    if not result.success:
        raise ValueError(f"PAC NLS did not converge: {result.message}")
    if np.linalg.matrix_rank(result.jac) != len(names):
        raise ValueError("Rank-deficient PAC Jacobian at the NLS solution")
    params = {**base, **dict(zip(names, result.x))}
    fitted = _solve(spec, params, solution.inspection, auxiliary)
    ssr = float(result.fun @ result.fun)
    covariance, errors, conventional, bandwidth = _hac_inference(
        result.jac,
        result.fun,
        len(index),
        len(names),
        bool(result.active_mask.any()),
    )
    dep = level(spec.dep)
    lhs = design[:, keys.index((dep, 0))] - design[:, keys.index((dep, 1))]
    return PACFit(
        pd.Series(result.x, index=names, name="estimate"),
        pd.Series(errors, index=names, name="standard_error"),
        pd.Series(result.fun, index=index, name=spec.residual or "residual"),
        ssr,
        fitted,
        int(result.nfev),
        pd.Series(lhs, index=index, name=spec.dep),
        pd.DataFrame(covariance, index=names, columns=names),
        bandwidth,
        pd.Series(conventional, index=names, name="homoskedastic_standard_error"),
        method="nls",
    )


def _fit_iterative_ols(
    solution: PACSolution,
    data: pd.DataFrame,
    initial: Mapping[str, float],
    first,
    last,
    *,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> PACFit:
    """Alternate closed-form PAC expectation evaluation with linear OLS projection."""
    if max_iter < 1 or tol <= 0.0:
        raise ValueError("max_iter must be >= 1 and tol must be positive")
    (
        spec,
        names,
        base,
        auxiliary,
        coefficients,
        x_init,
        lower,
        upper,
        keys,
        index,
        design,
    ) = _prepare_estimation_problem(solution, data, initial, first, last)

    ecm_idx = names.index(spec.adjustments[0]) if spec.adjustments[0] in names else None
    x = x_init.copy()
    if ecm_idx is not None and (x[ecm_idx] <= 0.0 or x[ecm_idx] >= 1.0):
        x[ecm_idx] = float(np.clip(x[ecm_idx], 1.0e-4, 1.0 - 1.0e-4))

    zero_overrides = {nm: 0.0 for nm in names}
    converged = False
    iters = 0

    for iters in range(1, max_iter + 1):
        params_curr = {**base, **dict(zip(names, x))}
        expectation, target, _, _ = _expectation(spec, params_curr, *auxiliary)

        # Holding (expectation, target) fixed, extract affine offset and columns in `names`
        params_zero = {**base, **zero_overrides}
        row_zero = _level_equation(spec, params_zero, spec.dep, expectation, target)
        if spec.residual and (spec.residual, 0) in row_zero:
            del row_zero[spec.residual, 0]
        _add(row_zero, (level(spec.dep), 0), -1.0)
        c_zero = np.array([row_zero.get(k, 0.0) for k in keys], dtype=float)
        y_fixed = -(design @ c_zero)

        X_reg = np.zeros((len(index), len(names)), dtype=float)
        for j, nm in enumerate(names):
            row_unit = _level_equation(
                spec, {**params_zero, nm: 1.0}, spec.dep, expectation, target
            )
            if spec.residual and (spec.residual, 0) in row_unit:
                del row_unit[spec.residual, 0]
            _add(row_unit, (level(spec.dep), 0), -1.0)
            dc_j = np.array([row_unit.get(k, 0.0) for k in keys], dtype=float) - c_zero
            X_reg[:, j] = design @ dc_j

        if np.linalg.matrix_rank(X_reg) < len(names):
            raise ValueError("Rank-deficient regressor matrix in PAC iterative OLS")
        x_ols, *_ = np.linalg.lstsq(X_reg, y_fixed, rcond=None)
        if ecm_idx is not None:
            x_ols[ecm_idx] = float(np.clip(x_ols[ecm_idx], 1.0e-6, 1.0 - 1.0e-6))

        # Damped step check to ensure discounted forecast polynomial stays convergent
        x_next = None
        for damp in (1.0, 0.5, 0.25, 0.1):
            cand = (1.0 - damp) * x + damp * x_ols
            cand = np.clip(cand, lower, upper)
            if ecm_idx is not None and cand[ecm_idx] <= 0.0:
                cand[ecm_idx] = 1.0e-6
            try:
                _ = coefficients(cand)
                x_next = cand
                break
            except (ValueError, np.linalg.LinAlgError):
                continue
        if x_next is None:
            raise ValueError("PAC iterative OLS stepped outside the convergent forecast domain")

        delta = float(np.max(np.abs(x_next - x)))
        x = x_next
        if delta < tol:
            converged = True
            break

    if not converged:
        raise ValueError(f"PAC iterative OLS did not converge within max_iter={max_iter}")

    def eval_res(vals: np.ndarray) -> np.ndarray:
        row = coefficients(vals)
        return -(design @ np.array([row.get(k, 0.0) for k in keys], dtype=float))

    fun = eval_res(x)
    jac = np.zeros((len(index), len(names)), dtype=float)
    for j in range(len(names)):
        step = 1.0e-6 * max(1.0, abs(float(x[j])))
        xp = x.copy()
        xm = x.copy()
        xp[j] = min(upper[j], x[j] + step)
        xm[j] = max(lower[j], x[j] - step)
        denom = float(xp[j] - xm[j])
        jac[:, j] = (eval_res(xp) - eval_res(xm)) / denom

    at_boundary = bool(
        ecm_idx is not None and (x[ecm_idx] <= 1.0e-6 or x[ecm_idx] >= 1.0 - 1.0e-6)
    )
    params_hat = {**base, **dict(zip(names, x))}
    fitted = _solve(spec, params_hat, solution.inspection, auxiliary)
    ssr = float(fun @ fun)
    covariance, errors, conventional, bandwidth = _hac_inference(
        jac, fun, len(index), len(names), at_boundary
    )
    dep = level(spec.dep)
    lhs = design[:, keys.index((dep, 0))] - design[:, keys.index((dep, 1))]
    return PACFit(
        pd.Series(x, index=names, name="estimate"),
        pd.Series(errors, index=names, name="standard_error"),
        pd.Series(fun, index=index, name=spec.residual or "residual"),
        ssr,
        fitted,
        iters,
        pd.Series(lhs, index=index, name=spec.dep),
        pd.DataFrame(covariance, index=names, columns=names),
        bandwidth,
        pd.Series(conventional, index=names, name="homoskedastic_standard_error"),
        method="iterative_ols",
    )


def _normalize_pac_estimation_inputs(
    pac_spec: PACSolution | str | Path,
    equation_name: str | pd.DataFrame | None,
    data: pd.DataFrame | None,
    params_init: Mapping[str, float] | None,
    range_slice: Any,
) -> tuple[PACSolution, pd.DataFrame, dict[str, float], Any, Any]:
    if isinstance(equation_name, pd.DataFrame) and data is None:
        data = equation_name
        equation_name = None
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Supply observed panel data as a pandas DataFrame")

    sol = pac_spec if isinstance(pac_spec, PACSolution) else read_pac(pac_spec)
    if equation_name is not None and str(equation_name) != sol.equation:
        raise ValueError(
            f"Unknown PAC equation {equation_name!r}; declared PAC equation is {sol.equation!r}"
        )

    if params_init is not None:
        initial = {str(k): float(v) for k, v in params_init.items()}
    else:
        initial = {}
        for idx, pname in enumerate(sol._spec.adjustments):
            default_v = float(sol.parameters.get(pname, 0.2 if idx == 0 else 0.0))
            if idx == 0:
                default_v = float(np.clip(default_v, 0.01, 0.99))
            initial[pname] = default_v

    first = last = None
    if range_slice is not None:
        if isinstance(range_slice, slice):
            first, last = range_slice.start, range_slice.stop
        elif isinstance(range_slice, str) and ":" in range_slice:
            left_s, right_s = range_slice.split(":", 1)
            first = left_s.strip() or None
            last = right_s.strip() or None
        elif isinstance(range_slice, (tuple, list)) and len(range_slice) == 2:
            first, last = range_slice[0], range_slice[1]
        else:
            raise ValueError(
                "range_slice must be a (first, last) tuple, slice(first, last), or 'YYYYQ#:YYYYQ#' string"
            )
    return sol, _observations(sol._spec, data), initial, first, last


def estimate_pac_nls(
    pac_spec: PACSolution | str | Path,
    equation_name: str | pd.DataFrame | None = None,
    data: pd.DataFrame | None = None,
    *,
    params_init: Mapping[str, float] | None = None,
    range_slice: Any = None,
) -> PACFit:
    """Estimate PAC equation parameters on an observed panel via bounded NLS.

    Parameters
    ----------
    pac_spec : PACSolution or str or Path
        Solved PAC model or ``.mod`` source/path containing ``pac_model(...)``.
    equation_name : str, optional
        Equation tag of the PAC equation (or ``data`` DataFrame directly).
    data : pd.DataFrame
        Observed time-series panel (``PeriodIndex``, ``DatetimeIndex``, or contiguous integers).
    params_init : Mapping[str, float], optional
        Initial parameter guesses for the PAC ECM and autoregressive lags.
    range_slice : tuple, slice, or str, optional
        Inclusive sample range ``(first, last)`` or ``'YYYYQ1:YYYYQ4'``.
    """
    sol, obs_df, initial, first, last = _normalize_pac_estimation_inputs(
        pac_spec, equation_name, data, params_init, range_slice
    )
    return sol.fit(obs_df, initial=initial, first=first, last=last)


def estimate_pac_iterative_ols(
    pac_spec: PACSolution | str | Path,
    equation_name: str | pd.DataFrame | None = None,
    data: pd.DataFrame | None = None,
    *,
    params_init: Mapping[str, float] | None = None,
    range_slice: Any = None,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> PACFit:
    """Estimate PAC equation parameters on an observed panel via Iterative OLS.

    Alternates closed-form companion forecast expectation evaluation with linear
    OLS projection of the PAC equation until parameter updates fall below ``tol``.
    """
    sol, obs_df, initial, first, last = _normalize_pac_estimation_inputs(
        pac_spec, equation_name, data, params_init, range_slice
    )
    return sol.fit_iterative_ols(
        obs_df, initial=initial, first=first, last=last, max_iter=max_iter, tol=tol
    )


__all__ = [
    "PACFit",
    "PACSolution",
    "PACTargetComponent",
    "PACTargetInfo",
    "estimate_pac_iterative_ols",
    "estimate_pac_nls",
    "inspect_pac",
    "read_pac",
    "run_pac",
]

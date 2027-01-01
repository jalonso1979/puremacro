"""Local responses of a coupled one-asset economy to policy and calibration changes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._economy_spec import _number
from ._labor import labor_errors
from .ha import _audit
from .economy import Economy, load_economy
from .modfile import _read_source


@dataclass(frozen=True)
class EconomyJacobian:
    """Local derivatives in model units, evaluated at one market-clearing solution.

    Rows are outputs and columns are interventions. A dated study indexes both
    axes by (date, name). The direct effect holds market unknowns fixed. Feedback
    is the additional effect when all markets clear. The two sum to jacobian.
    The condition number is for the unscaled market equations.
    """

    levels: pd.Series
    intervention_levels: pd.Series
    jacobian: pd.DataFrame
    direct: pd.DataFrame
    feedback: pd.DataFrame
    unknown_jacobian: pd.DataFrame
    market_jacobian: pd.DataFrame
    market_forcing: pd.DataFrame
    check_jacobian: pd.DataFrame
    diagnostics: pd.DataFrame
    verification: pd.DataFrame | None
    condition_number: float
    residual: float
    diagnostic_tol: float
    source_sha256: str | None

    @property
    def verified_error(self) -> float | None:
        """Largest scaled discrepancy against independent two-sided re-solves."""
        if self.verification is None:
            return None
        return _distance(self.jacobian.to_numpy(), self.verification.to_numpy())

    @property
    def passed(self) -> bool:
        """Numerical diagnostics, including verification only when requested."""
        return max(
            self.residual,
            float(self.diagnostics.slope_gap.max()),
            float(self.check_jacobian.abs().to_numpy().max()),
            self.verified_error or 0.0,
        ) <= self.diagnostic_tol

    def require(self) -> EconomyJacobian:
        """Reject unresolved slopes, accounting errors or inconsistent re-solves."""
        if not self.passed:
            raise RuntimeError(
                f"equilibrium Jacobian is unresolved. Inspect diagnostics, step size, "
                f"grid and solver tolerances.\n{self.summary()}"
            )
        return self

    def response(self, shocks: pd.DataFrame) -> pd.DataFrame:
        """Apply dated changes in input levels after checking the diagnostics.

        Supply dates as rows and names as columns. Omitted dates and inputs
        represent zero changes. Output rows include every response date.
        """
        self.require()
        axis = self.jacobian.columns
        if not isinstance(axis, pd.MultiIndex):
            raise ValueError("response requires dated derivatives")
        if (not isinstance(shocks, pd.DataFrame) or shocks.empty
                or not shocks.index.is_unique or not shocks.columns.is_unique
                or any(isinstance(t, bool) or not isinstance(t, (int, np.integer))
                       for t in shocks.index)
                or not shocks.index.isin(axis.get_level_values(0)).all()
                or not shocks.columns.isin(axis.get_level_values(1)).all()):
            raise ValueError("supply a unique subset of the intervention dates and names")
        if any(dtype.kind not in "iuf" for dtype in shocks.dtypes):
            raise ValueError("input changes must be real numeric values")
        values = shocks.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("input changes must be finite")
        vector = [float(shocks.at[t, name]) if t in shocks.index and name in shocks.columns
                  else 0. for t, name in axis]
        response = self.jacobian @ np.asarray(vector)
        if not np.isfinite(response.to_numpy()).all():
            raise ValueError("nonfinite equilibrium response")
        return response.unstack("output").reindex(columns=response.index.get_level_values(1).unique())

    def summary(self) -> str:
        verified = self.verified_error
        comparison = "not requested" if verified is None else f"{verified:.3g}"
        worst = self.diagnostics.slope_gap.idxmax()
        return (
            f"Equilibrium Jacobian {self.jacobian.shape}, "
            f"{'PASS' if self.passed else 'UNRESOLVED'} at {self.diagnostic_tol:g}\n"
            f"Market condition number {self.condition_number:.4g}, "
            f"linear residual {self.residual:.3g}, "
            f"accounting derivative {self.check_jacobian.abs().to_numpy().max():.3g}\n"
            f"Largest scaled slope gap {self.diagnostics.slope_gap.max():.3g} "
            f"at {worst}, re-solve discrepancy {comparison}"
        )


def _distance(a, b):
    scale = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
    return float(np.max(np.abs(a-b) / scale))


def _slope_gap(high, center, low, step):
    gap = _distance((high - center) / step, (center - low) / step)
    if not np.isfinite(gap):
        raise RuntimeError("nonfinite one-sided slope")
    return gap


def _names(names, available, label):
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, Sequence):
        raise ValueError(f"{label} must be a sequence of names")
    names = list(names)
    if any(not isinstance(k, str) or k not in available for k in names):
        raise ValueError(f"choose {label} from {list(available)}")
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate {label}")
    return names


def _frame_index(names, dates, label):
    if dates is None:
        return pd.Index(names, name=label)
    return pd.MultiIndex.from_product([dates, names], names=["date", label])


def _stack(mapping, names, T):
    return np.column_stack([np.broadcast_to(mapping[n], (T,)) for n in names]).ravel()


def _check_households(case, data, terminal):
    """Validate the household solution at trial prices, before market clearing."""
    env, _, mu, c, s, hours, wage, transfer = data
    case._check_mass(mu)
    if not np.isfinite(s).all() or np.any(s < case.assets[0]):
        raise ValueError("invalid perturbed saving policy")
    if hours is not None:
        labor_errors(case, c, s, hours, env["r"], wage, transfer)
    end_c, end_r = (
        (c[0], env["r"][0]) if terminal is None
        else (case._typed(terminal.consumption), terminal.levels["r"])
    )
    for i, (hh, weight) in enumerate(zip(case._households(), case._weights)):
        for t in range(len(c)):
            try:
                _audit(
                    hh, mu[t, i] / weight, c[t, i], s[t, i],
                    c[t + 1, i] if t + 1 < len(c) else end_c[i],
                    env["r"][t + 1] if t + 1 < len(c) else end_r,
                )
            except RuntimeError as exc:
                name = list(case._composition)[i]
                raise RuntimeError(f"{name} at date {t}: {exc}") from exc


def _linear_solve(A, B):
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise RuntimeError("nonfinite market partial derivatives")
    condition = float(np.linalg.cond(A))
    if not np.isfinite(condition) or condition > 1e10:
        raise RuntimeError(
            f"singular or ill-conditioned market Jacobian (condition {condition:.3g}). "
            "Check equation units and independent market restrictions."
        )
    response = np.linalg.solve(A, -B)
    residual = float(np.max(abs(A @ response + B)))
    return response, condition, residual


def economy_jacobian(
    source: Economy | str | Path,
    *,
    inputs: Sequence[str] | None = None,
    parameters: Sequence[str] = (),
    outputs: Sequence[str] | None = None,
    params: Mapping[str, Any] | None = None,
    dates: Sequence[int] | None = None,
    step: float = 2e-6,
    diagnostic_tol: float = 1e-3,
    verify: bool = False,
    strict: bool = True,
    method: str = "serial",
) -> EconomyJacobian:
    """Differentiate a stationary equilibrium or the declared transition.

    By default vary all declared inputs at the original steady state. Supplying
    parameters selects calibration derivatives and requires source text or a
    path. Each parameter perturbation recompiles the declarations with any
    other overrides in params held fixed. With a targets block, changing
    a non-fitted parameter recalibrates the initial steady state. Pass all
    solve_for values explicitly in params to keep them fixed. Input changes
    always hold calibrated parameters fixed.

    When dates are supplied, vary individual dated inputs on the announced path,
    holding the initial distribution and terminal continuation fixed. Dates are
    zero-based. A future change is known at date zero. All output dates are
    returned. Calibration derivatives are stationary only.

    method="batched" groups dated perturbations, using each date's actual
    household policies to locate nearby interpolation cells. It recomputes
    all household decisions and distributions at each perturbed price path.
    The default serial method processes one path at a time.

    Central differences of re-evaluated blocks use step * max(1, abs(level)).
    Solve F_x dx/du = -F_u and apply the chain rule to all selected outputs.
    Every trial enforces the household's Euler and, when applicable, labor
    conditions. Compare one-sided slopes along each coordinate and along
    the joint intervention and predicted price response. The latter step
    shrinks when needed to stay inside every coordinate's perturbation.
    verify=True also re-solves the center and each perturbed equilibrium
    at half the original step and market tolerance min(model.tol, 1e-10).
    slope_gap records the largest one-sided discrepancy across these checks.
    Slope gaps and re-solve errors divide absolute differences by the larger
    absolute slope or one. Both these scaled errors and the absolute market and
    accounting derivatives must be within diagnostic_tol under strict=True.
    Neither diagnostic certifies mathematical differentiability or grid accuracy.
    """
    if not isinstance(verify, bool) or not isinstance(strict, bool):
        raise ValueError("verify and strict must be boolean")
    step = _number(step, "step")
    diagnostic_tol = _number(diagnostic_tol, "diagnostic_tol")
    if not 0 < step < 1 or not 0 < diagnostic_tol < 1:
        raise ValueError("step and diagnostic_tol must be in (0, 1)")
    if step <= 4 * np.finfo(float).eps:
        raise ValueError("step too small to perturb an equilibrium coordinate")
    digest = None
    text = None
    if params is not None and not isinstance(params, Mapping):
        raise ValueError("params must map names to numeric overrides")
    overrides = dict(params or {})
    if isinstance(source, Economy):
        if params is not None or parameters is None or len(parameters):
            raise ValueError("calibration parameters require source text or a file")
        model = source
    else:
        text, _, digest = _read_source(source)
        model = load_economy(text, params=overrides)
    parameters = _names(parameters, model.parameters, "parameters")
    if model.calibration is not None and model.calibration.fitted:
        fitted = model.calibration.parameters.keys() & set(parameters)
        if fitted:
            raise ValueError(f"cannot perturb fitted parameters {sorted(fitted)}. "
                             "Fix all solve_for values in params or vary the target")
    if inputs is None:
        inputs = [] if parameters else list(model.inputs)
    inputs = _names(inputs, model.inputs, "inputs")
    if not inputs and not parameters:
        raise ValueError("select at least one input or parameter")
    markets = list(model.unknowns)
    checks = list(model._checks)
    available = [*markets, *model._macro, *model._aggregates]
    outputs = _names(available if outputs is None else outputs, available, "outputs")
    if not outputs:
        raise ValueError("select at least one output")

    dated = dates is not None
    if not isinstance(method, str) or method not in ("serial", "batched"):
        raise ValueError("method must be serial or batched")
    if method == "batched" and not dated:
        raise ValueError("batched derivatives require a declared transition and dates")
    stocks = {} if dated else model.stock_targets
    checks.extend(f"stock({k})" for k in stocks)
    if dated:
        if parameters:
            raise ValueError("dated responses require inputs only")
        if not model.periods:
            raise ValueError("dated responses require a declared transition")
        if (
            not isinstance(dates, Sequence) or not len(dates)
            or any(isinstance(t, bool) or not isinstance(t, (int, np.integer))
                   or not 0 <= t < model.periods for t in dates)
            or len(set(dates)) != len(dates)
        ):
            raise ValueError("dates must be distinct integer dates on the declared path")
    T = model.periods if dated else 1
    timeline = range(T) if dated else None
    m = T * len(markets)
    p = len(inputs) * (len(dates) if dates is not None else 1) + len(parameters)
    if (m + p) * (m + T * (len(outputs) + len(checks))) > 8_000_000:
        raise ValueError("dense Jacobian too large. Select fewer dates or outputs")
    unknown_index = _frame_index(markets, timeline, "unknown")
    output_index = _frame_index(outputs, timeline, "output")
    check_index = _frame_index(checks, timeline, "check")
    input_index = _frame_index([*inputs, *parameters], dates, "intervention")
    if dates is not None:
        base = model.transition(periods=T, paths=model.paths, terminal=model.terminal)
        schedule, _ = model._schedule(T, model.paths, model.terminal)
        x = base.path[markets].to_numpy().ravel()
        u = _stack(schedule, inputs, T).reshape(T, -1)[list(dates)].ravel()
    else:
        base = None
        steady = model.steady_state()
        x = steady.levels[markets].to_numpy()
        u = np.array([model.inputs[k] for k in inputs] + [model.parameters[k] for k in parameters])

    def evaluate(j, change, *, resolve=False, direction=None):
        """Move one coordinate, optionally with its implied market responses."""
        case = model
        trial = x.copy() if direction is None else x + direction * change
        levels = dict(schedule) if dated else dict(model.inputs)
        if j < m:
            trial[j] += change
        elif dated:
            date, name = input_index[j-m]
            levels[name] = levels[name].copy()
            levels[name][date] += change
        elif j-m < len(inputs):
            levels[inputs[j-m]] += change
        else:
            key = input_index[j-m]
            case = load_economy(text, params={**overrides, key: model.parameters[key] + change})
            levels = dict(case.inputs)

        if resolve:
            # Divide residual noise by a small perturbation only after
            # tightening the market solve; preserve tighter user tolerances.
            case = replace(case, tol=min(case.tol, 1e-10))
            if dated:
                result = case.transition(periods=T, paths=levels, terminal=case.terminal)
                return result.path[outputs].to_numpy().ravel()
            return case.steady_state(inputs=levels).levels[outputs].to_numpy()

        if dated:
            F, (data, mu) = case._transition_trial(
                trial.reshape(T, -1), levels, base.initial, base.terminal
            )
            case._check_mass(mu[-1:])
        else:
            F, data, _ = case._stationary_trial(trial, levels)
        env = data[0]
        _check_households(case, data, None if base is None else base.terminal)
        G = _stack(env, outputs, T)
        identities = {k: f(env) for k, f in case._checks.items()}
        identities.update({f"stock({k})": env[k] - env[target] for k, target in stocks.items()})
        H = _stack(identities, checks, T)
        values = np.concatenate((F, G, H))
        if not np.isfinite(values).all():
            raise RuntimeError("nonfinite market, output or check")
        return values

    center = evaluate(0, 0.0)
    end = m + len(output_index)
    if max(np.max(abs(center[:m])), np.max(abs(center[end:]))) > model.tol:
        raise RuntimeError("could not reproduce the baseline equilibrium equations")
    scales = step * np.maximum(1.0, np.abs(np.r_[x, u]))
    columns = np.empty((len(center), m + p))
    partial_gaps = np.empty(m + p)
    joint_gaps = np.zeros(m + p)
    joint_steps = np.zeros(m + p)
    solve_gaps = np.zeros(m + p)
    verified = np.empty((len(output_index), p)) if verify else None
    # A loose baseline residual divided by half a step can resemble a kink.
    tight_center = evaluate(0, 0., resolve=True) if verify else None
    trials = None
    if method == "batched":
        from ._economy_trials import TransitionTrials

        trials = TransitionTrials(model, base, schedule, input_index, outputs)
        for cols, plus, minus in trials.pairs(np.arange(m + p), scales):
            columns[:, cols] = (plus - minus) / (2 * scales[cols])
            for i, j in enumerate(cols):
                partial_gaps[j] = _slope_gap(plus[:, i], center, minus[:, i], scales[j])
    for j, delta in enumerate(scales):
        label = unknown_index[j] if j < m else input_index[j-m]
        try:
            if trials is None:
                plus = evaluate(j, delta)
                minus = evaluate(j, -delta)
                columns[:, j] = (plus - minus) / (2 * delta)
                partial_gaps[j] = _slope_gap(plus, center, minus, delta)
            if verified is not None and j >= m:
                high = evaluate(j, delta / 2, resolve=True)
                low = evaluate(j, -delta / 2, resolve=True)
                verified[:, j-m] = (high - low) / delta
                solve_gaps[j] = _slope_gap(high, tight_center, low, delta / 2)
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"cannot differentiate {label!r} at step {delta:g}: {exc}") from exc

    A, B = columns[:m, :m], columns[:m, m:]
    dx, condition, residual = _linear_solve(A, B)
    # Coordinate slopes alone can miss a joint kink. Central deviations
    # may cancel even after nonlinear verification. Follow the implicit
    # response and compare the left and right derivatives independently.
    joint_steps[m:] = scales[m:] / np.maximum(
        1., np.max(abs(dx) * scales[m:] / scales[:m, None], axis=0)
    )
    # Market curvature can be large. Retry only unresolved slopes at half step.
    pending = np.arange(m, m + p)
    for attempt in range(2):
        if attempt:
            pending = pending[joint_gaps[pending] > diagnostic_tol]
            if not len(pending):
                break
            joint_steps[pending] *= .5
        values, steps = u[pending-m], joint_steps[pending]
        if np.any(values + steps == values) or np.any(values - steps == values):
            raise ValueError("joint perturbation too small to change the intervention")
        if trials is not None:
            for cols, high, low in trials.pairs(pending, joint_steps, directions=dx):
                for i, j in enumerate(cols):
                    joint_gaps[j] = _slope_gap(high[:, i], center, low[:, i], joint_steps[j])
        else:
            for j in pending:
                k, h = j - m, joint_steps[j]
                try:
                    high = evaluate(j, h, direction=dx[:, k])
                    low = evaluate(j, -h, direction=dx[:, k])
                    joint_gaps[j] = _slope_gap(high, center, low, h)
                except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    raise ValueError(
                        f"cannot differentiate {input_index[k]!r} jointly at step {h:g}: {exc}"
                    ) from exc
    gaps = np.maximum.reduce([partial_gaps, joint_gaps, solve_gaps])
    diagnostics = pd.DataFrame(
        {"step": scales, "partial_gap": partial_gaps, "slope_gap": gaps},
        index=unknown_index.append(input_index),
    )
    # Only interventions have a corresponding equilibrium adjustment.
    diagnostics["joint_step"] = pd.Series(joint_steps[m:], index=input_index)
    diagnostics["joint_gap"] = pd.Series(joint_gaps[m:], index=input_index)
    if verify:
        diagnostics["solve_gap"] = pd.Series(solve_gaps[m:], index=input_index)
    direct = columns[m:end, m:]
    feedback = columns[m:end, :m] @ dx
    total = direct + feedback
    accounting = columns[end:, m:] + columns[end:, :m] @ dx
    if not all(np.isfinite(a).all() for a in (total, accounting, gaps, dx, residual)):
        raise RuntimeError("nonfinite equilibrium response")
    if verified is not None and not np.isfinite(verified).all():
        raise RuntimeError("nonfinite re-solve response")
    result = EconomyJacobian(
        levels=pd.Series(center[m:end], index=output_index, name="level"),
        intervention_levels=pd.Series(u, index=input_index, name="level"),
        jacobian=pd.DataFrame(total, index=output_index, columns=input_index),
        direct=pd.DataFrame(direct, index=output_index, columns=input_index),
        feedback=pd.DataFrame(feedback, index=output_index, columns=input_index),
        unknown_jacobian=pd.DataFrame(dx, index=unknown_index, columns=input_index),
        market_jacobian=pd.DataFrame(A, index=unknown_index, columns=unknown_index),
        market_forcing=pd.DataFrame(B, index=unknown_index, columns=input_index),
        check_jacobian=pd.DataFrame(accounting, index=check_index, columns=input_index),
        diagnostics=diagnostics,
        verification=(None if verified is None else
                      pd.DataFrame(verified, index=output_index, columns=input_index)),
        condition_number=condition,
        residual=residual,
        diagnostic_tol=diagnostic_tol,
        source_sha256=digest,
    )
    return result.require() if strict else result

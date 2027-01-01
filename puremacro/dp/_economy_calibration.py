"""Joint stationary price and moment calibration for one-asset economies."""
from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import re
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ._economy_markets import _EquationError
from ._economy_spec import _equation, _number
from ._expr import ModelSpecError
from .modfile import _Numbers


@dataclass(frozen=True)
class EconomyCalibration:
    """Stationary calibration diagnostics, indexed by the solve_for parameter.

    Residuals are achieved minus requested levels. Jacobian columns move
    parameters and allow all markets to re-clear. Rank and condition use
    locally scaled columns and target rows. These diagnostics are local.
    A fixed override run measures target discrepancies without fitting or
    certifying identification and leaves the Jacobian empty.
    """

    fitted: bool
    parameters: Mapping[str, float]
    targets: pd.DataFrame
    jacobian: pd.DataFrame
    market_residual: float
    iterations: int
    rank: int | None
    condition: float | None

    def summary(self) -> str:
        mode = "Fitted" if self.fitted else "Fixed"
        details = (f", rank {self.rank}/{len(self.parameters)}" if self.fitted else "")
        return (f"{mode} initial calibration{details}, market error {self.market_residual:.3g}\n"
                + self.targets.to_string())


@dataclass(frozen=True)
class _Target:
    parameter: str
    expression: str
    target: float
    lower: float
    upper: float
    line: int
    evaluate: Any


def _references(text):
    return {n.id for n in ast.walk(_Numbers._parse(text)) if isinstance(n, ast.Name)}


def parse_targets(model, block, lines, assignments, overrides):
    """The left side uses economic expressions, the right side fixed numbers."""
    if not block:
        raise ModelSpecError("targets requires at least one [solve_for='parameter'] equation")
    if len(block) > 20:
        raise ModelSpecError("at most 20 calibration targets")
    available = set(model.parameters) | set(model.inputs) | set(model.unknowns)
    available.update(model._macro)
    available.update(model._aggregates)
    targets = {}
    references = {}
    for key, statement in block.items():
        line = lines["targets", key]
        try:
            tag = re.fullmatch(r"\[([^\[\]]+)\]\s*([^=<>]+)=([^=<>]+)", statement, re.S)
            if not tag:
                raise ModelSpecError("expected [solve_for='parameter'] expression = target")
            _, args, kw = _Numbers({}).call(f"target({tag[1]})", "target")
            param = kw.get("solve_for")
            if args or set(kw) - {"solve_for", "lower", "upper"} or not isinstance(param, str):
                raise ModelSpecError("use a quoted solve_for name and optional numeric lower, upper")
            if param not in model.parameters:
                raise ModelSpecError(f"unknown solve_for parameter {param!r}")
            if param in targets:
                raise ModelSpecError(f"duplicate solve_for parameter {param!r}")
            lower = _number(kw["lower"], "lower") if "lower" in kw else -np.inf
            upper = _number(kw["upper"], "upper") if "upper" in kw else np.inf
            if lower >= upper or not lower <= model.parameters[param] <= upper:
                raise ModelSpecError(f"require lower < upper and {param} within bounds")
            expr, rhs = tag[2].strip(), tag[3].strip()
            fn = _equation(expr, available, model.parameters)
            goal = _number(_Numbers(model.parameters).evaluate(rhs), "target")
            references[param] = _references(rhs)
            targets[param] = _Target(param, expr, goal, lower, upper, line, fn)
        except (ArithmeticError, TypeError, ValueError) as exc:
            raise _EquationError(line, f"targets: {exc}") from exc

    # A solve_for assignment is a starting guess. Other assignments are
    # recomputed on every trial unless the caller has explicitly fixed them.
    depends = set(targets)
    for name, expr in assignments.items():
        if name not in overrides and depends.intersection(_references(expr)):
            depends.add(name)
    for name, t in targets.items():
        if references[name] & depends:
            raise _EquationError(t.line, "target value must be independent of fitted parameters")
    fixed = overrides.keys() & targets.keys()
    if fixed and fixed != targets.keys():
        raise ModelSpecError("fix all solve_for parameters together or omit them all")
    return list(targets.values())


def _moments(targets, env):
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        return np.array([t.evaluate(env).item() for t in targets])


def _slopes(evaluate, point, residual, lower, upper, *, central):
    """Use feasible differences for iteration and a local derivative at the fit."""
    jac = np.empty((len(residual), len(point)))
    for j, x in enumerate(point):
        h = 1e-6 * max(1., abs(x))
        sides = []
        # Prefer a full step. If that side fails an economic feasibility
        # check, keep the shorter feasible side even very near a bound.
        probes = (min(x+h, upper[j]), max(x-h, lower[j]))
        if upper[j]-x < h and x-lower[j] > upper[j]-x:
            probes = probes[::-1]
        for value in probes:
            trial = point.copy()
            trial[j] = value
            if abs(trial[j] - x) <= h * 1e-6:
                continue
            try:
                sides.append((trial[j] - x, evaluate(trial)[0]))
            except (ArithmeticError, ValueError, RuntimeError):
                continue
            if not central:
                break
        if not sides:
            raise ValueError(f"no feasible calibration slope for coordinate {j+1}. Check bounds")
        da, fa = sides[0]
        if not central:
            jac[:, j] = (fa - residual) / da
            continue
        if len(sides) == 2:
            db, fb = sides[1]
            # A midpoint slope across a kink can be nonzero even though
            # one whole side of the target is constant. Smooth curvature
            # gives a discrepancy that shrinks when the steps are halved.
            first, second = (fa - residual) / da, (fb - residual) / db
            gap = abs(first - second)
            scale = np.maximum(abs(first), abs(second))
            noise = 64 * np.finfo(float).eps / min(abs(da), abs(db))
            suspect = gap > np.maximum(1e-3 * scale, noise)
            if np.any(suspect):
                half = []
                for step in (da, db):
                    trial = point.copy()
                    trial[j] += step / 2
                    half.append((evaluate(trial)[0] - residual) / (trial[j] - x))
                if np.any(suspect & (abs(half[0] - half[1]) > .75 * gap)):
                    raise ValueError(f"unresolved one-sided calibration slopes at coordinate {j+1}")
        # At a bound a first-order secant can falsely identify a flat
        # target. Use a second point on the feasible side for a quadratic
        # interpolant, also avoiding cancellation at a nearly active bound.
        if len(sides) == 1 or abs(sides[1][0]) < .25 * abs(da):
            trial = point.copy()
            trial[j] += da / 2
            db = trial[j] - x
            if db == 0 or db == da:
                raise ValueError(f"insufficient resolution at calibration bound {j+1}")
            fb = evaluate(trial)[0]
        if abs(da + db) < 1e-8 * abs(da):
            jac[:, j] = (fa - fb) / (da - db)
        else:
            first, second = (fa - residual) / da, (fb - residual) / db
            jac[:, j] = (da * second - db * first) / (da - db)
    if not np.isfinite(jac).all():
        raise ValueError("nonfinite joint calibration Jacobian")
    return jac


def _identification(jac, n, param_scale, target_scale):
    # F(x,p) clears markets, M(x,p) reports moments. Total slope is
    # M_p - M_x F_x^{-1} F_p. F_x alone must remain invertible after fitting.
    prices = jac[:n, :n]
    if np.linalg.matrix_rank(prices) != n:
        raise ValueError("rank-deficient stationary markets in calibration")
    total = jac[n:, n:] - jac[n:, :n] @ np.linalg.solve(prices, jac[:n, n:])
    scaled = total * param_scale[None, :] / target_scale[:, None]
    singular = np.linalg.svd(scaled, compute_uv=False)
    rank = int(np.sum(singular > 1e-8 * max(1., singular[0])))
    if rank < len(singular):
        raise ValueError(f"unidentified calibration targets: numerical rank {rank}/{len(singular)}")
    return total, rank, float(singular[0]/singular[-1])


def calibrate(initial, targets, overrides, build):
    """Clear stationary markets and target equations in the same Newton step."""
    keys = [t.parameter for t in targets]
    start = np.array([initial.parameters[k] for k in keys])
    goals = np.array([t.target for t in targets])
    n = len(initial.unknowns)
    lower = np.r_[np.full(n, -np.inf), [t.lower for t in targets]]
    upper = np.r_[np.full(n, np.inf), [t.upper for t in targets]]
    target_scale = np.maximum(1., np.abs(goals))
    fitted = keys[0] not in overrides
    index = pd.Index(keys, name="parameter")
    slopes = pd.DataFrame()
    rank = condition = None
    iteration = 0
    model = initial
    labels = ", ".join(f"{t.parameter} for {t.expression}={t.target:g}" for t in targets)

    def evaluate(point):
        if not np.isfinite(point).all() or np.any((point < lower) | (point > upper)):
            raise ValueError("parameter outside calibration bounds")
        theta = point[n:]
        case = model
        if any(case.parameters[k] != v for k, v in zip(keys, theta)):
            case = build({**overrides, **dict(zip(keys, theta.tolist()))})
        market, data, _ = case._stationary_trial(point[:n], case.inputs)
        moments = _moments(targets, data[0])
        return np.r_[market, moments - goals], case, data[0]

    try:
        if fitted:
            point = np.r_[list(initial.unknowns.values()), start]
            residual, model, env = evaluate(point)
            scales = np.r_[np.abs(model._market_diagonal(env)), target_scale]
            for iteration in range(initial.max_iter + 1):
                done = (max(np.max(np.abs(residual[:n])), np.max(np.abs(residual/scales)))
                        <= initial.tol * .1)
                jac = _slopes(evaluate, point, residual, lower, upper, central=done)
                if done:
                    # Use the same market units for identification as for
                    # the Newton step. Moment slopes remain in model units.
                    jac[:n] /= scales[:n, None]
                    total, rank, condition = _identification(
                        jac, n, np.maximum(1., np.abs(point[n:])), target_scale)
                    # A small moment residual can still imply a large move
                    # beyond a parameter bound when the moment is insensitive.
                    implied = point[n:] + np.linalg.solve(jac, -residual/scales)[n:]
                    allowance = initial.tol * np.maximum(1., abs(point[n:]))
                    if np.any((implied < lower[n:] - allowance) | (implied > upper[n:] + allowance)):
                        raise ValueError("target correction exceeds calibration bounds")
                    slopes = pd.DataFrame(total, index=index, columns=keys)
                    # Retain the price solution as the starting point for all
                    # subsequent stationary solves with the fitted preferences.
                    model = replace(model, unknowns=MappingProxyType(
                        dict(zip(model.unknowns, point[:n].tolist()))))
                    break
                if iteration == initial.max_iter:
                    raise ValueError(f"targets did not converge, residuals {residual[n:]}")
                scaled = jac / scales[:, None]
                if np.linalg.matrix_rank(scaled) < len(point):
                    raise ValueError("unidentified targets or rank-deficient joint calibration")
                step = np.linalg.solve(scaled, -residual/scales)
                for k in range(20):
                    trial = np.clip(point + step * 2.**(-k), lower, upper)
                    if np.array_equal(trial, point):
                        continue
                    try:
                        candidate = evaluate(trial)
                    except (ArithmeticError, RuntimeError, ValueError):
                        continue
                    if np.linalg.norm(candidate[0]/scales) < np.linalg.norm(residual/scales):
                        point = trial
                        residual, model, env = candidate
                        break
                else:
                    raise ValueError(f"calibration stalled, residuals {residual[n:]}. "
                                     "Check attainable targets, bounds and initial guesses")

        # Audit the fitted solution with the ordinary solver, including
        # stocks, Euler errors, type masses and independent accounting checks.
        steady = model.steady_state()
        actual = _moments(targets, {**model.parameters, **steady.levels.to_dict()})
        errors = actual - goals
        if fitted and np.max(np.abs(errors/target_scale)) > initial.tol:
            raise ValueError(f"target verification failed after re-solving: {errors}")
    except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise _EquationError(targets[0].line, f"calibration ({labels}): {exc}") from exc

    parameters = {k: model.parameters[k] for k in keys}
    table = pd.DataFrame({
        "expression": [t.expression for t in targets], "line": [t.line for t in targets],
        "initial": start, "lower": lower[n:], "upper": upper[n:],
        "value": list(parameters.values()), "target": goals, "achieved": actual, "residual": errors,
    }, index=index)
    report = EconomyCalibration(
        fitted, MappingProxyType(parameters), table, slopes, float(steady.markets.abs().max()),
        iteration, rank, condition)
    return replace(model, calibration=report)

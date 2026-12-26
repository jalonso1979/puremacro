"""Nonlinear steady state and first-order policy under Ramsey commitment."""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ._commitment_parse import inspect_source, read_inputs
from ._mod_execution import ModCompatibilityError, ModExecutionError, _selected_result
from ._moments import compute_autocorr_matrices, conditional_fevd, first_order_moments
from ._results import (DynareCommandInvocation, DynareCommandResults, DynareDR,
                       StochSimulResult, TheoreticalMomentsResult)
from .inspection import ModInspectionReport
from .dynare import _check_lead_lag_residual, _solve_lead_lag_system
from .ramsey import derive_ramsey_focs


@dataclass(frozen=True)
class CommitmentSolution(_TabularResultMixin):
    """A stationary KKT solution and its local, determinate decision rule.

    Rows of policy and impact follow the original variables then the
    multipliers. Policy columns are dated t-1. Impact columns are unit
    structural innovations, before the covariance factor. IRFs apply that
    factor in declared shock order and start at impact.
    """

    steady: pd.Series
    multipliers: pd.Series
    policy: pd.DataFrame
    impact: pd.DataFrame
    irfs: dict[str, np.ndarray]
    discount: float
    planner_objective: float
    steady_value: float
    zero_multiplier_value: float
    max_steady_residual: float
    max_policy_residual: float
    instruments: tuple[str, ...]
    requested_periods: int
    source_hashes: dict[str, str]
    parameters: dict[str, float]
    inspection: ModInspectionReport = field(repr=False)
    _factor: np.ndarray = field(repr=False)
    _all_irfs: dict[str, np.ndarray] = field(repr=False)

    @property
    def planner_discount(self) -> float:
        return self.discount

    @property
    def planner_objective_value(self):
        """First-order welfare in Dynare's unconditional and conditional layout."""
        return {"unconditional": self.steady_value,
                "conditional": {"steady_initial_multiplier": self.steady_value,
                                "zero_initial_multiplier": self.zero_multiplier_value}}

    @property
    def omissions(self) -> tuple[str, ...]:
        skipped = []
        for issue in self.inspection.issues:
            loc = issue.location
            where = f"{loc.source}:{loc.line}" if loc else "source"
            if issue.code == "COMMITMENT_SAMPLE":
                skipped.append(f"{where} — omitted {self.requested_periods} simulated periods "
                               "and sample moments. Returned analytical moments.")
            elif issue.code == "COMMITMENT_TAIL":
                skipped.append(f"{where} — omitted datatomfile and all subsequent statements, "
                               "including any estimation.")
            elif issue.code == "HOST_SCRIPT":
                skipped.append(f"{where} — omitted trailing host script statement.")
        return tuple(skipped)


def _system(parser, params, beta, start, instruments):
    # Form the nonlinear first-order conditions *before* differentiating.
    # In particular, nonzero steady multipliers weight the curvature of
    # private constraints even under a first-order policy approximation.
    variables = parser.variables
    n = len(variables)
    m = len(parser.equations)
    foc, _, multiplier_names = derive_ramsey_focs(parser.planner_objective, parser.equations, variables,
                                  multiplier_prefix="MULT_", beta=beta)
    # derive_ramsey_focs numbers internal symbols from zero. The public
    # output below numbers multipliers from one, in equation order.
    names = [*variables, *multiplier_names]
    rows = [*parser.equations, *foc]
    shock_names = parser.shocks
    derivatives = []
    for i, row in enumerate(rows):
        for name, date in sorted(row.variables()):
            if abs(date) > 1 or name in shock_names and date:
                raise ValueError("Ramsey conditions require longer dates or shifted innovations")
            index = (shock_names if name in shock_names else names).index(name)
            block = 3 if name in shock_names else date+1
            derivatives.append((block, i, index, row.diff(name, date)))

    def scope(x):
        return {**dict.fromkeys(shock_names, 0.), **dict(zip(names, map(float, x)))}

    def jacobians(x):
        levels = scope(x)
        blocks = [np.zeros((n+m, n+m)) for _ in range(3)] + [np.zeros((n+m, len(shock_names)))]
        for block, i, j, node in derivatives:
            blocks[block][i, j] = node.eval(levels, params)
        if not all(np.isfinite(a).all() for a in blocks):
            raise ValueError("Nonfinite Ramsey derivatives")
        return blocks

    def residual(x):
        levels = scope(x)
        return np.array([node.eval(levels, params) for node in rows], dtype=float)

    def static(x):
        lag, current, lead, _ = jacobians(x)
        return lag + current + lead

    x0 = np.r_[start, np.zeros(m)]
    # Multipliers are affine conditional on private levels. This starting
    # projection is followed by a joint solve including the instruments.
    x0[n:] = np.linalg.lstsq(static(x0)[m:, n:], -residual(x0)[m:], rcond=None)[0]
    solved = least_squares(residual, x0, jac=static, x_scale="jac", max_nfev=500,
                           ftol=1.e-13, xtol=1.e-13, gtol=1.e-13)
    error = float(np.max(np.abs(solved.fun)))
    if not solved.success or not np.isfinite(error) or error > 1.e-9:
        raise ValueError(f"Ramsey steady state failed with maximum residual {error:g}")
    free = [i for i, name in enumerate(variables) if name not in instruments]
    if np.linalg.matrix_rank(solved.jac[:m, free]) < m:
        raise ValueError("Private steady equations are singular conditional on these instruments")
    if np.linalg.matrix_rank(solved.jac) != n+m:
        raise ValueError("Ramsey steady state is locally unidentified")
    return solved.x, jacobians(solved.x), error


def _responses(names, outputs, shocks, states, policy, impact, factor, horizon):
    indices = [names.index(name) for name in outputs]
    if horizon == 0:
        return {}
    values = np.empty((horizon, len(outputs), len(shocks)))
    response = impact @ factor
    for step in range(horizon):
        values[step] = response[indices]
        response = policy @ response[states]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite Ramsey impulse responses")
    irfs = {f"{name}_{shock}": values[:, i, j].copy() for i, name in enumerate(outputs)
            for j, shock in enumerate(shocks)}
    if len(irfs) != len(outputs)*len(shocks):
        raise ValueError("Ambiguous variable_shock response identifiers")
    return irfs


def read_commitment(
    path: str | Path, *, params: Mapping[str, float] | None = None,
    defines: Mapping[str, int | float | bool] | None = None,
) -> CommitmentSolution:
    """Solve the theoretical first-order Ramsey problem in a Dynare source.

    Instruments complete the private equations. Any conditional steady-state
    formulas supply the starting levels for the joint nonlinear solve. A
    positive periods request is recorded and never generates observations.
    Welfare values are first-order discounted values, with the steady and
    zero initial lagged multipliers respectively.
    """
    report = inspect_source(path, defines)
    if any(issue.code != "COMMITMENT_SAMPLE" for issue in report.issues):
        raise ModCompatibilityError(report)
    return _solve(report, params)


def _solve(report, params):
    parser, values, beta, start, factor, instruments, outputs, opts, hashes = read_inputs(report, params)
    levels, blocks, error = _system(parser, values, beta, start, instruments)
    lag, current, lead, shock = blocks
    states = np.flatnonzero(np.any(lag != 0., axis=0))
    _, _, _, _, policy, impact = _solve_lead_lag_system(
        lead, current, lag, shock, states.tolist(), strict=True)
    transition = policy[states]
    check = _check_lead_lag_residual(lead, current, lag[:, states], shock, policy, impact,
                                     transition, impact[states])
    if not np.isfinite(check) or check > 1.e-8:
        raise ValueError(f"Ramsey policy residual too large ({check:g})")
    if len(states) and np.max(np.abs(np.linalg.eigvals(transition))) >= 1:
        raise ValueError("Ramsey welfare requires a stationary state transition")
    n = len(parser.variables)
    names = [*parser.variables, *(f"MULT_{i+1}" for i in range(len(parser.equations)))]
    steady = pd.Series(levels[:n], index=parser.variables, name="steady")
    multipliers = pd.Series(levels[n:], index=names[n:], name="multiplier")
    all_irfs = _responses(names, parser.variables, parser.shocks, states, policy, impact, factor,
                          opts.get("irf", 40))
    irfs = {key: all_irfs[key] for name in outputs for shock_name in parser.shocks
            if (key := f"{name}_{shock_name}") in all_irfs}
    objective = parser.planner_objective
    flow = float(objective.eval(steady.to_dict(), values))
    welfare = flow / (1.-beta)
    marginal = np.array([objective.diff(v, 0).eval(steady.to_dict(), values) for v in parser.variables])
    # At the steady private state, resetting inherited promises changes
    # only lagged multiplier coordinates. Discount the resulting linear path.
    change = np.where(states >= n, -levels[states], 0.)
    present = np.linalg.solve(np.eye(len(states))-beta*transition, change)
    zero_value = welfare + float(marginal @ policy[:n] @ present)
    if not np.isfinite([flow, welfare, zero_value]).all():
        raise ValueError("Nonfinite Ramsey objective")
    return CommitmentSolution(
        steady=steady, multipliers=multipliers,
        policy=pd.DataFrame(policy, index=names, columns=[names[i] for i in states]),
        impact=pd.DataFrame(impact, index=names, columns=parser.shocks),
        irfs=irfs, discount=beta, planner_objective=flow, steady_value=welfare,
        zero_multiplier_value=zero_value, max_steady_residual=error, max_policy_residual=check,
        instruments=instruments, requested_periods=opts.get("periods", 0),
        source_hashes=hashes, parameters=values, inspection=report, _factor=factor, _all_irfs=all_irfs)


def _stoch_simul(plan, horizon):
    """Moments of the private variables with lagged promises in the state."""
    names = tuple(plan.steady.index)
    shocks = tuple(plan.impact.columns)
    states = tuple(plan.policy.columns)
    augmented = tuple(plan.policy.index)
    indices = [augmented.index(x) for x in states]
    n = len(names)
    ghx, ghu = plan.policy.to_numpy(), plan.impact.to_numpy()
    # Before innovations at t the relevant state is s(t-1). The rows
    # for multipliers transmit promises to future private allocations.
    G, N = ghx[indices], ghu[indices]
    C, D = ghx[:n], ghu[:n]
    factor = plan._factor
    _, cov, gammas = first_order_moments(G, N, C, D, factor @ factor.T, 5)
    if not np.isfinite(cov).all() or any(not np.isfinite(g).all() for g in gammas):
        raise ValueError("Nonfinite first-order Ramsey moments")
    corr, autocorr = compute_autocorr_matrices(cov, gammas, names)
    variance = np.diag(cov)
    # Fully stabilized variables can carry roundoff-sized responses.
    # Apply Dynare 7.2's printed correlation cutoff (disp_th_moments)
    # to the normalized statistics, never the raw moments or IRFs.
    small = np.abs(variance) <= 1.e-12
    if small.any():
        for matrix in [corr, *autocorr]:
            matrix.iloc[small, :] = np.nan
            matrix.iloc[:, small] = np.nan
    table = pd.DataFrame({"Mean": plan.steady, "Std.Dev.": np.sqrt(np.maximum(variance, 0.)),
                          "Variance": variance}, index=names)
    lags = pd.DataFrame({f"Lag {i}": np.diag(frame.to_numpy())
                         for i, frame in enumerate(autocorr, 1)}, index=names)
    fevd = conditional_fevd(G, N @ factor, C, D @ factor, np.ones(len(shocks)),
                            (1, 4, 8, 16, 32, None), names, shocks, warn=False)
    if small.any():
        fevd.loc[fevd.index.get_level_values("Variable").isin(plan.steady.index[small]), :] = np.nan
    moments = TheoreticalMomentsResult(table, pd.DataFrame(cov, index=names, columns=names),
                                       corr, lags, 100.*fevd, autocorr)
    rule = DynareDR(plan.policy.copy(), plan.impact.copy(), pd.concat([plan.steady, plan.multipliers]),
                    states, augmented, shocks)
    irfs = {key: pd.Series(values.copy(), index=pd.RangeIndex(horizon, name="h"), name=key)
            for key, values in plan._all_irfs.items()}
    return StochSimulResult(rule, moments, None, irfs, 1, names, shocks)


def run_commitment(report, *, data=None, params=None, sigma=None, theoretical_only=False):
    """Replay the validated policy commands with source-mapped snapshots."""
    allowed = {"COMMITMENT_SAMPLE", "COMMITMENT_TAIL", "HOST_SCRIPT"} if theoretical_only else set()
    if (report.entry_point != "commitment" or not hasattr(report, "_commitment_inputs")
            or any(issue.code not in allowed for issue in report.issues)):
        raise ModCompatibilityError(report)
    if data is not None:
        raise ValueError("The Ramsey commitment commands do not estimate from observations")
    if sigma is not None:
        raise ValueError("Specify the Ramsey innovation covariance in the shocks block")
    invocations = []
    plan = simulation = None
    active_overrides = {k: float(v) for k, v in (params or {}).items()}
    needs_resolve = False

    def make_fingerprint():
        return hashlib.sha256(json.dumps(
            [report.source_hashes, report.defines, active_overrides, theoretical_only],
            sort_keys=True,
        ).encode()).hexdigest()

    def snapshots():
        return DynareCommandResults(ramsey=plan, stoch_simul=simulation,
            commands_executed=tuple(i.command for i in invocations if i.status == "success"),
            invocations=tuple(invocations))

    for row in report.statements:
        if row.category != "command":
            continue
        effective = dict(row.effective_options)
        fingerprint = make_fingerprint()
        meta = dict(index=len(invocations), command=row.name, source=row.location,
                    requested_variables=row.variables, explicit_options=dict(row.options),
                    effective_options=effective, input_fingerprint=fingerprint)
        try:
            if row.name == "set_param_value":
                pname = str(row.options["parameter"])
                ast_expr = getattr(row, "_ast_expr", None)
                current_params = dict(plan.parameters) if plan is not None else dict(read_inputs(report, active_overrides)[1])
                new_val = float(ast_expr.eval({}, current_params)) if ast_expr is not None else float(current_params[pname])
                if not math.isfinite(new_val):
                    raise ValueError(f"Nonfinite set_param_value for {pname!r}")
                active_overrides[pname] = new_val
                needs_resolve = True
                effective["value"] = new_val
                result = selected = {pname: new_val}
            elif row.name == "ramsey_model":
                result = selected = plan = _solve(report, active_overrides)
                needs_resolve = False
                effective["planner_discount"] = plan.discount
            elif row.name == "stoch_simul":
                if plan is None or needs_resolve:
                    plan = _solve(report, active_overrides)
                    needs_resolve = False
                if theoretical_only:
                    effective["periods"] = 0
                effective.update(noprint=True, nograph=True)
                result = simulation = _stoch_simul(plan, effective["irf"])
                selected = _selected_result(result, row.variables, "stoch_simul")
            elif row.name == "evaluate_planner_objective":
                if plan is None or needs_resolve:
                    plan = _solve(report, active_overrides)
                    needs_resolve = False
                result = selected = plan.planner_objective_value
                effective["order"] = 1
            else:
                raise ValueError(f"Unsupported Ramsey command {row.name!r}")
            invocations.append(DynareCommandInvocation(**meta, status="success", result=result,
                                                       selected_result=selected))
        except Exception as exc:
            invocations.append(DynareCommandInvocation(**meta, status="failed", error=str(exc)))
            where = f"{row.location.source}:{row.location.line}"
            raise ModExecutionError(f"{where}: {row.name} failed: {exc}", snapshots(), report) from exc
    return snapshots()


def commitment_study(report, params=None, sigma=None):
    """Extract theoretical commands. Account for every skipped sample or export."""
    from ._theoretical import TheoreticalStudy

    run = run_commitment(report, params=params, sigma=sigma, theoretical_only=True)
    plan = run.ramsey
    stoch_inv = next(i for i in run.invocations if i.command == "stoch_simul")
    return TheoreticalStudy("ramsey", plan, plan.irfs, plan.source_hashes, plan.omissions,
                            plan.requested_periods, run, requested_order=1, order=1,
                            moments=stoch_inv.selected_result.theoretical_moments)

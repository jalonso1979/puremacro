"""Cross-method audits at one calibration. No command replay or generated data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np
import pandas as pd

from ._quality import _inputs, _plain


@dataclass(frozen=True)
class MethodComparison:
    """Native solves, common coordinates and diagnostics from one experiment.

    Point numbers in policies, residuals and pairwise differences index `points`.
    A solved method may fail the independent accuracy test. Gaps compare levels,
    including such approximations, but exclude failed or unfinished solves.
    """

    metadata: dict[str, Any]
    points: pd.DataFrame
    solutions: dict[str, Any]
    policies: dict[str, pd.DataFrame]
    residuals: dict[str, pd.DataFrame]
    differences: pd.DataFrame
    _summary: pd.DataFrame

    def to_frame(self) -> pd.DataFrame:
        """One row per requested method, in request order, including failures."""
        return self._summary.copy()

    @property
    def passed(self) -> bool:
        """True when every method completed, converged and passed its audit."""
        return bool(self._summary.passed.all())

    def require(self) -> MethodComparison:
        if not self.passed:
            raise MethodComparisonError(self)
        return self

    def export(self, path: str | Path) -> Path:
        """Create a JSON record of inputs and measurements, excluding solver objects."""
        evidence = dict(
            schema_version=1, passed=self.passed, metadata=self.metadata,
            summary=self._summary.reset_index().to_dict("records"),
            points=self.points.to_dict("split"), differences=self.differences.to_dict("records"),
            policies={m: p.to_dict("split") for m, p in self.policies.items()},
            residuals={m: r.to_dict("split") for m, r in self.residuals.items()},
        )
        text = json.dumps(_plain(evidence), indent=2, allow_nan=False)
        target = Path(path)
        with target.open("x", encoding="utf8") as out:
            out.write(text + "\n")
        return target


class MethodComparisonError(RuntimeError):
    """A strict comparison failed. `report` still contains the complete evidence."""

    def __init__(self, report: MethodComparison):
        self.report = report
        super().__init__("Method comparison failed\n" + report.to_frame().to_string())


@dataclass
class _Plan:
    points: pd.DataFrame
    metric: str
    settings: dict[str, Any]
    solve: Callable
    audit: Callable


def _samples(points, columns):
    if isinstance(points, pd.DataFrame) and tuple(points.columns) != tuple(columns):
        raise ValueError(f"points columns must follow {tuple(columns)}")
    values = np.asarray(points)
    if (values.ndim != 2 or not len(values) or values.shape[1] != len(columns)
            or values.dtype.kind not in "iuf" or not np.isfinite(values).all()):
        raise ValueError(f"provide finite numeric points with columns {tuple(columns)}")
    return pd.DataFrame(values, columns=columns, dtype=float, copy=True)


def _dp(model, methods, settings):
    """Use the same compiled-state convention as DPSolution.policy (C order)."""
    source = model.spec
    if (source._horizon is not None or source._agg_state or source._prices or source._drift
            or source._bernoulli or source._categorical or source._continuous or source._taste is not None):
        raise ValueError("comparison needs a stationary fixed-price grid DP without "
                         "aggregate risk, conditional draws, continuous effort or taste shocks")
    c = source.check()
    euler = "egm" in methods
    if euler and (len(c.state_names) != 1 or source._discrete or source._transitions):
        raise ValueError("EGM comparisons require a one-asset savings model")
    names = c.state_names + c.shock_names
    axes = c.state_grids + c.z_grids
    points = pd.DataFrame({k: v.ravel() for k, v in
                           zip(names, np.meshgrid(*axes, indexing="ij"))})
    outputs = [f"{s}(+1)" for s in c.state_names]
    outputs.extend(source._mod_controls.values())
    if source._discrete:
        outputs.append(source._discrete[0])
    declared = source._mod_options
    for method in methods:
        # The comparison controls the backend and excludes distribution work.
        settings[method].setdefault("tol", declared.get("tol", 1e-8))
        settings[method].setdefault("max_iter", declared.get("max_iter", 10000))
        if method == "vfi":
            settings[method].setdefault("howard", declared.get("howard", 20))
        settings[method]["distribution"] = False

    def solve(method):
        from .dp.modfile import _validate_options

        result = source.solve(method=method, **_validate_options(settings[method]))
        return result, getattr(result.raw, "converged", True), result.raw.n_iter

    def audit(method, result, tol):
        if result.method != method or list(result.grids) != names or not np.array_equal(result.P, c.P) or any(
                not np.array_equal(result.grids[k], x) for k, x in zip(names, axes)):
            raise ValueError("solver changed the method, state grids or transition matrix")
        if not np.isfinite(result.V).all():
            raise ValueError("nonfinite value function")
        levels = {s: result.policy(s).ravel() for s in outputs}
        if euler:
            from .dp._egm import EGMPlan

            if not source._mod_controls:
                consumption = EGMPlan(c).cname
                levels[consumption] = result.policy(consumption).ravel()
            errors = pd.DataFrame({"euler_kkt": result.euler_residuals().ravel()})
        else:
            errors = _bellman(result)
        return pd.DataFrame(levels), errors, ""

    metric = "normalized Euler KKT" if euler else "Bellman and policy gaps (value units)"
    return _Plan(points, metric, dict(scope="stationary DP grid", backend="numpy",
                                      transition=c.P), solve, audit)


def _bellman(result):
    """Recompute the value and selected-action errors on the entire finite grid."""
    from .vfi.returnfn import build_return_tensor

    c, raw = result._c, result.raw
    reward = build_return_tensor(c.household, c.a_arg, c.z_arg, result.params, c.d_grid)
    objective = reward + c.beta * (result.V @ c.P.T)[None, :, None, :]
    i, j = np.indices(result.V.shape)
    action = 0 if raw.policy_d is None else raw.policy_d
    chosen = objective[action, raw.policy_aprime, i, j]
    optimum = objective.max(axis=(0, 1))
    return pd.DataFrame(dict(bellman=(optimum - result.V).ravel(),
                             improvement=(optimum - chosen).ravel()))


def _dynare(model, methods, settings, points, quadrature_order):
    from .dsge.global_solution import gaussian_quadrature
    from .dsge.local_accuracy import evaluate_perturbation

    spec = model.spec
    lagged = [v for v in spec.variables if -1 in spec.timing[v]]
    if any(m in _GLOBAL for m in methods):
        return _recursive(model, methods, settings, points, quadrature_order, lagged)
    columns = [f"{v}(-1)" for v in lagged] + list(spec.shocks)
    samples = _samples(points, columns)
    x = samples.to_numpy()[:, :len(lagged)]
    u = samples.to_numpy()[:, len(lagged):]
    indices = [spec.variables.index(v) for v in lagged]
    cov = spec.shock_cov if spec.shock_cov is not None else np.eye(len(spec.shocks))
    nodes, weights = gaussian_quadrature(cov, order=quadrature_order)

    def solve(method):
        result = spec.solve(order=int(method[-1]), states=lagged, strict=True)
        return result, True, None

    def audit(method, result, tol):
        rules = result.decision_rules()
        if (tuple(rules.state_variables) != tuple(lagged)
                or tuple(rules.shock_names) != tuple(spec.shocks)
                or tuple(rules.variable_names) != tuple(spec.variables)):
            raise ValueError("unexpected decision-rule timing or ordering")
        steady = rules.ys.loc[list(spec.variables)].to_numpy()
        levels = evaluate_perturbation(result, x, u)
        errors = []
        for i, current in enumerate(levels):
            lag = steady.copy()
            lag[indices] = x[i]
            next_states = np.broadcast_to(current[indices], (len(nodes), len(indices)))
            leads = evaluate_perturbation(result, next_states, nodes)
            # Nonlinear residuals must be evaluated before integrating.
            # Today's innovations are fixed throughout the expectation.
            errors.append(weights @ np.stack([
                spec.residuals(lead, current, lag, u[i], steady) for lead in leads
            ]))
        return (pd.DataFrame(levels, columns=spec.variables),
                pd.DataFrame(errors, columns=spec.equation_names), "")

    config = dict(scope="lagged states and current innovations", quadrature_order=quadrature_order,
                  covariance=cov, quadrature_nodes=len(nodes))
    return _Plan(samples, "expected residual (source equation units)", config, solve, audit)


def _recursive(model, methods, settings, points, quadrature_order, lagged):
    from .dsge.global_solution import audit_policy, solve_time_iteration
    from .dsge.local_global import _local_rule
    from .dsge.recursive_mod import _compile
    from .dynamic import _audit_grid

    if model.companion is None:
        raise ValueError("time_iteration and projection require a .pm companion")
    if "perturbation3" in methods:
        raise ValueError("recursive comparisons support perturbation1 and perturbation2 only")
    problem = _compile(model._recursive, model.spec, quadrature_order,
                       model._sources[model.companion])
    samples = _samples(_audit_grid(problem) if points is None else points, problem.state_names)
    if not problem.contains(samples.to_numpy()).all():
        raise ValueError("all comparison points must lie inside the declared domain")
    initial = problem.metadata["initial_policy"]
    declared = model._recursive.options
    seed_name = declared.get("seed", "perturbation1" if initial is None else None)
    for method in methods:
        if method in _GLOBAL:
            opts = settings[method]
            for key in ("orders", "basis", "tol", "max_iter"):
                if key in declared:
                    opts.setdefault(key, declared[key])
            opts.setdefault("orders", 5)
            opts.setdefault("basis", "linear" if problem.complementarity else "chebyshev")
            opts.setdefault("tol", 1e-7)
            opts.setdefault("max_iter", 30 if method == "projection" else 200)
            opts.setdefault("max_nodes", 512 if method == "projection" else 10000)
            if method == "time_iteration":
                opts.setdefault("inner_max_iter", 100)
                opts.setdefault("damping", 1.)

    def local(order):
        solution = model.spec.solve(order=order, states=lagged, strict=True)
        return _local_rule(problem, solution, order)

    def solve(method):
        if method not in _GLOBAL:
            return local(int(method[-1])), True, None
        if seed_name is not None:
            rule = local(int(seed_name[-1]))

            def seed(state):
                return np.clip(rule(state), *problem.bounds(state))
        else:
            seed = initial
        if method == "projection":
            from .dsge.projection import solve_projection

            result = solve_projection(problem, seed, **settings[method])
        else:
            result = solve_time_iteration(problem, seed, **settings[method])
        return result, result.converged, result.iterations

    def audit(method, result, tol):
        # Extrapolate only to diagnose exits. Exits always fail the audit.
        rule = replace(result.policy, extrapolation="allow") if method in _GLOBAL else result
        evidence = audit_policy(problem, rule, samples, tol=tol, require_domain=True)
        policies = pd.DataFrame(rule(samples.to_numpy()), columns=problem.control_names)
        d = evidence.diagnostics
        issues = []
        if not d.feasible.all() or not d.future_feasible.all():
            issues.append("infeasible current or future controls")
        if (d.next_state_outside_mass > 0).any():
            issues.append("future states leave the domain")
        if (d.failure != "").any():
            issues.append(d.failure[d.failure != ""].iloc[0])
        return policies, evidence.kkt_residuals, ", ".join(issues)

    config = dict(scope="recursive observations", quadrature_order=quadrature_order,
                  domain=problem.domain, quadrature_nodes=len(problem.shock_weights),
                  covariance=model.spec.shock_cov, complementarity=problem.complementarity,
                  initial_policy=f"clipped {seed_name}" if seed_name is not None else initial)
    return _Plan(samples, "scaled KKT", config, solve, audit)


_GLOBAL = {"time_iteration", "projection"}
_OPTIONS = {
    "vfi": {"tol", "max_iter", "howard"},
    "policy_iteration": {"tol", "max_iter"},
    "egm": {"tol", "max_iter"},
    "perturbation1": set(),
    "perturbation2": set(),
    "perturbation3": set(),
    "projection": {"orders", "basis", "tol", "max_iter", "max_nodes"},
    "time_iteration": {"orders", "basis", "tol", "max_iter", "max_nodes", "inner_max_iter", "damping"},
}


def _settings(family, methods, options):
    from .dsge.global_solution import _integer, _positive

    if family not in {"dynare", "dp"}:
        raise ValueError("compare_methods supports Dynare and stationary DP models")
    if (not isinstance(methods, Sequence) or isinstance(methods, str) or len(methods) < 2
            or not all(isinstance(m, str) for m in methods) or len(set(methods)) != len(methods)):
        raise ValueError("provide at least two distinct method names in order")
    dp = {"vfi", "policy_iteration", "egm"}
    allowed = dp if family == "dp" else _OPTIONS.keys() - dp
    if set(methods) - allowed:
        raise ValueError(f"methods for {family} must come from {sorted(allowed)}")
    if options is None:
        options = {}
    if not isinstance(options, Mapping) or set(options) - set(methods):
        raise ValueError("options must be keyed by requested method")
    settings = {}
    for name in methods:
        opts = options.get(name, {})
        if not isinstance(opts, Mapping) or set(opts) - _OPTIONS[name]:
            raise ValueError(f"allowed options for {name} are {sorted(_OPTIONS[name])}")
        for key, value in opts.items():
            if key in ("tol", "damping"):
                if not isinstance(value, (int, float, np.integer, np.floating)):
                    raise ValueError(f"{key} must be numeric")
                _positive(value, key)
            elif key == "basis":
                if not isinstance(value, str) or value not in ("chebyshev", "linear", "smolyak"):
                    raise ValueError("basis must be chebyshev, linear or smolyak")
            elif key == "orders" and isinstance(value, (list, tuple)):
                for order in value:
                    _integer(order, key)
            elif key == "howard" and type(value) is int and value == 0:
                continue
            else:
                _integer(value, key)
        settings[name] = deepcopy(dict(opts))
    return settings


def _differences(policies):
    rows = []
    for left, right in combinations(policies, 2):
        a, b = policies[left], policies[right]
        if not a.columns.equals(b.columns) or not a.index.equals(b.index):
            raise ValueError("cannot compare different policy grids or variables")
        for name in a:
            gap = np.abs((a[name] - b[name]).to_numpy())
            rows.append((left, right, name, float(gap.max()), int(gap.argmax())))
    return pd.DataFrame(rows, columns=["left", "right", "variable", "max_abs", "point"])


def compare_methods(model, *, methods: Sequence[str], points: Any = None,
                    options: Mapping[str, Mapping[str, Any]] | None = None,
                    audit_tol: float = 1e-4, quadrature_order: int | None = None,
                    strict: bool = False) -> MethodComparison:
    """Compare solutions at identical coordinates with one independent accuracy threshold.

    For perturbation1, perturbation2 or perturbation3 supply lagged levels
    followed by realized innovations, in declaration order. Adding projection
    or time_iteration switches all methods to .pm observation coordinates and
    limits perturbation to orders one and two. A DP uses its full state grid.
    Adding egm to vfi or policy_iteration switches the common audit from
    discrete Bellman gaps to normalized Euler inequalities.
    """
    from . import __version__
    from .dsge.global_solution import _integer, _positive

    model._unchanged()
    settings = _settings(model.kind, methods, options)
    if not isinstance(strict, bool):
        raise ValueError("strict must be boolean")
    tol = _positive(audit_tol, "audit_tol")
    if model.kind == "dp":
        if points is not None or quadrature_order is not None:
            raise ValueError("DP comparisons use the full declared grid and transition matrix")
        plan = _dp(model, methods, settings)
    else:
        if quadrature_order is None:
            declared = model._recursive.options if model.companion and _GLOBAL.intersection(methods) else {}
            quadrature_order = declared.get("quadrature_order", 3)
        order = _integer(quadrature_order, "quadrature_order")
        if not 2 <= order <= 100:
            raise ValueError("quadrature_order must be between 2 and 100 to integrate variance")
        plan = _dynare(model, methods, settings, points, order)
    metadata = _plain(dict(**_inputs(model), puremacro=__version__, methods=methods, options=settings,
                           audit_tol=tol, metric=plan.metric, **plan.settings))
    solutions: dict[str, Any] = {}
    policies: dict[str, pd.DataFrame] = {}
    residuals: dict[str, pd.DataFrame] = {}
    rows = []
    for method in methods:
        model._unchanged()
        start = perf_counter()
        row = dict(method=method, converged=False, passed=False, iterations=None,
                   max_residual=None, worst_point=None, worst_equation=None,
                   metric=plan.metric, detail="")
        phase = "solve"
        try:
            result, converged, iterations = plan.solve(method)
            row.update(converged=bool(converged), iterations=iterations)
            solutions[method] = result
            if not converged:
                row["detail"] = getattr(result, "message", "solver did not converge")
            else:
                row["solve_seconds"] = perf_counter() - start
                phase = "audit"
                policy, errors, detail = plan.audit(method, result, tol)
                for frame in (policy, errors):
                    if (len(frame) != len(plan.points) or not frame.shape[1]
                            or not np.isrealobj(frame.to_numpy())
                            or not np.isfinite(frame.to_numpy()).all()):
                        raise ValueError("incomplete, non-real or nonfinite audit measurements. " + detail)
                policies[method] = policy
                residuals[method] = errors
                magnitude = np.abs(errors.to_numpy())
                i, j = np.unravel_index(magnitude.argmax(), magnitude.shape)
                maximum = float(magnitude[i, j])
                if maximum > tol:
                    detail = (detail + ", " if detail else "") + "residual exceeds audit_tol"
                row.update(max_residual=maximum, worst_point=int(i),
                           worst_equation=errors.columns[j], passed=not detail, detail=detail)
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            row["detail"] = f"{phase} failed: {type(exc).__name__}: {exc}"
        row.setdefault("solve_seconds", perf_counter() - start)
        rows.append(row)
        model._unchanged()
    summary = pd.DataFrame(rows).set_index("method")
    report = MethodComparison(metadata, plan.points, solutions, policies, residuals,
                              _differences(policies), summary)
    return report.require() if strict else report

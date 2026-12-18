"""Map perturbation rules into observed states and audit a global refinement.

Dynare rules condition on lagged states and current innovations. A recursive
companion may condition on current observations instead. Re-express both the
slopes and curvature through that information map before evaluating policies.
"""
from __future__ import annotations

from puremacro._quality import SolutionQuality

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ._policy_reporting import _PolicyReport
from .adaptive import AdaptiveGridResult, solve_adaptive_grid
from ._results import Dynare2ndDR
from .build import LinearModel, ModelError
from .global_solution import (
    EquilibriumProblem, PolicyAudit, TimeIterationResult, _integer, _points, _positive,
    audit_policy, solve_time_iteration,
)
from .pruning import PrunedDSGESolution
from .model import NonlinearModel
from .recursive_mod import _Spec, _compile, _read_recursive_inputs


@dataclass(frozen=True)
class LocalDecisionRule(_PolicyReport):
    """Taylor approximation in the companion's state and control levels.

    The additive risk adjustment already includes the one-half factor.
    At order one it is zero and the Hessian is absent. The callable accepts
    a single state or a matrix with states in rows. No bounds are enforced.
    """

    order: int
    state_names: tuple[str, ...]
    control_names: tuple[str, ...]
    steady_states: np.ndarray
    steady_controls: np.ndarray
    slope: np.ndarray
    hessian: np.ndarray | None
    risk_adjustment: np.ndarray
    observation_condition: float

    def __call__(self, states: Any) -> np.ndarray:
        points, single = _points(states, len(self.state_names))
        delta = points - self.steady_states
        result = self.steady_controls + self.risk_adjustment + delta @ self.slope.T
        if self.hessian is not None:
            result += .5 * np.einsum("mi,cij,mj->mc", delta, self.hessian, delta)
        return result[0] if single else result

    def jacobian(self, states: Any) -> np.ndarray:
        """Return d(control level)/d(observed level), ordered as in the companion."""
        points, single = _points(states, len(self.state_names))
        jac = np.broadcast_to(self.slope, (len(points), *self.slope.shape)).copy()
        if self.hessian is not None:
            jac += np.einsum("cij,mj->mci", self.hessian, points - self.steady_states)
        return jac[0] if single else jac

    def to_frame(self) -> pd.DataFrame:
        """Control slopes with respect to observed levels at the deterministic steady state."""
        return pd.DataFrame(self.slope.copy(), index=self.control_names, columns=self.state_names)


def _factor_check(expected: np.ndarray, reconstructed: np.ndarray, label: str) -> None:
    if (not np.isfinite(expected).all() or not np.isfinite(reconstructed).all()
            or not np.allclose(expected, reconstructed, atol=1e-9, rtol=1e-7)):
        raise ModelError(f"The local {label} cannot be expressed using the declared observations")


def _local_rule(problem: EquilibriumProblem, solution: LinearModel | PrunedDSGESolution,
                order: int) -> LocalDecisionRule:
    """Factor the control rule through the observed variables to the requested order."""
    dr = solution.decision_rules()
    x, u = tuple(dr.state_variables), tuple(dr.shock_names)
    m, n, q = len(x), len(u), problem.n_states
    names, controls = tuple(problem.state_names), tuple(problem.control_names)
    levels = [name[:-4] if name.endswith("(-1)") else name for name in names]
    current = [i for i, name in enumerate(names) if not name.endswith("(-1)")]
    selected = [levels[i] for i in current] + list(controls)
    linear = np.hstack([dr.ghx.loc[selected].to_numpy(), dr.ghu.loc[selected].to_numpy()])
    # A lag in 'observe' is an input. A current value in 'observe' is an
    # output of the solved system, possibly driven by several innovations.
    obs = np.zeros((q, m+n))
    for i, name in enumerate(names):
        if name.endswith("(-1)"):
            if levels[i] not in x:
                raise ModelError(f"Observed lag {name} is absent from the local state vector")
            obs[i, x.index(levels[i])] = 1.
    obs[current] = linear[:len(current)]
    singular = np.linalg.svd(obs, compute_uv=False)
    if len(singular) < q or singular[-1] <= 1.e-10 * max(1., singular[0]):
        raise ModelError("The local observation map is rank deficient or ill-conditioned. "
                         "Check innovation loadings and the declared state coordinates.")
    inverse = np.linalg.pinv(obs)
    response = linear[len(current):]
    slope = response @ inverse
    _factor_check(response, slope @ obs, "slope")
    hessian = None
    risk = np.zeros(len(controls))
    if order == 2:
        if not isinstance(dr, Dynare2ndDR):
            raise ModelError("Expected second-order Dynare decision rules")
        full = np.empty((len(selected), m+n, m+n))
        full[:, :m, :m] = dr.ghxx.loc[selected].to_numpy().reshape(len(selected), m, m)
        full[:, :m, m:] = dr.ghxu.loc[selected].to_numpy().reshape(len(selected), m, n)
        full[:, m:, :m] = full[:, :m, m:].transpose(0, 2, 1)
        full[:, m:, m:] = dr.ghuu.loc[selected].to_numpy().reshape(len(selected), n, n)
        full = .5 * (full + full.transpose(0, 2, 1))
        # Chain rule for c(v) = policy(s(v)). Remove curvature and risk
        # already embedded in the observation s before changing coordinates.
        reduced = full[len(current):].copy()
        ss = dr.ghs2.loc[selected].to_numpy()
        risk = ss[len(current):].copy()
        if current:
            reduced -= np.einsum("ca,aij->cij", slope[:, current], full[:len(current)])
            risk -= slope[:, current] @ ss[:len(current)]
        hessian = inverse.T @ reduced @ inverse
        _factor_check(reduced, obs.T @ hessian @ obs, "curvature")
        risk *= .5
    levels_ss = dr.ys.loc[levels].to_numpy()
    control_ss = dr.ys.loc[list(controls)].to_numpy()
    for values in (levels_ss, control_ss, slope, hessian, risk):
        if values is not None:
            if not np.isfinite(values).all():
                raise ModelError("The local Taylor rule contains nonfinite coefficients")
            values.setflags(write=False)
    return LocalDecisionRule(order, names, controls, levels_ss, control_ss, slope, hessian,
                             risk, float(singular[0]/singular[-1]))


@dataclass(frozen=True)
class LocalGlobalResult(_PolicyReport, SolutionQuality):
    """Local perturbation, global refinement, and independent pointwise audits.

    'passed' requires convergence and audited global accuracy, including
    domain closure at nodes and evaluation points. The original local rule
    is always audited without projection, even when the seed was projected.
    """

    problem: EquilibriumProblem
    audit_problem: EquilibriumProblem
    local_solution: LinearModel | PrunedDSGESolution
    local_policy: LocalDecisionRule
    global_solution: TimeIterationResult
    local_audit: PolicyAudit
    global_audit: PolicyAudit
    first_order_policy: LocalDecisionRule
    first_order_audit: PolicyAudit
    projected_nodes: int
    refinement: AdaptiveGridResult | None = None

    @property
    def passed(self) -> bool:
        g = self.global_solution
        return bool((self.refinement is None or self.refinement.accepted)
                    and g.converged and g.audit.passed
                    and (g.audit.diagnostics.next_state_outside_mass == 0).all()
                    and self.global_audit.passed)

    @property
    def comparison(self) -> pd.DataFrame:
        """Side-by-side accuracy on the same points. See 'passed' for overall acceptance."""
        audits = {"local_1": self.first_order_audit}
        if self.local_policy.order == 2:
            audits["local_2"] = self.local_audit
        audits["global"] = self.global_audit
        records = []
        for method, audit in audits.items():
            diagnostics = audit.diagnostics
            records.append(dict(
                method=method, passed=audit.passed,
                max_residual=audit.max_residual, max_kkt_residual=audit.max_kkt_residual,
                next_state_outside_mass=float(diagnostics.next_state_outside_mass.max()),
                infeasible_points=int((~diagnostics.feasible).sum()),
                future_infeasible_points=int((~diagnostics.future_feasible).sum()),
                outside_points=int((~diagnostics.state_inside).sum()),
                failed_points=int((~diagnostics.passed).sum()),
            ))
        return pd.DataFrame(records).set_index("method")

    def to_frame(self) -> pd.DataFrame:
        return self.comparison

    def summary(self) -> str:
        return (f"Local order {self.local_policy.order}, projected nodes {self.projected_nodes}, "
                f"global convergence {self.global_solution.converged}, "
                f"overall pass {self.passed}\n{self.comparison.to_string()}")


def solve_local_global(path_or_text: str | Path, *, points: Any,
                       params: Mapping[str, float] | None = None,
                       base_dir: str | Path | None = None,
                       local_order: int = 1, quadrature_order: int = 3,
                       audit_quadrature_order: int | None = None,
                       audit_tol: float = 1e-4, project_bounds: bool = False,
                       strict: bool = False, adaptive: bool = False, **options: Any) -> LocalGlobalResult:
    """Initialize time iteration from a perturbation and compare accuracy.

    The model and companion are read once. 'points' has one row per test
    point with columns in 'observe' order. Use independent points away from
    collocation nodes. A higher 'audit_quadrature_order' checks integration
    sensitivity. Audits use original equations, declared feasibility, bounds
    and complementarity. Any probability outside the domain fails that point.
    'local_order=2' also reports first-order accuracy. Second-order policies
    are Taylor polynomials in levels, evaluated directly at each state.

    The unconstrained local policy replaces the companion's initial values.
    With 'project_bounds=True' only the starting values for time iteration
    are projected onto the box bounds. Other feasibility conditions are still
    mandatory. Remaining options are forwarded to 'solve_time_iteration'
    or, with adaptive=True, 'solve_adaptive_grid'. In adaptive mode the
    independent points are used only after refinement, and the result's
    refinement field retains node counts and all probe failures.
    'strict=True' raises on global nonconvergence or failed global audit.
    """
    spec, model, digest = _read_recursive_inputs(path_or_text, params, base_dir)
    problem = _compile(spec, model, quadrature_order, digest)
    return _solve_loaded(spec, model, digest, problem, points=points,
                         local_order=local_order, audit_quadrature_order=audit_quadrature_order,
                         audit_tol=audit_tol, project_bounds=project_bounds,
                         strict=strict, adaptive=adaptive, **options)


def _solve_loaded(spec: _Spec, model: NonlinearModel, digest: str, problem: EquilibriumProblem, *,
                  points: Any, local_order: int, audit_quadrature_order: int | None = None,
                  audit_tol: float = 1e-4, project_bounds: bool = False,
                  strict: bool, adaptive: bool, **options: Any) -> LocalGlobalResult:
    """Use the same parsed equations and calibration for every rule and audit."""
    if _integer(local_order, "local_order") not in (1, 2):
        raise ValueError("local_order must be 1 or 2")
    if not all(isinstance(v, bool) for v in (project_bounds, strict, adaptive)):
        raise ValueError("project_bounds, strict and adaptive must be boolean")
    if "initial_policy" in options:
        raise ValueError("The perturbation supplies the initial policy. Use solve_recursive_mod "
                         "for another initial_policy.")
    audit_tol = _positive(audit_tol, "audit_tol")
    if isinstance(points, pd.DataFrame):
        if tuple(points.columns) != tuple(problem.state_names):
            raise ValueError(f"Audit columns must follow observe order {problem.state_names}")
    samples = _points(points, problem.n_states)[0].copy()
    if not len(samples):
        raise ValueError("audit points must be nonempty")
    audit_problem = problem if audit_quadrature_order is None else _compile(
        spec, model, audit_quadrature_order, digest)
    # Use the original lag structure, including a lag whose first derivative
    # vanishes at the steady state. This preserves quadratic state dependence.
    lagged = [v for v in model.variables if -1 in model.timing[v]]
    if not lagged:
        raise ModelError("The local solver requires a lagged source variable")
    local = model.solve(order=local_order, states=lagged, strict=True)
    policy = _local_rule(problem, local, local_order)
    first = policy if local_order == 1 else _local_rule(problem, local.first_order, 1)
    projected = 0

    def seed(state: np.ndarray) -> np.ndarray:
        nonlocal projected
        values = policy(state)
        lo, hi = problem.bounds(state)
        if np.any((values < lo) | (values > hi)):
            if not project_bounds:
                raise ModelError("The local policy violates control bounds at a node. "
                                 "Use project_bounds=True to project the starting policy.")
            projected += 1
            return np.clip(values, lo, hi)
        return values

    refinement = None
    if adaptive:
        refinement = solve_adaptive_grid(problem, seed, samples, audit_problem=audit_problem,
                                         audit_tol=audit_tol, strict=strict, **options)
        global_solution = refinement.result
    else:
        global_solution = solve_time_iteration(problem, seed, strict=strict, **options)

    def check(rule: Any) -> PolicyAudit:
        return audit_policy(audit_problem, rule, samples, tol=audit_tol, require_domain=True)

    local_audit = check(policy)
    first_audit = local_audit if local_order == 1 else check(first)
    # Evaluate continuations to measure exit mass even when the returned
    # policy forbids extrapolation. Such points can never pass the audit.
    evaluator = replace(global_solution.policy, extrapolation="allow")
    global_audit = refinement.audit if refinement is not None else check(evaluator)
    result = LocalGlobalResult(problem, audit_problem, local, policy, global_solution,
                               local_audit, global_audit, first, first_audit, projected, refinement)
    if strict and not result.passed:
        raise RuntimeError("Global solution failed the domain or independent accuracy check. "
                           + result.summary())
    return result

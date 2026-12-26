"""Joint collocation of recursive equilibrium conditions on a fixed grid."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from ._policy_reporting import _PolicyReport
from .global_solution import (
    EquilibriumPolicy, EquilibriumProblem, PolicyAudit, _Basis, _expected,
    _expected_details, _integer, _kkt, _positive, audit_policy,
)


@dataclass(frozen=True)
class ProjectionResult(_PolicyReport):
    """Policy and collocation diagnostics. The audit covers the fitted grid."""

    policy: EquilibriumPolicy
    converged: bool
    iterations: int
    history: pd.DataFrame
    audit: PolicyAudit
    state_names: tuple[str, ...]
    control_names: tuple[str, ...]
    message: str
    require_domain: bool
    callback_evaluations: Mapping[str, int]

    def __call__(self, states: Any) -> np.ndarray:
        return self.policy(states)

    def jacobian(self, states: Any) -> np.ndarray:
        """Derivative of the policy with respect to the state coordinates."""
        return self.policy.jacobian(states)

    def to_frame(self) -> pd.DataFrame:
        states = pd.DataFrame(self.policy._basis.nodes, columns=self.state_names)
        return pd.concat([states, pd.DataFrame(self.policy.values, columns=self.control_names)], axis=1)

    def summary(self) -> str:
        return (f"Joint projection: converged={self.converged}, iterations={self.iterations}, "
                f"{self.message}. {self.audit.summary()}")


def _derivative(function: Callable[[np.ndarray], np.ndarray], x: np.ndarray,
                column: int, base: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Use the side with more room, then the opposite side near a domain edge."""
    direction = 1 if hi[column] - x[column] >= x[column] - lo[column] else -1
    step = np.sqrt(np.finfo(float).eps) * max(1., abs(x[column]))
    for sign in (direction, -direction):
        trial = x.copy()
        trial[column] = np.clip(x[column] + sign * step, lo[column], hi[column])
        delta = trial[column] - x[column]
        if delta == 0:
            continue
        try:
            diff = (function(trial) - base) / delta
            if np.isfinite(diff).all():
                return diff
        except (ArithmeticError, ValueError):
            continue
    raise ValueError(f"cannot differentiate at control {column} within its feasible set")


def _system(problem: EquilibriumProblem, policy: EquilibriumPolicy,
            cardinal: EquilibriumPolicy | None, counters: dict[str, int],
            ) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute all residuals. Optionally assemble the dense joint Jacobian.

    Each row depends on today's control both directly and through the next
    state. It also depends on *all* nodal controls through interpolation at
    that state. Differentiating those two terms separately avoids recomputing
    the entire conditional expectation for each individual grid ordinate.
    """
    grid = policy._basis.nodes
    n, m = policy.values.shape
    residuals = np.empty((n, m))
    jac = None if cardinal is None else np.zeros((n, m, n, m))
    for i, (state, x) in enumerate(zip(grid, policy.values)):
        if problem.admissible is not None and not problem.admissible(state, x):
            raise ValueError(f"inadmissible policy at node {i}")
        raw, _, _, following, controls = _expected_details(problem, state, x, policy, counters=counters)
        residuals[i] = _kkt(problem, state, x, raw)
        if jac is None or cardinal is None:
            continue
        lo, hi = problem.bounds(state)

        def today(value: np.ndarray) -> np.ndarray:
            if problem.admissible is not None and not problem.admissible(state, value):
                raise ValueError("inadmissible control")
            return _expected(problem, state, value, policy, counters=counters)[0]

        for j in range(m):
            jac[i, :, i, j] = _derivative(today, x, j, raw, lo, hi)

        # Fitting the identity matrix yields the cardinal interpolation
        # weights d policy(next_state) / d nodal_values for every basis.
        interpolation = cardinal(following)
        innovations, weights = problem.integration(state)
        for q, (sp, xp, shock, weight) in enumerate(zip(following, controls, innovations, weights)):
            def tomorrow(value: np.ndarray) -> np.ndarray:
                counters["residual_evaluations"] += 1
                if problem.batched:
                    out = problem.residual(state[None], x[None], sp[None], value[None], shock[None])
                    return np.asarray(out, dtype=float)[0]
                return np.asarray(problem.residual(state, x, sp, value, shock), dtype=float)

            base = tomorrow(xp)
            flo, fhi = problem.bounds(sp)
            for j in range(m):
                dr = _derivative(tomorrow, xp, j, base, flo, fhi)
                jac[i, :, :, j] += weight * dr[:, None] * interpolation[q]

        jac[i] /= problem.residual_scale[:, None, None]
        for row, ctrl in problem.complementarity.items():
            free = x[ctrl] - raw[row] / problem.residual_scale[row]
            if free <= lo[ctrl] or free >= hi[ctrl]:
                jac[i, row] = 0.
                jac[i, row, i, ctrl] = 1.
    if not np.isfinite(residuals).all() or (jac is not None and not np.isfinite(jac).all()):
        raise ValueError("nonfinite collocation system")
    return residuals.ravel(), None if jac is None else jac.reshape(n * m, n * m)


def solve_projection(problem: EquilibriumProblem, initial_policy: Any, *,
                     orders: Any = 5, basis: str = "chebyshev", tol: float = 1e-7,
                     max_iter: int = 30, max_nodes: int = 512,
                     extrapolation: str = "raise", require_domain: bool = True,
                     strict: bool = False) -> ProjectionResult:
    """Jointly solve for all policy values by damped Newton collocation.

    Each step recomputes expectations under the candidate policy, including
    the effect of today's controls on future states. The Jacobian uses local
    finite differences and exact weights for the interpolated continuation.
    The dense system is limited to 1,024 unknowns. Use a linear basis for
    kinks and a feasible starting rule. The natural map applies only to
    declared complementarity pairs. Trial evaluations allow extrapolation.

    Success requires a fresh node audit of the scaled residuals, present
    and future feasibility and, by default, closure under the integration
    rule. Use audit_policy on separate points to check interpolation error.
    A failed audit raises RuntimeError with strict=True.
    """
    tol = _positive(tol, "tol")
    max_iter = _integer(max_iter, "max_iter")
    max_nodes = _integer(max_nodes, "max_nodes")
    if not isinstance(require_domain, bool) or not isinstance(strict, bool):
        raise ValueError("require_domain and strict must be boolean")
    if extrapolation not in ("raise", "allow"):
        raise ValueError("extrapolation must be 'raise' or 'allow'")
    budget = min(max_nodes, 1024 // problem.n_controls)
    grid = _Basis(problem, orders, basis, budget)
    x = np.asarray([initial_policy(s) for s in grid.nodes] if callable(initial_policy)
                   else initial_policy, dtype=float)
    if x.shape == (problem.n_controls,):
        x = np.tile(x, (len(grid.nodes), 1))
    if x.shape != (len(grid.nodes), problem.n_controls) or not np.isfinite(x).all():
        raise ValueError("initial_policy must supply one finite control vector per grid point")
    lo, hi = np.stack([problem.bounds(s) for s in grid.nodes], axis=1)
    if np.any((x < lo) | (x > hi)):
        raise ValueError("initial policy violates control bounds")
    cardinal = grid.fit(np.eye(len(grid.nodes)), extrapolation="allow")
    policy = grid.fit(x, extrapolation="allow")
    counters = dict(transition_evaluations=0, residual_evaluations=0, trial_rejections=0)
    history = []
    r, _ = _system(problem, policy, None, counters)
    message = "iteration limit"
    for step in range(1, max_iter + 1):
        if np.max(np.abs(r)) <= tol:
            break
        try:
            _, jac = _system(problem, policy, cardinal, counters)
            assert jac is not None
            direction = np.linalg.solve(jac, -r).reshape(x.shape)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            message = f"Newton step failed ({exc})"
            break
        for trial in range(20):
            damping = 0.5 ** trial
            updated = np.clip(x + damping * direction, lo, hi)
            try:
                candidate = grid.fit(updated, extrapolation="allow")
                trial_r, _ = _system(problem, candidate, None, counters)
                if np.linalg.norm(trial_r) <= (1 - 1e-4 * damping) * np.linalg.norm(r):
                    break
            except (ArithmeticError, ValueError):
                pass
            counters["trial_rejections"] += 1
        else:
            message = "no feasible residual-reducing step"
            break
        history.append(dict(iteration=step, damping=damping, max_change=float(np.max(abs(updated-x))),
                            max_kkt_residual=float(np.max(abs(trial_r)))))
        x, policy, r = updated, candidate, trial_r

    audit = audit_policy(problem, policy, grid.nodes, tol=tol, require_domain=require_domain)
    if audit.passed:
        message = "node audit passed"
    elif np.max(np.abs(r)) <= tol:
        message = "node residuals within tolerance but feasibility or domain audit failed"
    result = ProjectionResult(
        replace(policy, extrapolation=extrapolation), audit.passed, len(history),
        pd.DataFrame(history, columns=["iteration", "damping", "max_change", "max_kkt_residual"]),
        audit, tuple(problem.state_names), tuple(problem.control_names), message, require_domain, counters,
    )
    if strict and not result.converged:
        raise RuntimeError(result.summary())
    return result

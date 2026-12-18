"""Residual-driven local refinement for equilibrium time iteration.

Start with nested dyadic increments. Sparse interpolation uses hierarchical
piecewise linear hats. For kinks, simplicial interpolation keeps the convex
hull of each cell's control values. Only the probe set drives insertion.
The caller's test states are evaluated after the last grid has been chosen.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations, product
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.linalg import spsolve_triangular
from scipy.spatial import Delaunay

from .global_solution import (
    EquilibriumPolicy,
    EquilibriumProblem,
    PolicyAudit,
    TimeIterationResult,
    _Basis,
    _integer,
    _expected,
    _iterate_on_grid,
    _points,
    _positive,
    audit_policy,
)
from ._policy_reporting import _PolicyReport

Node = tuple[tuple[int, int], ...]


def _initial(d: int, level: int, budget: int) -> list[Node]:
    """Endpoints at level zero, then the new odd dyadic nodes at each level."""
    if d > 10 or level > 12 or (1 << d) > budget:
        raise ValueError("initial sparse grid exceeds max_nodes or dimension/level limits")
    nodes: list[Node] = []

    def add(prefix: Node, left: int) -> None:
        if len(prefix) == d:
            if len(nodes) >= budget:
                raise ValueError("initial sparse grid exceeds max_nodes")
            nodes.append(prefix)
            return
        for l in range(left + 1):
            for i in (range(2) if l == 0 else range(1, 1 << l, 2)):
                add(prefix + ((l, i),), left - l)

    add((), level)
    return sorted(nodes, key=lambda key: sum(l for l, _ in key))


def _coordinates(keys: list[Node]) -> np.ndarray:
    return np.array([[i / (1 << l) for l, i in key] for key in keys], dtype=float)


def _children(key: Node):
    for d, (l, i) in enumerate(key):
        if l < 26:
            for j in ((1,) if l == 0 else (2 * i - 1, 2 * i + 1)):
                yield key[:d] + ((l + 1, j),) + key[d + 1 :]


def _parents(key: Node):
    for d, (l, i) in enumerate(key):
        if l:
            for parent in ((0, 1) if l == 1 else (2 * (i // 4) + 1,)):
                yield key[:d] + ((l - 1, parent),) + key[d + 1 :]


def _frontier(keys: list[Node], joint: bool) -> list[Node]:
    """Look past an admissible frontier to detect missing mixed surpluses."""
    existing = set(keys)
    new = {child for key in keys for child in _children(key)} - existing
    if not joint:
        return [key for key in sorted(new) if all(p in existing for p in _parents(key))]
    # In low dimension test a second split to cover e.g. a thin diagonal
    # binding region. In higher dimension bound probe growth by O(n*d).
    if len(keys[0]) <= 3:
        new |= {child for key in new for child in _children(key)} - existing
    return sorted(new, key=lambda k: (sum(l for l, _ in k), k))


def _complete(keys, candidates, priority, allowance):
    """Insert only downward-closed increments, even within a partial batch."""
    known = set(keys)
    additions = []

    def visit(key):
        if key in known or len(additions) == allowance:
            return
        for parent in _parents(key):
            visit(parent)
            if len(additions) == allowance:
                return
        known.add(key)
        additions.append(key)

    for i in priority:
        visit(candidates[i])
        if len(additions) == allowance:
            break
    return additions


@dataclass(kw_only=True)
class _NormalPolicy(EquilibriumPolicy):
    """Sparse coefficients describe z. Public node values and calls return x = P(z)."""

    lower: np.ndarray
    upper: np.ndarray

    def __call__(self, states):
        return np.clip(super().__call__(states), self.lower, self.upper)

    def jacobian(self, states):
        points, single = _points(states, self._basis.dimension)
        z = super().__call__(points)
        jac = super().jacobian(points)
        jac[(z < self.lower) | (z > self.upper)] = 0.0
        # At a switching point use the two projected one-sided slopes,
        # including the case in which a sparse knot and switch coincide.
        atol = 32 * np.finfo(float).eps * np.maximum(1.0, np.abs(z))
        at_switch = (np.abs(z - self.lower) <= atol) | (np.abs(z - self.upper) <= atol)
        if at_switch.any():
            for j, (lo, hi) in enumerate(self._basis.domain):
                left, right = points.copy(), points.copy()
                h = (hi - lo) * 1e-7
                left[:, j] = np.maximum(lo, points[:, j] - h)
                right[:, j] = np.minimum(hi, points[:, j] + h)
                if self.extrapolation == "allow":
                    outside = (points[:, j] < lo) | (points[:, j] > hi)
                    left[outside, j] = points[outside, j] - h
                    right[outside, j] = points[outside, j] + h
                diff = right[:, j] - left[:, j]
                if np.any(diff <= 0.0):
                    raise ValueError("switching derivative unresolved at grid precision")
                slope = (self(right) - self(left)) / diff[:, None]
                jac[:, :, j][at_switch] = slope[at_switch]
        return jac[0] if single else jac


def _normal_system(problem, slopes):
    """For fixed complementarity bounds solve F(P(z)) + m*(z-P(z)) = 0.

    Each positive m preserves the economic KKT conditions. Interpolate
    signed coordinates through the switching surface at every iteration.
    Other controls retain their bounds.
    """
    lo, hi = problem.bounds(np.mean(problem.domain, axis=1))
    lower = np.full(problem.n_controls, -np.inf)
    upper = np.full(problem.n_controls, np.inf)
    bounds = np.column_stack([lo, hi])
    for j in problem.complementarity.values():
        lower[j], upper[j] = bounds[j]
        bounds[j] = (-np.inf, np.inf)

    lower.setflags(write=False)
    upper.setflags(write=False)

    def project(z):
        return np.clip(z, lower, upper)

    def transition(s, z, e):
        return problem.transition(s, project(z), e)

    def residual(s, z, n, w, e):
        x = project(z)
        raw = np.array(problem.residual(s, x, n, project(w), e), dtype=float, copy=True)
        if raw.shape != z.shape:
            raise ValueError("residual shape must match controls")
        for i, j in problem.complementarity.items():
            raw[..., i] += slopes[i] * (z[..., j] - x[..., j])
        return raw

    def admissible(s, z):
        return problem.admissible(s, project(z))

    # Use finite differences of the full normal map. The original analytical
    # Jacobian is for x, and would be incorrect in the active region.
    proxy = replace(
        problem,
        transition=transition,
        residual=residual,
        control_bounds=bounds,
        complementarity={},
        transition_jacobian=None,
        residual_jacobian=None,
        admissible=admissible if problem.admissible is not None else None,
    )
    return proxy, lower, upper


def _normal_slopes(problem, policy, nodes, counters):
    """Estimate positive own slopes of E[F] at interior nodes, including continuation."""
    slopes = problem.residual_scale.copy()
    for i, j in problem.complementarity.items():
        positive = []
        for s, x in zip(nodes, policy.values):
            lo, hi = problem.bounds(s)
            h = 1e-6 * max(1.0, abs(x[j]))
            if x[j] - h <= lo[j] or x[j] + h >= hi[j]:
                continue
            left, right = x.copy(), x.copy()
            left[j] -= h
            right[j] += h
            try:
                if problem.admissible is not None and not (
                    problem.admissible(s, left) and problem.admissible(s, right)
                ):
                    continue
                a, outside_a, ok_a = _expected(problem, s, left, policy, counters)
                b, outside_b, ok_b = _expected(problem, s, right, policy, counters)
            except (ValueError, ArithmeticError):
                continue
            m = (b[i] - a[i]) / (2 * h)
            if not outside_a and not outside_b and ok_a and ok_b and np.isfinite(m) and m > 0.0:
                positive.append(m)
        if positive:
            slopes[i] = np.median(positive)
    return slopes


class _LocalBasis(_Basis):
    """Elements on a normalized box. Delaunay cells use physical gradients."""

    def __init__(self, problem: EquilibriumProblem, method: str, unit: np.ndarray, keys: list[Node]):
        self.domain = np.asarray(problem.domain)
        self.dimension = problem.n_states
        self.kind = method
        self.span = self.domain[:, 1] - self.domain[:, 0]
        self.unit = unit
        self.nodes = self.physical(unit)
        if len(np.unique(self.nodes, axis=0)) != len(unit):
            raise ValueError("grid nodes coincide at floating-point precision")
        self.collocation_matrix_allocated = False
        self.storage_bytes = int(self.nodes.nbytes + unit.nbytes)
        if method == "sparse":
            self.scale = 2.0 ** np.array([[l for l, _ in key] for key in keys])
            self.center = unit * self.scale
            self.interior = self.scale > 1
            # Triangular in insertion order even if some dimensions advance
            # faster than others. Never form a dense N by N collocation matrix.
            chunks = [csr_matrix(self._hats(unit[i : i + 64], None)) for i in range(0, len(unit), 64)]
            self.tri = vstack(chunks, format="csr")
            self.storage_bytes += self.scale.nbytes + self.center.nbytes + self.interior.nbytes
            self.storage_bytes += self.tri.data.nbytes + self.tri.indices.nbytes + self.tri.indptr.nbytes
        elif self.dimension == 1:
            self.order = np.argsort(unit[:, 0])
            self.axis = unit[self.order, 0]
            self.storage_bytes += self.order.nbytes + self.axis.nbytes
        else:
            self.mesh = Delaunay(unit)
            # Co-spherical dyadic nodes can create zero-volume connector
            # simplices in 3D. Qhull supplies no barycentric map for them.
            self.valid = np.isfinite(self.mesh.transform).all(axis=(1, 2))
            if len(np.unique(self.mesh.simplices[self.valid])) != len(unit):
                raise ValueError("degenerate adaptive mesh, reduce resolution or rescale the domain")
            self.storage_bytes += self.mesh.transform.nbytes + self.mesh.simplices.nbytes

    def physical(self, x):
        return (1.0 - x) * self.domain[:, 0] + x * self.domain[:, 1]

    def probes(self) -> np.ndarray:
        if self.dimension == 1:
            return ((self.axis[1:] + self.axis[:-1]) * 0.5)[:, None]
        v = self.unit[self.mesh.simplices[self.valid]]
        pieces = [v.mean(axis=1)]
        pieces.extend((v[:, i] + v[:, j]) * 0.5 for i, j in combinations(range(self.dimension + 1), 2))
        return np.unique(np.concatenate(pieces), axis=0)

    def _hats(self, q, derivative):
        out = np.ones((len(q), len(self.nodes)))
        for d in range(self.dimension):
            delta = q[:, d, None] * self.scale[:, d] - self.center[:, d]
            if d == derivative:
                # Average the one-sided derivatives at an interior knot,
                # and use the interior derivative at a domain boundary.
                weight = (np.abs(delta) < 1.0).astype(float)
                weight += 0.5 * ((np.abs(delta) == 1.0) & (q[:, d, None] > 0.0) & (q[:, d, None] < 1.0))
                weight += (np.abs(delta) == 1.0) & ((q[:, d, None] == 0.0) | (q[:, d, None] == 1.0))
                values = -np.sign(delta) * weight * self.scale[:, d]
                boundary = 2 * self.center[:, d] - 1.0
                out *= np.where(self.interior[:, d], values, boundary) / self.span[d]
            else:
                boundary = np.where(self.center[:, d] == 0.0, 1.0 - q[:, d, None], q[:, d, None])
                out *= np.where(self.interior[:, d], np.maximum(1.0 - np.abs(delta), 0.0), boundary)
        return out

    def _weights(self, points, derivative):
        q = (points - self.domain[:, 0]) / self.span
        if self.kind == "sparse":
            if derivative is not None:
                # Undo rounding in the physical-to-unit map before deciding
                # which side of a hat to differentiate. The finest dyadic
                # lattice contains every coarser knot on this axis.
                d = derivative
                scale = self.scale[:, d].max()
                knot = np.rint(q[:, d] * scale) / scale
                lo, hi = self.domain[d]
                physical = (1.0 - knot) * lo + knot * hi
                at_knot = (points[:, d] == physical) | (
                    np.abs(q[:, d] - knot) <= 4 * np.finfo(float).eps
                )
                q[at_knot, d] = knot[at_knot]
            if len(q) * len(self.nodes) > 500000:
                return vstack(
                    [csr_matrix(self._hats(q[i : i + 64], derivative)) for i in range(0, len(q), 64)],
                    format="csr",
                )
            return self._hats(q, derivative)
        if self.dimension == 1:
            j = np.clip(np.searchsorted(self.axis, q[:, 0], side="right"), 1, len(self.axis) - 1)
            cols = np.column_stack([self.order[j - 1], self.order[j]])
            t = (q[:, 0] - self.axis[j - 1] if derivative is None else 1.0 / self.span[0]) / (
                self.axis[j] - self.axis[j - 1]
            )
            weights = np.column_stack([(1.0 if derivative is None else 0.0) - t, t])
        else:
            # Select an incident simplex on the box face for extrapolation,
            # but evaluate the original point. Domain exits remain observable.
            simplex = self.mesh.find_simplex(np.clip(q, 0.0, 1.0))
            missing = (simplex < 0) | ~self.valid[simplex]
            if missing.any():
                simplex[missing] = self.mesh.find_simplex(np.clip(q[missing], 0.0, 1.0), bruteforce=True)
            if np.any(simplex < 0) or not self.valid[simplex].all():
                raise ValueError("point not covered by adaptive triangulation")
            cols = self.mesh.simplices[simplex]
            mat = self.mesh.transform[simplex]
            if derivative is None:
                first = np.einsum("ijk,ik->ij", mat[:, :-1], q - mat[:, -1])
            else:
                first = mat[:, :-1, derivative] / self.span[derivative]
            weights = np.column_stack([first, (1.0 if derivative is None else 0.0) - first.sum(axis=1)])
        shape = (len(points), len(self.nodes))
        if shape[0] * shape[1] < 100000:
            result = np.zeros(shape)
            result[np.arange(len(q))[:, None], cols] = weights
            return result
        return csr_matrix(
            (weights.ravel(), cols.ravel(), np.arange(len(q) + 1) * cols.shape[1]), shape=shape
        )

    def matrix(self, points):
        return self._weights(points, None)

    def derivative_matrix(self, points, dim):
        return self._weights(points, dim)

    def fit(self, values, *, extrapolation):
        coef = values
        if self.kind == "sparse":
            coef = spsolve_triangular(self.tri, values, lower=True, unit_diagonal=True)
        return EquilibriumPolicy(self, values, coef, extrapolation)


@dataclass(frozen=True)
class AdaptiveGridResult(_PolicyReport):
    """Final policy, refinement log, last probe audit and untouched test audit."""

    result: TimeIterationResult
    history: pd.DataFrame
    probes: PolicyAudit
    audit: PolicyAudit
    method: str
    stop_reason: str

    @property
    def accepted(self) -> bool:
        return bool(
            self.result.converged
            and self.result.audit.passed
            and self.probes.passed
            and self.audit.passed
        )

    def __call__(self, states: Any) -> np.ndarray:
        return self.result(states)

    def to_frame(self) -> pd.DataFrame:
        return self.history.copy()

    def summary(self) -> str:
        return (
            f"{self.method} grid, {len(self.result.policy.values)} nodes, "
            f"{self.stop_reason}, accepted={self.accepted}. {self.audit.summary()}"
        )

    def plot(self, *, ax=None):
        """Plot a one- or two-dimensional grid with residuals on the final probes."""
        import matplotlib.pyplot as plt

        if len(self.result.state_names) > 2:
            raise ValueError("plot requires one or two states")
        if ax is None:
            _, ax = plt.subplots()
        nodes = self.result.policy._basis.nodes
        q = self.probes.points.to_numpy()
        score = self.probes.diagnostics.max_kkt_residual
        if nodes.shape[1] == 1:
            ax.scatter(q[:, 0], score, s=14)
            ax.scatter(nodes[:, 0], np.zeros(len(nodes)), s=12, c="black")
            ax.set_ylabel("KKT residual")
        else:
            m = ax.scatter(q[:, 0], q[:, 1], c=score, s=9, cmap="viridis")
            ax.scatter(nodes[:, 0], nodes[:, 1], s=17, c="black", marker="+")
            ax.figure.colorbar(m, ax=ax, label="KKT residual")
            ax.set_ylabel(self.result.state_names[1])
        ax.set_xlabel(self.result.state_names[0])
        return ax


def solve_adaptive_grid(
    problem: EquilibriumProblem,
    initial_policy: Any,
    points: Any,
    *,
    method: str = "auto",
    sparse_strategy: str = "auto",
    level: int = 2,
    max_nodes: int = 512,
    batch_size: int = 16,
    max_rounds: int = 10,
    tol: float = 1e-7,
    audit_tol: float = 1e-3,
    audit_problem: EquilibriumProblem | None = None,
    strict: bool = False,
    max_iter: int = 200,
    inner_max_iter: int = 100,
    damping: float = 1.0,
) -> AdaptiveGridResult:
    """Insert local nodes where expected equations or complementarity fail.

    The initial grid includes dyadic increments whose levels sum to at most
    level. Auto uses simplicial linear interpolation in one to three dimensions
    and hierarchical sparse hats above three. Explicit sparse works in 1–10
    dimensions. In multidimensional sparse grids, sparse_strategy="auto"
    checks children even if a missing parent prevents immediate insertion.
    It adds a second level of probes through three dimensions. With fixed
    complementarity bounds the same strategy interpolates signed coordinates
    z, solving F(x) + m*(z-x) = 0 with x the box projection of z. The first
    pass uses the declared residual scales for m. Subsequent grids use positive
    median interior slopes of expected equations when available. Original
    equations, controls and feasibility are rechecked after the transformation.
    Callable bounds use direct control interpolation. Use "frontier" to
    reproduce the single-level eligible-child rule with direct interpolation.
    The last audit on points never drives the mesh. Supply a copy
    of the same economic problem with higher quadrature as audit_problem to
    independently test integration. A failed test is returned or, with strict,
    raises. Convergence over this finite sample gives no uniform error bound.
    """
    max_nodes = _integer(max_nodes, "max_nodes")
    batch_size = _integer(batch_size, "batch_size")
    max_rounds = _integer(max_rounds, "max_rounds")
    level = _integer(level, "level")
    audit_tol = _positive(audit_tol, "audit_tol")
    # Control numerical noise from the inner solves before trying to
    # resolve a tighter interpolation tolerance by adding more nodes.
    tol = min(_positive(tol, "tol"), audit_tol * 0.01)
    if not isinstance(strict, bool):
        raise ValueError("strict must be boolean")
    if method == "auto":
        method = "simplicial" if problem.n_states <= 3 else "sparse"
    if method not in ("simplicial", "sparse") or (method == "simplicial" and problem.n_states > 3):
        raise ValueError("choose sparse, auto, or simplicial (at most three dimensions)")
    if isinstance(points, pd.DataFrame) and tuple(points.columns) != tuple(problem.state_names):
        raise ValueError("test columns must match state_names in order")
    holdout = _points(points, problem.n_states)[0].copy()
    if len(holdout) == 0:
        raise ValueError("empty test states")
    test = problem if audit_problem is None else audit_problem
    if any(
        getattr(test, k) != getattr(problem, k)
        for k in ["state_names", "control_names", "domain", "equation_names"]
    ):
        raise ValueError("audit problem requires the same states, controls, domains and equations")
    if sparse_strategy not in ("auto", "frontier") or (sparse_strategy != "auto" and method != "sparse"):
        raise ValueError("sparse_strategy must be auto, or frontier with method='sparse'")
    joint = method == "sparse" and problem.n_states > 1 and sparse_strategy == "auto"
    normal = joint and bool(problem.complementarity) and not callable(problem.control_bounds)
    slopes = problem.residual_scale
    keys = _initial(problem.n_states, level, max_nodes)
    unit = _coordinates(keys)
    initial = initial_policy
    rows = []
    for step in range(1, max_rounds + 1):
        basis = _LocalBasis(problem, method, unit, keys)
        system = problem
        if normal:
            system, lower, upper = _normal_system(problem, slopes)
            if step == 1:
                initial = np.array(
                    [initial(s) for s in basis.nodes] if callable(initial) else initial, dtype=float
                )
                if np.any(initial < lower) or np.any(initial > upper):
                    raise ValueError("initial policy violates control bounds")
        result = _iterate_on_grid(
            system,
            initial,
            basis,
            tol=tol,
            max_iter=max_iter,
            inner_max_iter=inner_max_iter,
            damping=damping,
        )
        if normal:
            z = result.policy
            projected = _NormalPolicy(
                basis, np.clip(z.values, lower, upper), z.coefficients, lower=lower, upper=upper
            )
            original = audit_policy(
                problem,
                replace(projected, extrapolation="allow"),
                basis.nodes,
                tol=tol,
                require_domain=True,
            )
            result = replace(
                result,
                policy=projected,
                audit=original,
                converged=result.converged and original.passed,
                message=(
                    "original KKT check failed at nodes"
                    if result.converged and not original.passed
                    else result.message
                ),
            )
        evaluator = replace(result.policy, extrapolation="allow")
        if method == "sparse":
            candidates = _frontier(keys, joint)
            if not candidates:
                raise RuntimeError("sparse grid exhausted its precision budget")
            trial = _coordinates(candidates)
        else:
            trial = basis.probes()
        audit = audit_policy(
            problem, evaluator, basis.physical(trial), tol=audit_tol, require_domain=True
        )
        diag = audit.diagnostics
        failures = np.flatnonzero(~diag.passed.to_numpy())
        row = dict(
            round=step,
            nodes=len(unit),
            iterations=result.iterations,
            probes=len(trial),
            converged=result.converged,
            failed_probes=len(failures),
            max_kkt=audit.max_kkt_residual,
            added=0,
        )
        if normal:
            for equation, control in problem.complementarity.items():
                row[f"normal_slope[{problem.control_names[control]}]"] = float(slopes[equation])
        rows.append(row)
        if not result.converged:
            reason = "node solve failed"
            break
        if audit.passed:
            reason = "probe tolerance reached"
            break
        if len(unit) >= max_nodes or step == max_rounds:
            reason = "node budget" if len(unit) >= max_nodes else "round budget"
            break
        if (diag.next_state_outside_mass > 0).any():
            reason = "probe domain exit or evaluation failure"
            break
        score = diag.max_kkt_residual.to_numpy()
        priority = failures[np.argsort(-score[failures], kind="stable")]
        allowance = min(batch_size, max_nodes - len(unit))
        if method == "sparse":
            more = _complete(keys, candidates, priority, allowance)
            keys.extend(more)
            new = _coordinates(more)
        else:
            new = trial[priority[:allowance]]
        unit = np.concatenate([unit, new])
        row["added"] = len(new)
        if normal and step == 1:
            slopes = _normal_slopes(problem, evaluator, basis.nodes, result.callback_evaluations)

        # Start the next solve with feasible economic choices. Even for the
        # normal map, these provide valid initial coordinates with zero slack.
        def warm(s, fn=evaluator):
            return np.clip(fn(s), *problem.bounds(s))

        initial = warm
    check = audit_policy(test, evaluator, holdout, tol=audit_tol, require_domain=True)
    outcome = AdaptiveGridResult(result, pd.DataFrame(rows), audit, check, method, reason)
    if strict and not outcome.accepted:
        raise RuntimeError(outcome.summary())
    return outcome

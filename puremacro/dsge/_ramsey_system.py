"""Planner's first-order conditions: steady state and linearisation.

The planner's problem is

    min or max  E_0 sum_t beta^t U_t   s.t.   f(y_{t+1}, y_t, y_{t-1}, u_t) = 0,

with U_t a function of y_{t+1}, y_t, y_{t-1}. Write L_t = U_t + lambda_t' f_t and let
D_a L_t be its gradient with respect to y_{t+a}, a = +1, 0, -1. The condition for y_t is

    D_0 L_t + beta^{-1} D_{+1} L_{t-1} + beta E_t D_{-1} L_{t+1} = 0.

At the steady state this reads g(y) + J(y)' lambda = 0 with J = A_0 + A_+/beta +
beta A_-, to be solved together with f(y) = 0. The multipliers are generally not
zero there, so the linearised condition also contains the curvature of the
constraints: with w_a = (beta^{-1}, 1, beta) for a = (+1, 0, -1), y_{t+s} has the
coefficient sum over b - a = s of w_a D_a D_b L, which reaches s = -2 and s = +2, and
the shock of the previous period enters with beta^{-1} D_{+1} D_u L.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from puremacro.dsge._ast import Const, Node

DATES = (1, 0, -1)
_EVALUATION_ERRORS = (ArithmeticError, ValueError, TypeError)

# Rounding splits a root at one that is repeated k times (a price level and its
# cumulated sum) by about eps^(1/k): 1e-8 for a pair, 6e-6 for three.
REPEATED_UNIT_ROOT_SPREAD = 1e-5


def repeated_unit_root_threshold(solution: Any) -> float | None:
    """Stability threshold that admits a repeated unit root, or None if ``solution`` does not need it.

    The solver admits roots up to 1 + 1e-8, so one half of a double root at one can
    be counted as explosive and a well-posed problem reported as having no solution.
    """
    if tuple(solution.eu) == (1, 1):
        return None
    near_one = np.abs(np.abs(solution.eigenvalues) - 1.0) < REPEATED_UNIT_ROOT_SPREAD
    return 1.0 + REPEATED_UNIT_ROOT_SPREAD if np.count_nonzero(near_one) > 1 else None


class _Constraints(Protocol):
    """Constraint block of the planner's problem at a constant path."""

    n: int

    def residual(self, y: np.ndarray) -> np.ndarray: ...

    def jacobians(self, y: np.ndarray) -> tuple[dict[int, np.ndarray], np.ndarray]: ...

    def curvature(
        self, y: np.ndarray, weights: np.ndarray
    ) -> tuple[dict[tuple[int, int], np.ndarray], dict[int, np.ndarray]] | None: ...


@dataclass
class _LinearConstraints:
    """Constraints given by constant matrices around the steady state ``center``."""

    A_plus: np.ndarray
    A_0: np.ndarray
    A_minus: np.ndarray
    B_u: np.ndarray
    center: np.ndarray

    def __post_init__(self) -> None:
        self.n = self.A_0.shape[0]

    def residual(self, y: np.ndarray) -> np.ndarray:
        return (self.A_plus + self.A_0 + self.A_minus) @ (y - self.center)

    def jacobians(self, y: np.ndarray) -> tuple[dict[int, np.ndarray], np.ndarray]:
        return {1: self.A_plus, 0: self.A_0, -1: self.A_minus}, self.B_u

    def curvature(
        self, y: np.ndarray, weights: np.ndarray
    ) -> tuple[dict[tuple[int, int], np.ndarray], dict[int, np.ndarray]] | None:
        return None


class _SymbolicFunctions:
    """A list of expressions with exact first and second derivatives."""

    def __init__(
        self, nodes: Sequence[Node], variables: Sequence[str], shocks: Sequence[str], params: Mapping[str, float]
    ) -> None:
        self.nodes = list(nodes)
        self.n = len(self.nodes)
        self.variables, self.shocks, self.params = list(variables), list(shocks), dict(params)
        column = {name: j for j, name in enumerate(self.variables)}
        shock_column = {name: j for j, name in enumerate(self.shocks)}
        self._first: list[tuple[int, int, int, Node]] = []
        self._shock_first: list[tuple[int, int, Node]] = []
        self._second: list[tuple[int, int, int, int, int, Node]] = []
        self._shock_second: list[tuple[int, int, int, int, Node]] = []
        for i, node in enumerate(self.nodes):
            coords = sorted(node.variables())
            far = [f"{n}({lead:+d})" for n, lead in coords if n in column and abs(lead) > 1]
            if far:
                raise ValueError(
                    f"{far} in {node!r}: the planner's problem allows one lead and one lag; "
                    "define an auxiliary variable for longer ones."
                )
            for name, lead in coords:
                d = node.diff(name, lead).simplify()
                if _is_zero(d):
                    continue
                if name in shock_column:
                    self._shock_first.append((i, shock_column[name], d))
                    continue
                self._first.append((i, column[name], lead, d))
                for other, other_lead in sorted(d.variables()):
                    dd = d.diff(other, other_lead).simplify()
                    if _is_zero(dd):
                        continue
                    if other in shock_column:
                        self._shock_second.append((i, column[name], lead, shock_column[other], dd))
                    else:
                        self._second.append((i, column[name], lead, column[other], other_lead, dd))

    def _value(self, node: Node, point: Mapping[tuple[str, int] | str, float]) -> float:
        value = node.eval(point, self.params)
        if isinstance(value, complex) or not np.isfinite(value):
            raise FloatingPointError("an equation is not defined at this point")
        return float(value)

    def _point(self, y: np.ndarray) -> dict[tuple[str, int] | str, float]:
        point: dict[tuple[str, int] | str, float] = {s: 0.0 for s in self.shocks}
        point.update({v: float(x) for v, x in zip(self.variables, y)})
        return point

    def residual(self, y: np.ndarray) -> np.ndarray:
        point = self._point(y)
        return np.array([self._value(node, point) for node in self.nodes])

    def jacobians(self, y: np.ndarray) -> tuple[dict[int, np.ndarray], np.ndarray]:
        point = self._point(y)
        A = {a: np.zeros((self.n, len(self.variables))) for a in DATES}
        B = np.zeros((self.n, len(self.shocks)))
        for i, j, lead, node in self._first:
            A[lead][i, j] = self._value(node, point)
        for i, s, node in self._shock_first:
            B[i, s] = self._value(node, point)
        return A, B

    def curvature(
        self, y: np.ndarray, weights: np.ndarray
    ) -> tuple[dict[tuple[int, int], np.ndarray], dict[int, np.ndarray]] | None:
        """Weighted sums of Hessians, ``sum_i weights_i D_a D_b f_i``, by date pair (a, b)."""
        point, N = self._point(y), len(self.variables)
        Q = {(a, b): np.zeros((N, N)) for a in DATES for b in DATES}
        Q_u = {a: np.zeros((N, len(self.shocks))) for a in DATES}
        for i, j, a, k, b, node in self._second:
            if weights[i] != 0.0:
                Q[a, b][j, k] += weights[i] * self._value(node, point)
        for i, j, a, s, node in self._shock_second:
            if weights[i] != 0.0:
                Q_u[a][j, s] += weights[i] * self._value(node, point)
        return Q, Q_u


def _is_zero(node: Node) -> bool:
    return isinstance(node, Const) and float(node.value) == 0.0


@dataclass
class _LinearisedPlanner:
    """Linearised constraints and first-order conditions at (y, lambda)."""

    y: np.ndarray
    multipliers: np.ndarray
    A_plus: np.ndarray
    A_0: np.ndarray
    A_minus: np.ndarray
    B_u: np.ndarray
    Q: dict[int, np.ndarray]  # coefficient of y_{t+s} in the planner's conditions, s = -2..2
    Q_shock_now: np.ndarray
    Q_shock_lag: np.ndarray


class _PlannerProblem:
    """Steady state and linearisation of the planner's first-order conditions."""

    def __init__(self, objective: _SymbolicFunctions, constraints: _Constraints, beta: float) -> None:
        self.objective, self.constraints = objective, constraints
        self.weight = {1: 1.0 / beta, 0: 1.0, -1: beta}
        self.n = len(objective.variables)

    def _static(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """f(y), its static Jacobian, g(y) and J(y)."""
        A, _ = self.constraints.jacobians(y)
        U, _ = self.objective.jacobians(y)
        g = sum((self.weight[a] * U[a][0] for a in DATES), start=np.zeros(self.n))
        J = sum((self.weight[a] * A[a] for a in DATES), start=np.zeros((self.constraints.n, self.n)))
        return self.constraints.residual(y), A[1] + A[0] + A[-1], g, J

    def _curvature(self, y: np.ndarray, lam: np.ndarray) -> tuple[dict[tuple[int, int], np.ndarray], dict[int, np.ndarray]]:
        out = self.objective.curvature(y, np.ones(1))
        assert out is not None
        Q, Q_u = out
        extra = self.constraints.curvature(y, lam) if np.any(lam) else None
        if extra is not None:
            for key, block in extra[0].items():
                Q[key] = Q[key] + block
            for a, block in extra[1].items():
                Q_u[a] = Q_u[a] + block
        return Q, Q_u

    def gradient_at(self, y: np.ndarray) -> np.ndarray:
        """Objective gradient g(y); zero multipliers are optimal exactly when it vanishes."""
        return self._static(y)[2]

    def steady_state(self, start: np.ndarray, max_iter: int = 200) -> tuple[np.ndarray, np.ndarray] | None:
        """Damped Newton on f(y) = 0, g(y) + J(y)' lambda = 0; None if it does not converge."""
        y = np.asarray(start, dtype=float).copy()
        try:
            f, A, g, J = self._static(y)
        except _EVALUATION_ERRORS:
            return None
        lam = np.linalg.lstsq(J.T, -g, rcond=None)[0]

        def merit(f: np.ndarray, g: np.ndarray, J: np.ndarray, lam: np.ndarray) -> float:
            return max(float(np.max(np.abs(f), initial=0.0)),
                       float(np.max(np.abs(g + J.T @ lam), initial=0.0)) / max(1.0, float(np.max(np.abs(g)))))

        size = merit(f, g, J, lam)
        m, n = self.constraints.n, self.n
        for _ in range(max_iter):
            if size <= 1e-13:
                break
            try:
                Q, _ = self._curvature(y, lam)
            except _EVALUATION_ERRORS:
                return None
            K = np.zeros((m + n, n + m))
            K[:m, :n] = A
            K[m:, :n] = sum((self.weight[a] * Q[a, b] for a in DATES for b in DATES), start=np.zeros((n, n)))
            K[m:, n:] = J.T
            step = np.linalg.lstsq(K, -np.concatenate([f, g + J.T @ lam]), rcond=None)[0]
            damping, accepted = 1.0, False
            while damping > 1e-10:
                y_new, lam_new = y + damping * step[:n], lam + damping * step[n:]
                try:
                    f_new, A_new, g_new, J_new = self._static(y_new)
                    size_new = merit(f_new, g_new, J_new, lam_new)
                except _EVALUATION_ERRORS:
                    size_new = np.inf
                if size_new < size:
                    y, lam, f, A, g, J, size = y_new, lam_new, f_new, A_new, g_new, J_new, size_new
                    accepted = True
                    break
                damping *= 0.5
            if not accepted:
                break
        return (y, lam) if size <= 1e-9 else None

    def linearise(self, y: np.ndarray, lam: np.ndarray) -> _LinearisedPlanner:
        A, B = self.constraints.jacobians(y)
        Q, Q_u = self._curvature(y, lam)
        by_date = {s: np.zeros((self.n, self.n)) for s in range(-2, 3)}
        for (a, b), block in Q.items():
            by_date[b - a] += self.weight[a] * block
        return _LinearisedPlanner(
            y=y, multipliers=lam, A_plus=A[1], A_0=A[0], A_minus=A[-1], B_u=B, Q=by_date,
            Q_shock_now=Q_u[0], Q_shock_lag=self.weight[1] * Q_u[1],
        )

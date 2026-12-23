"""Controlled finite transition laws for the declarative Bellman solver.

Only the *selected* action induces a joint sparse state/shock matrix. During
improvement we first average over exogenous shocks and then integrate the
conditionally independent categorical draws. This avoids building a dense
matrix for each action. The action, expected payoff and probability law
are evaluated together, including during scalar optimization.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import csr_matrix

from ._expr import ModelSpecError, parse, is_relational
from ._results import DPSolution
from puremacro.vfi._scale import value_unit
from puremacro.vfi.distribution import _limiting_distribution
from puremacro.vfi.equilibrium import EquilibriumResult
from puremacro.vfi.finite_horizon import _z_stationary
from puremacro.vfi.solve import _evaluate_sparse_policy


def compile_laws(c, timed):
    m = c.model
    if not np.isfinite(c.beta) or not (0 <= c.beta <= 1 if c.finite else 0 < c.beta < 1):
        raise ModelSpecError("invalid categorical discount factor for this horizon")
    if m._continuous:
        for node in c.constraints:
            if (m._continuous[0], 0) in c._deps(node):
                raise ModelSpecError(
                    "use the continuous bounds for feasibility, keep constraints independent of effort"
                )
    laws, functions = {}, {}
    for name, terms in m._categorical.items():
        grid = c.state_grids[c.state_names.index(name)]
        if len(grid) != len(terms):
            raise ModelSpecError(
                f"categorical {name}: expected one probability per grid point ({len(grid)})"
            )
        row = tuple(parse(t, timed, functions=m._functions) for t in terms)
        if any(is_relational(node) for node in row):
            raise ModelSpecError(f"categorical {name}: probabilities must be numerical expressions")
        laws[name] = row
        functions[name] = tuple(c._household_function("_dp_probability", node) for node in row)
    for node in [c.reward, *c.constraints, *(node for row in laws.values() for node in row)]:
        if any(lead and key in laws for key, lead in c._deps(node)):
            raise ModelSpecError(
                "decisions, rewards and probabilities cannot observe a future categorical draw"
            )
    return laws, functions


@dataclass(frozen=True)
class _Decision:
    flow: np.ndarray
    probability: np.ndarray
    destinations: np.ndarray
    policy_d: np.ndarray | None
    control: np.ndarray | None
    transition: csr_matrix
    indices: np.ndarray


@dataclass(frozen=True)
class _Solution:
    V: np.ndarray
    probability: np.ndarray
    destinations: np.ndarray
    policy_d: np.ndarray | None
    control: np.ndarray | None
    transition: csr_matrix | tuple
    n_iter: int
    horizon: int | None = None
    bellman_residual: float | None = None
    value_error_bound: float | None = None


def _z_values(c):
    return [a.reshape(1, -1, 1) for a in np.meshgrid(*c.z_grids, indexing="ij")] or [np.zeros((1, 1, 1))]


def _at_grid(grids, indices):
    return [grid[i] for grid, i in zip(grids, np.unravel_index(indices, tuple(map(len, grids))))]


def evaluate(c, fn, raw, params, age):
    """Evaluate an expression *at every successor*, then take its expectation."""

    def get(x):
        return x if age is None else x[age]

    probabilities = get(raw.probability)
    indices = get(raw.destinations)
    args = []
    if raw.policy_d is not None:
        args.append(c.d_grid[get(raw.policy_d)][..., None])
    if raw.control is not None:
        args.append(get(raw.control)[..., None])
    args.extend(_at_grid(c.state_grids, indices))
    args.extend(_at_grid(c.state_grids, np.arange(indices.shape[0])[:, None, None]))
    args.extend(_z_values(c))
    if age is not None:
        args.append(age)
    val = fn(*args, *params.values(), xp=np)
    with np.errstate(invalid="ignore"):
        return np.where(probabilities > 0.0, probabilities * val, 0.0).sum(axis=-1)


def _joint(p, indices, P):
    """Flatten (endogenous cell, exogenous shock) with shock varying fastest."""
    n, z, k = p.shape
    if n * k * np.count_nonzero(P) > 10_000_000:
        raise ModelSpecError("selected categorical kernel exceeds 10 million nonzero entries")
    # Store only positive successor probabilities, including for sparse shocks.
    a, j, h = np.nonzero(p)
    rows = a * z + j
    z0, z1 = np.nonzero(P)
    counts = np.bincount(z0, minlength=z)
    starts = counts.cumsum() - counts
    rep = counts[j]
    blocks = np.repeat(np.arange(len(rows)), rep)
    offsets = np.arange(len(blocks)) - (rep.cumsum() - rep)[blocks]
    next_z = z1[starts[j[blocks]] + offsets]
    vals = p[a, j, h][blocks] * P[j[blocks], next_z]
    dest = indices[a, j, h][blocks] * z + next_z
    T = csr_matrix((vals, (rows[blocks], dest)), shape=(n * z, n * z))
    T.eliminate_zeros()
    return T


def _table(fn, args, shape):
    try:
        v = fn(*args, xp=np)
        if np.iscomplexobj(v):
            raise ValueError("complex result")
        return np.broadcast_to(np.asarray(v, float), shape)
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ModelSpecError(f"error evaluating a categorical expression: {exc}") from exc


class _Grid:
    def __init__(self, c, params):
        self.c, self.params = c, params
        self.states = tuple(map(len, c.state_grids))
        draw = [s in c.categorical_laws for s in c.state_names]
        random_shape = [n if r else 1 for n, r in zip(self.states, draw)]
        choice_shape = [1 if r else n for n, r in zip(self.states, draw)]
        n, z, k = prod(self.states), len(c.P), prod(random_shape)
        nd = 1 if c.d_grid is None else len(c.d_grid)
        count = prod(choice_shape) * nd
        if n * z * k * count > 6_000_000 or n * z * k * (c.model._horizon or 1) > 10_000_000:
            raise ModelSpecError("categorical grid too large for the dense decision table")
        if n * k * np.count_nonzero(c.P) * (c.model._horizon or 1) > 10_000_000:
            raise ModelSpecError("categorical kernels across ages exceed 10 million entries")
        self.shape = (n, z, count)
        self.ds = np.repeat(np.arange(nd), prod(choice_shape))
        self.draw_index = np.unravel_index(np.arange(k), random_shape)
        chosen = np.unravel_index(np.arange(count) % prod(choice_shape), choice_shape)
        self.dest = np.ravel_multi_index(
            tuple(a[:, None] + b for a, b in zip(chosen, self.draw_index)), self.states
        )
        self.cur = _at_grid(c.state_grids, np.arange(n)[:, None, None])
        self.next = [g[v][None, None, :] for g, v in zip(c.state_grids, chosen)]
        self.shocks = _z_values(c)
        self.fixed = None

    def actions(self, u, age):
        c = self.c
        args = [] if c.d_grid is None else [c.d_grid[self.ds][None, None, :]]
        if u is not None:
            args.append(u)
        args += self.next + self.cur + self.shocks
        if age is not None:
            args.append(age)
        args += list(self.params.values())
        flow = _table(c.household, args, self.shape)
        valid = np.isfinite(flow)
        if np.any(np.isnan(flow) | np.isposinf(flow)):
            raise ModelSpecError("admissible categorical rewards must be finite")
        if not valid.any(axis=2).all():
            raise ModelSpecError("no feasible categorical action in at least one state")
        p = np.ones((*self.shape, self.dest.shape[1]))
        for i, name in enumerate(c.state_names):
            if name not in c.categorical_laws:
                continue
            row = np.stack([_table(fn, args, self.shape) for fn in c._law_functions[name]], axis=-1)
            row[~valid] = 0.0
            row[..., 0][~valid] = 1.0
            # Expressions such as 1-.8-.2 round just below zero. Only clip
            # boundary errors at machine precision after checking the row.
            eps = 8 * np.finfo(float).eps
            bad = (~np.isfinite(row) | (row < -eps) | (row > 1 + eps)).any(axis=-1)
            bad |= abs(row.sum(axis=-1) - 1.0) > 1.0e-12
            if np.any(bad):
                index = tuple(map(int, np.argwhere(bad)[0]))
                raise ModelSpecError(
                    f"categorical {name} at (state, shock, action) {index}: "
                    f"expected probabilities in [0, 1] summing to one, got {row[index]}"
                )
            np.clip(row, 0.0, 1.0, out=row)
            p *= (row / row.sum(axis=-1, keepdims=True))[..., self.draw_index[i]]
        return flow, p

    def improve(self, V, beta, age=None):
        c = self.c
        if age is None:
            # Stationary iteration uses a drift to retain small returns at high beta.
            change = np.empty_like(V)
            for j, row in enumerate(c.P):
                change[:, j] = (V - V[:, j, None]) @ row
            diff = (V.T[:, self.dest][None, ...] - V[..., None, None]) + change.T[:, self.dest][
                None, ...
            ]
        elif beta:
            # Next age's current-state entry can have arbitrary magnitude and
            # be unreachable. Subtracting it can erase the entire flow payoff.
            diff = (c.P @ V.T)[:, self.dest][None, ...]

        def score(u):
            if u is None and age is None and self.fixed is not None:
                flow, p = self.fixed
            else:
                flow, p = self.actions(u, age)
                if u is None and age is None:
                    self.fixed = flow, p
            q = flow + beta * np.einsum("szck,szck->szc", p, diff) if beta else flow
            if not np.isfinite(q.max(axis=-1)).all():
                raise RuntimeError("nonfinite categorical Bellman improvement")
            return q, flow, p

        control = None
        if c.model._continuous:
            _, left, right = c.model._continuous
            control = _maximize(lambda u: score(u)[0], self.shape, left, right)
        q, flow, p = score(control)
        idx = q.argmax(axis=2)
        a, z = np.indices(idx.shape)
        selected = a, z, idx
        prob, dst = p[selected], self.dest[idx]
        decision = _Decision(
            flow[selected],
            prob,
            dst,
            None if c.d_grid is None else self.ds[idx],
            None if control is None else control[selected],
            _joint(prob, dst, c.P),
            idx,
        )
        return q[selected], decision


def _maximize(score, shape, left, right):
    """Batched golden-section search on each unimodal conditional objective.

    Keep both bounds as candidates. A flat objective selects the lower bound.
    Bracketing all actions in parallel avoids a Python loop over states.
    """
    lo, hi = np.full(shape, left), np.full(shape, right)
    best, best_q = lo, score(lo)

    def keep(x, y):
        nonlocal best, best_q
        better = y > best_q
        best, best_q = np.where(better, x, best), np.where(better, y, best_q)

    keep(hi, score(hi))
    r = (np.sqrt(5.0) - 1.0) / 2
    x, y = r * lo + (1 - r) * hi, (1 - r) * lo + r * hi
    fx, fy = score(x), score(y)
    for _ in range(46):
        keep(x, fx)
        keep(y, fy)
        left_better = fx >= fy
        lo, hi = np.where(left_better, lo, x), np.where(left_better, y, hi)
        prev, fprev = np.where(left_better, x, y), np.where(left_better, fx, fy)
        new = np.where(left_better, r * lo + (1 - r) * hi, (1 - r) * lo + r * hi)
        val = score(new)
        x, y = np.where(left_better, new, prev), np.where(left_better, prev, new)
        fx, fy = np.where(left_better, val, fprev), np.where(left_better, fprev, val)
    keep(x, fx)
    keep(y, fy)
    return best


def _stationary(grid, method, tol, max_iter, howard):
    c = grid.c
    if not np.isfinite(tol) or tol <= 0:
        raise ModelSpecError("tol must be positive and finite")
    for key, value, minimum in (("max_iter", max_iter, 1), ("howard", howard, 0)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ModelSpecError(f"invalid {key} for categorical solver")
    beta = c.beta
    V = np.zeros(grid.shape[:2])
    q, active = grid.improve(V, beta)
    for it in range(1, max_iter + 1):
        if method == "policy_iteration":
            V, _, _ = _evaluate_sparse_policy(
                active.transition, active.flow, beta, np.full(len(c.P), 1.0 - beta)
            )
        else:
            V = V + (q - (1.0 - beta) * V)
            for _ in range(howard):
                V = active.flow + beta * (active.transition @ V.ravel()).reshape(V.shape)
        if not np.isfinite(V).all():
            raise RuntimeError("nonfinite categorical value")
        q, proposed = grid.improve(V, beta)
        residual = float(np.max(np.abs(q - (1.0 - beta) * V)))
        # Check the actually evaluated action too. A small residual can
        # accompany a change of policy at a switching point.
        matrix = active.transition.tocoo()
        delta = V.ravel()[matrix.col] - V.ravel()[matrix.row]
        drift = np.bincount(matrix.row, weights=matrix.data * delta, minlength=V.size).reshape(V.shape)
        incumbent = active.flow + beta * drift
        magnitude = np.maximum.reduce([np.abs(q), np.abs(active.flow), np.abs(incumbent)])
        noise = 64 * np.finfo(float).eps * magnitude
        same = proposed.indices == active.indices
        if active.control is not None:
            same &= proposed.control == active.control
        stable = np.all(same | (q - incumbent <= noise))
        gap = max(residual, float(np.max(np.abs(incumbent - (1.0 - beta) * V))))
        if stable and gap <= tol * value_unit(V):
            return _Solution(
                V,
                active.probability,
                active.destinations,
                active.policy_d,
                active.control,
                active.transition,
                it,
                bellman_residual=residual,
                value_error_bound=None if active.control is not None else residual / (1.0 - beta),
            )
        if stable and method == "policy_iteration" and active.control is None:
            raise RuntimeError("categorical policy iteration reached its precision limit")
        active = proposed
    raise RuntimeError(f"categorical {method} failed to converge in {max_iter} iterations")


def _finite(grid):
    c, shape = grid.c, grid.shape[:2]
    m = c.model
    J = m._horizon
    survival = np.ones(J) if m._survival is None else np.asarray(m._survival, float)
    if (
        survival.shape != (J,)
        or not np.isfinite(survival).all()
        or np.any((survival < 0) | (survival > 1))
    ):
        raise ModelSpecError("survival must have one probability per age")
    V = np.zeros((J + 1, *shape))
    offset = 0.0
    if m._terminal is not None:
        terminal = np.asarray(m._terminal, float)
        if terminal.shape != shape or not np.isfinite(terminal).all():
            raise ModelSpecError(f"terminal must be finite and have shape {shape}")
        # A constant bequest shifts levels only. Keep it out of action
        # comparisons so even a large common payoff leaves choices intact.
        if np.all(terminal == terminal.flat[0]):
            offset = float(terminal.flat[0])
        else:
            V[J] = terminal
    actions = []
    for j in reversed(range(J)):
        beta = c.beta * survival[j]
        V[j], act = grid.improve(V[j + 1], beta, age=j)
        if not np.isfinite(V[j]).all():
            raise RuntimeError("nonfinite categorical finite-horizon value")
        actions.append(act)
    actions.reverse()
    if offset:
        for j in reversed(range(J)):
            offset *= c.beta * survival[j]
            V[j] += offset
        if not np.isfinite(V[:-1]).all():
            raise RuntimeError("nonfinite categorical finite-horizon value")

    def stack(key):
        return np.stack([getattr(a, key) for a in actions])

    raw = _Solution(
        V[:-1],
        stack("probability"),
        stack("destinations"),
        None if c.d_grid is None else stack("policy_d"),
        None if m._continuous is None else stack("control"),
        tuple(a.transition for a in actions),
        J,
        horizon=J,
    )
    # Age-specific probabilities are conditional on survival. Mortality
    # only changes continuation values and cross-sectional cohort weights.
    mu = np.zeros_like(V[:-1])
    if m._newborns is None:
        mu[0, 0] = _z_stationary(c.P)
    else:
        start = np.asarray(m._newborns, float)
        if start.shape != shape or not np.isfinite(start.sum()) or start.sum() <= 0 or np.any(start < 0):
            raise ModelSpecError(f"newborns must have nonnegative finite mass and shape {shape}")
        mu[0] = start / start.sum()
    for j in range(J - 1):
        mu[j + 1] = (mu[j].ravel() @ actions[j].transition).reshape(shape)
    return DPSolution(c, raw, params=grid.params, distribution=mu)


def solve_categorical(c, method, tol, max_iter, howard, distribution, xtol, max_evals):
    """Fixed-price solution or a checked, single-price stationary equilibrium."""
    if (c.finite or c.model._prices) and not distribution:
        raise ModelSpecError("finite horizons and equilibria require distribution=True")
    if any(not np.isfinite(v).all() for v in c.model._params.values()):
        raise ModelSpecError("categorical parameters must be finite")
    if c.finite:
        return _finite(_Grid(c, c.param_values()))

    def solve(prices):
        params = c.param_values(prices)
        raw = _stationary(_Grid(c, params), method, tol, max_iter, howard)
        mu, aggs = None, {}
        if distribution:
            initial = np.full(raw.V.size, 1.0 / raw.V.size)
            mass = _limiting_distribution(raw.transition, initial)
            if np.max(np.abs(mass @ raw.transition - mass)) > 1.0e-11:
                raise RuntimeError("categorical stationary mass check failed")
            mu = mass.reshape(raw.V.shape)
            for key, fn in c._agg_fns.items():
                v = evaluate(c, fn, raw, params, None)
                aggs[key] = float(mu[mu > 0] @ v[mu > 0])
                if not np.isfinite(aggs[key]):
                    raise ModelSpecError(f"nonfinite aggregate {key!r} on the stationary support")
        return DPSolution(
            c, raw, params=params, distribution=mu, aggregates=aggs, method=method, prices=prices
        )

    if not c.model._prices:
        return solve({})
    ((key, (lo, hi)),) = c.model._prices.items()
    if not np.isfinite([lo, hi, xtol]).all() or xtol <= 0:
        raise ModelSpecError("categorical price requires a finite bracket and positive xtol")

    def balance(sol):
        return float(c._clear_fn(*sol.aggregates.values(), *sol.params.values(), xp=np))

    result, report = brentq(
        lambda price: balance(solve({key: price})),
        lo,
        hi,
        xtol=xtol,
        maxiter=max_evals,
        full_output=True,
    )
    sol = solve({key: result})
    gap = balance(sol)
    if not np.isfinite(gap) or abs(gap) > max(xtol, 10 * tol):
        raise RuntimeError(
            f"price did not clear the market (residual {gap:.3g}). Check for a policy jump."
        )
    sol.equilibrium = EquilibriumResult(result, gap, sol.raw, sol.distribution, c, report.function_calls)
    return sol

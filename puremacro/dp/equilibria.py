"""Stationary price equilibria of binary decisions in a two-state economy.

For fixed policies, invariant populations are price independent and clearing
is affine. At indifference mix *occupation measures*. Averaging the policies
themselves with the same weights generally fails to clear the market.
"""
from __future__ import annotations

from puremacro._quality import SolutionQuality

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._expr import ModelSpecError, parse
from .model import Model

__all__ = ["EquilibriumSet", "StationaryEquilibrium", "enumerate_equilibria"]


@dataclass(frozen=True)
class StationaryEquilibrium:
    """A verified policy at one clearing price. Rows follow the binary state grid."""
    price: float
    distribution: tuple[float, float]
    action_probabilities: tuple[tuple[float, float], tuple[float, float]]
    values: tuple[float, float]
    aggregates: dict[str, float]
    clearing_residual: float
    bellman_residual: float

    @property
    def mixed(self) -> bool:
        return any(min(row) > 0 for row in self.action_probabilities)


@dataclass(frozen=True)
class EquilibriumSet(SolutionQuality):
    """Isolated symmetric stationary equilibria inside the model's price bracket."""
    price_name: str
    actions: tuple[float, float]
    ties: str
    equilibria: tuple[StationaryEquilibrium, ...]

    def to_frame(self) -> pd.DataFrame:
        """Prices and named aggregates. Full conditional probabilities stay on each result."""
        return pd.DataFrame([{self.price_name: e.price, **e.aggregates} for e in self.equilibria])

    def summary(self) -> str:
        heading = f"{len(self.equilibria)} stationary equilibria (ties={self.ties})"
        if not self.equilibria:
            return heading + f" in the declared {self.price_name} bracket"
        return heading + "\n" + self.to_frame().to_string(index=False)


def _require_affine(c, node, names: set[str], label: str) -> None:
    """Prove affine dependence, including local aliases, before interpolating."""
    from puremacro.dsge._ast import BinOp, Param, UnaryOp

    aliases = dict(c.locals)
    cache: dict[str, bool] = {}

    def depends(expr) -> bool:
        if not any(s in names for s, _ in c._deps(expr)):
            return False
        if isinstance(expr, Param):
            if expr.name not in aliases:
                return True
            if expr.name not in cache:
                cache[expr.name] = depends(aliases[expr.name])
            return cache[expr.name]
        if isinstance(expr, UnaryOp) and expr.op in {"+", "-"}:
            return depends(expr.expr)
        if isinstance(expr, BinOp):
            left, right = depends(expr.left), depends(expr.right)
            if expr.op in {"+", "-"} or (expr.op == "*" and not (left and right)):
                return True
            if expr.op == "/" and not right:
                return True
        raise ModelSpecError(f"{label} must be affine in {sorted(names)}")

    depends(node)


def _validate(c) -> None:
    m = c.model
    if (not m._bernoulli or not m._prices or m._shocks or m._functions
            or len(c.d_grid) != 2):
        raise ModelSpecError("enumeration needs one Bernoulli state, two actions, one price, "
                             "no other shocks and no custom functions")
    name, bounds = next(iter(m._prices.items()))
    if not np.isfinite(bounds).all():
        raise ModelSpecError("enumeration requires finite price bounds")
    law = parse(next(iter(m._bernoulli.values())), c.state_names + [m._discrete[0]])
    for expr in [law, *c.constraints, *c.aggregates.values()]:
        if (name, 0) in c._deps(expr):
            raise ModelSpecError("transitions, constraints and aggregate definitions must be price independent")
    _require_affine(c, c.reward, {name}, "reward")
    clear = parse(m._clear)
    _require_affine(c, clear, {name}, "clearing residual")
    _require_affine(c, clear, set(c.aggregates), "clearing residual")


def _root(a: float, b: float, label: str) -> float | None:
    """Fraction along the segment where the interpolated scalar vanishes."""
    if not np.isfinite([a, b]).all():
        raise ModelSpecError(f"nonfinite {label} endpoints")
    if a == b == 0.:
        raise ModelSpecError(f"{label} does not identify an isolated solution")
    if a == 0.:
        return 0.
    if b == 0.:
        return 1.
    if (a > 0) == (b > 0):
        return None
    scale = max(abs(a), abs(b))
    return float((a/scale)/(a/scale-b/scale))


def enumerate_equilibria(model: Model, *, ties: str = "pure",
                         method: str = "policy_iteration") -> EquilibriumSet:
    """Check each pure policy by evaluation and greedy improvement.

    Use ties="mix" to also solve for interior randomization. Exactly one
    state must have two feasible actions and the other a single action.
    The chain must be irreducible under both policies. Price-dependent
    feasibility, non-affine objectives in price, and non-isolated roots are
    unsupported. The scalar clearing condition may contain price × aggregate.
    """
    from ._stochastic import bernoulli_kernel

    if ties not in ("mix", "pure") or method != "policy_iteration":
        raise ModelSpecError("enumeration requires policy_iteration and ties='pure' or 'mix'")
    c = model.check()
    _validate(c)
    name, (lo, hi) = next(iter(c.model._prices.items()))

    def kernel(price):
        return bernoulli_kernel(c, prices={name: price})

    start, end = kernel(lo), kernel(hi)
    feasible = np.isfinite(start.reward[:, 0])
    if not np.array_equal(feasible, np.isfinite(end.reward[:, 0])):
        raise ModelSpecError("price changes the feasible action set")
    if sorted(feasible.sum(axis=1)) != [1, 2]:
        raise ModelSpecError("one state must have two feasible actions and the other exactly one")
    i = int(np.argmax(feasible.sum(axis=1)))
    j = 1-i
    forced = int(np.argmax(feasible[j]))
    p = start.probability[:, 0]
    # q is the chance of leaving the decision state, h that of returning.
    q = p[i] if i == 0 else 1.-p[i]
    h = (1.-p[j, forced]) if i == 0 else p[j, forced]
    if h <= 0 or np.any(q <= 0):
        raise ModelSpecError("each policy must have an irreducible transition matrix")
    measures = np.zeros((2, 2, 2))
    for d in (0, 1):
        measures[d, i, d] = h/(h+q[d])
        measures[d, j, forced] = q[d]/(h+q[d])

    tables = {key: start.aggregate(key)[:, 0] for key in c.aggregates}
    if any(not np.isfinite(table).all() for table in tables.values()):
        raise ModelSpecError("nonfinite aggregate under a feasible action")

    def aggregates(mass):
        return {key: float(np.sum(mass * table)) for key, table in tables.items()}

    def clearing(price, mass):
        params = c.param_values({name: price})
        return float(c._clear_fn(*aggregates(mass).values(), *params.values(), xp=np))

    def advantage(k):
        # Signed gain from action 1 vs 0 evaluated at policy 0. Eliminate
        # the value level to avoid cancellation when beta is near one.
        r = k.reward[:, 0]
        gap = (r[j, forced] - r[i, 0]) / ((1.-c.beta) + c.beta*(q[0]+h))
        current = r[i, 1]-r[i, 0]
        future = c.beta*(q[1]-q[0])*gap
        delta = float(current+future)
        if not np.isfinite(delta):
            raise ModelSpecError("nonfinite action advantage")
        # At a switch an exact tie can round a few ulps to either side.
        # Scale by the cancelling terms so a change of payoff units is harmless.
        noise = 32*np.finfo(float).eps*max(abs(current), abs(future))
        return 0. if abs(delta) <= noise else delta

    results: list[StationaryEquilibrium] = []

    def accept(price: float, mass: np.ndarray) -> None:
        k = kernel(price)
        mu = mass.sum(axis=1)
        strategy = mass / mu[:, None]
        prob = np.sum(strategy * k.probability[:, 0], axis=1)
        transition = np.column_stack((1.-prob, prob))
        r = k.reward[:, 0]
        flow = np.sum(strategy * np.where(feasible, r, 0.), axis=1)
        # Evaluate the level and spread separately for persistent discounting.
        spread = (flow[1]-flow[0]) / ((1.-c.beta)+c.beta*(prob[0]+(1.-prob[1])))
        level = (flow[0]+c.beta*prob[0]*spread)/(1.-c.beta)
        values = np.array([level, level+spread])
        gaps = k.gaps(values[:, None], c.beta)[1][:, 0]
        used = strategy > 0
        residual = float(np.max(np.abs(gaps.max(axis=1))))
        error = float(np.max(np.abs(gaps[used])))
        balance = clearing(price, mass)
        scale = max(abs(clearing(price, pure)) for pure in measures)
        if (not np.isfinite([residual, error, balance, scale, *values]).all()
                or max(residual, error) > 1e-10 * max(1., np.max(np.abs(flow)))
                or abs(balance) > 1e-11 * max(1., scale)
                or np.max(np.abs(mu @ transition-mu)) > 1e-12
                or abs(float(mu.sum())-1.) > 1e-12):
            raise RuntimeError("equilibrium failed independent policy, distribution or market checks")
        offset = c.value_offset(k._params)
        if offset is not None:
            values = values + float(offset[0])
        results.append(StationaryEquilibrium(
            float(price), (float(mu[0]), float(mu[1])),
            (tuple(strategy[0]), tuple(strategy[1])), (float(values[0]), float(values[1])),
            aggregates(mass), balance, residual))

    left, right = advantage(start), advantage(end)
    indifferent_pure = 0
    for d, pure in enumerate(measures):
        t = _root(clearing(lo, pure), clearing(hi, pure), "pure-policy clearing")
        if t is None:
            continue
        price = (1.-t)*lo+t*hi
        # Evaluate the affine gain in bracket coordinates. When the flow
        # itself vanishes at indifference, evaluating it only at the rounded
        # clearing price loses the scale of the two cancelling endpoint terms.
        a, b = (1.-t)*left, t*right
        delta = a+b
        if abs(delta) <= 32*np.finfo(float).eps*max(abs(a), abs(b)):
            delta = 0.
        if (1-2*d)*delta <= 0:
            accept(price, pure)
            indifferent_pure += int(delta == 0.)

    if ties == "mix":
        t = _root(left, right, "indifference price")
        if indifferent_pure == 2:
            raise ModelSpecError("indifference does not identify an isolated mixture")
        # With one indifferent pure equilibrium the only clearing occupation
        # measure at the switch is already listed. Avoid a duplicate tiny mix.
        if t is not None and indifferent_pure == 0:
            price = (1.-t)*lo + t*hi
            weight = _root(clearing(price, measures[0]), clearing(price, measures[1]), "mixture")
            if weight is not None and 0. < weight < 1.:
                accept(price, (1.-weight)*measures[0] + weight*measures[1])
    ordered = tuple(sorted(results, key=lambda eq: eq.price))
    return EquilibriumSet(name, tuple(c.d_grid), ties, ordered)

"""Compare first decision dates across nested finite-horizon VFI grids."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from puremacro.vfi.distribution import push_distribution

from ._expr import ModelSpecError
from .modfile import load_mod

__all__ = ["refine_decision"]


def _lift(shape: tuple, axis: int, factor: int) -> np.ndarray:
    """Location of every old endogenous cell in the new Cartesian grid."""
    indices = list(np.unravel_index(np.arange(np.prod(shape)), shape))
    indices[axis] = indices[axis]*factor
    target = list(shape)
    target[axis] = (shape[axis]-1)*factor+1
    return np.ravel_multi_index(tuple(indices), tuple(target))


def _changed_share(old, new, mapping, survival, P) -> float:
    # Evolve paired states under the same exogenous draw and survival event.
    # After either first event, whether they differ is already determined.
    before, after = old[0], new[0]
    old_plan, new_plan = old[1], new[1]
    mu = old[2]
    pairs = {(a, mapping[a], z): float(mu[a,z]) for a,z in zip(*np.nonzero(mu))}
    changed = 0.
    successors = [np.flatnonzero(row) for row in P]
    for age, prob_alive in enumerate(survival):
        following: dict[tuple[int, int, int], float] = defaultdict(float)
        for (a,b,z), mass in pairs.items():
            first, second = before[age,a,z], after[age,b,z]
            if first != second:
                changed += mass
            elif not first and prob_alive and age+1 < len(survival):
                ap, bp = old_plan[age,a,z], new_plan[age,b,z]
                for zp in successors[z]:
                    following[ap,bp,zp] += mass*prob_alive*P[z,zp]
        pairs = following
    if not 0 <= changed <= 1.+1e-12:
        raise RuntimeError("paired decision histories failed the population mass check")
    return min(1., float(changed))


def refine_decision(source: str | Path, *, state: str, event: str, nodes: Sequence[int],
                    params: Mapping[str, Any] | None = None,
                    max_entries: int = 50_000_000) -> pd.DataFrame:
    """Re-solve one finite VFI declaration, subdividing each original grid cell.

    The first node count must be the declared count. Each next grid subdivides
    every previous interval equally. The event is a binary policy expression.
    First dates are one-based, while the expression variable age starts at zero.
    Changed share compares adjacent grids under identical initial conditions,
    survival and shock histories, including paths where the event never occurs.
    max_entries limits the number of dense return entries per age, not bytes.
    """
    model = load_mod(source, params=params)
    if model._categorical:
        raise ModelSpecError("paired refinement currently requires deterministic endogenous transitions")
    opts = model._mod_options
    if (model._horizon is None or model._drift or model._prices
            or opts.get("method", "vfi") != "vfi" or opts.get("backend", "numpy") != "numpy"):
        raise ModelSpecError("decision refinement requires finite-horizon NumPy VFI at fixed prices")
    if model._terminal is not None:
        raise ModelSpecError("a supplied terminal array lacks values at new nodes")
    if not isinstance(max_entries, int) or isinstance(max_entries, bool) or max_entries <= 0:
        raise ModelSpecError("max_entries must be a positive integer")
    c = model.check()
    if state not in c.state_names:
        raise ModelSpecError(f"unknown state {state!r}")
    axis = c.state_names.index(state)
    grid = np.asarray(c.state_grids[axis])
    if len(nodes) < 2:
        raise ModelSpecError("supply at least two grid sizes")
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) for n in nodes):
        raise ModelSpecError("node counts must be integers")
    counts = [int(n) for n in nodes]
    if counts[0] != grid.size or any(n >= m for n,m in zip(counts, counts[1:])):
        raise ModelSpecError("node counts must be increasing from the declared grid size")
    if any((m-1) % (n-1) for n,m in zip(counts, counts[1:])):
        raise ModelSpecError("each refinement must be nested, with an integer subdivision factor")
    size = counts[-1]
    for k,g in enumerate(c.state_grids):
        if k != axis:
            size *= len(g)
    entries = size**2 * len(c.P) * (1 if c.d_grid is None else len(c.d_grid))
    if entries > max_entries:
        raise ModelSpecError(f"finest VFI grid needs {entries} return entries per age, above max_entries")
    P = c.P
    if (not np.isfinite(P).all() or np.any(P < 0) or
            not np.allclose(P.sum(axis=1), 1., rtol=0., atol=1e-13)):
        raise ModelSpecError("invalid shock transition matrix")
    J = model._horizon
    survival = np.ones(J) if model._survival is None else np.asarray(model._survival)
    previous = None
    records = []
    current = deepcopy(model)
    for n in counts:
        if previous is not None:
            old_grid = current._states[axis][1]
            factor = (n-1)//(len(old_grid)-1)
            mapping = _lift(tuple(len(g) for _,g in current._states), axis, factor)
            refined = np.interp(np.arange(n)/factor, np.arange(len(old_grid)), old_grid)
            refined[::factor] = old_grid
            if not np.all(np.diff(refined) > 0):
                raise ModelSpecError("refinement produced indistinguishable grid points")
            current._states[axis] = (state, refined)
            newborns = np.zeros((len(mapping)*n//len(old_grid), len(P)))
            newborns[mapping] = previous[2]
            current._newborns = newborns
        elif current._newborns is not None:
            initial = np.asarray(current._newborns, dtype=float)
            if (not np.isfinite(initial).all() or np.any(initial < 0) or
                    not 0 < initial.sum() < np.inf):
                raise ModelSpecError("invalid newborn distribution")
        sol = current.solve(method="vfi")
        events = sol.policy(event)
        if not np.isin(events, [0,1]).all():
            raise ModelSpecError("event must be a binary expression")
        hit = events.astype(bool)
        initial = sol.distribution[0]
        if (not np.isfinite(initial).all() or np.any(initial < 0.) or
                abs(float(initial.sum())-1.) > 1e-12):
            raise ModelSpecError("invalid initial population, supply explicit newborns")
        remaining = initial.copy()
        mass = np.zeros(J)
        no_event = 0.
        plan = sol.raw.policy_aprime
        for age in range(J):
            mass[age] = remaining[hit[age]].sum()
            remaining[hit[age]] = 0.
            if age+1 < J:
                no_event += float(remaining.sum())*(1.-survival[age])
                remaining = survival[age]*push_distribution(remaining, plan[age], P)
            else:
                no_event += float(remaining.sum())
        total = float(mass.sum())
        if abs(total + no_event - 1) > 1e-12:
            raise RuntimeError("first-event distribution failed the population mass check")
        result = (hit, plan, initial)
        changed = np.nan if previous is None else _changed_share(previous, result, mapping, survival, P)
        records.append(dict(nodes=n, initial_value=float(np.sum(initial*sol.V[0])),
                            first_event_mass=tuple(mass), event_probability=total,
                            no_event_probability=no_event,
                            mean_period_given_event=float(np.arange(1,J+1)@mass/total) if total else np.nan,
                            changed_share=changed))
        previous = result
    return pd.DataFrame(records)

"""Differentiate stationary finite-state policy and equilibrium equations.

Automatic differentiation follows the calibrated model and the support of
the optimal policy. It never differentiates the iteration count, a discrete
argmax at a tie or a search algorithm for market-clearing prices.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from puremacro._autodiff import DualArray

from ._expr import ModelSpecError, parse
from ._sensitivity_control import best_response, check_control
from ._sensitivity_expr import Environment, calibrate, level, tangent
from .equilibria import enumerate_equilibria
from .model import _matches_grid_transition
from .modfile import load_mod

__all__ = ["DPSensitivity", "differentiate_mod"]


@dataclass(frozen=True)
class DPSensitivity:
    """Levels and local derivatives in model units, on one policy support.

    Rows include price and aggregate names, E[V], V[i], mu[i] and pi[i,a].
    Continuous-control levels are reported as u[i].
    The decomposition applies to aggregates and E[V]. Columns are calibrated
    inputs in the requested order. The condition number refers to the unscaled
    implicit equations. The residual is the largest absolute error across
    primal equations and their total derivatives.
    """

    levels: pd.Series
    jacobian: pd.DataFrame
    within_state: pd.DataFrame
    composition: pd.DataFrame
    mixed: bool
    condition_number: float
    residual: float
    policy_gap: float


def _baseline(model, branch, n, actions, free):
    options = dict(model._mod_options)
    if "equilibria" in options:
        result = enumerate_equilibria(model, ties=options.get("ties", "pure"))
        count = len(result.equilibria)
        if not count:
            raise ModelSpecError("no equilibrium in the supplied bracket")
        if branch is None and count == 1:
            branch = 0
        if (not isinstance(branch, (int, np.integer)) or isinstance(branch, (bool, np.bool_))
                or not 0 <= branch < count):
            raise ModelSpecError(f"select equilibrium=0 through {count-1} in ascending price order")
        eq = result.equilibria[branch]
        return (np.array(eq.values), np.array(eq.distribution), np.array(eq.action_probabilities),
                {result.price_name: eq.price}, eq.aggregates, None)
    if branch is not None:
        raise ModelSpecError("equilibrium index requires equilibria=enumerate")
    options["distribution"] = True
    sol = model.solve(**options)
    strategy = np.zeros((n, actions))
    d = sol.raw.policy_d
    indices = np.zeros(n, dtype=int) if d is None else d.ravel()
    if free:
        indices = indices*len(model._states[0][1]) + sol.raw.policy_aprime.ravel()
    strategy[np.arange(n), indices] = 1.
    control = sol.raw.control.ravel() if model._continuous else None
    return sol.V.ravel(), sol.distribution.ravel(), strategy, sol.prices, sol.aggregates, control


def _law(c, probability, env, chosen, width):
    """Finite successor probabilities prior to the exogenous draw."""
    if probability is not None:
        success = env(probability)
        probs = [1.-success, success]
    elif c.model._categorical:
        probs = [env(expr) for expr in c.categorical_laws[c.state_names[0]]]
        total = sum(probs)
        if abs(level(total)-1.) > 1.e-12 or np.any(np.abs(tangent(total, width)) > 1.e-12):
            raise ModelSpecError("categorical probability derivatives must sum to zero")
        probs = [p/total for p in probs]
    else:
        return [(chosen, 1.)]
    for p in probs:
        if not 0. <= level(p) <= 1.:
            raise ModelSpecError("probability out of bounds")
        if level(p) in (0., 1.) and np.any(tangent(p, width) != 0.):
            raise ModelSpecError("a probability is on a moving support boundary")
    return [(i, p) for i, p in enumerate(probs) if level(p) > 0.]


def _equations(c, parameters, V, masses, strategy, mix, free, zero):
    """Build dual residuals for a fixed support and the original market equation."""
    model = c.model
    state = c.state_names[0]
    grid = c.state_grids[0]
    nz = len(c.P)
    beta = parameters[model._beta]
    observed = [z.ravel() for z in np.meshgrid(*c.z_grids, indexing="ij")]
    probability = None
    if model._bernoulli:
        probability = parse(model._bernoulli[state], [state, *c.shock_names, model._discrete[0]])

    incoming = [zero]*len(V)
    bellman = []
    indifference = []
    moments = {key: [] for key in c.aggregates}
    output = {}
    policy_gap = np.inf
    for i, row in enumerate(strategy):
        ix, z = divmod(i, nz)
        current = dict(parameters)
        current[state, 0] = float(grid[ix])
        for shock, values in zip(c.shock_names, observed):
            current[shock, 0] = float(values[z])
        chosen_gap = zero
        at_state = dict.fromkeys(c.aggregates, zero)
        used = []
        for a, share in enumerate(row):
            weight = share
            if mix is not None and np.count_nonzero(row) > 1:
                weight = mix if a == 1 else 1.-mix
            output[f"pi[{i},{a}]"] = weight
            action, target = divmod(a, len(grid)) if free else (a, None)
            inputs = current.copy()
            if model._discrete:
                inputs[model._discrete[0], 0] = float(c.d_grid[action])
            if c.transition_laws:
                target_value = Environment(c, inputs.copy())(c.transition_laws[state])
                if isinstance(target_value, DualArray):
                    raise ModelSpecError("a moving deterministic transition cannot be differentiated on a fixed grid")
                hit = np.flatnonzero(_matches_grid_transition(grid, target_value, grid, np))
                if not len(hit):
                    continue
                target = int(hit[0])
            if target is not None:
                inputs[state, 1] = float(grid[target])
            env = Environment(c, inputs.copy())
            if not all(env(expr) for expr in c.constraints):
                if share:
                    raise ModelSpecError("a policy action violates a constraint")
                continue
            if model._continuous:
                u = best_response(c, inputs, V, i, beta, share)
                inputs[model._continuous[0], 0] = u
                env = Environment(c, inputs.copy())
                if share:
                    output[f"u[{i}]"] = u
            law = _law(c, probability, env, target, zero.n_params)
            # Compute Q-V using expected changes to avoid subtracting two large levels.
            gap = env(c.reward) - (1.-beta)*V[i]
            for j, p in law:
                for zp in np.flatnonzero(c.P[z]):
                    nxt = j*nz+zp
                    chance = p*c.P[z, zp]
                    gap = gap + beta*chance*(V[nxt]-V[i])
                    if share:
                        incoming[nxt] = incoming[nxt] + masses[i]*weight*chance
                if share and c.aggregates:
                    future = Environment(c, {**inputs, (state, 1): float(grid[j])})
                    for name, expr in c.aggregates.items():
                        at_state[name] = at_state[name] + weight*p*future(expr)
            if share:
                used.append(gap)
                chosen_gap = chosen_gap + weight*gap
            else:
                policy_gap = min(policy_gap, -level(gap))
        if not used:
            raise ModelSpecError("no supported action at current state")
        bellman.append(chosen_gap)
        if len(used) == 2:
            indifference.append(used[1]-used[0])
        for name, value in at_state.items():
            moments[name].append(value)
    # Drop one redundant stationarity row and impose population normalization.
    stationarity = [m-inflow for m, inflow in zip(masses, incoming)]
    equations = bellman + stationarity[:-1] + [sum(masses)-1.]
    means = {name: sum(m*v for m, v in zip(masses, values)) for name, values in moments.items()}
    if model._prices:
        equations.append(Environment(c, {**parameters, **means})(parse(model._clear)))
    equations.extend(indifference)
    moments["E[V]"] = V
    means["E[V]"] = sum(m*v for m, v in zip(masses, V))
    return equations, stationarity[-1], means, moments, output, policy_gap


def _differentiate(c, names, overrides, branch):
    model = c.model
    n = len(c.state_grids[0])*len(c.P)
    free = not (model._bernoulli or model._categorical or model._transitions)
    actions = 1 if c.d_grid is None else len(c.d_grid)
    if free:
        actions *= len(c.state_grids[0])
    if n > 256 or n*actions > 65536 or len(names) > 64:
        raise ModelSpecError("dense sensitivity limits: 256 state cells, 65536 state-action pairs, 64 parameters")
    if not np.allclose(c.P.sum(axis=1), 1., rtol=0., atol=1.e-12):
        raise ModelSpecError("exogenous transition probabilities must sum to one")
    if model._continuous:
        check_control(c)
    values, mu, strategy, prices, aggregates, control = _baseline(model, branch, n, actions, free)
    mixed = np.flatnonzero(np.count_nonzero(strategy, axis=1) > 1)
    size = 2*n + len(prices) + len(mixed)
    width = size + len(names)
    eye = np.eye(width)
    zero = DualArray(0., np.zeros(width))
    parameters = calibrate(model, dict(zip(names, eye[size:])), overrides)
    V = [DualArray(v, eye[i]) for i, v in enumerate(values)]
    masses = [DualArray(v, eye[n+i]) for i, v in enumerate(mu)]
    output = {}
    for name, price in prices.items():
        lo, hi = model._prices[name]
        if min(price-lo, hi-price) <= 1.e-10*max(1., abs(price)):
            raise ModelSpecError("equilibrium price is at a bracket boundary")
        output[name] = parameters[name] = DualArray(price, eye[2*n])
    mix = None
    if mixed.size:
        share = strategy[mixed[0], 1]
        if min(share, 1.-share) <= 1.e-9:
            raise ModelSpecError("a mixed equilibrium is at a support boundary")
        mix = DualArray(share, eye[size-1])
    F, omitted, means, moments, policies, gap = _equations(c, parameters, V, masses, strategy, mix, free, zero)
    if control is not None and not np.allclose([level(policies[f"u[{i}]"]) for i in range(n)],
                                               control, rtol=1.e-6, atol=1.e-7):
        raise ModelSpecError("continuous policy differs from the recovered optimum. Tighten the solve tolerance.")
    tol = 1.e-7 if control is not None else 1.e-10
    if any(not np.isclose(level(means[k]), val, rtol=tol, atol=tol)
           for k, val in aggregates.items()):
        raise ModelSpecError("aggregate reconstruction failed")
    primal = max(abs(level(eq)) for eq in [*F, omitted])
    if not np.isfinite(primal) or primal > 1.e-7:
        raise ModelSpecError("stationary equations have large residuals. Tighten the solve tolerance.")
    # A computed tie may be hidden by household solver tolerance.
    if gap <= max(1.e-9, 4.*primal/(1.-c.beta)):
        raise ModelSpecError("policy tie or near-switch. Re-solve on each side of the parameter.")
    derivatives = np.stack([tangent(eq, width) for eq in F])
    J = derivatives[:, :size]
    if not np.all(np.isfinite(derivatives)):
        raise ModelSpecError("nonfinite sensitivity system")
    condition = float(np.linalg.cond(J))
    if not np.isfinite(condition) or condition > 1.e10:
        raise ModelSpecError("singular or ill-conditioned system. Check stationary uniqueness and price identification.")
    # Stack dz/dtheta over dtheta/dtheta, then differentiate each output once.
    direction = np.vstack((np.linalg.solve(J, -derivatives[:, size:]), np.eye(len(names))))
    residual = max(primal, float(np.max(np.abs(derivatives @ direction))),
                   float(np.max(np.abs(tangent(omitted, width) @ direction))))
    if residual > 1.e-7 or not np.isfinite(residual):
        raise ModelSpecError("linearized equations failed the residual check")
    output.update(means)
    output.update({f"V[{i}]": v for i, v in enumerate(V)})
    output.update({f"mu[{i}]": m for i, m in enumerate(masses)})
    output.update(policies)
    levels = pd.Series({k: level(v) for k, v in output.items()}, name="level")
    # Pure policy probabilities are constant. Avoid a dense tangent for every action.
    gradients = np.zeros((len(output), len(names)))
    active = {i: v.der for i, v in enumerate(output.values()) if isinstance(v, DualArray)}
    if active:
        gradients[list(active)] = np.stack(list(active.values())) @ direction
    if not np.isfinite(gradients).all() or not np.isfinite(levels).all():
        raise ModelSpecError("nonfinite sensitivity output")
    jacobian = pd.DataFrame(gradients, index=levels.index, columns=names)
    composition = pd.DataFrame(
        np.array([[level(v) for v in row] for row in moments.values()]) @ direction[n:2*n],
        index=list(moments), columns=names)
    within = jacobian.loc[list(moments)] - composition
    return DPSensitivity(levels, jacobian, within, composition, mix is not None, condition, residual, float(gap))


def differentiate_mod(source: str | Path, *, wrt: str | Sequence[str],
                      params: Mapping[str, Any] | None = None, equilibrium: int | None = None) -> DPSensitivity:
    """Solve and differentiate one isolated stationary finite-grid equilibrium.

    Supply file text or a path and one or more scalar calibration names.
    For enumerated models, use the zero-based index in ascending price order.
    Recalibration propagates through dependent assignments unless overridden.
    Pure policies require strict optimality. Interior mixing adds an
    indifference equation and a conditional randomization probability.

    Supports one endogenous finite grid with free, deterministic, Bernoulli
    or categorical transitions and fixed exogenous chains. Categorical models
    may add one continuous control with a strictly concave quadratic payoff
    and affine probabilities. Interior controls and strict bounds are supported.
    The dense system is limited to 256 state cells and 65536 state-action pairs.
    Only smooth points of the selected branch are meaningful.
    """
    names = (wrt,) if isinstance(wrt, str) else tuple(wrt)
    if (not names or not all(isinstance(name, str) for name in names)
            or len(set(names)) != len(names)):
        raise ModelSpecError("wrt must specify nonempty, unique parameter names")
    model = load_mod(source, params=params)
    unknown = set(names) - model._params.keys()
    if unknown:
        raise ModelSpecError(f"unknown sensitivity parameters {sorted(unknown)}")
    if (len(model._states) != 1 or model._horizon is not None
            or model._drift or model._taste is not None or model._mod_options.get("backend", "numpy") != "numpy"
            or model._mod_options.get("method", "vfi") not in ("vfi", "policy_iteration")):
        raise ModelSpecError("sensitivities require stationary NumPy VFI or policy iteration, one state grid "
                             "and discrete or supported quadratic actions")
    c = model.check()
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            return _differentiate(c, names, params or {}, equilibrium)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ModelSpecError(f"ill-defined derivative in stationary model: {exc}") from exc

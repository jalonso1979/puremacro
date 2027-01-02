"""Stationary sequence-space derivatives for declared one-asset economies.

Auclert, Bardóczy, Rognlie and Straub (2021), Econometrica, section 3.
Household news is indexed by the date at which prices actually change.
A dated model input may move several price dates, including a lag or lead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from puremacro.vfi.continuous_distribution import build_continuous_transition_matrix
from puremacro.vfi.distribution import lottery_push

from ._economy_spec import _number
from .economy import _AggregateValues
from .economy_jacobian import (
    EconomyJacobian, _check_households, _frame_index, _linear_solve, _names,
)


def _expectations(model, ss, horizon, mu):
    """Stack E[y(a_t,z_t) | a_0,z_0,type] for each stationary aggregate."""
    x = ss.levels[list(model.unknowns)].to_numpy()[None]
    env, y = model._prices(x, model.inputs)
    wage = None
    if model.labor:
        y, wage = y
    saving = model._typed(ss.savings)
    hours = None if ss.hours is None else model._typed(ss.hours)[None]
    scope = model._aggregate_scope(env, y, model._typed(ss.consumption)[None],
                                   saving[None], hours, wage)
    values = np.column_stack([
        np.broadcast_to(fn(scope), (1, *mu.shape)).ravel() for fn in model._aggregates.values()
    ])
    transition = sparse.block_diag([
        build_continuous_transition_matrix(s, model.assets, model.P, model.efficiency)
        for s in saving
    ], format="csr")
    expected = np.empty((horizon - 1, *values.shape))
    for t in range(horizon - 1):
        expected[t] = values
        values = transition @ values
    return expected


def _news(model, ss, mu, env, income):
    """Impact at a fixed distribution and the separate one-step mass change."""
    y, c, savings, hours, wage = model._backward(env, income, ss)
    mass = np.broadcast_to(mu, c.shape)
    _check_households(model, (env, None, mass, c, savings, hours, wage, y), ss)
    scope = model._aggregate_scope(env, y, c, savings, hours, wage)
    direct = np.column_stack([
        np.sum(mass * fn(scope), axis=(1, 2, 3)) for fn in model._aggregates.values()
    ])
    pushed = np.empty_like(savings)
    for t in range(len(savings)):
        for i, law in enumerate(mu):
            pushed[t, i] = lottery_push(law, savings[t, i], model.assets, model.P)
    return direct[::-1], pushed.reshape(len(savings), -1)[::-1]


def _accumulate(delta, expected):
    direct, distribution = delta
    T, n = direct.shape
    responses = np.empty((n, T, T))
    for i, matrix in enumerate(responses):
        matrix[0] = direct[:, i]
        matrix[1:] = np.ascontiguousarray(expected[:, :, i]) @ distribution.T
        # J[t,s] = F[t,s] + J[t-1,s-1], including all earlier news.
        for t in range(1, T):
            matrix[t, 1:] += matrix[t - 1, :-1]
    return responses


def _impulse(model, ss, name, size):
    """One input or unknown at the center of a three-date stationary path."""
    x = np.tile(ss.levels[list(model.unknowns)].to_numpy(), (3, 1))
    inputs = {k: np.full(3, v, dtype=float) for k, v in model.inputs.items()}
    if name in inputs:
        inputs[name][1] += size
    else:
        x[1, list(model.unknowns).index(name)] += size
    env, income = model._prices(x, inputs, endpoints=(ss.levels, ss.levels))
    return env, (income if model.labor else (income,))


def _slices(T, offset):
    return slice(max(0, offset), T + min(0, offset)), slice(max(0, -offset), T - max(0, offset))


def _partials(model, ss, T, baseline, center, expected, name, delta, outputs):
    """Assemble all dated columns for one declaration without wrapping endpoints."""
    env0, y0 = baseline
    env, y = _impulse(model, ss, name, delta)
    mu = model._typed(ss.distribution)
    path = _AggregateValues({}, (ss.levels, ss.levels))
    for k, v in env.items():
        path[k] = np.full((T, T), env0[k][1])
    aggregates = np.zeros((len(model._aggregates), T, T))
    for j in range(3):
        offset = j - 1
        if abs(offset) >= T:
            continue
        if all(env[k][j] == env0[k][j] for k in env):
            continue
        dest, source = _slices(T, offset)
        dates = np.arange(T)
        for k, v in env.items():
            path[k][dates[dest], dates[source]] = v[j]
        # A single date's joint price change is announced at the beginning.
        # Shift its price-date Jacobian back to the input's actual dates.
        def last(a, b):
            return np.concatenate((np.repeat(a[1:2], T - 1, axis=0), b[j:j + 1]))
        news_env = {k: last(env0[k], env[k]) for k in env}
        income = tuple(last(a, b) for a, b in zip(y0, y))
        news = _news(model, ss, mu, news_env, income if model.labor else income[0])
        change = tuple(a - b for a, b in zip(news, center))
        aggregates[:, :, source] += _accumulate(change, expected)[:, :, dest]
    for k, response in zip(model._aggregates, aggregates):
        path[k] = ss.levels[k] + response
    # Market and check expressions can themselves contain dated references.
    # Evaluate them only after all price and distribution channels are summed.
    def rows(scope):
        return np.stack([
            *(np.broadcast_to(f(scope), (T, T)) for f in model._targets.values()),
            *(scope[k] for k in outputs),
            *(np.broadcast_to(f(scope), (T, T)) for f in model._checks.values()),
        ], axis=1)
    zero = _AggregateValues({k: np.broadcast_to(env0[k][1] if k in env0 else ss.levels[k],
                                                (T, T)) for k in path}, path.endpoints)
    return ((rows(path) - rows(zero)) / delta).reshape(-1, T)


def sequence_jacobian(model, *, periods, inputs, outputs, step, diagnostic_tol, strict,
                      digest=None):
    if isinstance(periods, bool) or not isinstance(periods, (int, np.integer)) or periods < 1:
        raise ValueError("periods must be a positive integer")
    T = int(periods)
    if not isinstance(strict, bool):
        raise ValueError("strict must be boolean")
    step, tol = _number(step, "step"), _number(diagnostic_tol, "diagnostic_tol")
    if not 4 * np.finfo(float).eps < step < 1 or not 0 < tol < 1:
        raise ValueError("step and diagnostic_tol must lie in (0, 1) and allow perturbation")
    markets, checks = list(model.unknowns), list(model._checks)
    inputs = _names(list(model.inputs) if inputs is None else inputs, model.inputs, "inputs")
    available = [*markets, *model._macro, *model._aggregates]
    outputs = _names(available if outputs is None else outputs, available, "outputs")
    if not inputs or not outputs:
        raise ValueError("select at least one input and output")
    n, p, q = len(markets), len(inputs), len(outputs)
    width = n + q + len(checks)
    states = max(1, len(model.types)) * len(model.assets) * len(model.efficiency)
    if ((n + p) * width * T**2 > 8_000_000
            or T**2 * (len(model.parameters) + len(model.inputs) + len(available)) > 16_000_000
            or T * states * (len(model._aggregates) + 8) > 32_000_000):
        raise ValueError("sequence Jacobian too large. Reduce periods or the grid")
    ss = model.steady_state()
    mu = model._typed(ss.distribution)
    expected = _expectations(model, ss, T, mu)
    baseline = _impulse(model, ss, markets[0], 0.)
    env, income = baseline
    prices = {k: np.full(T, v[1]) for k, v in env.items()}
    earnings = tuple(np.repeat(v[1:2], T, axis=0) for v in income)
    center = _news(model, ss, mu, prices, earnings if model.labor else earnings[0])

    ix = _frame_index(markets, range(T), "unknown")
    iu = _frame_index(inputs, range(T), "intervention")
    iy = _frame_index(outputs, range(T), "output")
    ic = _frame_index(checks, range(T), "check")
    derivatives = np.empty((T * width, T * (n + p)))
    gaps, steps = np.empty(T * (n + p)), np.empty(T * (n + p))
    for j, name in enumerate(markets + inputs):
        delta = step * max(1., abs(ss.levels[name]))
        high, low = (_partials(model, ss, T, baseline, center, expected, name, h, outputs)
                     for h in (delta, -delta))
        cols = slice(j, n*T, n) if j < n else slice(n*T + j - n, None, p)
        derivatives[:, cols] = .5 * (high + low)
        gaps[cols] = np.max(abs(high - low) / np.maximum(1., np.maximum(abs(high), abs(low))), axis=0)
        steps[cols] = delta
    if not np.isfinite(derivatives).all() or not np.isfinite(gaps).all():
        raise RuntimeError("nonfinite sequence-space derivatives")
    cube = derivatives.reshape(T, width, -1)
    F, G, H = (v.reshape(T * v.shape[1], derivatives.shape[1])
               for v in (cube[:, :n], cube[:, n:n+q], cube[:, n+q:]))
    A, B = F[:, :n*T], F[:, n*T:]
    dx, condition, residual = _linear_solve(A, B)
    direct, feedback = G[:, n*T:], G[:, :n*T] @ dx
    accounting = H[:, n*T:] + H[:, :n*T] @ dx
    if not all(np.isfinite(v).all() for v in (dx, direct + feedback, accounting, residual)):
        raise RuntimeError("nonfinite equilibrium response")
    diagnostics = pd.DataFrame({"step": steps, "partial_gap": gaps, "slope_gap": gaps},
                               index=ix.append(iu))
    result = EconomyJacobian(
        levels=pd.Series(np.tile(ss.levels[outputs], T), index=iy, name="level"),
        intervention_levels=pd.Series(np.tile(ss.levels[inputs], T), index=iu, name="level"),
        jacobian=pd.DataFrame(direct + feedback, index=iy, columns=iu),
        direct=pd.DataFrame(direct, index=iy, columns=iu),
        feedback=pd.DataFrame(feedback, index=iy, columns=iu),
        unknown_jacobian=pd.DataFrame(dx, index=ix, columns=iu),
        market_jacobian=pd.DataFrame(A, index=ix, columns=ix),
        market_forcing=pd.DataFrame(B, index=ix, columns=iu),
        check_jacobian=pd.DataFrame(accounting, index=ic, columns=iu),
        diagnostics=diagnostics, verification=None, condition_number=condition,
        residual=residual, diagnostic_tol=tol, source_sha256=digest,
    )
    return result.require() if strict else result

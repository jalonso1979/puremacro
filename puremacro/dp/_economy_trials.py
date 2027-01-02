"""Batch dated price perturbations on a changing one-asset equilibrium path.

Every column has its own nonlinear household policies and probability laws.
Only the search for interpolation cells is warm-started from the baseline.
Time stays on the first axis, including inside leads, lags and shock means.
"""
from __future__ import annotations

import numpy as np

from ._labor import _allocation, labor_errors


def _interpolate(a, endogenous, baseline_left):
    """Locate the exogenous grid on each perturbed endogenous grid.

    The baseline saving policy identifies a candidate interpolation cell.
    Test both ends against the new grid and search again at any crossing.
    Flat indices include the trial, type and shock, separated by asset strides.
    """
    if not np.isfinite(endogenous).all() or np.any(np.diff(endogenous, axis=-2) <= 0):
        raise ValueError("EGM requires a strictly increasing endogenous grid")
    b, h, n, z = endogenous.shape
    offset = np.arange(b * h).reshape(b, h, 1, 1) * n * z + np.arange(z)
    left = baseline_left * z + offset
    grid = endogenous.ravel()
    lo, hi = grid[left], grid[left + z]
    outside = ((a < lo) & (baseline_left > 0)) | ((a > hi) & (baseline_left < n - 2))
    if np.any(outside):
        for i, j, k, l in zip(*np.nonzero(outside)):
            pos = np.searchsorted(endogenous[i, j, :, l], a[k, 0])
            left[i, j, k, l] = offset[i, j, 0, l] + z * min(n - 2, max(0, pos - 1))
        lo, hi = grid[left], grid[left + z]
    return left, np.clip((a - lo) / (hi - lo), 0., 1.)


def _lottery(a, s):
    """Use the same asset cells for the Euler check and the forward lottery."""
    b, h, n, z = s.shape
    if not np.isfinite(s).all() or np.any(s < a[0]) or np.any(s >= a[-1]):
        raise RuntimeError("saving outside grid or at numerical upper boundary")
    j = np.clip(np.searchsorted(a, s) - 1, 0, n - 2)
    prob = (a[j+1] - s) / (a[j+1] - a[j])
    cell = (np.arange(b*h).reshape(b, h, 1, 1) * n + j) * z
    return cell, prob


def _audit(model, c, s, nxt, discount, cell, prob):
    if np.any(c <= 1e-10) or not np.isfinite(c).all():
        raise RuntimeError("unresolved household consumption")
    z = len(model.P)
    future = nxt.ravel()
    rhs = np.zeros_like(c)
    for j in range(z):
        low = future[cell + j]
        high = future[cell + z + j]
        rhs += model.P[:, j] * (high + prob * (low - high)) ** (-model.gamma)
    gap = 1 - discount * rhs * c**model.gamma
    error = np.max(abs(np.where(s <= model.assets[0]+1e-12, np.minimum(gap, 0.), gap)))
    if not np.isfinite(error) or error > model.euler_tol:
        raise RuntimeError(f"Euler violation {error:.3g} exceeds euler_tol")


def _backward(model, env, income, final, guesses):
    """Return dated consumption, saving and hours for every price trial."""
    y, wage = income if model.labor else (income, None)
    T, b, h, z = y.shape
    a = model.assets[:, None]
    beta = np.array([hh.beta for hh in model._households()])[None, :, None, None]
    nxt = np.broadcast_to(model._typed(final.consumption), (b, h, len(a), z))
    rate = final.levels["r"]
    c = np.empty((T, *nxt.shape))
    s = np.empty_like(c)
    hours = np.empty_like(c) if model.labor else None
    for t in reversed(range(T)):
        gross = 1 + env["r"][t, :, None, None, None]
        discount = beta * (1 + rate)
        rhs = discount * (nxt ** (-model.gamma) @ model.P.T)
        spending = rhs ** (-1 / model.gamma)
        transfer = y[t, :, :, None, :]
        resources = gross * a + transfer
        if model.labor:
            chi, nu = model.labor
            w = wage[t, :, :, None, :]
            work = np.minimum(1., (w * rhs / chi) ** (1 / nu))
            grid = (a + spending - w * work - transfer) / gross
        else:
            grid = (spending + a - transfer) / gross
        left, weight = _interpolate(a, grid, guesses[t])
        if model.labor:
            j = (left // z) % len(a)
            s[t] = model.assets[j] + weight * (model.assets[j+1] - model.assets[j])
            c[t], hours[t] = _allocation(resources - s[t], w, model.gamma, chi, nu)
            labor_errors(model, c[t], s[t], hours[t], env["r"][t], wage[t], y[t])
        else:
            flat = spending.ravel()
            interpolated = flat[left] + weight * (flat[left + z] - flat[left])
            unconstrained = np.maximum(interpolated, 1e-10)
            s[t] = np.where(a <= grid[:, :, :1], a[0], np.maximum(a[0], resources - unconstrained))
            c[t] = resources - s[t]
        _audit(model, c[t], s[t], nxt, discount, *_lottery(model.assets, s[t]))
        nxt, rate = c[t], env["r"][t, :, None, None, None]
    return y, c, s, hours, wage


def _evaluate(model, x, inputs, base, guesses, outputs):
    T, b, _ = x.shape
    env, income = model._prices(x, inputs, endpoints=(base.initial.levels, base.terminal.levels))
    y, c, s, hours, wage = _backward(model, env, income, base.terminal, guesses)
    mu = np.broadcast_to(model._typed(base.initial.distribution), c.shape[1:])
    totals = {k: np.empty((T, b)) for k in model._aggregates}
    z = len(model.P)
    for t in range(T):
        scope = model._aggregate_scope(
            {k: v[t] for k, v in env.items()}, y[t], c[t], s[t],
            None if hours is None else hours[t], None if wage is None else wage[t],
        )
        for name, fn in model._aggregates.items():
            totals[name][t] = np.sum(mu * fn(scope), axis=(1, 2, 3))
        cell, prob = _lottery(model.assets, s[t])
        index = (cell + np.arange(z)).ravel()
        lo = np.bincount(index, (mu * prob).ravel(), minlength=mu.size)
        hi = np.bincount(index + z, (mu * (1 - prob)).ravel(), minlength=mu.size)
        mu = (lo + hi).reshape(mu.shape) @ model.P
        model._check_mass(mu)
    env.update(totals)

    def stack(rows):
        return np.stack([np.broadcast_to(row, (T, b)) for row in rows], axis=1).reshape(-1, b)

    return np.vstack((
        stack(row(env) for row in model._targets.values()),
        stack(env[k] for k in outputs),
        stack(fn(env) for fn in model._checks.values()),
    ))


class TransitionTrials:
    """Evaluate paired interventions in memory-bounded groups."""

    def __init__(self, model, base, schedule, input_index, outputs):
        self.model, self.base = model, base
        self.schedule, self.input_index, self.outputs = schedule, input_index, outputs
        self.x = base.path[list(model.unknowns)].to_numpy()
        saving = base.savings if model.types else base.savings[:, None]
        self.guesses = np.clip(np.searchsorted(model.assets, saving) - 1, 0, len(model.assets)-2)
        # Bound both time stacks and one-date working arrays. Each column
        # needs two paths. Use a small number of pairs even on short horizons.
        self.width = max(1, min(32, 1_200_000 // saving.size, 40_000 // saving[0].size))

    def pairs(self, indices, steps, directions=None):
        T, n = self.x.shape
        m = T * n
        for start in range(0, len(indices), self.width):
            cols = indices[start:start + self.width]
            b = 2 * len(cols)
            x = np.repeat(self.x[:, None, :], b, axis=1)
            inputs = {k: np.repeat(v[:, None], b, axis=1) for k, v in self.schedule.items()}
            for i, j in enumerate(cols):
                change = np.array([steps[j], -steps[j]])
                pair = slice(2*i, 2*i+2)
                if j < m:
                    x[j // n, pair, j % n] += change
                else:
                    date, name = self.input_index[j-m]
                    inputs[name][date, pair] += change
                    if directions is not None:
                        x[:, pair] += directions[:, j-m].reshape(T, 1, n) * change[None, :, None]
            try:
                result = _evaluate(self.model, x, inputs, self.base, self.guesses, self.outputs)
                if not np.isfinite(result).all():
                    raise RuntimeError("nonfinite market, output or check")
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                raise ValueError(
                    f"cannot differentiate transition columns {cols[0]} through {cols[-1]}: {exc}"
                ) from exc
            yield cols, result[:, ::2], result[:, 1::2]

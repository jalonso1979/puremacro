"""Stationary controlled binary transitions with conditionally independent shocks.

At a current cell (state, z), action d is chosen before either random draw.
The Bellman operator factors the successor law into a Bernoulli probability
and the current row of the exogenous Markov matrix. Only the selected policy
ever needs an explicit joint transition matrix.
"""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack

from puremacro.dp._expr import ModelSpecError
from puremacro.dp._results import DPSolution
from puremacro.vfi.distribution import _limiting_distribution
from puremacro.vfi.solve import _evaluate_sparse_policy


def conditional_mean(p, low, high):
    """Average the expression at each successor, skipping zero-probability values."""
    with np.errstate(invalid="ignore"):
        return np.where(p < 1, (1-p)*low, 0.) + np.where(p > 0, p*high, 0.)


@dataclass(frozen=True)
class BernoulliKernel:
    """Per-action arrays in (state, shock, choice) order. Infeasible reward is −∞."""
    reward: np.ndarray
    probability: np.ndarray
    transition: np.ndarray
    _compiled: Any
    _params: dict

    def aggregate(self, name: str) -> np.ndarray:
        """Conditional expected aggregate expression for each feasible action."""
        fn = self._compiled._agg_fns[name]
        low = _table(self._compiled, self._params, fn, 0.)
        high = _table(self._compiled, self._params, fn, 1.)
        mean = conditional_mean(self.probability, low, high)
        return np.where(np.isfinite(self.reward), mean, 0.)

    def joint(self, p: np.ndarray) -> csr_matrix:
        """Sparse row transition under a policy, flattened state first, shock fastest."""
        base = vstack([csr_matrix(self.transition)]*2, format="csr")
        col = p.reshape(-1, 1)
        out = hstack([base.multiply(1-col), base.multiply(col)], format="csr")
        # Strong component detection must not follow zero-probability edges.
        out.eliminate_zeros()
        return out

    def gaps(self, V: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
        """Compare alternatives using expected changes relative to the current cell."""
        # Compute E[V(s', z') - V(s, z)] in two parts. Centering within
        # each state preserves small values in disconnected classes.
        change = np.empty_like(V)
        for z, row in enumerate(self.transition):
            change[:, z] = (V - V[:, z, None]) @ row
        centered = self.reward + beta*conditional_mean(
            self.probability,
            ((V[0] - V) + change[0])[..., None],
            ((V[1] - V) + change[1])[..., None],
        )
        return centered, centered - ((1.-beta)*V)[..., None]


def _table(c, params, fn, successor):
    d = c.d_grid[None, None, :]
    s = c.state_grids[0][:, None, None]
    z = [grid.reshape(1, -1, 1) for grid in np.meshgrid(*c.z_grids, indexing="ij")]
    try:
        values = fn(d, np.float64(successor), s, *(z or [0.]), *params.values(), xp=np)
        if np.iscomplexobj(values):
            raise ValueError("complex values")
        return np.broadcast_to(np.asarray(values, dtype=float), (2, c.P.shape[0], d.size))
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ModelSpecError(f"invalid Bernoulli {fn.__name__.removeprefix('_dp_')} expression: {exc}") from exc


def bernoulli_kernel(compiled, prices: dict | None = None) -> BernoulliKernel:
    """Build the fixed-price arrays, without optimization or invariant distribution."""
    c = compiled
    if not c.model._bernoulli:
        raise ModelSpecError("expected a Bernoulli transition")
    if set(prices or {}) != set(c.model._prices):
        raise ModelSpecError("supply exactly the declared price names for a Bernoulli kernel")
    params = c.param_values(prices)
    if not np.all(np.isfinite(list(params.values()))):
        raise ModelSpecError("Bernoulli parameters and prices must be finite")
    reward = _table(c, params, c.household, 0.)
    if np.isnan(reward).any() or np.isposinf(reward).any():
        raise ModelSpecError("Bernoulli rewards cannot be NaN or positive infinity for admissible actions")
    feasible = np.isfinite(reward)
    if not feasible.any(axis=2).all():
        raise ModelSpecError("no feasible action in at least one Bernoulli state")
    p = _table(c, params, c._probability_fn, 0.)
    bad = feasible & (~np.isfinite(p) | (p < 0) | (p > 1))
    if np.any(bad):
        i, j, k = np.argwhere(bad)[0]
        raise ModelSpecError(
            f"Bernoulli probability must be finite and in [0, 1], got {p[i,j,k]!r} "
            f"at {c.state_names[0]}={i}, shock index {j}, action {c.d_grid[k]:g}"
        )
    return BernoulliKernel(reward, np.where(feasible, p, 0.), c.P, c, params)


@dataclass(frozen=True)
class BernoulliSolution(_TabularResultMixin):
    """Conditional success probabilities under the chosen action, not a successor index."""
    V: np.ndarray
    policy_d: np.ndarray
    success_probability: np.ndarray
    transition: csr_matrix
    n_iter: int
    bellman_residual: float
    value_error_bound: float


def _selected(array, policy):
    return np.take_along_axis(array, policy[..., None], axis=-1)[..., 0]


def _solve_policy(kernel: BernoulliKernel, beta, method, tol, max_iter, howard):
    if not np.isfinite(tol) or tol <= 0:
        raise ModelSpecError("tol must be finite and positive")
    for name, value, lower in (("max_iter", max_iter, 1), ("howard", howard, 0)):
        if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
                or value < lower):
            raise ModelSpecError(f"{name} must be an integer >= {lower}")
    V = np.zeros((2, kernel.transition.shape[0]))
    gap = np.full(kernel.transition.shape[0], 1.-beta)
    Q = kernel.reward
    for it in range(1, max_iter+1):
        policy = np.argmax(Q, axis=2)
        p = _selected(kernel.probability, policy)
        flow = _selected(kernel.reward, policy)
        if method == "policy_iteration":
            matrix = kernel.joint(p)
            V, _, _ = _evaluate_sparse_policy(matrix, flow, beta, gap)
        else:
            for _ in range(1+howard):
                expected = V @ kernel.transition.T
                V = flow + beta*conditional_mean(p, expected[0], expected[1])
        if not np.isfinite(V).all():
            raise RuntimeError("nonfinite policy value under a Bernoulli transition")
        Q, gaps = kernel.gaps(V, beta)
        residual = float(np.max(np.abs(gaps.max(axis=2))))
        incumbent = _selected(Q, policy)
        best = Q.max(axis=2)
        magnitude = np.maximum(np.abs(best), np.abs(incumbent))
        noise = 16*np.finfo(float).eps*np.maximum(magnitude, np.abs(flow))
        if np.all(best-incumbent <= noise):
            error = max(residual, float(np.max(np.abs(_selected(gaps, policy)))))
            if error <= tol:
                return BernoulliSolution(V, policy, p, kernel.joint(p), it, residual, residual/(1.-beta))
            if method == "policy_iteration":
                raise RuntimeError(f"policy_iteration reached a stable policy with residual "
                                   f"{error:.3e} > tol={tol:.3e}. Check numerical precision.")
    raise RuntimeError(f"{method} did not converge in {max_iter} iterations under a Bernoulli transition")


def solve_bernoulli(c, *, method, tol, max_iter, howard, distribution):
    """Solve a fixed-price stationary problem and propagate its own selected law."""
    if c.model._prices:
        raise ModelSpecError("Bernoulli models with a price require equilibria=enumerate")
    kernel = bernoulli_kernel(c)
    raw = _solve_policy(kernel, c.beta, method, tol, max_iter, howard)
    params = c.param_values()
    mu = None
    aggregates = {}
    if distribution:
        initial = np.full(raw.V.size, 1./raw.V.size)
        mass = _limiting_distribution(raw.transition, initial)
        if np.max(np.abs(mass @ raw.transition - mass)) >= 1.e-12:
            raise RuntimeError("Bernoulli occupation measure failed the stationarity check")
        mu = mass.reshape(raw.V.shape)
        for name, fn in c._agg_fns.items():
            values = c.evaluate(fn, raw, params)
            if not np.isfinite(values[mu > 0]).all():
                raise ModelSpecError(f"nonfinite aggregate {name!r} on the stationary support")
            aggregates[name] = float(np.sum(mu[mu > 0]*values[mu > 0]))
    return DPSolution(c, raw, params=params, distribution=mu, aggregates=aggregates, method=method)

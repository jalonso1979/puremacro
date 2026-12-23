"""Low-level & high-level VFI solvers."""
from __future__ import annotations

import time
from typing import Callable, Dict, Any, Tuple
import numpy as np

from puremacro import _backend as _bk
from puremacro.vfi._scale import _ROUNDOFF, settled, value_unit
from puremacro.vfi.kernels import bellman_step


def solve_vfi(
    R: np.ndarray,
    P: np.ndarray,
    beta: float,
    howard: bool = True,
    n_howard: int = 20,
    tol: float = 1e-8,
    max_iter: int = 10_000,
    *,
    xp=np,
) -> Tuple[np.ndarray, np.ndarray, int, int, float]:
    """Low-level VFI solver operating on return tensor R (n_d, n_ap, n_a, n_z).

    Iteration stops once no value changes by more than ``tol`` times the unit
    of ``V`` (:func:`puremacro.vfi._scale.value_unit`): one when the
    interquartile range of ``V`` lies between 1 and 100, proportional to that
    range outside. Rescaling payoffs therefore leaves the policy unchanged.
    Returns (V, flat_policy, n_ap, n_iter, sup_norm), with the last absolute
    change as ``sup_norm``.
    """
    R_arr = xp.asarray(R)
    P_arr = xp.asarray(P)

    if R_arr.ndim == 3:
        n_ap, n_a, n_z = R_arr.shape
        R_arr = R_arr.reshape(1, n_ap, n_a, n_z)
    elif R_arr.ndim != 4:
        raise ValueError(f"R must be 3-D or 4-D; got shape {R_arr.shape}")

    n_d, n_ap, n_a, n_z = R_arr.shape

    V = xp.zeros((n_a, n_z), dtype=R_arr.dtype)
    flat_policy = xp.zeros((n_a, n_z), dtype=xp.int64)

    n_iter = 0
    sup_norm = np.inf
    converged = False

    while not converged and n_iter < max_iter:
        n_iter += 1
        V_old = xp.array(V)

        if n_a == n_ap:
            EV = V_old @ P_arr.T
        else:
            EV = V_old[:n_ap, :] @ P_arr.T

        V_new, flat_idx = bellman_step(R_arr, EV, beta, xp=xp)

        if not bool(xp.all(xp.isfinite(V_new))):
            raise RuntimeError("nonfinite Bellman value or no feasible action for state")

        V = V_new
        flat_policy = flat_idx

        if howard and n_howard > 0:
            d_idx = flat_idx // n_ap
            ap_idx = flat_idx % n_ap

            states = xp.arange(n_a).reshape(n_a, 1)
            shocks = xp.arange(n_z).reshape(1, n_z)
            rewards = R_arr[d_idx, ap_idx, states, shocks]
            for _ in range(n_howard):
                EV_h = V[:n_ap] @ P_arr.T
                V = rewards + beta * EV_h[ap_idx, shocks]

        sup_norm, converged = settled(V, V_old, tol, value_unit, xp)

    if not converged:
        raise RuntimeError(
            f"VFI did not converge in {max_iter} iterations (sup_norm={sup_norm:.3e} > tol={tol:.3e} "
            f"times the unit of the value function, {value_unit(_bk.to_numpy(V)):.3g})"
        )

    return V, flat_policy, n_ap, n_iter, sup_norm


def _evaluate_sparse_policy(transition, reward, beta, gap):
    """Evaluate a policy with a separate value level per connected component.

    gap holds one minus discounted row mass for each exogenous state, using
    the model probabilities before splitting them across successor assets.
    """
    import warnings

    from scipy.sparse import csr_matrix, eye, hstack
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import MatrixRankWarning, spsolve

    n_a, n_z = reward.shape
    identity = eye(reward.size, format="csr")
    scale = float(gap.max())
    if not np.isfinite(scale) or np.any(gap <= 0):
        raise RuntimeError("discounted transition must contract in every state")
    weights = np.tile(gap / scale, n_a)
    indices = np.arange(reward.size)
    lhs = identity - beta * transition
    # Disconnected components need separate levels. A single reference
    # can otherwise erase a small value in a different absorbing class.
    count, labels = connected_components(transition, directed=False)
    keep = np.ones(reward.size, dtype=bool)
    keep[np.unique(labels, return_index=True)[1]] = False
    levels = csr_matrix((weights, (indices, labels)), shape=(reward.size, count))
    system = hstack((lhs[:, keep], levels), format="csc")
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            value = spsolve(system, reward.ravel())
        except (MatrixRankWarning, RuntimeError) as exc:
            raise RuntimeError("policy evaluation failed in the sparse linear solve") from exc
    relative = np.zeros(reward.size)
    relative[keep] = value[:-count]
    gains = value[-count:]
    anchors = gains / scale
    V = (relative + anchors[labels]).reshape(n_a, n_z)
    if not np.all(np.isfinite(V)):
        raise RuntimeError("policy evaluation returned nonfinite values")
    # Subtract one common level from all actions. Choosing the level
    # nearest zero preserves small values in disconnected classes.
    relative += ((gains - gains[np.argmin(np.abs(gains))]) / scale)[labels]
    return V, relative.reshape(n_a, n_z), labels


def _solve_policy_iteration(R, P, beta, tol, max_iter):
    """Evaluate each stationary policy by a sparse linear solve, then improve it."""
    from puremacro.vfi.distribution import joint_transition_matrix

    _, n_ap, n_a, n_z = R.shape
    states = np.arange(n_a)[:, None]
    shocks = np.arange(n_z)[None, :]
    # Write V = c + h with h zero at one reference state. The coefficient
    # of c is 1-beta for stochastic rows. Keep any row sum deviations
    # accepted by the grid validator and scale this column to unit size.
    gap = (1.0 - beta) - beta * (P.sum(axis=1) - 1.0)
    best_payoff, policy = bellman_step(R, np.zeros((n_ap, n_z)), beta)
    if not np.all(np.isfinite(best_payoff)):
        raise RuntimeError("nonfinite best payoff or no feasible action for state")

    for iteration in range(1, max_iter + 1):
        next_asset = policy % n_ap
        reward = R[policy // n_ap, next_asset, states, shocks]
        transition = joint_transition_matrix(next_asset, P, sparse=True)
        V, relative, labels = _evaluate_sparse_policy(transition, reward, beta, gap)
        continuation = relative @ P.T
        improved, greedy = bellman_step(R, continuation, beta)
        incumbent = reward + beta * continuation[next_asset, shocks]
        magnitude = np.maximum(np.abs(improved), np.abs(incumbent))
        # Both centered action values can be zero at an exact tie even
        # though the policy solve used nonzero flows.
        magnitude = np.maximum(magnitude, np.abs(gap * V))
        if labels.max() > 0:
            # Comparing two independently solved levels also incurs their
            # rounding error. Within a component this common level cancels.
            groups = labels.reshape(n_a, n_z)
            for z, row in enumerate(P):
                targets = groups[greedy[:, z] % n_ap]
                cross = np.any((targets != groups[:, z, None]) & (row > 0), axis=1)
                magnitude[cross, z] = np.maximum(magnitude[cross, z], np.abs(V[cross, z]))
        # Retain the incumbent on roundoff ties. A fixed absolute cutoff
        # or tol here can discard genuine gains for small flow payoffs.
        noise = 16. * np.finfo(float).eps * np.maximum(magnitude, np.abs(reward))
        greedy = np.where(improved - incumbent > noise, greedy, policy)
        if np.array_equal(policy, greedy):
            # The residual is formed from flows, not from value levels, so its
            # own rounding error is a multiple of the flow payoff. A linear
            # solve cannot deliver a relative accuracy much below 1e-12.
            limit = np.maximum(max(tol, 1e-12) * value_unit(V),
                               4 * _ROUNDOFF * np.finfo(float).eps * np.abs(reward))
            residual = _bellman_residual(R, V, P, beta, policy=policy, limit=limit)
            return V, policy, n_ap, iteration, residual
        policy = greedy
    residual = _bellman_residual(R, V, P, beta)
    raise RuntimeError(
        f"policy iteration did not converge in {max_iter} evaluations "
        f"(Bellman residual={residual:.3e}, policy still changed)"
    )


def _bellman_residual(R, V, P, beta, *, policy=None, limit=None):
    """Full maximization at the returned value, with bounded temporary memory.

    With a ``policy``, raise unless both the value of that policy and the best
    action reproduce ``V`` within ``limit``, an array over states.
    """
    n_d, n_ap, n_a, n_z = R.shape
    V = np.asarray(V, dtype=float)
    # Form the gap as flow - (1-beta)*V + beta*E[V' - V]. Center
    # each asset's continuation before averaging shocks, including when
    # disconnected recurrent classes have very different value levels.
    mass = P.sum(axis=1)
    discount = (1.0 - beta) - beta * (mass - 1.0)
    reference = V[:, np.argmax(P, axis=1)]
    change = np.empty_like(V)
    for z, row in enumerate(P):
        change[:, z] = (V - reference[:, z, None]) @ row
    # At most a million action-state entries per block, or all actions for
    # one current asset. This also limits host transfers for GPU backends.
    block_size = max(1, 1_000_000 // (n_d * n_ap * n_z))
    residual = 0.0
    for first in range(0, n_a, block_size):
        block = slice(first, first + block_size)
        payoffs = _bk.to_numpy(R[:, :, block, :])
        drift = change[:, None, :] + mass * (reference[:, None, :] - V[None, block, :])
        gaps = (payoffs - discount * V[block]) + beta * drift
        errors = np.abs(gaps.max(axis=(0, 1)))
        error = float(np.max(errors))
        if not np.isfinite(error):
            raise RuntimeError("nonfinite Bellman residual: check payoffs and feasible actions")
        if policy is not None:
            selected = np.take_along_axis(
                gaps.reshape(n_d * n_ap, -1, n_z), policy[None, block, :], axis=0
            )
            for what, size in (("policy evaluation", np.abs(selected[0])), ("Bellman", errors)):
                over = size > limit[block]
                if np.any(over):
                    worst = np.unravel_index(np.argmax(np.where(over, size, 0.0)), size.shape)
                    raise RuntimeError(
                        f"policy iteration reached a stable policy but the {what} residual "
                        f"{size[worst]:.3e} exceeds {limit[block][worst]:.3e}; check numerical precision"
                    )
        residual = max(residual, error)
    return residual


def solve_vfi_howard(
    return_fn: Callable[[float, float, float], float],
    a_grid: np.ndarray,
    z_grid: np.ndarray,
    P: np.ndarray,
    beta: float,
    max_iter: int = 2000,
    tol: float = 1e-7,
    howard_steps: int = 20,
) -> Dict[str, Any]:
    """High-level VFI solver with 3D tensor vectorization and Howard acceleration."""
    a_grid = np.asarray(a_grid, dtype=float)
    z_grid = np.asarray(z_grid, dtype=float)
    Na = len(a_grid)
    Nz = len(z_grid)

    t_start = time.time()

    R_mat = np.zeros((Na, Na, Nz))
    for k in range(Nz):
        z_val = z_grid[k]
        for i in range(Na):
            a_val = a_grid[i]
            for j in range(Na):
                ap_val = a_grid[j]
                u = return_fn(a_val, ap_val, z_val)
                R_mat[i, j, k] = -1e10 if (u is None or np.isnan(u) or not np.isreal(u)) else float(u)

    V = np.zeros((Na, Nz))
    policy_idx = np.zeros((Na, Nz), dtype=int)
    iter_count = 0
    converged = False

    while not converged and iter_count < max_iter:
        iter_count += 1
        V_old = V.copy()

        EV = V_old @ P.T

        W = np.zeros((Na, Na, Nz))
        for k in range(Nz):
            W[:, :, k] = R_mat[:, :, k] + beta * EV[:, k]

        policy_idx = np.argmax(W, axis=1)
        V = np.max(W, axis=1)

        if howard_steps > 0:
            u_policy = np.zeros((Na, Nz))
            for k in range(Nz):
                for i in range(Na):
                    u_policy[i, k] = R_mat[i, policy_idx[i, k], k]

            for _ in range(howard_steps):
                EV_h = V @ P.T
                for k in range(Nz):
                    for i in range(Na):
                        V[i, k] = u_policy[i, k] + beta * EV_h[policy_idx[i, k], k]

        _, converged = settled(V, V_old, tol, value_unit)

    policy_a = np.zeros((Na, Nz))
    for k in range(Nz):
        policy_a[:, k] = a_grid[policy_idx[:, k]]

    elapsed = time.time() - t_start

    return {
        "V": V,
        "policy_idx": policy_idx,
        "policy_a": policy_a,
        "n_iter": iter_count,
        "elapsed": elapsed,
    }


def simulate_vfi_panel(
    policy_a: np.ndarray,
    a_grid: np.ndarray,
    z_grid: np.ndarray,
    P: np.ndarray,
    n_agents: int = 2000,
    T_periods: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Simulate panel of agents and compute Gini inequality."""
    rng = np.random.default_rng(seed)
    Na = len(a_grid)
    Nz = len(z_grid)

    eigvals, eigvecs = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    p_stat = np.real(eigvecs[:, idx])
    p_stat = np.maximum(p_stat / np.sum(p_stat), 0)

    z_states = rng.choice(Nz, size=n_agents, p=p_stat)
    a_states = np.full(n_agents, Na // 2, dtype=int)

    asset_panel = np.zeros((n_agents, T_periods))

    for t in range(T_periods):
        for i in range(n_agents):
            a_i = a_states[i]
            z_i = z_states[i]
            asset_panel[i, t] = a_grid[a_i]

            a_next = policy_a[a_i, z_i]
            a_states[i] = int(np.argmin(np.abs(a_grid - a_next)))
            z_states[i] = int(rng.choice(Nz, p=P[z_i, :]))

    final_assets = np.sort(asset_panel[:, -1])
    mean_assets = float(np.mean(final_assets))

    n_a = len(final_assets)
    cum_a = np.cumsum(final_assets - np.min(final_assets))
    gini = 1.0 - 2.0 * np.sum(cum_a) / (n_a * max(cum_a[-1], 1e-10)) + 1.0 / n_a

    return {
        "mean_assets": mean_assets,
        "gini": float(gini),
        "asset_panel": asset_panel,
    }

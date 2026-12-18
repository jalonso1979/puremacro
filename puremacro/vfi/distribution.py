"""Stationary agent distribution over a solved VFI policy (VFIToolkit StationaryDist_Case1).

Given the optimal next-state policy a'(a,z) and the exogenous Markov transition
P_z, the joint state (a,z) evolves under a known transition; this finds its
stationary occupation measure mu(a,z). The joint graph is stored sparsely and
its closed classes are combined using the absorption weights from the initial
distribution. An explicit forward-iteration budget uses the matrix-free Tan
two-step and checks convergence against that occupation measure.
"""
from __future__ import annotations

import math

import numpy as np


def push_distribution(mu, policy_aprime, P_z):
    """One forward step of the agent distribution (the Tan 2020 two-step).

    (1) push mass through the deterministic a'-policy (scatter along a, z fixed);
    (2) apply the z-transition (mu @ P_z). Mass-conserving. ``mu`` and the result
    are (n_a, n_z). This is the single-period operator that
    ``stationary_distribution`` iterates and that the transition path applies
    period by period.
    """
    mu = np.asarray(mu, dtype=float)
    pol = np.asarray(policy_aprime)
    P = np.asarray(P_z, dtype=float)
    n_a, n_z = pol.shape
    mu_half = np.zeros((n_a, n_z))
    z_idx = np.broadcast_to(np.arange(n_z), (n_a, n_z))
    np.add.at(mu_half, (pol.astype(np.intp), z_idx), mu)
    return mu_half @ P


def lottery_push(mu, aprime_values, a_grid, P_z):
    """One forward step for a CONTINUOUS next-asset policy (lottery/histogram).

    Each (a,z) sends mass mu[a,z] to a' = aprime_values[a,z], split between the
    bracketing grid nodes by linear weights (so the expected next asset equals
    a'); a' outside [a_grid[0], a_grid[-1]] goes entirely to the nearest endpoint.
    Then apply the z-transition (mu @ P_z). Mass-conserving. Returns (n_a, n_z).
    """
    mu = np.asarray(mu, dtype=float)
    ap = np.asarray(aprime_values, dtype=float)
    a = np.asarray(a_grid, dtype=float)
    P = np.asarray(P_z, dtype=float)
    n_a, n_z = mu.shape
    # bracketing lower index j in [0, n_a-2]
    j = np.clip(np.searchsorted(a, ap) - 1, 0, n_a - 2)
    a_lo = a[j]
    a_hi = a[j + 1]
    w_lo = np.clip((a_hi - ap) / (a_hi - a_lo), 0.0, 1.0)     # weight to node j
    z_idx = np.broadcast_to(np.arange(n_z), (n_a, n_z))
    mu_half = np.zeros((n_a, n_z))
    np.add.at(mu_half, (j, z_idx), mu * w_lo)
    np.add.at(mu_half, (j + 1, z_idx), mu * (1.0 - w_lo))
    return mu_half @ P


def lottery_distribution(aprime_values, a_grid, P_z, *, tol: float = 1e-12,
                         max_iter: int = 100_000, mu0=None):
    """Stationary distribution for a CONTINUOUS next-asset policy (lottery method).

    Iterates ``lottery_push`` to a sup-norm tolerance. ``aprime_values`` is
    (n_a, n_z) continuous next assets (e.g. ``solve_egm(...).aprime``); returns
    an (n_a, n_z) measure summing to 1.
    """
    ap = np.asarray(aprime_values, dtype=float)
    n_a, n_z = ap.shape
    if mu0 is None:
        mu = np.full((n_a, n_z), 1.0 / (n_a * n_z))
    else:
        mu = np.asarray(mu0, dtype=float).copy()
        mu = mu / mu.sum()
    for _ in range(max_iter):
        mu_new = lottery_push(mu, ap, a_grid, P_z)
        if np.max(np.abs(mu_new - mu)) < tol:
            return mu_new / mu_new.sum()
        mu = mu_new
    raise RuntimeError(
        f"lottery_distribution did not converge in {max_iter} iterations"
    )


def _censor_states(transition, order, mass=None):
    """Eliminate states by routing incoming flow through their conditional exits.

    Positive rates are added, never subtracted from one. For a closed class
    save the incoming coefficients for stationary back substitution. For a
    transient set route its initial mass to the remaining (closed) classes.
    """
    n = transition.shape[1]
    rows = []
    incoming = [set() for _ in range(n)]
    for i in range(transition.shape[0]):
        a, b = transition.indptr[i:i+2]
        row = {int(j): float(p) for j, p in zip(transition.indices[a:b], transition.data[a:b])
               if j != i and p > 0}
        rows.append(row)
        for j in row:
            incoming[j].add(i)
    history = []
    for k in order:
        row = rows[k]
        total = math.fsum(row.values())
        if total <= 0:
            raise RuntimeError("stationary_distribution lost a positive exit during state elimination")
        exits = [(j, p / total) for j, p in row.items()]
        for j in row:
            incoming[j].remove(k)
        predecessors = list(incoming[k])
        rates = [rows[i].pop(k) for i in predecessors]
        if mass is None:
            history.append((k, total, predecessors, rates))
        else:
            for j, p in exits:
                mass[j] += mass[k] * p
            mass[k] = 0.
        for i, rate in zip(predecessors, rates):
            pred = rows[i]
            for j, p in exits:
                if j == i:
                    continue  # a self-loop cancels from the balance equation
                redirect = rate * p
                if redirect > 0:
                    if j not in pred:
                        incoming[j].add(i)
                    pred[j] = pred.get(j, 0.) + redirect
        row.clear()
        incoming[k].clear()
    return history


def _sparse_elimination_order(block):
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    # Keep local asset transitions near each other to limit sparse fill.
    return reverse_cuthill_mckee(block, symmetric_mode=False).tolist()


def _class_distribution(block):
    """Invariant weights in one irreducible class, including periodic classes."""
    n = block.shape[0]
    off = block.copy()
    off.setdiag(0.)
    off.eliminate_zeros()
    exits = np.asarray(off.sum(axis=1)).ravel()
    # With one non-self successor per state the jump chain is a cycle. Its
    # stationary occupation is proportional to the mean holding times.
    if np.all(np.diff(off.indptr) == 1):
        relative = np.min(exits) / exits
        return relative / relative.sum()
    if n <= 128:
        from puremacro._linalg import markov_stationary_gth

        # Work with the jump chain so tiny exit rates do not create large
        # intermediate reciprocals in the dense elimination.
        jump = block.toarray()
        np.fill_diagonal(jump, 0.)
        jump /= exits[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            invariant = markov_stationary_gth(jump)
        if np.all(np.isfinite(invariant)) and np.all(invariant > 0):
            log_mass = np.log(invariant) - np.log(exits)
            relative = np.exp(log_mass - np.max(log_mass))
            return relative / relative.sum()
    # Rare exits can yield unrepresentably large intermediate ratios, even
    # in a small class. Back substitution in log space avoids those ratios.
    order = _sparse_elimination_order(off)
    history = _censor_states(off, order[:-1])
    log_mass = np.full(n, -np.inf)
    log_mass[order[-1]] = 0.
    for k, total, predecessors, rates in reversed(history):
        log_mass[k] = np.logaddexp.reduce(log_mass[predecessors] + np.log(rates)) - math.log(total)
    relative = np.exp(log_mass - np.max(log_mass))
    return relative / relative.sum()


def _limiting_distribution(transition, initial):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n_comp, labels = connected_components(transition, directed=True, connection="strong")
    source, dest = transition.nonzero()
    closed = np.ones(n_comp, dtype=bool)
    cross_class = labels[source] != labels[dest]
    closed[labels[source[cross_class]]] = False
    closed_ids = np.flatnonzero(closed)
    transient = np.flatnonzero(~closed[labels])
    class_mass = np.bincount(labels, weights=initial, minlength=n_comp)[closed_ids]
    if len(closed_ids) == 1:
        class_mass[0] = 1.
    elif len(transient) and np.any(initial[transient] > 0):
        # Collapse each recurrent class to a single destination. No dense
        # matrix of state-by-class absorption probabilities is required.
        nt = len(transient)
        ids = np.full(n_comp, -1, dtype=int)
        ids[closed_ids] = np.arange(len(closed_ids)) + nt
        columns = ids[labels]
        columns[transient] = np.arange(nt)
        outgoing = transition[transient].tocoo()
        collapsed = csr_matrix((outgoing.data, (outgoing.row, columns[outgoing.col])),
                               shape=(nt, nt + len(closed_ids)))
        mass = np.concatenate((initial[transient], class_mass))
        _censor_states(collapsed, _sparse_elimination_order(collapsed[:, :nt]), mass)
        class_mass = mass[nt:]

    result = np.zeros_like(initial)
    groups = np.argsort(labels, kind="stable")
    ends = np.r_[0, np.cumsum(np.bincount(labels, minlength=n_comp))]
    for comp, weight in zip(closed_ids, class_mass):
        if weight == 0:
            continue
        states = groups[ends[comp]:ends[comp+1]]
        if len(states) == 1:
            result[states] = weight
        else:
            result[states] = weight * _class_distribution(transition[states][:, states])
    total = result.sum()
    if not np.isfinite(total) or total <= 0 or abs(total - 1.) > 1e-9:
        raise RuntimeError("stationary_distribution could not preserve unit mass")
    return result / total


def stationary_distribution(policy_aprime, P_z, *, tol: float = 1e-12,
                            max_iter: int | None = None, mu0=None):
    """Stationary distribution mu(a,z) (n_a, n_z), summing to 1.

    policy_aprime: (n_a, n_z) int indices into the a-grid (a' chosen at each
    (a,z)). P_z: row-stochastic shock transition. The result is the long-run
    occupation measure from mu0 (uniform by default): each recurrent class
    receives its initial mass plus the absorption flow from transient states.
    Within classes, balance uses positive transition rates and also handles
    periodic chains. The one-period stationarity defect must be below tol.
    With max_iter=None (default), return the direct class solution. An integer
    budget requires a forward iterate or detected complete cycle's mean to
    reach that solution within tol (sup norm) in at most max_iter steps.
    Raise RuntimeError when the forward budget is exhausted.
    """
    pol = np.asarray(policy_aprime)
    P = np.asarray(P_z, dtype=float)
    n_a, n_z = pol.shape
    if P.shape != (n_z, n_z):
        raise ValueError(f"P_z must be ({n_z},{n_z}); got {P.shape}")
    if not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError("P_z must contain finite, nonnegative probabilities")
    if not np.allclose(P.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("P_z rows must sum to 1")
    if (not np.all(np.isfinite(pol)) or np.any(pol < 0) or np.any(pol >= n_a)
            or not np.all(pol == np.floor(pol))):
        raise ValueError("policy_aprime must hold valid a-grid indices in [0, n_a)")
    if mu0 is None:
        mu = np.full((n_a, n_z), 1.0 / (n_a * n_z))
    else:
        mu = np.asarray(mu0, dtype=float)
        if (mu.shape != (n_a, n_z) or not np.all(np.isfinite(mu))
                or np.any(mu < 0) or not 0 < mu.sum() < np.inf):
            raise ValueError("mu0 must be finite, nonnegative mass on the state grid with positive total")
        mu = mu / mu.sum()
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    if max_iter is not None and (not isinstance(max_iter, (int, np.integer))
                                 or isinstance(max_iter, (bool, np.bool_)) or max_iter < 1):
        raise ValueError("max_iter must be None or a positive integer")
    transition = joint_transition_matrix(pol, P, sparse=True)
    result = _limiting_distribution(transition, mu.ravel()).reshape(mu.shape)
    if np.max(np.abs(push_distribution(result, pol, P) - result)) >= tol:
        raise RuntimeError("stationary_distribution did not meet the requested one-period tolerance")
    if max_iter is None:
        return result

    # Doubling checkpoints detect a periodic orbit with constant storage.
    # Certifying its mean against the closed-class weights also prevents a
    # nearly absorbing transient from passing on a small one-step defect.
    checkpoint = mu.copy()
    phase_sum = mu.copy()
    window = 1
    length = 0
    for _ in range(max_iter):
        mu = push_distribution(mu, pol, P)
        if np.max(np.abs(mu - result)) < tol:
            return result
        length += 1
        if length > 1 and np.max(np.abs(mu - checkpoint)) < tol:
            if np.max(np.abs(phase_sum / length - result)) < tol:
                return result
        if length == window:
            checkpoint = mu.copy()
            phase_sum = mu.copy()
            window *= 2
            length = 0
        else:
            phase_sum += mu
    raise RuntimeError(f"stationary_distribution did not converge in {max_iter} iterations")


def joint_transition_matrix(policy_aprime, P_z, *, sparse=False):
    """Explicit row-stochastic joint transition over flattened (a,z) [C-order a*n_z+z].

    A row sends mass to (policy(a,z), z') with probability P_z[z,z'].
    The default returns a dense array for small problems. With
    ``sparse=True``, return a SciPy CSR matrix using n_a * nnz(P_z) entries.
    """
    from scipy.sparse import csr_matrix

    pol = np.asarray(policy_aprime, dtype=np.intp)
    P = np.asarray(P_z, dtype=float)
    n_a, n_z = pol.shape
    if P.shape != (n_z, n_z):
        raise ValueError(f"P_z must be ({n_z},{n_z}); got {P.shape}")
    if np.any((pol < 0) | (pol >= n_a)):
        raise ValueError("policy_aprime must hold valid a-grid indices")
    z, zp = np.nonzero(P)
    rows = (np.arange(n_a)[:, None] * n_z + z).ravel()
    cols = (pol[:, z] * n_z + zp).ravel()
    entries = np.tile(P[z, zp], n_a)
    transition = csr_matrix((entries, (rows, cols)), shape=(pol.size, pol.size))
    return transition if sparse else transition.toarray()


__all__ = ["push_distribution", "stationary_distribution", "joint_transition_matrix",
           "lottery_push", "lottery_distribution"]

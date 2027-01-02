"""One scenario loss convention for portfolio construction and evaluation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def uniform_tail(returns: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Boundary loss and mean loss on exactly the worst alpha mass per column."""
    mass = alpha * len(returns)
    # Treat 0.07 * 100 as seven observations, even when rounded slightly up.
    if round(mass) and abs(mass - round(mass)) <= 4 * np.spacing(mass):
        mass = float(round(mass))
    rank = int(np.ceil(mass)) - 1
    worst = np.partition(returns, rank, axis=0)
    boundary = -worst[rank]
    return boundary, (boundary * (mass - rank) - worst[:rank].sum(axis=0)) / mass


def tail_weights(losses: np.ndarray, probabilities: np.ndarray, alpha: float) -> np.ndarray:
    """Worst alpha probability mass, splitting a tied boundary proportionally."""
    positive = np.flatnonzero(probabilities > 0)
    order = positive[np.argsort(-losses[positive])]
    cumulative = np.cumsum(probabilities[order])
    cutoff = losses[order[min(int(cumulative.searchsorted(alpha)), len(order) - 1)]]
    # A binding pair of scenario rows may differ by a few ulps after the
    # LP solve. Make attribution invariant to changes in return units.
    tied = np.isclose(losses, cutoff, rtol=32 * np.finfo(float).eps, atol=0.)
    selected = np.where((losses > cutoff) & ~tied, probabilities, 0.)
    selected[tied] = probabilities[tied] * np.clip(
        (alpha - selected.sum()) / probabilities[tied].sum(), 0., 1.)
    return selected / alpha


@dataclass(frozen=True)
class _Solution:
    weights: np.ndarray
    contributions: np.ndarray
    mean: float
    turnover: float
    nominal: float
    robust: float
    objective: float
    gap: float
    violation: float


def solve_tail_risk(
    returns: np.ndarray, probabilities: np.ndarray, alpha: float,
    lower: np.ndarray, upper: np.ndarray, *,
    radius: float = 0., previous: np.ndarray | None = None,
    max_turnover: float | None = None, penalty: float = 0.,
    target: float | None = None, tolerance: float = 1e-7,
) -> _Solution:
    """Rockafellar-Uryasev LP with finite boxes for a dual lower bound.

    Variables are positions, a free loss threshold, one positive excess per
    scenario, optional absolute position changes and optional largest weight.
    Only the nominal, unpenalized case permits negative lower bounds.
    """
    t, n = returns.shape
    premium = radius / alpha
    if not np.isfinite(premium):
        raise ValueError("wasserstein_radius / alpha is too large")
    # Scale the loss block, including tiny returns. A fully invested long-only
    # portfolio is a convex combination. For shorts use the box bound instead.
    loss_limit = (np.max(np.abs(returns)) if lower.min() >= 0 else
                  np.max(np.abs(returns) @ np.maximum(np.abs(lower), np.abs(upper))))
    scale = float(max(loss_limit, premium, penalty)) or 1.
    r = returns / scale
    change = penalty > 0 or max_turnover is not None
    d = n if change else 0
    h = int(radius > 0)
    # No single scenario needs more than all of the tail probability.
    cost = np.r_[np.zeros(n), 1., np.minimum(probabilities, alpha) / alpha,
                 np.full(d, penalty / scale), np.full(h, premium / scale)]
    lo = np.r_[lower, -1., np.zeros(t + d + h)]
    hi = np.r_[upper, 1., np.full(t, 2.), np.ones(d + h)]
    budget = np.r_[np.ones(n), np.zeros(1 + t + d + h)]
    # Never allocate a dense T by T scenario slack matrix.
    blocks = [sparse.hstack((-r, -np.ones((t, 1)), -sparse.eye(t),
                             sparse.csr_matrix((t, d + h))))]
    rhs = [np.zeros(t)]
    if target is not None:
        blocks.append(sparse.csr_matrix(np.r_[-(probabilities @ r), np.zeros(1 + t + d + h)]))
        rhs.append(np.array([-target / scale]))
    if change:
        assert previous is not None
        for sign in (1., -1.):
            blocks.append(sparse.hstack((sign * sparse.eye(n), sparse.csr_matrix((n, 1 + t)),
                                         -sparse.eye(n), sparse.csr_matrix((n, h)))))
            rhs.append(sign * previous)
        if max_turnover is not None:
            blocks.append(sparse.csr_matrix(np.r_[np.zeros(n + 1 + t), np.ones(n), np.zeros(h)]))
            rhs.append(np.array([max_turnover]))
    if h:
        blocks.append(sparse.hstack((sparse.eye(n), sparse.csr_matrix((n, 1 + t + d)),
                                     -np.ones((n, 1)))))
        rhs.append(np.zeros(n))
    a = sparse.vstack(blocks, format="csr")
    b = np.concatenate(rhs)
    result = linprog(cost, A_ub=a, b_ub=b, A_eq=budget[None, :], b_eq=[1.],
                     bounds=np.column_stack((lo, hi)), method="highs",
                     options={"primal_feasibility_tolerance": 1e-9,
                              "dual_feasibility_tolerance": 1e-9})
    if result.status == 2:
        raise ValueError(f"infeasible portfolio constraints: {result.message}")
    if not result.success:
        raise RuntimeError(f"expected shortfall optimization failed: {result.message}")

    # Reconstruct the economic quantities from positions alone, including
    # fractional mass at the loss threshold. No reliance on arbitrary LP slacks.
    w = np.clip(result.x[:n], lower, upper)
    losses = -(returns @ w)
    q = tail_weights(losses, probabilities, alpha)
    nominal = float(q @ losses)
    robust = nominal + premium * float(np.max(w))
    mean = -float(probabilities @ losses)
    turnover = float(np.abs(w - previous).sum()) if previous is not None else 0.
    objective = robust + penalty * turnover
    violation = max(abs(float(w.sum()) - 1.), 0. if target is None else target - mean,
                    0. if max_turnover is None else turnover - max_turnover)

    # For any y <= 0 and free z, minimize the Lagrangian over the finite
    # variable box. Even inexact dual multipliers give a lower bound.
    y = np.minimum(result.ineqlin.marginals, 0.)
    z = float(result.eqlin.marginals[0])
    reduced = cost - a.T @ y - z * budget
    bound = float(b @ y + z + np.minimum(reduced * lo, reduced * hi).sum())
    gap = abs(objective / scale - bound)
    if (not np.isfinite([objective, mean, violation, gap]).all()
            or violation > tolerance or gap > tolerance or abs(w.sum() - 1.) > 1e-12):
        raise RuntimeError(f"uncertified expected shortfall solution: violation={violation:g}, "
                           f"normalized gap={gap:g}")
    return _Solution(w, -w * (q @ returns), mean, turnover, nominal, robust,
                     objective, gap * scale, violation)

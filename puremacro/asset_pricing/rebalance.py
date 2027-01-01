"""One-period portfolio choice with cash and exact proportional trading costs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from .._tail_risk import tail_weights
from ._research import ResearchReport, dated_frame, finite, readonly
from ._validate import _validate_returns
from .allocation import _vector
from .execution import _fill
from .risk import _check_alpha
from .tail_risk import _scenario_probabilities

__all__ = ["RebalanceResult", "rebalance_expected_shortfall"]


@dataclass(frozen=True)
class RebalanceResult(ResearchReport):
    """One self-financing decision in the order of the supplied risky assets.

    Weights include the effect of paying fees. Signed trades, gross turnover,
    fees, net returns and losses are fractions of *pretrade* wealth. Positive
    shadow prices measure local potential reductions in robust ES per unit
    relaxation of the corresponding constraint. Multipliers at kinks need
    not be unique and do not price finite changes to a policy.
    """

    names: tuple[str, ...]
    weights: np.ndarray
    cash_weight: float
    trades: np.ndarray
    turnover: float
    fee: float
    expected_return: float
    expected_shortfall: float
    robust_expected_shortfall: float
    optimality_gap: float
    constraint_violation: float
    weight_shadow_prices: np.ndarray
    max_cash_shadow_price: float
    min_cash_shadow_price: float
    turnover_shadow_price: float | None

    @property
    def trade_required(self) -> bool:
        return self.turnover > 0

    def as_series(self) -> pd.Series:
        """Post-fee risky targets. The unallocated balance is cash."""
        return pd.Series(self.weights.copy(), index=self.names, name="weight")

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({"asset": self.names, "weight": self.weights,
                             "trade": self.trades, "cap_shadow_price": self.weight_shadow_prices})


def rebalance_expected_shortfall(
    returns: pd.DataFrame, *, previous_weights: Any, cost_bps: float,
    cash_return: float = 0., alpha: float = .05, max_weight: Any = 1.,
    max_cash: float = 1., min_cash: float = 0., max_turnover: float | None = None,
    target_return: float | None = None, wasserstein_radius: float = 0.,
    probabilities: pd.Series | None = None, check_scale: bool = True,
    tolerance: float = 1e-7, buy_bps: Any = 0., sell_bps: Any = 0.,
) -> RebalanceResult:
    """Minimize one-period worst-case expected shortfall after trading fees.

    Supply dated simple-return scenarios in decimals and current long-only
    risky weights, with residual wealth in cash. The cash return is known at
    decision time. Each purchase and sale pays cost_bps on its risky notional.
    Optional buy_bps and sell_bps are additional nonnegative basis points,
    scalar or per asset in scenario order (Series align by name). Together
    each side and the common rate must remain below 10000 bps.
    For each starting dollar the trade buys risky positions x and retains b in
    cash. These obey sum(x) + b = 1 - fee with fees on signed trades x minus
    previous_weights. Caps and the cash band apply to shares of
    remaining wealth. max_turnover limits the sum of absolute trades per
    starting dollar. target_return is a floor on the nominal mean net return.

    Losses are fee - returns @ x - cash_return * b. Each date has equal mass
    unless assigned a probability by date. Average exactly the worst alpha
    probability mass. The L1 Wasserstein-1 stress on unrestricted risky returns
    adds wasserstein_radius * max(x) / alpha. Cash remains deterministic.
    Prefer keeping feasible existing holdings when tied. Reconstruct actual
    execution and require a small gap to a dual bound for the LP relaxation,
    which can be loose under extreme stresses that reward destroying wealth.
    """
    frame = dated_frame(returns, "returns")
    _validate_returns(frame, "returns", check_scale)
    if np.any(frame.to_numpy() < -1):
        raise ValueError("simple returns cannot be below -1")
    names = tuple(frame.columns)
    prior = _vector(previous_weights, names, "previous_weights")
    if np.any(prior < 0) or prior.sum() > 1 + 1e-12:
        raise ValueError("previous_weights must be long-only and unlevered")
    prior = prior / max(1., float(prior.sum()))
    caps = _vector(max_weight, names, "max_weight")
    floor = finite(min_cash, "min_cash", 0)
    ceiling = finite(max_cash, "max_cash", 0)
    if not floor <= ceiling <= 1:
        raise ValueError("require 0 <= min_cash <= max_cash <= 1")
    if np.any(caps < 0) or np.any(caps > 1) or caps.sum() + ceiling < 1 - 1e-12:
        raise ValueError("max_weight is outside [0,1] or infeasible with max_cash")
    cost = finite(cost_bps, "cost_bps", 0) / 10_000
    if cost >= 1:
        raise ValueError("cost_bps must be below 10000")
    for label, extra in (("buy_bps", buy_bps), ("sell_bps", sell_bps)):
        if np.asarray(extra).dtype.kind not in "iuf":
            raise ValueError(f"{label} must be real numeric rates")
    buy = _vector(buy_bps, names, "buy_bps") / 10_000
    sell = _vector(sell_bps, names, "sell_bps") / 10_000
    max_rate = cost + max(float(buy.max()), float(sell.max()))
    if min(buy.min(), sell.min()) < 0 or max_rate >= 1:
        raise ValueError("buy_bps and sell_bps must be nonnegative with combined rates below 10000")
    # For signed trades v, fees equal avg @ abs(v) + skew @ v.
    # The constant term -offset enters the target, budget and dual bound.
    avg = cost + (buy + sell) * .5
    skew = (buy - sell) * .5
    offset = float(skew @ prior)
    rates = (buy, sell) if buy.any() or sell.any() else None
    rf = finite(cash_return, "cash_return")
    if rf <= -1:
        raise ValueError("cash_return must exceed -1")
    limit = None if max_turnover is None else finite(max_turnover, "max_turnover", 0)
    target = None if target_return is None else finite(target_return, "target_return")
    a = _check_alpha(alpha)
    premium = finite(wasserstein_radius, "wasserstein_radius", 0) / a
    if not np.isfinite(premium):
        raise ValueError("wasserstein_radius / alpha is too large")
    tol = finite(tolerance, "tolerance", 0)
    if not 0 < tol <= .01:
        raise ValueError("tolerance must be in (0, .01]")
    p = _scenario_probabilities(probabilities, frame.index)
    active = p > 0
    r, p = frame.to_numpy()[active], p[active]
    t, n = r.shape
    scale = max(float(np.abs(r).max()), abs(rf), max_rate, premium) or 1.

    # Positions x, cash b, absolute trades d, post-fee wealth q, largest
    # exposure h, scaled loss threshold z and one excess u per scenario.
    cash, delta = n, slice(n + 1, 2 * n + 1)
    wealth, peak, threshold = 2 * n + 1, 2 * n + 2, 2 * n + 3
    size = threshold + 1 + t
    excess = slice(threshold + 1, size)
    eye = sparse.eye(size, format="csr")
    x, b, d, q, h = eye[:n], eye[cash], eye[delta], eye[wealth], eye[peak]
    # The first rows determine the order of shadow prices below.
    rows = [x - sparse.csr_matrix(caps[:, None]) @ q, b - ceiling*q, floor*q - b]
    rhs = [np.zeros(n + 2)]
    if limit is not None:
        rows.append(sparse.csr_matrix(d.sum(axis=0)))
        rhs.append(np.array([limit]))
    rows.extend([x - d, -x - d, x - sparse.csr_matrix(np.ones((n, 1))) @ h,
                 -sparse.csr_matrix(r / scale) @ x
                 - sparse.csr_matrix(np.ones((t, 1))) @ eye[threshold] - eye[excess]])
    rhs.extend([prior, -prior, np.zeros(n + t)])
    # Deterministic fees and cash earnings translate the whole loss distribution.
    objective = np.zeros(size)
    objective[delta] = avg / scale
    objective[:n] = skew / scale
    objective[cash] = -rf / scale
    if target is not None:
        mean_row = objective.copy()
        mean_row[:n] -= p @ (r / scale)
        rows.append(sparse.csr_matrix(mean_row))
        rhs.append(np.array([(offset - target) / scale]))
    objective[peak] = premium / scale
    objective[threshold] = 1.
    objective[excess] = np.minimum(p, a) / a
    ub, bounds = sparse.vstack(rows, format="csr"), np.concatenate(rhs)
    eq = np.zeros((2, size))
    eq[0, :n + 1], eq[0, wealth] = 1., -1.
    eq[1, wealth], eq[1, delta], eq[1, :n] = 1., avg, skew
    lo, hi = np.zeros(size), np.ones(size)
    lo[threshold], hi[excess] = -1., 2.
    # ||x - prior||_1 <= q + 1 bounds feasible post-cost wealth away from zero.
    lo[wealth] = (1 - max_rate) / (1 + max_rate)
    result = linprog(objective, A_ub=ub, b_ub=bounds, A_eq=eq, b_eq=[0., 1. + offset],
                     bounds=np.column_stack((lo, hi)), method="highs",
                     options={"primal_feasibility_tolerance": 1e-9,
                              "dual_feasibility_tolerance": 1e-9})
    if result.status == 2:
        raise ValueError(f"infeasible rebalance constraints: {result.message}")
    if not result.success:
        raise RuntimeError(f"rebalance optimization failed: {result.message}")

    # A valid lower bound even with imperfect multipliers follows by minimizing
    # the Lagrangian over the finite variable box, including every slack.
    y = np.minimum(result.ineqlin.marginals, 0.)
    z = result.eqlin.marginals
    reduced = objective - ub.T @ y - eq.T @ z
    bound = float(bounds @ y + (1. + offset) * z[1] - offset / scale
                  + np.minimum(lo * reduced, hi * reduced).sum())

    def execute(weights: np.ndarray) -> RebalanceResult:
        # Reconstruct from the proposed targets alone. Artificial round trips
        # in the LP's absolute trade variables cannot pay for reported losses.
        retained, trades, fee = _fill(weights, prior, cost, rates)
        positions = retained * weights
        turnover = float(np.abs(trades).sum())
        cash_weight = max(0., 1. - float(weights.sum()))
        losses = fee - r @ positions - rf * retained * cash_weight
        mean = -float(p @ losses)
        es = float(tail_weights(losses, p, a) @ losses)
        robust = es + premium * float(positions.max())
        gap = abs(robust / scale - bound) * scale
        violation = max(abs(retained + fee - 1.), float(np.max(weights - caps)),
                        floor - cash_weight, cash_weight - ceiling,
                        0. if target is None else target - mean,
                        0. if limit is None else turnover - limit)
        shadow = -scale * y
        return RebalanceResult(
            names, readonly(weights), cash_weight, readonly(trades), turnover, fee,
            mean, es, robust, gap, violation, readonly(retained * shadow[:n]),
            float(retained * shadow[n]), float(retained * shadow[n + 1]),
            None if limit is None else float(shadow[n + 2]))

    proposal = np.clip(result.x[:n] / result.x[wealth], 0., caps)
    if proposal.sum() > 1 + 1e-9:
        raise RuntimeError("uncertified rebalance: risky weights exceed post-fee wealth")
    candidate = execute(proposal / max(1., float(proposal.sum())))
    hold = execute(prior)
    if (hold.constraint_violation <= 1e-13
            and hold.robust_expected_shortfall <= candidate.robust_expected_shortfall
            + 64 * np.finfo(float).eps * scale):
        candidate = hold
    if (not np.isfinite([candidate.optimality_gap, candidate.constraint_violation,
                         candidate.expected_return]).all()
            or candidate.optimality_gap > tol * scale or candidate.constraint_violation > tol):
        slack = avg @ (result.x[delta] - np.abs(result.x[:n] - prior))
        if slack > tol * scale:
            raise RuntimeError("uncertified rebalance: the LP relaxation spends excess fees "
                               "on fictitious trades under this stress")
        raise RuntimeError(f"uncertified rebalance: violation={candidate.constraint_violation:g}, "
                           f"gap={candidate.optimality_gap:g}")
    return candidate

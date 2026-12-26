"""Global segment search with a linear continuation and endogenous hours."""
from __future__ import annotations

import numpy as np

from ._labor import _allocation


def levels(grid, index, weight):
    """Value of the piecewise-linear policy, including the last grid point."""
    lo = grid[index]
    return lo + weight*(grid[np.minimum(index+1, len(grid)-1)]-lo)


def _choices(m, t, continuation, income, price):
    """Compare every local maximum, including kinks in a nonconcave continuation.

    For slope b of discounted continuation, the envelope condition is
    c**(-gamma) = b. At that point non-labor resources net of saving
    equal c - wage*n. This sets the cash interval where each segment
    has an interior solution. The end of one interval and the start of
    the next bound the cash region where their shared knot is optimal.
    Intervals can overlap after a future retirement decision.
    """
    from .lifecycle import _felicity

    a = np.asarray(m.assets)
    width = np.diff(a)
    cash = m.gross_return[t]*a
    count, size = continuation.shape
    slope = m.beta*m.survival[t]*np.diff(continuation, axis=1)/width
    w = price[:, None]
    positive = slope > 0
    c_star = np.where(positive, slope, 1.)**(-1/m.gamma)
    n_star = np.minimum(1., (w*np.maximum(slope, 0.)/m.chi)**(1/m.nu))
    boundary = np.where(positive, c_star-w*n_star, np.inf)
    left = a[:-1]+boundary
    right = a[1:]+boundary
    # Interleave nodes and open intervals in increasing order of saving.
    # Search the sorted current resources, even when slopes are not monotone.
    low = np.empty((count, 2*size-1), dtype=int)
    high = np.empty_like(low)
    for row in range(count):
        funds = cash + income[row]
        low[row, 0], high[row, -1] = 0, size
        low[row, 2::2] = np.searchsorted(funds, right[row])
        high[row, :-1:2] = np.searchsorted(funds, left[row], side="right")
        low[row, 1::2] = high[row, :-1:2]
        high[row, 1::2] = low[row, 2::2]
    lengths = np.maximum(high-low, 0).ravel()
    group = np.repeat(np.arange(lengths.size), lengths)
    row, code = divmod(group, 2*size-1)
    i = low.ravel()[group]+np.arange(len(group))-(lengths.cumsum()-lengths)[group]
    j, interior = divmod(code, 2)
    spread = np.minimum(j, size-2)
    funds = cash[i]+income[row]
    weight = np.where(interior, (funds-left[row, spread])/width[spread], 0.).clip(0., 1.)
    # An interior solution can round to its right endpoint.
    up = weight == 1.
    j += up
    weight[up] = 0.
    resources = funds-levels(a, j, weight)
    wage = price[row]
    c = resources+wage
    if (c <= 0.).any():
        raise ArithmeticError("infeasible continuous saving candidate")
    n = np.zeros_like(c)
    if np.any(price):
        cap = m.chi*c**m.gamma <= wage
        n[cap] = 1.
        interior_hours = (wage > 0.) & ~cap
        if interior_hours.any():
            c[interior_hours], n[interior_hours] = _allocation(
                resources[interior_hours], wage[interior_hours], m.gamma, m.chi, m.nu
            )
    future = continuation[row, j]
    future += weight*(continuation[row, np.minimum(j+1, size-1)]-future)
    value = (_felicity(c, m.gamma)-m.chi*n**(1+m.nu)/(1+m.nu)
             + m.beta*m.survival[t]*future)
    best = np.full_like(continuation, -np.inf)
    np.maximum.at(best, (row, i), value)
    if not np.isfinite(best).all():
        raise ArithmeticError("unresolved continuous saving maximum")
    # Groups are ordered by the saving level. Use the first maximizer on ties.
    match = np.flatnonzero(value == best[row, i])
    choice = np.full_like(best, len(group), dtype=int)
    np.minimum.at(choice, (row[match], i[match]), match)
    return best, c[choice], n[choice], j[choice], weight[choice]


def continuous_step(m, t, nxt):
    """Combine worker and retiree problems in one segment search."""
    z = len(m.initial)
    age = t+m.first_age
    k = max(0, min(t-m._start+1, len(m.claim_factors)))
    work = z if age < m.mandatory else 0
    v, c, n, weight = (np.zeros_like(nxt) for _ in range(4))
    index = np.zeros_like(v, dtype=int)
    retired = np.zeros_like(v, dtype=bool)
    inputs = np.empty((work+k, v.shape[1]))
    income = np.zeros(work+k)
    wage = np.zeros(work+k)
    if work:
        inputs[:z] = np.asarray(m.transition) @ nxt[:z]
        wage[:z] = m.wage[t]*m.efficiency[t]*(1-m.tax[t])*np.asarray(m.productivity)
    if k:
        inputs[work:] = nxt[z:z+k]
        income[work:] = m.pension[t]*np.asarray(m.claim_factors[:k])
        retired[z:z+k] = True
    rows = slice(z-work, z+k)
    v[rows], c[rows], n[rows], index[rows], weight[rows] = _choices(m, t, inputs, income, wage)
    if m.eligibility <= age <= m.mandatory:
        claim = z + t-m._start
        take = (age == m.mandatory) | (v[claim] > v[:z])
        retired[:z] = take
        for x in (v, c, n, index, weight):
            x[:z] = np.where(take, x[claim], x[:z])
    return v, c, n, index, retired, weight

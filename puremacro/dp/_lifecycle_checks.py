"""Recheck policies, cohort flows and valuation from a returned life-cycle solution."""
from __future__ import annotations

import numpy as np

from .lifecycle import _felicity, _offsets, _step


def collect(s, audit):
    m = s.model
    z = len(m.productivity)
    T, S, A = m._shape
    v, c, n = s.value, s.consumption, s.hours
    j, retired, d = s.policy_index, s.retired, s.distribution
    q = s.policy_weight
    arrays = (v, c, n, j, retired, d, q)
    if (not all(isinstance(x, np.ndarray) and x.shape == m._shape for x in arrays)
            or not all(x.dtype.kind == "f" for x in (v, c, n, d, q))
            or (q < 0).any() or (q >= 1).any() or (q[j == A-1] != 0.).any()
            or j.dtype.kind not in "iu" or retired.dtype.kind != "b"
            or (j < 0).any() or (j >= A).any() or not all(np.isfinite(x).all() for x in arrays)):
        audit.flag("domain", False, "Invalid shape, dtype, number or saving index")
        return
    valid = np.broadcast_to(s.valid_states[:, :, None], m._shape)
    if ((c[valid] <= 0).any() or (n < 0).any() or (n > 1).any() or (d < 0).any()
            or any(x[~valid].any() for x in arrays)):
        audit.flag("domain", False, "Check consumption, hours, probabilities and inactive cells")
        return
    audit.flag("domain", True, "Finite policies with positive consumption and valid support")
    working = valid & ~retired
    durable = (
        not retired[:m._start, :z].any() and not working[m.mandatory-m.first_age:].any()
        and not working[:, z:].any() and not n[retired].any() and (n[working] > 0).all()
    )
    audit.flag("retirement", durable, "Eligibility, compulsory retirement and no work after claiming")
    if not durable:
        return
    assets = np.asarray(m.assets)
    earnings, benefits = s._flows()
    resources = (np.asarray(m.gross_return)[:, None, None]*assets
                 + (1-np.asarray(m.tax))[:, None, None]*earnings + benefits)
    saving_levels = s.saving
    cost = c + saving_levels
    audit.error("budget", (cost-resources)[valid], 1e-9, "Consumption plus saving less resources")
    audit.error("relative_budget", (cost-resources)[valid]/cost[valid], 1e-9, "Budget gap relative to spending")
    if working.any():
        age, state, _ = np.nonzero(working)
        wage = (np.asarray(m.wage)[age]*np.asarray(m.efficiency)[age]
                * np.asarray(m.productivity)[state]*(1-np.asarray(m.tax)[age]))
        gap = m.chi*n[working]**m.nu*c[working]**m.gamma/wage - 1
        audit.error("hours", np.where(n[working] == 1, np.maximum(gap, 0), gap),
                    1e-8, "Intratemporal condition including the time cap")
    audit.error("terminal", saving_levels[-1], 0., "No saving at the terminal age")

    # Rebuild continuations before the CRRA normalization. Its additive
    # constant can hide changes in both the policy and the welfare ranking.
    # Compare discrete controls directly, including the specified tie rules.
    utility = _felicity(np.where(valid, c, 1.), m.gamma) - m.chi*n**(1+m.nu)/(1+m.nu)
    best = np.zeros_like(v)
    utility[~valid] = 0.
    realized = utility.copy()
    exact_policy = True
    predicted = np.zeros_like(d)
    predicted[0, :z, m.assets.index(m.initial_assets)] = m.initial
    P = np.array(m.transition)
    for t in reversed(range(T)):
        nxt = best[t+1] if t < T-1 else np.zeros((S, A))
        best[t], _, _, saving, claim, weight = _step(m, t, nxt)
        if (not np.array_equal(j[t], saving) or not np.array_equal(retired[t], claim)
                or not np.array_equal(q[t], weight)):
            exact_policy = False
        if t == T-1:
            continue
        disc = m.beta*m.survival[t]
        for is_retired, active in ((False, working[t]), (True, retired[t])):
            row, a = np.nonzero(active)
            lower = j[t, row, a]
            fraction = q[t, row, a]
            for idx, share in ((lower, 1.-fraction), (np.minimum(lower+1, A-1), fraction)):
                if is_retired:
                    dest = np.where(row < z, z+t-m._start, row)
                    realized[t, row, a] += disc*share*nxt[dest, idx]
                    np.add.at(predicted[t+1], (dest, idx), share*d[t, row, a])
                else:
                    for next_z in range(z):
                        prob = P[row, next_z]*share
                        realized[t, row, a] += disc*prob*nxt[next_z, idx]
                        np.add.at(predicted[t+1, next_z], idx, prob*d[t, row, a])

    offsets = _offsets(m)[:, None, None]*valid
    audit.flag("policy", exact_policy, "Saving and retirement agree with exhaustive backward optimization")
    audit.error("bellman", v-(best-offsets), 1e-9, "Gap from global optimum of the approximated problem at every state")
    # Scale by the sizes of the additive terms, even when present and
    # future utility cancel near the logarithmic case.
    scale = np.maximum(np.abs(utility)+np.abs(realized-utility), np.finfo(float).tiny)
    audit.error("valuation", (best-realized)/scale, 1e-9, "Relative gap before CRRA normalization")
    audit.error("mass", d.sum(axis=(1, 2))-1, 1e-10, "Conditional cohort shares sum to one")
    audit.error("forward", d-predicted, 1e-10, "Entry, status, asset and productivity flows")
    p = s.profile()
    audit.error("upper_mass", p.upper_mass, 1e-6, "Mass projected onto the last asset node. Widen the grid.")
    audit.error("claims", p.retired-p.claim.cumsum(), 1e-10, "Cumulative claims among survivors")
    value = (s._alive*m.beta**np.arange(T)) @ np.sum(d*utility, axis=(1, 2))
    entry = float(np.dot(m.initial, best[0, :z, m.assets.index(m.initial_assets)]))
    norm = (s._alive*m.beta**np.arange(T)) @ np.sum(d*np.abs(utility), axis=(1, 2))
    audit.error("welfare", (value-entry)/max(norm, np.finfo(float).tiny), 1e-9, "Relative gap in discounted utility before normalization")
    audit.add("grid", "info", f"{m.saving.capitalize()} saving. Refine asset spacing before interpreting results.")

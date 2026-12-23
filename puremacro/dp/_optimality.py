"""Optimality tests that recompute the household's choice from the returned policy.

Each function takes a ``DPSolution`` and an audit and adds its rows. None of
them calls the solver that produced the policy. Tables cover one option and one
shock at a time, assets by next assets, so that a test needs no more memory
than the solve and no solution is too large for it.
"""
from __future__ import annotations

import numpy as np

from puremacro.vfi._scale import value_unit

# Largest accepted loss from the reported choice, as a share of current consumption.
# Like the Euler limit it screens for coarse grids: near a switch between options
# the interpolated continuation has a kink and the loss falls only with the grid.
_CONSUMPTION_LOSS = 1e-2


def _survival(c, T):
    s = c.model._survival
    return np.ones(T) if s is None else np.asarray(s, dtype=float)


def _terminal(c, shape):
    m = c.model
    return np.zeros(shape) if m._terminal is None else np.asarray(m._terminal, dtype=float)


def _continuation(later, P):
    """Expected value by next state and current shock. A state worth -inf that
    can be reached rules the action out, whatever its probability."""
    forbidden = np.isneginf(later)
    if not forbidden.any():
        return later @ P.T
    expected = np.where(forbidden, 0.0, later) @ P.T
    return np.where(forbidden @ (P.T > 0), -np.inf, expected)


def _age_label(c, k, label):
    age, cell = divmod(k, int(np.prod([len(g) for g in c.state_grids])) * len(c.P))
    return f"age={age}, {label(c, cell)}"


def grid_life_cycle(s, audit, tol, label):
    """Backward induction on the grid: value and best-action gaps at every age."""
    from puremacro.vfi.returnfn import build_return_tensor

    c, raw = s._c, s.raw
    V = s._solver_value()
    T, n, n_z = V.shape
    options = [None] if c.d_grid is None else [c.d_grid[k:k + 1] for k in range(len(c.d_grid))]
    later, survival, here = _terminal(c, (n, n_z)), _survival(c, T), np.arange(n)
    gaps = np.empty_like(V)
    for age in range(T - 1, -1, -1):
        params, discount = {"age": age, **s.params}, c.beta * survival[age]
        expected = discount * _continuation(later, c.P) if discount > 0 else np.zeros((n, n_z))
        for z in range(n_z):
            best, chosen = np.full(n, -np.inf), np.full(n, -np.inf)
            for k, option in enumerate(options):
                value = build_return_tensor(c.household, c.a_arg, c.z_arg[z:z + 1], params, option)[0, :, :, 0]
                value = value + expected[:, z, None]
                np.maximum(best, value.max(axis=0), out=best)
                taken = np.ones(n, dtype=bool) if raw.policy_d is None else raw.policy_d[age][:, z] == k
                chosen[taken] = value[raw.policy_aprime[age][taken, z], here[taken]]
            with np.errstate(invalid="ignore"):
                gaps[age][:, z] = np.maximum(abs(V[age][:, z] - chosen), abs(best - chosen))
        later = V[age]
    audit.error("optimality", gaps / value_unit(V), tol,
                "Recomputed value and best-action gaps on this grid at every age",
                labels=lambda k: _age_label(c, k, label))


def categorical_life_cycle(s, audit, tol, label):
    """Best action at every age under the declared categorical law."""
    from puremacro.dp._categorical import _Grid

    c = s._c
    V = s._solver_value()
    T, *shape = V.shape
    survival, later = _survival(c, T), _terminal(c, shape)
    grid = _Grid(c, s.params)
    gaps = np.empty_like(V)
    for age in range(T - 1, -1, -1):
        best, decision = grid.improve(later, c.beta * survival[age], age=age)
        later = V[age]
        gaps[age] = abs(best - V[age])
        for name in ("probability", "destinations"):
            differs = getattr(decision, name) != getattr(s.raw, name)[age]
            gaps[age][differs.any(axis=-1)] = np.inf
    audit.error("optimality", gaps / value_unit(V), tol,
                "Recomputed value and action at every age",
                labels=lambda k: _age_label(c, k, label))


def egm_life_cycle(s, audit, label):
    """Euler inequality at every age, with next period's consumption interpolated.

    Marginal utility is applied after the interpolation: that is the policy the
    solution describes between nodes, and it is exact where consumption is linear.
    """
    from puremacro.dp._egm import EGMPlan
    from puremacro.validation._audit_dp import _kkt

    c, raw = s._c, s.raw
    plan = EGMPlan(c)
    a, P = plan.a, c.P
    T, n, n_z = raw.c.shape
    survival = _survival(c, T)
    _, bequest = plan._terminal()                # marginal terminal value on the grid, or None
    later = None                                 # next age's return and marginal utility
    out = np.empty_like(raw.c)
    for age in range(T - 1, -1, -1):
        params = plan.at_age(s.params, age)
        R, income = plan.budget(s.params, age)
        _, marginal, _ = plan._u_funcs(params, float(np.max(R * a[-1] + income) - a[0]))
        with np.errstate(all="ignore"):
            now = marginal(raw.c[age])
            expected = np.zeros((n, n_z))
            for z in range(n_z):
                savings = raw.aprime[age][:, z]
                if later is not None:
                    gross, marginal_next = later
                    expected[:, z] = gross * sum(
                        P[z, k] * marginal_next(np.interp(savings, a, raw.c[age + 1][:, k])) for k in range(n_z))
                elif bequest is not None:
                    expected[:, z] = np.interp(savings, a, bequest @ P[z])
            out[age] = _kkt((c.beta * survival[age] * expected - now) / now, raw.aprime[age], a)
        later = R, marginal
    audit.error("euler", out, 0.01, "Relative Euler violation at grid nodes, every age",
                labels=lambda k: _age_label(c, k, label))


def discrete_choice_egm(s, audit, label):
    """No option and no savings node may beat the reported choice.

    The value of each reported choice is recomputed as utility plus the
    interpolated continuation, and compared with every pair of an option and a
    next-asset node. The gain is expressed as a share of current consumption.
    """
    from puremacro.dp._egm import EGMPlan

    c, raw = s._c, s.raw
    plan = EGMPlan(c)
    a, P, options = plan.a, c.P, range(plan.dvals.size)
    V = s._solver_value()
    stacked = V if c.finite else V[None]
    T, n, n_z = stacked.shape
    survival = _survival(c, T) if c.finite else np.ones(1)
    noisy = raw.choice_prob is not None
    gains = np.zeros_like(stacked)
    identity = np.zeros_like(stacked)

    def pick(array, t):
        return array[t] if c.finite else array

    for t in range(T):
        age = t if c.finite else None
        params = plan.at_age(s.params, t) if c.finite else s.params
        R, Y = plan.budgets(s.params, age)
        last = c.finite and t == T - 1
        later = _terminal(c, (n, n_z)) if last else stacked[t + 1] if c.finite else stacked[0]
        W = c.beta * survival[t] * (later @ P.T)
        best = np.full((len(options), n, n_z), -np.inf)
        value = np.full_like(best, -np.inf)
        slope = np.zeros_like(best)
        for k, (u, up, _) in enumerate(plan._dc_funcs(params, R, Y)):
            cash = R * a[:, None] + Y[k][None, :]
            with np.errstate(all="ignore"):
                for z in range(n_z):
                    spend = cash[None, :, z] - a[:, None]
                    table = np.where(spend > 0, u(np.where(spend > 0, spend, 1.0)), -np.inf) + W[:, z, None]
                    best[k, :, z] = table.max(axis=0)
                cons = pick(raw.c_by_choice, t)[k] if noisy else pick(raw.c, t)
                nxt = pick(raw.aprime_by_choice, t)[k] if noisy else pick(raw.aprime, t)
                cont = np.stack([np.interp(nxt[:, z], a, W[:, z]) for z in range(n_z)], axis=1)
                value[k] = np.where(cons > 0, u(np.where(cons > 0, cons, 1.0)) + cont, -np.inf)
                slope[k] = up(np.maximum(cons, 1e-300)) * cons
        with np.errstate(all="ignore"):
            if noisy:
                probs = pick(raw.choice_prob, t)
                loss = np.where(probs > 1e-6, (best - value) / slope, 0.0)
                gains[t] = np.max(loss, axis=0)
                total, *_ = plan._combine(value, plan._taste_scale(params))
            else:
                d = np.asarray(pick(raw.policy_d, t))[None]
                total = np.take_along_axis(value, d, axis=0)[0]
                gains[t] = (best.max(axis=0) - total) / np.take_along_axis(slope, d, axis=0)[0]
        identity[t] = total - stacked[t]
    flat = (lambda k: _age_label(c, k, label)) if c.finite else (lambda k: label(c, k))
    audit.error("value_identity", identity / value_unit(V), 1e-6,
                "Reported value minus the value of the reported choice", labels=flat)
    audit.error("optimality", np.maximum(gains, 0.0), _CONSUMPTION_LOSS,
                "Largest gain from another option or savings node, as a share of consumption", labels=flat)


def continuous_time(s, audit, label):
    """Residual of the upwind Hamilton-Jacobi-Bellman equation at the returned value."""
    plan, raw = s._c, s.raw
    a, V = plan.a, s._solver_value()
    income = plan.income(s.params)
    u, _, inverse = plan.felicity.funcs(s.params, float(max(np.max(income), 1.0)))
    rho = float(s.params[f"p_{plan.model._rate}"])
    slope = np.diff(V, axis=0) / np.diff(a)[:, None]
    n, n_z = V.shape
    drift, c = np.zeros((n, n_z)), np.array(income)
    gradient = np.zeros((n, n_z))
    with np.errstate(all="ignore"):
        # Save where the forward difference implies saving, dissave where the
        # backward one implies dissaving, and stay put otherwise and at bounds.
        ahead = inverse(np.maximum(slope, np.finfo(float).tiny))
        up = income[:-1] - ahead > 0
        down = (income[1:] - ahead < 0) & ~np.vstack([up[1:], np.zeros((1, n_z), dtype=bool)])
        for rows, use in ((slice(0, -1), up), (slice(1, None), down)):
            c[rows] = np.where(use, ahead, c[rows])
            gradient[rows] = np.where(use, slope, gradient[rows])
        drift = income - c
        residual = rho * V - u(c) - gradient * drift - V @ plan.P.T
    policy = np.abs(raw.c_policy - c) / np.maximum(c, np.finfo(float).tiny)
    audit.error("optimality", np.abs(residual) / (rho * value_unit(V)), 1e-6,
                "Upwind HJB equation at the returned value, relative to the scale of values",
                labels=lambda k: label(plan, k))
    audit.error("policy", policy, 1e-5, "Consumption minus the optimum implied by V'(a), relative",
                labels=lambda k: label(plan, k))

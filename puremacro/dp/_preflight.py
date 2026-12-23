"""Bounded checks on a loaded Bellman file, without optimizing policies."""

from __future__ import annotations

from math import prod

import numpy as np

from ._expr import ModelSpecError
from .modfile import _applicable_options, _validate_options

# Diagnostic work limits only. The actual solver has its own resource limits.
_MAX_ENTRIES = 1_000_000
_MAX_AGES = 1_000


def _timing(m):
    if m._drift:
        return f"Continuous time. Choose {', '.join(m._controls)} to affect the drift."
    drawn = [*m._bernoulli, *m._categorical]
    choices = [f"{k}(+1)" for k, _ in m._states if k not in m._transitions and k not in drawn]
    choices.extend(opt[0] for opt in (m._discrete, m._continuous) if opt is not None)
    horizon = "Infinite horizon" if not m._horizon else f"Ages 0 through {m._horizon - 1}"
    text = f"{horizon}. Choose {', '.join(choices) or 'no controls'} given current states."
    if m._transitions:
        text += " Transition rules determine " + ", ".join(k + "(+1)" for k in m._transitions) + "."
    if drawn:
        text += " Draw " + ", ".join(k + "(+1)" for k in drawn) + " after choosing."
    if m._shocks:
        text += " Observe current shocks before choosing and average over future shocks."
    return text


def _check_method(c, options):
    m = c.model
    method = options["method"]
    _applicable_options(m, _validate_options(options))
    if m._drift:
        if method != "hjb":
            raise ModelSpecError("continuous-time drift requires method='hjb'")
        if m._params[m._rate] <= 0:
            raise ModelSpecError("use a positive continuous-time discount rate")
        return None
    if m._controls or method == "hjb":
        raise ModelSpecError("hjb requires a continuous-time drift and control")
    if c.finite and m._prices:
        raise ModelSpecError("finite horizons require fixed prices")
    if m._taste is not None and method != "egm":
        raise ModelSpecError("taste shocks require method='egm'")
    if m._bernoulli and m._prices:
        from .equilibria import _validate

        if "equilibria" not in options:
            raise ModelSpecError("a priced Bernoulli model requires equilibria=enumerate")
        _validate(c)
    if method == "egm":
        from ._egm import EGMPlan

        if not c.finite and not 0 < c.beta < 1:
            raise ModelSpecError("stationary EGM requires 0 < beta < 1")
        plan = EGMPlan(c)
        if c.finite:
            plan._terminal()
            plan._survival()
        return plan
    if not (m._categorical or m._bernoulli):
        if c.finite:
            from puremacro.vfi.finite_horizon import FiniteHorizonProblem

            FiniteHorizonProblem(
                a_grid=c.a_arg,
                z_grid=c.z_arg,
                P_z=c.P,
                return_fn=c.household,
                beta=c.beta,
                horizon=m._horizon,
                params=c.param_values(),
                d_grid=c.d_grid,
                terminal_value=m._terminal,
                survival=m._survival,
            )
        else:
            # Constructor checks grids, discounting and the transition kernel.
            c._vfi_problem(c.param_values(), options)
    return None


def _grid_payoffs(c, params, age):
    from puremacro.vfi.returnfn import build_return_tensor

    if age is not None:
        params = {"age": age, **params}
    rewards = build_return_tensor(c.household, c.a_arg, c.z_arg, params, c.d_grid)
    if np.isposinf(rewards).any():
        raise ModelSpecError("positive infinite payoff. Check the domain of the reward")
    feasible = np.isfinite(rewards).any(axis=(0, 1))
    if not feasible.all():
        i, j = np.argwhere(~feasible)[0]
        where = []
        for names, grids, index in (
            (c.state_names, c.state_grids, i),
            (c.shock_names, c.z_grids, j),
        ):
            if grids:
                indices = np.unravel_index(index, tuple(map(len, grids)))
                where.extend(f"{k}={g[idx]:g}" for k, g, idx in zip(names, grids, indices))
        raise ModelSpecError(
            f"no feasible action at {', '.join(where)}. "
            "Check constraints, the reward domain and the next-state grid"
        )


def _probe(c, plan, prices, age, control):
    m = c.model
    params = c.param_values(prices)
    if m._drift:
        income = c.income(params)
        if (income[0] <= 0).any():
            raise ModelSpecError("income must allow positive consumption at the borrowing limit")
        c.felicity.funcs(params, float(max(income.max(), 1.0)))
    elif m._bernoulli:
        from ._stochastic import bernoulli_kernel

        bernoulli_kernel(c, prices)
    elif m._categorical:
        from ._categorical import _Grid

        _Grid(c, params).actions(control, age)
    elif plan is not None:
        gross, income = plan.budgets(params, age)
        if c.finite:
            plan._scalar_R(gross, age)
        # A positive return makes the bottom node the tightest budget.
        if (income.max(axis=0) + (gross - 1) * plan.a[0] <= 0).any():
            raise ModelSpecError("no feasible positive consumption at the borrowing limit")
        values = plan.at_age(params, age) if c.finite else params
        if plan.dname:
            plan._taste_scale(params)
            plan._dc_funcs(values, gross, income)
        else:
            plan._u_funcs(values, float(np.max(gross * plan.a[-1] + income) - plan.a[0]))
    else:
        _grid_payoffs(c, params, age)


def _stationarity(c, plan, prices):
    """Reason why no stationary distribution of assets exists, or None.

    Applies when the budget is ``c + a(+1) = R*a + y``: with income risk and
    ``beta*R >= 1`` assets grow without bound (Chamberlain and Wilson 2000), so
    a solver returns whatever the top of the grid allows. Continuous time has
    the analogous condition ``r >= rho``. None also when no such condition is
    known: finite lives, aggregate risk and other resource constraints.
    """
    m = c.model
    if c.finite or m._categorical or m._bernoulli or m._transitions or m._agg_state:
        return None
    params = c.param_values(prices)
    if m._drift:
        a, income = c.state_grids[0], c.income(params)
        r = (income[-1] - income[0]) / (a[-1] - a[0])
        linear = np.allclose(income - income[0], r * (a[:, None] - a[0]), rtol=0, atol=1e-9 * np.max(np.abs(income)))
        rate = float(params[f"p_{m._rate}"])
        gap = float(np.min(r)) - rate
        if linear and (gap > 1e-12 or (gap >= -1e-12 and len(c.P) > 1)):
            return f"the return {np.min(r):.6g} is not below the discount rate {rate:.6g}"
        return None
    if len(m._states) != 1:
        return None
    from ._egm import EGMPlan

    try:
        gross, _ = (plan or EGMPlan(c)).budgets(params)
    except (ValueError, TypeError, ArithmeticError):
        return None             # the budget is not affine in assets
    growth = c.beta * float(np.min(gross))
    if growth > 1.0 + 1e-12 or (growth >= 1.0 - 1e-12 and len(c.P) > 1):
        return f"beta*R = {growth:.6g} is not below 1"
    return None


def diagnose_dp(model, add, method=None):
    """Use the solver's compiler and constraints. Never run Bellman iterations."""
    m = model.spec
    opts = dict(m._mod_options)
    default = "policy_iteration" if "equilibria" in opts else ("hjb" if m._drift else "vfi")
    if method is None:
        method = opts.get("method", default)
    opts["method"] = method
    add("dp.timing", "info", _timing(m))
    if m._drift:
        from ._hjb import HJBPlan

        c = HJBPlan(m)
    else:
        c = m.check()
    n = prod(map(len, c.state_grids))
    z = len(c.P)
    d = len(m._discrete[1]) if m._discrete else 1
    entries = n * z * d * (1 if m._drift or m._bernoulli else n)
    dimensions = ", ".join(
        f"{k} [{g[0]:g}, {g[-1]:g}] with {len(g)} nodes" for k, g in m._states
    )
    detail = f"{dimensions}. Grid {n} × {z} (endogenous × exogenous). {n * z} states per date."
    if method in ("vfi", "policy_iteration") and not m._drift:
        detail += (
            f" One dense float64 table with {entries} entries uses {8 * entries / 2**20:.3g} MiB."
        )
    add("dp.grid", "info", detail)

    try:
        plan = _check_method(c, opts)
    except (ValueError, TypeError, ArithmeticError) as exc:
        add("dp.method", "fail", f"{method} is incompatible. {exc}")
        return
    add("dp.method", "pass", f"{method} passed the structural checks for this file.")
    if plan is not None and len(m._states) == 2:
        add(
            "dp.feasibility",
            "info",
            "Two-asset EGM checks the budget on sample points only. "
            "Validate the computed policies and refine the grid.",
        )
        return

    if opts.get("distribution", True):
        for case in [{k: v} for k, b in m._prices.items() for v in b] or [{}]:
            reason = _stationarity(c, plan, case)
            if reason is not None:
                where = "".join(f" at {k}={v:g}" for k, v in case.items())
                add(
                    "dp.stationarity",
                    "warning" if case else "fail",
                    f"No stationary distribution exists{where}: {reason}. Households accumulate until "
                    "the top of the asset grid stops them, and every mean depends on that grid.",
                )

    limits = []
    price_cases = [{}]
    if m._prices:
        name, bounds = next(iter(m._prices.items()))
        price_cases = [{name: endpoint} for endpoint in bounds]
        limits.append("Only the two price endpoints are checked. Market clearing needs a solve.")
    controls = [None]
    if m._continuous:
        name, lo, hi = m._continuous
        controls = [lo, 0.5 * lo + 0.5 * hi, hi]
        limits.append(f"Only the bounds and midpoint of {name} are sampled.")
    ages = m._horizon or 1
    work = entries * ages * len(price_cases) * len(controls)
    if work > _MAX_ENTRIES or ages > _MAX_AGES:
        add(
            "dp.feasibility",
            "warning",
            f"Skipped the payoff scan ({work} entries, {ages} dates). "
            f"Preflight checks at most {_MAX_ENTRIES} entries and {_MAX_AGES} dates. "
            "Try a smaller diagnostic grid.",
        )
        return

    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for prices in price_cases:
            for age in range(ages) if c.finite else [None]:
                for control in controls:
                    try:
                        _probe(c, plan, prices, age, control)
                    except (ValueError, TypeError, ArithmeticError) as exc:
                        where = [f"{k}={v:g}" for k, v in prices.items()]
                        if age is not None:
                            where.append(f"age={age}")
                        if control is not None:
                            where.append(f"{m._continuous[0]}={control:g}")
                        suffix = f" ({', '.join(where)})" if where else ""
                        add("dp.feasibility", "fail", f"{exc}{suffix}")
                        return
    if plan is not None or m._drift:
        message = "The budget allows positive consumption at the borrowing limit."
    else:
        message = "Each state has a feasible current action at every tested date."
    add("dp.feasibility", "pass", " ".join([message, *limits]))

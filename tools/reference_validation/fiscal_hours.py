"""Compare debt repayment rules with a labor choice for every household.

Run python -m tools.reference_validation.fiscal_hours
--output tools/reference_validation/fiscal_hours.json from the checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
import pandas as pd
import scipy

import puremacro as pm


ROOT = Path(__file__).resolve().parents[2]
DP = ROOT / "puremacro" / "dp"
SOURCE = DP / "_examples" / "fiscal_hours.mod"
RULES = {"transfer_cut": 0., "payroll_tax": 1.}
TYPES = ("impatient", "patient")
GROUPED = ("C", "H", "labor", "assets", "disposable")
OUTPUTS = ["K", "B", "L", "tau", "rebate", "primary_surplus", *GROUPED,
           *(f"{x}_{kind}" for x in GROUPED for kind in TYPES)]


def load(rule, periods, nodes=160):
    return pm.load(SOURCE, params={"T": periods, "nodes": nodes, "tax_share": RULES[rule]})


def _maxabs(x):
    return float(np.max(np.abs(np.asarray(x))))


def _check(x, tol=1e-8):
    np.testing.assert_allclose(x, 0., rtol=0., atol=tol)
    return _maxabs(x)


def _saving_audit(spec, run, weights, betas, utility):
    """Propagate mass forward by hand and evaluate the household policy backward."""
    c, s, mu = run.consumption, run.savings, run.distributions
    grid, P = spec.assets, spec.P
    if s.min() < grid[0] or s.max() >= grid[-1]:
        raise ValueError("savings outside the supported asset interval")
    euler = np.empty_like(s)
    propagated = np.zeros_like(mu[1:])
    values = run.terminal.value.copy()
    next_c = run.terminal.consumption
    future_r = np.r_[run.path.r.iloc[1:], run.terminal.levels.r]
    constrained = s <= grid[0] + 1e-12
    for t in reversed(range(len(c))):
        for i, beta in enumerate(betas):
            lo = np.searchsorted(grid, s[t, i], side="right") - 1
            f = (s[t, i] - grid[lo]) / (grid[lo+1] - grid[lo])
            marginal, continuation = np.zeros_like(lo, float), np.zeros_like(lo, float)
            for j in range(P.shape[1]):
                mass = mu[t, i] * P[:, j]
                np.add.at(propagated[t, i, :, j], lo, mass * (1-f))
                np.add.at(propagated[t, i, :, j], lo+1, mass * f)
                future = (1-f)*next_c[i, lo, j] + f*next_c[i, lo+1, j]
                marginal += P[:, j] / future**2
                continuation += P[:, j] * ((1-f)*values[i, lo, j] + f*values[i, lo+1, j])
            values[i] = utility[t, i] + beta * continuation
            gap = 1. - beta * (1+future_r[t]) * marginal * c[t, i]**2
            euler[t, i] = abs(np.where(constrained[t, i], np.minimum(gap, 0.), gap))
        next_c = c[t]

    # With gamma=2, scaling baseline consumption by 1+q adds
    # q/(1+q) times expected discounted inverse consumption, holding hours fixed.
    inv = 1/(1-betas[:, None, None]) - run.initial.consumption_value
    gain = values - run.initial.value
    type_max = euler.max(axis=(0, 2, 3))
    _check(type_max, spec.euler_tol)
    errors = {
        "law_of_motion": propagated - mu[1:],
        "constrained_share": (mu[:-1]*constrained).sum((1, 2, 3)) - run.path.constrained_share,
        "euler_mean": (mu[:-1]*euler).sum((1, 2, 3)) - run.path.euler_mean,
        "euler_max": euler.max((1, 2, 3)) - run.path.euler_max,
        "type_euler_max": type_max - run.type_welfare.euler_max,
        "state_cev_percent": 100*gain/(inv-gain) - run.cev_percent,
    }
    stats = {
        "max_euler_error": dict(zip(TYPES, type_max.tolist())),
        "peak_mean_euler_error": dict(zip(TYPES, (
            (mu[:-1]*euler).sum((2, 3)).max(axis=0) / weights
        ).tolist())),
    }
    return errors, stats


def audit(model, run):
    """Recover allocations, budgets, Euler errors and CEVs from individual policies."""
    spec, p = model.spec, run.path
    par = spec.parameters
    if spec.gamma != 2 or not spec.labor or tuple(spec.types) != TYPES:
        raise ValueError("this check assumes two named types with gamma=2 and endogenous hours")
    weights, betas = np.array(list(spec.types.values())).T
    c, h, mu = run.consumption, run.hours, run.distributions
    if np.any(c <= 0.) or np.any((h <= 0.) | (h > 1.)):
        raise ValueError("nonpositive consumption or infeasible hours")
    a, efficiency = spec.assets[:, None], np.exp(spec.efficiency)
    effective = h*efficiency
    labor = (mu[:-1]*effective).sum((1, 2, 3))
    wealth = (mu*a).sum((1, 2, 3))
    opening = np.r_[run.initial.levels.B, p.B.iloc[:-1]]
    alpha, delta = par["alpha"], par["delta"]
    output = p.A * p.K**alpha * labor**(1-alpha)
    wage = (1-alpha)*output/labor
    receipts = p.tau*wage*labor
    correction = par["adjustment"]*(opening - p.debt_target)
    net_wage = ((1-p.tau)*p.w).to_numpy()[:, None, None, None] * efficiency
    income = net_wage*h + p.rebate.to_numpy()[:, None, None, None]
    chi, nu = spec.labor
    wedge = 1 - chi*h**nu*c**2/net_wage
    hours_error = np.where(h >= 1., np.minimum(wedge, 0.), wedge)

    def utility(consumption, hours):
        return 1 - 1/consumption - chi*hours**(1+nu)/(1+nu)

    flow = utility(c, h)
    errors, stats = _saving_audit(spec, run, weights, betas, flow)
    stats.update({
        "min_hours": float(h.min()), "max_hours": float(h.max()),
        "max_hours_foc_error": dict(zip(TYPES, abs(hours_error).max((0, 2, 3)).tolist())),
        "peak_hours_cap_share": float((mu[:-1]*(h >= 1.)).sum((1, 2, 3)).max()),
    })
    errors.update({
        "type_mass": mu.sum((2, 3)) - weights,
        "labor": labor - p.L,
        "wealth": wealth[:-1] - p.K - opening,
        "savings": wealth[1:] - p.next_assets,
        "wage": wage - p.w,
        "interest_rate": alpha*output/p.K - delta - p.r,
        "revenue": receipts - p.revenue,
        "goods": output + (1-delta)*p.K - p.C - (wealth[1:]-p.B),
        "treasury": p.B + receipts - (1+p.r)*opening - p.rebate,
        "extra_tax": receipts - p.base_tax*wage*labor - par["tax_share"]*correction,
        "primary_surplus": receipts - p.rebate - p.r*p.debt_target - correction + p.stimulus,
        "household_budget": c + run.savings - (1+p.r.to_numpy())[:, None, None, None]*a - income,
        "hours_foc": hours_error,
    })
    for key, policy in {"C": c, "H": h, "labor": effective, "assets": a, "disposable": income}.items():
        conditional = (mu[:-1]*policy).sum((2, 3))/weights
        errors[f"conditional_{key}"] = conditional - p[[f"{key}_{g}" for g in TYPES]].to_numpy()
        errors[f"population_{key}"] = conditional @ weights - p[key]

    # Forward average utility under each type's actual sequence of distributions.
    # At T use the inherited mass, which can differ from the stationary mass.
    inv = (mu[0]/run.initial.consumption).sum((1, 2))/weights
    original = (mu[0]*utility(run.initial.consumption, run.initial.hours)).sum((1, 2))/weights
    means = (mu[:-1]*flow).sum((2, 3))/weights
    tail = (mu[-1]*run.terminal.value).sum((1, 2))/weights
    discount = betas**np.arange(len(p))[:, None]
    gain = (1-betas)*((means*discount).sum(axis=0) + betas**len(p)*tail) - original
    errors["type_cev_percent"] = 100*gain/(inv-gain) - run.type_welfare.welfare_percent
    errors["population_cev_percent"] = (
        100*(weights @ gain)/(weights @ (inv-gain)) - run.welfare_percent
    )
    stats["max_discrepancies"] = {key: _check(x) for key, x in errors.items()}
    return stats


def derivatives(rule, periods=40):
    """Shock the transfer at date 1 around the announced nonzero policy."""
    model = load(rule, periods)
    local = model.transition_jacobian(inputs=["stimulus"], dates=[1], outputs=OUTPUTS).require()
    shock = model.spec.parameters["shock"]
    _check(local.intervention_levels.loc[1, "stimulus"] - shock)
    slope = local.jacobian[1, "stimulus"].unstack("output")[OUTPUTS]
    _check(slope.B.iloc[:2] - [0., 1.])
    h = 2e-5
    up, down = (
        model.transition(periods=periods, paths={"stimulus": [0., shock+sign*h]})
        for sign in (1, -1)
    )
    resolved = (up.path[OUTPUTS]-down.path[OUTPUTS])/(2*h)
    return {
        "periods": periods, "date": 1, "baseline_stimulus": shock, "step": h,
        "maximum_absolute_slope_error": _check(slope - resolved, 1e-5),
        "maximum_error_by_output": (slope - resolved).abs().max().to_dict(),
        "max_accounting_derivative": _maxabs(local.check_jacobian),
        "max_one_sided_gap": float(local.diagnostics.slope_gap.max()),
        "first_five_slopes": slope.iloc[:5].to_dict(orient="list"),
        "type_welfare_slope_pp_per_unit_from_resolves": (
            (up.type_welfare.welfare_percent - down.type_welfare.welfare_percent)/(2*h)
        ).to_dict(),
    }


def _summary(model, run):
    first = run.path.iloc[:5]
    changes = ["C", "C_impatient", "C_patient", "H", "H_impatient", "H_patient", "L"]
    return {
        "welfare_percent": run.welfare_percent,
        "type_welfare": run.type_welfare.to_dict(orient="index"),
        "first_five_dates": first[OUTPUTS + ["issuance", "correction"]].to_dict(orient="list"),
        "change_percent": (100*(first[changes]/run.initial.levels[changes]-1)).to_dict(orient="list"),
        "max_market_residual": _maxabs(run.markets),
        "max_check_residual": _maxabs(run.checks),
        "terminal_asset_gap": run.terminal_asset_gap,
        "terminal_total_variation": run.terminal_total_variation,
        "terminal_debt_gap": abs(float(run.path.B.iat[-1] - run.terminal.levels.B)),
        "audit": audit(model, run),
    }


def compare(periods, nodes):
    models = {key: load(key, periods, nodes) for key in RULES}
    results = {key: model.solve() for key, model in models.items()}
    cuts, tax = results["transfer_cut"], results["payroll_tax"]
    initial = {
        field: _check(getattr(cuts.initial, field) - getattr(tax.initial, field), 1e-9)
        for field in ("levels", "distribution", "consumption", "hours", "savings",
                      "value", "consumption_value")
    }
    for run in results.values():
        _check(run.path.B.iloc[:2] - [.2, .225], 1e-9)
    threshold = cuts.welfare_threshold_percent
    differences = tax.cev_percent - cuts.cev_percent
    preferences = {}
    for i, group in enumerate(TYPES):
        mass = cuts.initial.distribution[i] / cuts.initial.distribution[i].sum()
        preferences[group] = {
            "payroll_tax": float(mass[differences[i] > threshold].sum()),
            "transfer_cut": float(mass[differences[i] < -threshold].sum()),
            "unresolved": float(mass[abs(differences[i]) <= threshold].sum()),
        }
    return {
        "periods": periods, "nodes": nodes,
        "common_initial_levels": cuts.initial.levels[OUTPUTS].to_dict(),
        "maximum_initial_discrepancies": initial,
        "closures": {key: _summary(models[key], results[key]) for key in RULES},
        "tax_minus_cut_type_welfare_pp": (
            tax.type_welfare.welfare_percent - cuts.type_welfare.welfare_percent
        ).to_dict(),
        "initial_mass_preferring_each_rule_by_type": preferences,
        "reporting_threshold_pp": threshold,
        "max_debt_path_difference": _maxabs(tax.path.B - cuts.path.B),
    }, results


def _sensitivity(a, b):
    gap = a.path[OUTPUTS] - b.path[OUTPUTS].iloc[:len(a.path)]
    welfare = a.type_welfare.welfare_percent - b.type_welfare.welfare_percent
    losses = a.type_welfare.losers - b.type_welfare.losers
    return {
        "first_40_max_abs_difference": _maxabs(gap.iloc[:40]),
        "all_shared_dates_max_abs_difference": _maxabs(gap),
        "hours_max_abs_difference": _maxabs(gap[["H", "H_impatient", "H_patient"]]),
        "type_welfare_max_abs_difference_pp": _maxabs(welfare),
        "type_loss_share_abs_difference": losses.abs().to_dict(),
    }


def study():
    runs, cases = {}, {}
    for label, periods, nodes in (("baseline", 120, 160), ("extended_horizon", 180, 160),
                                  ("finer_grid", 120, 320), ("extended_finer_grid", 180, 320)):
        cases[label], runs[periods, nodes] = compare(periods, nodes)
    return {
        "case": "Transfer of 0.025 at date 1, announced at date 0. Initial and target debt 0.20.",
        "interpretation": (
            "Hold the fiscal_closures preferences, productivity and 0.40 adjustment rule fixed. "
            "Add a unit time endowment and disutility 8*h^3/3 (Frisch elasticity 0.5). "
            "H is mean hours. L is effective labor. Payroll tax repayment changes the net wage. "
            "Ex-ante CEV scales baseline consumption with baseline hours held fixed. "
            "Type winners and losers compare against no reform. Direct rule comparisons "
            "use the same initial state distribution within each type."
        ),
        "versions": {"python": platform.python_version(), "puremacro": pm.__version__,
                     "platform": platform.system(), "machine": platform.machine(),
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        **cases,
        "horizon_sensitivity": {
            str(n): {rule: _sensitivity(runs[120, n][rule], runs[180, n][rule]) for rule in RULES}
            for n in (160, 320)
        },
        "grid_sensitivity": {
            str(t): {rule: _sensitivity(runs[t, 160][rule], runs[t, 320][rule]) for rule in RULES}
            for t in (120, 180)
        },
        "changing_baseline_derivatives": {rule: derivatives(rule) for rule in RULES},
    }


def write_report(report, output):
    files = [SOURCE, Path(__file__).resolve(), DP.parent / "dynamic.py",
             DP / "economy.py", DP / "economy_jacobian.py", DP / "_economy_trials.py",
             DP / "_economy_markets.py", DP / "_economy_spec.py", DP / "_labor.py", DP / "ha.py"]
    report["file_sha256"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../fiscal_hours.json"))
    args = parser.parse_args()
    write_report(study(), args.output)


if __name__ == "__main__":
    main()

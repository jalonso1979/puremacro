"""Hold mean initial hours fixed across illustrative Frisch elasticities.

From the checkout run python -m tools.reference_validation.fiscal_targets
--output tools/reference_validation/fiscal_targets.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
import pandas as pd
import scipy

import puremacro as pm
from puremacro.dp._labor import _allocation
from . import fiscal_hours
from .fiscal_hours import DP, ROOT, RULES, TYPES, _check, _maxabs


SOURCE = DP / "_examples" / "fiscal_targets.mod"
HOUR_TARGET = .5088409049724569
ELASTICITIES = (.5, .25, 1.)
LEVELS = ["K", "Y", "H", "L", "tau", "C", "at_cap", "at_cap_impatient",
          "at_cap_patient", "H_impatient", "H_patient", "C_impatient", "C_patient"]


def calibrate(elasticity):
    """Fit chi once at the initial equilibrium with a unit time endowment."""
    start = perf_counter()
    model = pm.load(SOURCE, params={"nu": 1/elasticity})
    elapsed = perf_counter() - start
    fit = model.spec.calibration
    row = fit.targets.loc["chi"]
    if not fit.fitted or fit.rank != 1 or not np.isfinite(fit.condition):
        raise ValueError("unidentified hours target")
    _check(row["achieved"] - HOUR_TARGET)
    _check(fit.market_residual)
    chi = model.spec.parameters["chi"]
    if elasticity == .5:
        _check(chi - 8., 1e-6)
    return {
        "frisch": elasticity, "nu": 1/elasticity, "chi": chi,
        "target": row.to_dict(), "rank": fit.rank, "condition": fit.condition,
        "dH_dchi": float(fit.jacobian.iloc[0, 0]), "iterations": fit.iterations,
        "market_residual": fit.market_residual, "seconds": elapsed,
    }


def solve(rule, elasticity, chi, cap, nodes, periods):
    """Use the supplied chi even if the grid or the time endowment changes."""
    start = perf_counter()
    model = pm.load(SOURCE, params={
        "nu": 1/elasticity, "chi": chi, "Tmax": cap, "tax_share": RULES[rule],
        "nodes": nodes, "T": periods,
    })
    fit = model.spec.calibration
    if fit.fitted or model.spec.parameters["chi"] != chi:
        raise ValueError("model refitted a fixed preference parameter")
    run = model.solve()
    elapsed = perf_counter() - start
    _check(fit.targets.loc["chi", "achieved"] - run.initial.levels.H)
    return model.spec, run, elapsed


def audit(spec, run):
    """Recover physical time, labor supply, budgets and welfare from state policies."""
    p, par = run.path, spec.parameters
    cap, chi, nu = par["Tmax"], par["chi"], par["nu"]
    weights, betas = np.array(list(spec.types.values())).T
    if spec.gamma != 2 or tuple(spec.types) != TYPES:
        raise ValueError("the independent CEV calculation assumes gamma=2 and two named types")
    mu, c = run.distributions, run.consumption
    h = cap*run.hours
    if np.any((h <= 0) | (h > cap)) or np.any(c <= 0):
        raise ValueError("infeasible hours or consumption")
    z = np.exp(spec.efficiency)
    wage = ((1-p.tau)*p.w).to_numpy()[:, None, None, None]*z
    wedge = 1 - chi*h**nu*c**2/wage
    income = wage*h + p.rebate.to_numpy()[:, None, None, None]
    labor = (mu[:-1]*h*z).sum((1, 2, 3))
    assets = (mu*spec.assets[:, None]).sum((1, 2, 3))
    opening = np.r_[run.initial.levels.B, p.B.iloc[:-1]]
    receipts = p.tau*p.w*labor
    alpha, delta = par["alpha"], par["delta"]
    output = p.A*p.K**alpha*labor**(1-alpha)
    correction = par["adjustment"]*(opening-p.debt_target)

    def utility(consumption, hours):
        return 1 - 1/consumption - chi*hours**(1+nu)/(1+nu)

    flow = utility(c, h)
    errors, stats = fiscal_hours._saving_audit(spec, run, weights, betas, flow)
    errors.update({
        "time_cap_foc": np.where(h == cap, np.minimum(wedge, 0.), wedge),
        "type_mass": mu.sum((2, 3)) - weights,
        "capital": assets[:-1] - opening - p.K,
        "effective_labor": labor - p.L,
        "production": output - p.Y,
        "factor_prices": p.w*labor - (1-alpha)*output,
        "net_return": p.r + delta - alpha*output/p.K,
        "goods": output + (1-delta)*p.K - p.C - (assets[1:]-p.B),
        "treasury": p.B + receipts - (1+p.r)*opening - p.rebate,
        "payroll_tax": receipts - p.base_tax*p.w*labor - par["tax_share"]*correction,
        "primary_surplus": receipts - p.rebate - p.r*p.debt_target - correction + p.stimulus,
        "budget": c + run.savings - (1+p.r.to_numpy())[:, None, None, None]*spec.assets[:, None]
                  - income,
    })
    for name, policy in (("H", h), ("at_cap", h == cap), ("C", c), ("labor", h*z),
                         ("assets", spec.assets[:, None]), ("disposable", income)):
        means = (mu[:-1]*policy).sum((2, 3))/weights
        cols = [f"{name}_{kind}" for kind in TYPES]
        errors[f"{name}_by_type"] = means - p[cols].to_numpy()
        errors[name] = means @ weights - p[name]

    # Check the initial physical time units separately from transition date 0.
    initial = run.initial
    h0 = cap*initial.hours
    errors["initial_hours"] = (mu[0]*h0).sum() - initial.levels.H
    errors["initial_at_cap"] = (mu[0]*(h0 == cap)).sum() - initial.levels.at_cap
    inv = (mu[0]/initial.consumption).sum((1, 2))/weights
    base = (mu[0]*utility(initial.consumption, h0)).sum((1, 2))/weights
    means = (mu[:-1]*flow).sum((2, 3))/weights
    tail = (mu[-1]*run.terminal.value).sum((1, 2))/weights
    discount = betas**np.arange(len(p))[:, None]
    gain = (1-betas)*((means*discount).sum(axis=0) + betas**len(p)*tail) - base
    errors["type_cev_percent"] = 100*gain/(inv-gain) - run.type_welfare.welfare_percent
    errors["population_cev_percent"] = (
        100*(weights @ gain)/(weights @ (inv-gain)) - run.welfare_percent
    )
    stats.update({
        "max_discrepancies": {key: _check(x) for key, x in errors.items()},
        "max_market_residual": _maxabs(run.markets),
        "max_check_residual": _maxabs(run.checks),
        "max_physical_hours": float(h.max()),
        "peak_cap_share": float(p.at_cap.max()),
        "terminal_debt_gap": abs(float(p.B.iat[-1]-run.terminal.levels.B)),
        "terminal_asset_gap": run.terminal_asset_gap,
        "terminal_total_variation": run.terminal_total_variation,
    })
    return stats


def incidence(spec, cuts, tax):
    """Decompose the type CEV gap using utility gains at each initial state."""
    assets, productivity = spec.assets, spec.efficiency
    if len(productivity) != 3 or np.min(np.diff(productivity)) <= 0 or assets[0] != 0:
        raise ValueError("expected three ordered productivity states and a zero debt limit")
    threshold = cuts.welfare_threshold_percent
    low, middle, high = np.eye(3, dtype=bool)
    zero = (assets == 0)[:, None]
    partitions = {
        "all": {"population": np.ones((len(assets), 3), bool)},
        "productivity": {"low": low, "middle": middle, "high": high},
        "initial_assets": {"zero": zero, "positive": ~zero},
    }
    partitions["joint"] = {
        f"{z}_{a}": mask_z & mask_a
        for z, mask_z in partitions["productivity"].items()
        for a, mask_a in partitions["initial_assets"].items()
    }
    result = {}
    for i, (name, (weight, beta)) in enumerate(spec.types.items()):
        mass = cuts.initial.distribution[i]/weight
        delta = tax.cev_percent[i]-cuts.cev_percent[i]
        prefers_cuts, prefers_tax = delta < -threshold, delta > threshold
        undecided = ~(prefers_cuts | prefers_tax)
        # Ex ante CEV equals 100*G/(I-G) at gamma=2. I is the type
        # mean discounted inverse consumption, G the type utility gain.
        inverse = 1/(1-beta) - cuts.initial.consumption_value[i]
        inv = (mass*inverse).sum()
        t, c = [inverse*run.cev_percent[i]/(100+run.cev_percent[i]) for run in (tax, cuts)]
        contribution = 100*inv*mass*(t-c)/((inv-(mass*t).sum())*(inv-(mass*c).sum()))
        gap = tax.type_welfare.loc[name, "welfare_percent"] - cuts.type_welfare.loc[name, "welfare_percent"]
        result[name] = {}
        for label, masks in partitions.items():
            rows = {}
            for group, mask in masks.items():
                weighted = mass*mask
                size = float(weighted.sum())
                rows[group] = {
                    "share": size,
                    "prefer_cuts": float((weighted*prefers_cuts).sum()/size) if size else None,
                    "prefer_tax": float((weighted*prefers_tax).sum()/size) if size else None,
                    "unresolved": float((weighted*undecided).sum()/size) if size else None,
                    "contribution_pp": float((mask*contribution).sum()),
                }
            _check(sum(row["share"] for row in rows.values()) - 1)
            _check(sum(row["contribution_pp"] for row in rows.values()) - gap, 2e-10)
            result[name][label] = rows
    return result


def _summary(spec, run, elapsed):
    changes = ["H", "H_impatient", "H_patient", "L", "C", "C_impatient", "C_patient"]
    first = run.path.iloc[:3]
    return {
        "passed": True, "seconds": elapsed,
        "welfare_percent": run.welfare_percent,
        "type_welfare": run.type_welfare.to_dict(orient="index"),
        "announcement_payment_repayment": first[["tau", "B", "rebate", "at_cap"]].to_dict("list"),
        "change_percent": (100*(first[changes]/run.initial.levels[changes]-1)).to_dict("list"),
        "audit": audit(spec, run),
    }


def compare(elasticity, chi, cap, nodes, periods):
    """Preserve failures. Withhold paired contrasts unless both policies pass."""
    solutions, failures = {}, {}
    for rule in RULES:
        start = perf_counter()
        try:
            solutions[rule] = solve(rule, elasticity, chi, cap, nodes, periods)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            failures[rule] = {"passed": False, "seconds": perf_counter()-start,
                              "error": type(exc).__name__, "reason": str(exc)}
    return paired_report(elasticity, chi, cap, nodes, periods, solutions, failures)


def paired_report(elasticity, chi, cap, nodes, periods, solutions, failures):
    """Audit completed paths separately from numerical failures during solution."""
    rows = {key: _summary(*values) for key, values in solutions.items()}
    rows.update(failures)
    results = {key: values[1] for key, values in solutions.items()}
    report = {
        "frisch": elasticity, "chi": chi, "Tmax": cap, "nodes": nodes, "periods": periods,
        "closures": rows, "paired": len(results) == len(RULES),
    }
    if results:
        spec = next(iter(solutions.values()))[0]
        initial = next(iter(results.values())).initial
        report.update({
            "initial": initial.levels[LEVELS].to_dict(),
            "fixed_chi_target_error": float(initial.levels.H-HOUR_TARGET),
            "transfer_percent_of_initial_output": 100*spec.parameters["shock"]/initial.levels.Y,
            "initial_share_above_0.6": float(initial.distribution[initial.hours*cap > .6].sum()),
        })
        for run in results.values():
            _check(run.path.B.iloc[:2] - [.2, .225], 1e-9)
    if report["paired"]:
        cuts, tax = results["transfer_cut"], results["payroll_tax"]
        differences = {
            field: _check(getattr(cuts.initial, field) - getattr(tax.initial, field), 1e-9)
            for field in ("levels", "distribution", "consumption", "hours", "savings",
                          "value", "consumption_value")
        }
        report.update({
            "max_initial_discrepancy": max(differences.values()),
            "tax_minus_cut_type_welfare_pp": (
                tax.type_welfare.welfare_percent - cuts.type_welfare.welfare_percent
            ).to_dict(),
            "threshold_pp": cuts.welfare_threshold_percent,
            "initial_state_comparison": incidence(spec, cuts, tax),
        })
    return report, results


def _invariance(reference, shorter):
    """Physical hours and allocations should be unchanged when the cap stays slack."""
    if reference.hours.max() >= .8:
        raise ValueError("the 0.8 cap was assumed to be slack")
    return {
        "path": _check(reference.path[LEVELS]-shorter.path[LEVELS]),
        "hours": _check(reference.hours-.8*shorter.hours),
        "consumption": _check(reference.consumption-shorter.consumption),
        "savings": _check(reference.savings-shorter.savings),
        "distribution": _check(reference.distributions-shorter.distributions),
        "state_welfare_pp": _check(reference.cev_percent-shorter.cev_percent),
    }


def _bisection(resources, wage, gamma, chi, nu):
    """Reference in original time units, including the upper corner."""
    lo = np.maximum(0., -resources/wage)
    hi = np.ones_like(lo)
    for _ in range(49):
        mid = (lo+hi)/2
        c = np.maximum(resources+wage*mid, 0.)
        lower = chi*mid**nu*c**gamma < wage
        lo, hi = np.where(lower, mid, lo), np.where(lower, hi, mid)
    hours = np.where(chi*(resources+wage)**gamma <= wage, 1., (lo+hi)/2)
    return resources+wage*hours, hours


def benchmark():
    """Compare full 160 by 3 allocations with independent bisection, holding inputs fixed."""
    wage = np.array([.8, 1.2, 1.7])
    resources = np.linspace(-.98, 5., 160)[:, None]*wage
    output = {}
    for nu in (1., 4.):
        args = (resources, wage, 2., 8., nu)
        a, b = _allocation(*args), _bisection(*args)
        gap = _check(np.asarray(a)-np.asarray(b), 1e-12)
        times = {"newton": [], "bisection": []}
        methods = {"newton": _allocation, "bisection": _bisection}
        for k in range(5):
            for key in (methods if k % 2 == 0 else reversed(methods)):
                start = perf_counter()
                for _ in range(100):
                    methods[key](*args)
                times[key].append((perf_counter()-start)/100)
        output[str(nu)] = {
            "max_absolute_error": gap, "seconds_per_call": times,
            "median_speedup": float(np.median(times["bisection"])/np.median(times["newton"])),
        }
    return output


def designs():
    for nodes, periods in ((160, 120), (320, 120), (160, 180)):
        for e in ELASTICITIES:
            yield e, 1., nodes, periods
        if periods == 120:
            yield .5, .6, nodes, periods
    yield .5, .8, 160, 120
    yield .5, .6, 640, 120


def assemble(fits, cases):
    """Compare matched runs. An absent pair must never enter a refinement contrast."""
    invariance, horizon, grid = {}, {}, {}
    for rule in RULES:
        reference = cases[.5, 1., 160, 120][1]
        shorter = cases[.5, .8, 160, 120][1]
        if rule in reference and rule in shorter:
            invariance[rule] = _invariance(reference[rule], shorter[rule])
    for e in ELASTICITIES:
        base = cases[e, 1., 160, 120][1]
        for collection, n, t in ((horizon, 160, 180), (grid, 320, 120)):
            other = cases[e, 1., n, t][1]
            if set(base) == set(other) == set(RULES):
                collection[str(e)] = {
                    rule: fiscal_hours._sensitivity(base[rule], other[rule]) for rule in RULES
                }
    cap_grid = {}
    medium, fine = (cases[.5, .6, n, 120][1] for n in (320, 640))
    if set(medium) == set(fine) == set(RULES):
        cap_grid = {rule: fiscal_hours._sensitivity(medium[rule], fine[rule]) for rule in RULES}
    return {
        "design": (
            "Calibrate chi at 160 nodes to initial mean hours, once per Frisch elasticity. "
            "Hold it fixed across rules and refinements. Compare time endowments separately "
            "at chi=8 and Frisch=0.5. Policy hours are fractions of available time. "
            "H and its type means report physical time. A transfer of 0.025 at date 1 is "
            "announced at date 0. Each type's CEV uses its own stationary consumption and "
            "hours. Preference shares condition on the initial state, ignoring differences "
            "inside the reporting band. Contributions sum within each partition separately."
        ),
        "timing": (
            "One BLAS thread requested. Calibration includes a stationary re-solve. "
            "Each policy time covers fixed model loading and nonlinear solution. "
            "Allocation medians use five alternating sets of 100 calls on a 160 by 3 array."
        ),
        "versions": {"python": platform.python_version(), "puremacro": pm.__version__,
                     "platform": platform.system(), "machine": platform.machine(),
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "calibrations": {str(e): fits[e] for e in ELASTICITIES},
        "cases": [cases[key][0] for key in designs()],
        "slack_cap_max_differences": invariance,
        "binding_cap_grid_sensitivity": cap_grid,
        "horizon_sensitivity": horizon, "grid_sensitivity": grid,
        "allocation_benchmark": benchmark(),
    }


def study():
    fits = {e: calibrate(e) for e in ELASTICITIES}
    cases = {}
    for e, cap, n, t in designs():
        chi = fits[e]["chi"] if cap == 1. else 8.
        cases[e, cap, n, t] = compare(e, chi, cap, n, t)
    return assemble(fits, cases)


def write_report(report, output):
    files = [SOURCE, Path(__file__).resolve(), Path(fiscal_hours.__file__).resolve(),
             DP.parent / "dynamic.py", DP / "economy.py", DP / "_economy_spec.py",
             DP / "_economy_calibration.py", DP / "_economy_markets.py", DP / "_labor.py",
             DP / "ha.py"]
    report["file_sha256"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../fiscal_targets.json"))
    args = parser.parse_args()
    write_report(study(), args.output)


if __name__ == "__main__":
    main()

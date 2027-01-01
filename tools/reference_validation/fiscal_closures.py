"""Compare payroll-tax and uniform-transfer responses to the same debt shock.

Run from the checkout with python -m tools.reference_validation.fiscal_closures
--output tools/reference_validation/fiscal_closures.json.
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


ROOT = Path(__file__).resolve().parents[2]
DP = ROOT / "puremacro" / "dp"
SOURCE = DP / "_examples" / "fiscal_closures.mod"
RULES = {"transfer_cut": 0., "payroll_tax": 1.}
OUTPUTS = ["K", "B", "C", "C_impatient", "C_patient", "tau", "rebate", "primary_surplus"]


def _maxabs(value):
    return float(np.max(np.abs(np.asarray(value))))


def _check(value, tolerance):
    np.testing.assert_allclose(value, 0., atol=tolerance, rtol=0)
    return _maxabs(value)


def load(rule, periods, nodes=160):
    return pm.load(SOURCE, params={"T": periods, "nodes": nodes, "tax_share": RULES[rule]})


def audit(model, result):
    """Reconstruct budgets and integrate utility forward from initial population mass."""
    spec, p = model.spec, result.path
    law, consumption = result.distributions, result.consumption
    masses = law.sum(axis=(2, 3))
    weights, betas = np.array(list(spec.types.values())).T
    wealth = law.sum(axis=(1, 3)) @ spec.assets
    labor = law[:-1].sum(axis=(1, 2)) @ np.exp(spec.efficiency)
    means = (law[:-1] * consumption).sum(axis=(2, 3)) / weights
    opening = np.r_[result.initial.levels.B, p.B.iloc[:-1]]
    output = p.A * p.K**spec.parameters["alpha"] * labor**(1-spec.parameters["alpha"])
    wages = (1 - spec.parameters["alpha"]) * output
    receipts = p.tau * wages
    correction = spec.parameters["adjustment"] * (opening - p.debt_target)
    tax_fraction = spec.parameters["tax_share"]
    errors = {
        "type_mass": masses - weights,
        "conditional_consumption": means - p[["C_impatient", "C_patient"]].to_numpy(),
        "population_consumption": means @ weights - p.C,
        "wealth": wealth[:-1] - p.K - opening,
        "goods": output + (1-spec.parameters["delta"]) * p.K - p.C - (wealth[1:] - p.B),
        "households": (1+p.r)*wealth[:-1] + wages - receipts + p.rebate - p.C - wealth[1:],
        "treasury": p.B + receipts - (1+p.r)*opening - p.rebate,
        "extra_tax": receipts - p.base_tax*wages - tax_fraction*correction,
        "primary_surplus": receipts - p.rebate - p.r*p.debt_target - correction + p.stimulus,
    }
    # For gamma=2 the consumption equivalent comes from the ratio of
    # discounted expected inverse consumption. At T use the actual inherited
    # distribution and the continuation value of the stationary policy.
    if spec.gamma != 2 or spec.labor:
        raise ValueError("this independent welfare calculation requires gamma=2 and fixed labor")
    original = (law[0] / result.initial.consumption).sum(axis=(1, 2)) / weights
    flow = (law[:-1] / consumption).sum(axis=(2, 3)) / weights
    continuation = (law[-1] * result.terminal.value).sum(axis=(1, 2)) / weights
    discount = betas ** np.arange(len(p))[:, None]
    reform = ((1-betas) * (discount * flow).sum(axis=0)
              + betas**len(p) * (1 - (1-betas)*continuation))
    errors["type_welfare_percent"] = 100*(original/reform - 1) - result.type_welfare.welfare_percent
    errors["population_welfare_percent"] = (
        100 * ((weights @ original)/(weights @ reform) - 1) - result.welfare_percent
    )
    return {key: _check(value, 1e-8) for key, value in errors.items()}


def _summary(model, result):
    p, initial = result.path, result.initial.levels
    return {
        "welfare_percent": result.welfare_percent,
        "type_welfare": result.type_welfare.to_dict(orient="index"),
        "consumption_change_percent": {
            group: (100 * (p[f"C_{group}"].iloc[:5] / initial[f"C_{group}"] - 1)).tolist()
            for group in model.spec.types
        },
        "first_five_dates": p[OUTPUTS + ["issuance", "correction"]].iloc[:5].to_dict(orient="list"),
        "peak_market_residual": _maxabs(result.markets),
        "peak_check_residual": _maxabs(result.checks),
        "terminal_asset_gap": result.terminal_asset_gap,
        "terminal_total_variation": result.terminal_total_variation,
        "terminal_debt_gap": abs(float(p.B.iat[-1] - result.terminal.levels.B)),
        "maximum_independent_discrepancies": audit(model, result),
    }


def compare(periods, nodes):
    models = {key: load(key, periods, nodes) for key in RULES}
    results = {key: model.solve() for key, model in models.items()}
    cuts, tax = results["transfer_cut"], results["payroll_tax"]
    for field in ("levels", "distribution", "consumption", "savings", "value"):
        _check(getattr(cuts.initial, field) - getattr(tax.initial, field), 1e-9)
    for run in (cuts, tax):
        _check(run.path.B.iloc[:2] - [.2, .225], 1e-9)
    # Both consumption equivalents scale the same lifetime consumption stream.
    # A positive difference above the reporting threshold favors the tax rule.
    differences = tax.cev_percent - cuts.cev_percent
    threshold = cuts.welfare_threshold_percent
    preferences = {}
    for i, group in enumerate(cuts.type_welfare.index):
        mass = cuts.initial.distribution[i] / cuts.initial.distribution[i].sum()
        preferences[group] = {
            "payroll_tax": float(mass[differences[i] > threshold].sum()),
            "transfer_cut": float(mass[differences[i] < -threshold].sum()),
            "unresolved": float(mass[abs(differences[i]) <= threshold].sum()),
        }
    report = {
        "periods": periods, "nodes": nodes,
        "common_initial_levels": cuts.initial.levels[OUTPUTS].to_dict(),
        "closures": {key: _summary(models[key], results[key]) for key in RULES},
        "tax_minus_cut_type_welfare_pp": (
            tax.type_welfare.welfare_percent - cuts.type_welfare.welfare_percent
        ).to_dict(),
        "initial_mass_preferring_each_rule_by_type": preferences,
        "reporting_threshold_pp": threshold,
        "max_debt_path_difference": _maxabs(tax.path.B - cuts.path.B),
    }
    return report, results


def consumption_slopes(local):
    """Separate the direct response to date-1 news from equilibrium feedback."""
    cols = ["C_impatient", "C_patient", "C"]
    return {
        key: getattr(local, key)[1, "stimulus"].unstack("output")[cols].iloc[:5].to_dict(orient="list")
        for key in ("direct", "feedback", "jacobian")
    }


def derivatives(rule):
    """Differentiate the announced reform, then perturb one input date at a time."""
    T, dates = 40, [1, 4]
    model = load(rule, T)
    opts = dict(inputs=["stimulus"], outputs=OUTPUTS, dates=list(range(T)))
    model.solve()
    methods = {"batched": model.transition_jacobian, "serial": model.jacobian}
    elapsed = {name: [] for name in methods}
    results = {}
    for run in range(3):
        for name in (methods if run % 2 == 0 else reversed(methods)):
            start = perf_counter()
            results[name] = methods[name](**opts).require()
            elapsed[name].append(perf_counter() - start)
    local, dense = results["batched"], results["serial"]
    matrices = {}
    for name in ("market_jacobian", "market_forcing", "unknown_jacobian", "direct", "feedback",
                 "jacobian", "check_jacobian"):
        a, b = getattr(local, name), getattr(dense, name)
        pd.testing.assert_frame_equal(a, b, rtol=0, atol=1e-7)
        matrices[name] = _maxabs(a - b)
    checks = []
    for date in dates:
        derivative = local.jacobian[date, "stimulus"].unstack("output")[OUTPUTS]
        for h in (1e-4, 2e-5):
            def perturb(size):
                path = np.zeros(T)
                path[1] = .025
                path[date] += size
                return model.transition(periods=T, paths={"stimulus": path})

            up, down = perturb(h), perturb(-h)
            resolved = (up.path[OUTPUTS] - down.path[OUTPUTS]) / (2*h)
            delta = derivative - resolved
            _check(delta, 1e-4)
            checks.append({
                "stimulus_date": date,
                "step": h,
                "maximum_absolute_slope_error": _maxabs(delta),
                "maximum_error_by_output": delta.abs().max().to_dict(),
                "welfare_slope_pp_per_unit_from_resolves": (
                    (up.type_welfare.welfare_percent - down.type_welfare.welfare_percent)/(2*h)
                ).to_dict(),
            })
    return {
        "periods": T,
        "baseline_stimulus": local.intervention_levels.to_list(),
        "all_intervention_dates": opts["dates"],
        "timing": {
            "protocol": "Three calls per method alternating order after one nonlinear solve. One BLAS thread requested.",
            "seconds": elapsed,
            "median_seconds": {key: float(np.median(times)) for key, times in elapsed.items()},
            "serial_over_batched": float(np.median(elapsed["serial"])/np.median(elapsed["batched"])),
        },
        "max_discrepancies_vs_individual_dated_columns": matrices,
        "max_accounting_derivative": _maxabs(local.check_jacobian),
        "max_one_sided_gap": float(local.diagnostics.slope_gap.max()),
        "first_five_consumption_slopes_to_date_one_transfer": consumption_slopes(local),
        "nonlinear_resolves": checks,
    }


def study(timings):
    base, short = compare(120, 160)
    extended, long = compare(180, 160)
    refined, _ = compare(180, 320)
    sensitivity = {}
    for key in RULES:
        a, b = short[key], long[key]
        early = a.path[OUTPUTS].iloc[:40] - b.path[OUTPUTS].iloc[:40]
        welfare = a.type_welfare.welfare_percent - b.type_welfare.welfare_percent
        sensitivity[key] = {
            "first_40_max_abs_difference": _check(early, 1e-7),
            "type_welfare_max_abs_difference_pp": _check(welfare, 1e-7),
            "all_120_max_abs_difference": _maxabs(a.path[OUTPUTS] - b.path[OUTPUTS].iloc[:120]),
        }
    return {
        "case": "One equal transfer of 0.025 at date 1, announced at date 0. Initial and target debt 0.20.",
        "interpretation": (
            "Fixed labor, a common asset return and a common 0.40 fiscal feedback coefficient. "
            "The payroll tax spreads repayment by earnings. Transfer cuts spread it equally. "
            "Welfare is an ex-ante permanent consumption equivalent relative to no shock. "
            "State preference shares use the common initial distribution."
        ),
        "versions": {"python": platform.python_version(), "puremacro": pm.__version__,
                     "platform": platform.system(), "machine": platform.machine(),
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "baseline": base,
        "extended_horizon": extended,
        "finer_grid": refined,
        "horizon_sensitivity": sensitivity,
        "changing_baseline_derivatives": timings,
    }


def write_report(report, output):
    files = [SOURCE, Path(__file__).resolve(), DP.parent / "dynamic.py",
             DP / "economy.py", DP / "economy_jacobian.py", DP / "_economy_trials.py",
             DP / "_economy_markets.py", DP / "_economy_spec.py"]
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in files}
    report["file_sha256"] = hashes
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../fiscal_closures.json"))
    args = parser.parse_args()
    timings = {key: derivatives(key) for key in RULES}
    write_report(study(timings), args.output)


if __name__ == "__main__":
    main()

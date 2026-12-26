"""Reproduce the six native Dynare 7.2 household checks, without sampling.

Run from the repository root with PYTHONPATH=. and a local copy of the
official examples. The only source variant changes the horizon to 350 in
memory for a separate full solve. All equilibrium equations are preserved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from puremacro.dsge._heterogeneity import run_heterogeneity
from puremacro.dsge.inspection import inspect_mod


def check_two_asset_bounds(ss):
    """Check Euler signs independently using interpolated continuation values."""
    par, x = ss.parameters, ss.policies
    b, a = ss.grids["b"], ss.grids["a"]
    points = np.stack([np.clip(x["b"], b[0], b[-1]), np.clip(x["a"], a[0], a[-1])], axis=-1)
    # Recover the conditional shock probabilities by summing over asset choices.
    shape = x["c"].shape
    ne = shape[0]
    probs = np.stack(
        [ss.transition[:, j * len(b) * len(a) : (j + 1) * len(b) * len(a)].sum(axis=1).A1 for j in range(ne)]
    ).reshape((ne,) + shape)
    wealth = (1 + ss.aggregate["ra"]) * a
    trade = (x["a"] - wealth) / (wealth + par["chi0"])
    marginal = x["c"] ** (-1 / par["eis"])
    cost = par["chi1"] * np.sign(trade) * np.abs(trade) ** (par["chi2"] - 1)
    errors = {}
    for name, lhs in (("a", marginal * (1 + cost)), ("b", marginal)):
        expected = sum(
            pr * RegularGridInterpolator((b, a), policy)(points) for pr, policy in zip(probs, x["V" + name])
        )
        gap = lhs - par["beta_ss"] * expected
        bound = x[name] <= 1e-12
        if np.min(x[name]) < -1e-10 or np.min(gap[bound]) <= 0:
            raise ValueError(f"Invalid {name} choices or binding Euler inequalities")
        np.testing.assert_allclose(np.min(gap[bound]), ss.minimum_multiplier[name], atol=1e-11)
        errors[name] = float(np.max(abs(gap[~bound])))
        if errors[name] > 1e-9:
            raise ValueError(f"Interior {name} Euler residual {errors[name]:g}")
    return errors


def run(source, *, data=None, refine=False):
    report = inspect_mod(source, ordered=True, data=data)
    study = run_heterogeneity(report, data=data, theoretical_only=True, refine_steady_state=refine)
    ss, sol = study.stationary, study.solution
    if refine and study.loaded_stationary.parameters != ss.parameters:
        raise ValueError("Refinement changed the calibration")
    if data is None or refine:
        np.testing.assert_allclose(
            [ss.household_residual, ss.aggregate_residual, ss.distribution_residual], 0, atol=1e-9
        )
    if sol.horizon_stable is None or sol.linear_residual > 1e-7:
        raise ValueError("Inconclusive horizon check or inaccurate aggregate solve")
    result = dict(
        source_hashes={Path(k).name: v for k, v in report.source_hashes.items()},
        omissions=study.omissions,
        refined=refine,
        aggregate=ss.aggregate,
        calibrated={key: float(ss.parameters[key]) for key in ss.calibrated},
        nodes=ss.distribution.size,
        binding_nodes=ss.binding_nodes,
        minimum_slack=ss.minimum_slack,
        minimum_multiplier=ss.minimum_multiplier,
        outside_grid_mass=ss.outside_grid_mass,
        household_residual=ss.household_residual,
        scaled_household_residual=ss.scaled_household_residual,
        aggregate_residual=ss.aggregate_residual,
        distribution_residual=ss.distribution_residual,
        warnings=sol.warnings,
        peak_response=sol.peak_response,
        horizon=sol.horizon,
        horizon_stable=sol.horizon_stable,
        diagnostics=sol.horizon_diagnostics.to_dict("index"),
    )
    if study.simulation.levels is not None:
        result["impact_levels"] = study.simulation.levels.iloc[0].to_dict()
        if data is None or refine:
            result["independent_euler_errors"] = check_two_asset_bounds(ss)
    return result


def check(directory):
    results = {}
    for family in ("hank_two_assets", "hank_one_asset", "krusell_smith_1998"):
        for suffix, refine in (("_steady_state", False), ("", False), ("", True)):
            source = directory / f"{family}{suffix}.mod"
            data = None if suffix else directory
            label = source.stem + ("_refined" if refine else "")
            print(label, flush=True)
            row = results[label] = run(source, data=data, refine=refine)
            unstable = family == "hank_two_assets" and data is None
            if row["horizon_stable"] == unstable:
                raise ValueError(f"Unexpected horizon sensitivity in {label}")
            if family == "hank_two_assets":
                text = source.read_text(encoding="utf8")
                token = "truncation_horizon = 300"
                if text.count(token) != 1:
                    raise ValueError("Expected the original two-asset horizon of 300")
                long = run(text.replace(token, "truncation_horizon = 350"), data=data, refine=refine)
                for name, level in long["impact_levels"].items():
                    expected = row["aggregate"][name] + row["diagnostics"][350]["impact_" + name]
                    np.testing.assert_allclose(level, expected, rtol=1e-7, atol=1e-8)
                results[label + "_350"] = long
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Path to Dynare 7.2 examples/heterogeneity")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON file")
    args = parser.parse_args()
    results = check(args.directory)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"Passed {len(results)} solves. Results written to {args.out}.")


if __name__ == "__main__":
    main()

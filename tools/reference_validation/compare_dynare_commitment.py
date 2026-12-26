"""Check first-order Ramsey commands and welfare against Dynare 7.2.

Supply the upstream examples directory, --matlab /path/to/dynare/matlab
and --out /path/to/summary.json. Only the reviewed files can be run.
Dynare uses temporary, hash-checked copies requesting zero periods.
PureMacro reads the original files. Neither side generates observations.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat

from puremacro.dsge._commitment import commitment_study
from puremacro.dsge._commitment_parse import inspect_source


# The default macros in both reviewed sources select the first-order
# commitment branch and disable the optional data export and estimation.
# The companion .m file contains only the reviewed transfers and formulas.
SOURCES = {
    "nk_ramsey_osr.mod": "d0a7f5c8088d334ef0b43e26fafd34d2047008d959e8772e8c7b4c05b5237afd",
    "nk_ramsey_steady_file.mod": "24ddf4fb40c06e514a2d7adf6af6e02a0b965ab0d8bd9ec6a5a9d85795e7810d",
    "nk_ramsey_steady_file_steadystate.m":
        "a84bd87e6141daad831a01c386b03cee50cc142cf170dc8a1d217bc67789e6f0",
}
COPIES = {
    "nk_ramsey_osr.mod": "f728e5d87ff944bc6e3898bc5eef8cf532eee83899e1ddcda517f86541a27eb5",
    "nk_ramsey_steady_file.mod": "006ebcd48a550870e1e577c500ca6f2f3bb9b40f675525e1bb63a241eb5e1ffa",
}
COMMANDS = ["ramsey_model", "stoch_simul", "evaluate_planner_objective"]
EXPORT = """
addpath(getenv('PM_DYNARE_MATLAB'));
dynare(getenv('PM_RAMSEY_CASE'), 'nograph', 'console', 'nointeractive', 'noclearall');
assert(strcmp(M_.dynare_version, '7.2'));
assert(options_.order==1 && options_.periods==0 && options_.irf==20);
summary=struct();
summary.welfare=oo_.planner_objective_value;
summary.names=M_.endo_names;
summary.selected=oo_.var_list;
summary.irfs=oo_.irfs;
% oo_.steady_state retains initval guesses here. The solved rule stores its levels in dr.ys.
summary.steady=oo_.dr.ys;
summary.covariance=oo_.var;
summary.mean=oo_.mean;
summary.autocorr=oo_.autocorr;
summary.dynare=M_.dynare_version;
summary.octave=version();
summary.periods=options_.periods;
save('-mat7-binary', 'reference.mat', 'summary');
"""


def reviewed_copies(root: Path, work: Path) -> None:
    for name, digest in SOURCES.items():
        raw = (root/name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected Dynare 7.2 source {name}")
        copy = raw.replace(b"periods=500", b"periods=0")
        if sha256(copy).hexdigest() != COPIES.get(name, digest):
            raise ValueError(f"Unexpected reference copy {name}")
        (work/name).write_bytes(copy)
    for name in COPIES:
        report = inspect_source(work/name, None)
        commands = [s for s in report.statements if s.category == "command"]
        if (report.exit_code or [s.name for s in commands] != COMMANDS
                or commands[1].options != {"periods": 0, "order": 1, "irf": 20}):
            raise ValueError(f"Expected only analytical Ramsey commands in {name}")


def reference(work: Path, name: str, matlab: Path, octave: str) -> dict:
    env = {**os.environ, "OCTAVE_HISTFILE": os.devnull,
           "PM_DYNARE_MATLAB": str(matlab.resolve()), "PM_RAMSEY_CASE": Path(name).stem}
    process = subprocess.run([octave, "-qf", "--eval", EXPORT], cwd=work, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    if process.returncode:
        raise RuntimeError(process.stdout[-2000:])
    return loadmat(work/"reference.mat", simplify_cells=True)["summary"]


def compare(path: Path, expected: dict) -> dict:
    study = commitment_study(inspect_source(path, None))
    commands = study.results.invocations
    if ([c.command for c in commands] != COMMANDS or study.requested_periods != 500
            or commands[1].effective_options["periods"] != 0
            or commands[1].result.simulated_moments is not None or expected["periods"] != 0):
        raise ValueError("Expected first-order theoretical commands without observations")
    plan = study.solution
    selected = commands[1].selected_result
    moments = selected.theoretical_moments
    if tuple(expected["selected"]) != selected.variable_names:
        raise ValueError("Selected Ramsey variables differ")
    levels = {**plan.steady.to_dict(), **plan.multipliers.to_dict()}
    if set(expected["names"]) != set(levels) or set(expected["irfs"]) != set(selected.irfs):
        raise ValueError("Steady-state or IRF names differ")
    checks = {}

    def check(label, actual, target):
        a, b = np.asarray(actual), np.asarray(target)
        if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Unexpected shape or nonfinite values in {label}")
        checks[label] = {"count": int(a.size), "max_abs_error": float(np.max(np.abs(a-b)))}

    check("steady_and_multipliers", [levels[k] for k in expected["names"]], expected["steady"])
    check("irfs", [selected.irfs[k] for k in expected["irfs"]], list(expected["irfs"].values()))
    check("mean", moments.moments["Mean"], expected["mean"])
    check("covariance", moments.covariance, expected["covariance"])
    # Two fully stabilized variables have no theoretical variance. Dynare
    # reports infinite entries for their undefined cross-correlations.
    defined = np.diag(expected["covariance"]) > 0.
    ix = np.ix_(defined, defined)
    check("lagged_correlations", [m.to_numpy()[ix] for m in moments.autocorr_matrices],
          [m[ix] for m in expected["autocorr"]])
    actual = commands[2].result
    target = expected["welfare"]
    check("unconditional", actual["unconditional"], target["unconditional"])
    for key in ("steady_initial_multiplier", "zero_initial_multiplier"):
        check(key, actual["conditional"][key], target["conditional"][key])
    return {"source": path.name, "dynare": expected["dynare"], "octave": expected["octave"],
            "commands": COMMANDS, "requested_periods": study.requested_periods,
            "reference_periods": int(expected["periods"]), "puremacro_periods": 0,
            "zero_variance_variables": list(expected["selected"][~defined]),
            "reference_welfare": target, "puremacro_welfare": actual, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("--matlab", type=Path, required=True)
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.examples / "optimal_policy"
    results = []
    for name in COPIES:
        with TemporaryDirectory() as folder:
            work = Path(folder)
            reviewed_copies(root, work)
            result = reference(work, name, args.matlab, args.octave)
        results.append(compare(root/name, result))
    record = {"sources": SOURCES, "zero_period_copies": COPIES, "results": results}
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    if any(c["max_abs_error"] > 1.e-11 for r in results for c in r["checks"].values()):
        raise SystemExit("Ramsey comparison exceeded absolute tolerance 1e-11")


if __name__ == "__main__":
    main()

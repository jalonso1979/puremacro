"""Verify the Chari et al. (2007) steady-state routine in isolation.

Usage: PYTHONPATH=. python tools/reference_validation/check_chari_steady.py
    /path/to/DSGE_mod --out /tmp/chari.json

The original declarations, calibration and model equations are read from the
pinned .mod file. Python computes the VAR intercept normally supplied by the
verbatim block. No host code, shock covariance setup or estimation is run.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import puremacro as pm
from puremacro.dsge._parser import parse_mod_to_dag
from puremacro.dsge._steady_file import attach

REVISION = "26c21f79e4c6a6b19b18e6330edc5b23489907a4"
MODEL = "Chari_et_al_2007/Chari_et_al_2007.mod"
ROUTINE = "Chari_et_al_2007/Chari_et_al_2007_steadystate.m"
DIGESTS = {
    MODEL: "92a27dce2edae894ba20892350bf38909b3edda5a0265119043710ca6c3f3f2a",
    ROUTINE: "c1b8a0f6426f1c6b42802b9f306bb1334a087b961d368acd6a7006a59f0359bb",
}
ATOL = 1e-12


def evaluate(root: Path) -> dict:
    sources = {}
    for name, expected in DIGESTS.items():
        path = root / name
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular file at {name}")
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Expected {name} from DSGE_mod revision {REVISION}")
        sources[name] = data

    # The source has Windows punctuation in comments. Slice the original
    # sections before parsing, leaving the model block itself unchanged.
    text = sources[MODEL].decode("cp1252")
    declarations = text[text.index("\nvar y "):text.index("\nverbatim;")]
    start = text.index("\nmodel;")
    equations = text[start:text.index("\nend;", start) + len("\nend;")]
    dag = parse_mod_to_dag(declarations + equations)
    attach(dag, (root / ROUTINE, sources[ROUTINE].decode("utf-8")))
    names = ("z_bar", "tau_l_bar", "tau_x_bar", "g_bar")
    if (len(dag.equations) != 13 or len(dag.variables) != 13
            or set(dag.calibrated_parameters) != {*names, "beta_hat"}):
        raise ValueError("Unexpected model dimensions or calibration outputs")

    # Recover the VAR intercept from the published mean and transition.
    base = dag.parameter_values
    target = np.array([base[name] for name in names])
    transition = np.array([[base[f"rho_{i}{j}"] for j in "zlxg"] for i in "zlxg"])
    intercept = (np.eye(4) - transition) @ target
    inputs = {f"P0_{name}": float(v) for name, v in zip(names, intercept, strict=True)}
    params, steady = dag.evaluate_calibration(inputs)
    if steady is None:
        raise ValueError("No steady state returned")
    recovered = np.array([params[name] for name in names])
    np.testing.assert_allclose(recovered, target, rtol=0, atol=ATOL)
    np.testing.assert_allclose(params["beta_hat"], base["betta"] / (1 + base["gamma_z"])**base["siggma"],
                               rtol=0, atol=ATOL)

    # Use each original equilibrium equation at a constant path, with every
    # innovation set to zero. This tests levels and terminal log conversions.
    levels = steady | dict.fromkeys(dag.shocks, 0.)
    residuals = []
    for eq in dag.equations:
        state = {(name, date): levels[name] for name, date in eq.variables()}
        residuals.append(float(eq.eval(state, params)))
    np.testing.assert_allclose(residuals, 0., rtol=0, atol=ATOL)
    return dict(
        scope="Isolated steady-state routine with the original calibration and equations. "
              "Python supplied the VAR intercept. No host code, shock covariance setup, "
              "estimation or complete .mod execution.",
        repository="https://github.com/JohannesPfeifer/DSGE_mod", revision=REVISION,
        source_sha256=DIGESTS, puremacro=pm.__version__, absolute_tolerance=ATOL,
        var_intercept=inputs, declared_means={k: base[k] for k in names},
        calibrated_parameters={k: params[k] for k in dag.calibrated_parameters},
        max_abs_mean_error=float(np.max(np.abs(recovered - target))), steady_state=steady,
        equations=len(residuals), residuals_in_model_order=residuals,
        max_abs_residual=max(map(abs, residuals)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="DSGE_mod checkout")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.root.resolve()):
        parser.error("Store the evidence outside the DSGE_mod checkout")
    args.out.write_text(json.dumps(evaluate(args.root), indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")

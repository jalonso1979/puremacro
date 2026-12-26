"""Compare the three fiscal studies to a separately installed Dynare 7.2.

Only the reviewed hashes below may enter the scratch Octave process. Python
takes the unchanged program. Dynare overwrites earlier estimates, so each
reference run stops after its designated command. Suppress plots, including
the graphics-dependent MCMC diagnostics, inside the command on headless hosts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.io import loadmat

import puremacro as pm


FILES = {
    "rbc_irf_matching.mod": "347b8bbccb88ac2223caecd9e78e67f8abe9851c52def70aa96dbb1ce47af9fb",
    "rbc_irf_matching_transformations.m": "335a92fd5f3c681f977c30f01759baf9da5ef5db3fe3fb5688eb1057a119bf28",
    "rbc_irf_matching_data.csv": "d5835c53b60d010ab26faeb84ee5373fc438b177acf289ff6d178046f81cd76c",
}


def _reference(inputs, number, dynare, outdir):
    text = inputs["rbc_irf_matching.mod"].decode()
    end = list(re.finditer(r"method_of_moments\([^;]*;", text))[number - 1].end()
    prefix = text[:end].replace("method_of_moments(", "method_of_moments(nograph,")
    prefix = prefix.replace("mh_nblocks = 2", "nodiagnostic, mh_nblocks = 2")
    stem = f"study{number}"
    path = str(dynare.resolve()).replace("'", "''")
    command = (f"addpath('{path}'); assert(strcmp(dynare_version,'7.2')); disp(version); "
               f"dynare {stem}.mod nointeractive nograph nolog noclearall;")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for name, raw in inputs.items():
            if not name.endswith(".mod"):
                (work / name).write_bytes(raw)
        (work / f"{stem}.mod").write_text(prefix)
        proc = subprocess.run(["octave-cli", "-qf", "--no-history", "--eval", command],
                              cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=180, text=True)
        (outdir / f"{stem}.log").write_text(proc.stdout)
        proc.check_returncode()
        return loadmat(work / stem / "method_of_moments" / f"{stem}_mom_results.mat",
                       simplify_cells=True)


def _compare(spec, fit, ref):
    mom, model = ref["oo_"]["mom"], ref["M_"]
    params = dict(zip(model["param_names"], model["params"]))
    point = {key: float(params[key]) for key in fit.parameters.index}
    # The slice study reports IRFs at the mean of its short chains. Its two
    # AR roots can swap labels. Compare responses at exactly the same point.
    order = list(ref["options_mom_"]["varobs"])
    table = fit.targets.assign(position=fit.targets.variable.map(order.index))
    table = table.sort_values(["position", "period"])
    np.testing.assert_allclose(table.empirical, mom["data_moments"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(table.weight, mom["weighting_info"]["W"].diagonal(), rtol=1e-12)
    path = spec.solve(order=1, params=point).irf("eps_g", horizon=79, size=1.)
    common = np.array([path[row.variable].iat[row.period - 1] * row.model_scale
                       for row in table.itertuples()])
    error = float(np.max(np.abs(common - mom["model_moments"])))
    np.testing.assert_allclose(common, mom["model_moments"], rtol=1e-9, atol=1e-10)
    sse = float((table.weight * (common - table.empirical)**2).sum())
    np.testing.assert_allclose(sse, mom["Q"], rtol=1e-9)
    row = dict(targets=len(table), estimate=fit.estimate_type, dynare_parameters=point,
               python_parameters=fit.parameters.to_dict(), python_sse=fit.objective,
               dynare_sse=float(mom["Q"]), python_sse_at_dynare_parameters=sse,
               max_abs_irf_error_at_dynare_parameters=error)
    if fit.posterior_draws.empty:
        delta = fit.parameters.to_numpy() - np.array(list(point.values()))
        row["max_abs_parameter_error"] = float(np.max(np.abs(delta)))
        np.testing.assert_allclose(delta, 0., atol=2e-5)
        np.testing.assert_allclose(fit.objective, mom["Q"], atol=1e-6, rtol=1e-8)
    else:
        row["retained_draws"] = len(fit.posterior_draws)
        row["comparison"] = "common parameters only, no draw or posterior convergence claim"
    return row


def run(source, dynare, outdir):
    inputs = {name: (source / name).read_bytes() for name in FILES}
    if {k: hashlib.sha256(v).hexdigest() for k, v in inputs.items()} != FILES:
        raise ValueError("expected the reviewed Dynare 7.2 fiscal study and companions")
    outdir.mkdir(parents=True, exist_ok=False)
    spec = pm.load(source / "rbc_irf_matching.mod")
    result = spec.run(data=source)
    fits = [inv.result for inv in result.invocations if inv.command == "method_of_moments"]
    if len(fits) != 3:
        raise ValueError("expected three IRF studies")
    comparisons = [_compare(spec.spec, fit, _reference(inputs, i, dynare, outdir))
                   for i, fit in enumerate(fits, 1)]
    report = dict(sha256=FILES, dynare="7.2", puremacro=pm.__version__, studies=comparisons,
                  reference_options="command prefixes, nograph and MCMC nodiagnostic")
    output = json.dumps(report, indent=2, allow_nan=False)
    (outdir / "comparison.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Dynare 7.2 examples/estimation directory")
    parser.add_argument("--trusted", action="store_true", required=True)
    parser.add_argument("--dynare", type=Path, required=True, help="trusted Dynare matlab directory")
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.dynare, args.outdir)

"""Compare the bundled first-order fiscal response fit to Dynare 7.2.

Requires the reviewed 7.2 examples/estimation/rbc_irf_matching_data.csv
and an explicit, trusted Dynare installation. No script input is accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
from scipy.io import loadmat

import puremacro as pm


SOURCE = Path(__file__).resolve().parents[2] / "puremacro/dsge/_references/fiscal_responses.mod"
MODEL = "fa0e0fce3f057e1249804831fb140031d9300a659357674825edae9fe0f0a6e9"
EMPIRICAL = "d5835c53b60d010ab26faeb84ee5373fc438b177acf289ff6d178046f81cd76c"


def compare(csv: Path, dynare: Path, outdir: Path) -> None:
    source = SOURCE.read_bytes()
    observed = csv.read_bytes()
    if hashlib.sha256(source).hexdigest() != MODEL or hashlib.sha256(observed).hexdigest() != EMPIRICAL:
        raise ValueError("Unreviewed model or empirical IRF file")
    from io import BytesIO
    table = pd.read_csv(BytesIO(observed))
    fit = pm.dynare(SOURCE).method_of_moments
    for var, col in (("spend", "G"), ("output", "Y")):
        rows = fit.targets[fit.targets.variable == var]
        periods = np.arange(2 if var == "spend" else 1, 25)
        np.testing.assert_array_equal(rows.period, periods)
        np.testing.assert_allclose(rows.empirical, table[col].iloc[periods-1], atol=1.e-14, rtol=0)
        np.testing.assert_allclose(rows.weight, 1/table["var_"+col].iloc[periods-1], rtol=1.e-12)
    outdir.mkdir(parents=True, exist_ok=False)
    path = str(dynare.resolve()).replace("'", "''")
    command = (f"addpath('{path}'); assert(strcmp(dynare_version,'7.2')); "
               "disp(version); dynare fiscal_responses.mod nograph nointeractive nolog noclearall;")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        (work / SOURCE.name).write_bytes(source)
        proc = subprocess.run([shutil.which("octave-cli") or "octave-cli", "-qf", "--no-history",
                               "--eval", command], text=True, cwd=work, timeout=180,
                              env=dict(os.environ, OCTAVE_HISTFILE=os.devnull),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (outdir / "engine.log").write_text(proc.stdout, encoding="utf-8")
        errors = [s for s in proc.stdout.splitlines() if s.startswith("error:")]
        graphics = (errors == ["error: no graphics toolkits are available!", "error: called from"]
                    and "graph_comparison_irfs" in proc.stdout)
        if (proc.returncode and not graphics) or "RESULTS FROM IRF_MATCHING ESTIMATION" not in proc.stdout:
            raise RuntimeError("Dynare fit did not finish. See engine.log")
        output = loadmat(work / "fiscal_responses/method_of_moments/fiscal_responses_mode.mat",
                         simplify_cells=True)
    names = list(output["parameter_names"])
    if sorted(names) != sorted(fit.parameters.index):
        raise RuntimeError("Estimated parameters differ")
    mode = pd.Series(output["xparam1"], index=names)
    # Gaussian normalization of the diagonal precision changes the level of
    # the objective. Compare the same weighted residual sum at both optima.
    def sse(p):
        x, lag, y = 0., 0., 0.
        total = 0.
        for t in range(24):
            x, lag = (p.slow+p.fast)*x - p.slow*p.fast*lag + (t == 0), x
            y = p.carry*y + p.multiplier*x
            if t:
                total += (x-table.G[t])**2/table.var_G[t]
            total += (y-table.Y[t])**2/table.var_Y[t]
        return float(total)
    np.testing.assert_allclose(sse(fit.parameters), fit.objective, atol=1e-10, rtol=0)
    np.testing.assert_allclose(sse(mode), fit.objective, atol=1e-6, rtol=0)
    np.testing.assert_allclose(mode, fit.parameters.loc[names], atol=2e-5, rtol=0)
    record = dict(dynare="7.2", version=pm.__version__, data_sha256=EMPIRICAL,
                  model_sha256=MODEL, periods=24, targets=len(fit.targets), graphics_warning=graphics,
                  dynare_estimates=mode.to_dict(), python_estimates=fit.parameters.to_dict(),
                  max_abs_error=float((mode-fit.parameters).abs().max()),
                  dynare_weighted_sse=sse(mode), python_weighted_sse=fit.objective)
    text = json.dumps(record, indent=2, allow_nan=False)
    (outdir / "comparison.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("csv", type=Path)
    arg.add_argument("--dynare", type=Path, required=True)
    arg.add_argument("--trusted", action="store_true", required=True)
    arg.add_argument("--outdir", type=Path, required=True)
    options = arg.parse_args()
    compare(options.csv, options.dynare, options.outdir)

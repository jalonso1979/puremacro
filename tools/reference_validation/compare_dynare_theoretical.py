"""Compare analytical moments, first- and second-order IRFs and report tables on reviewed Dynare 7.2 examples.

External oracle only. Sources are digest-pinned. No command generates observations.
Run with a path to the upstream examples folder and --matlab /path/to/dynare/matlab.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat

import puremacro as pm

CASES = {
    "estimation/gali_2015.mod": "2ca3b3c80aa981608e4ee1161ce6c911948525fdcad1d78ca4042f4c9d17cde5",
    "stochastic_simulations/collard_2001_simulated_moments.mod":
        "86f330e6434e2898f6a3552843081e45eeec360b151fa1874118aa5d39ef3cfe",
    "reporting/collard_2001_reporting.mod":
        "22d65c03fa3d92ff6052e3da2c5c49108ec93136285dec30af01f2046fd88914",
}


def compare(path: Path, digest: str, matlab: Path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected Dynare example {path.name}")
    report = path.name.endswith("_reporting.mod")
    order = 1 if path.name == "gali_2015.mod" else 2
    # Truncate *only* the reference side. In particular never invoke the
    # original Galí command to create and estimate a generated data set.
    source = raw.decode().rsplit("\nstoch_simul", 1)[0]
    if "stoch_simul" in source:
        raise ValueError("Unexpected earlier stoch_simul command")
    # Dynare's standard second-order IRF averages random histories even
    # when periods=0. Evaluate its pruned rule on a single innovation and
    # subtract the zero-innovation baseline instead.
    source = source.replace("\nsteady;", "\nsteady(tolf=1e-12);")
    options = f"order={order},periods=0,nograph," + (
        "irf=0,nomoments,pruning" if report else ("irf=0" if order == 2 else "irf=40,nomoments"))
    evaluate = """dr=oo_.dr; E=zeros(40,M_.exo_nbr); L=chol(M_.Sigma_e,'lower');
        base=simult_(M_,options_,dr.ys,dr,E,2);
        for j=1:M_.exo_nbr
          E(1,:)=L(:,j)';
          dy=simult_(M_,options_,dr.ys,dr,E,2)-base;
          for i=1:M_.endo_nbr
            key=[M_.endo_names{i},'_',M_.exo_names{j}];
            responses.(key)=dy(i,end-39:end);
          end
        end
    """ if order == 2 else "responses=oo_.irfs; "
    if not report and order == 2:
        evaluate = "options_.pruning=true; " + evaluate
    evaluate += " means=oo_.mean; covariance=oo_.var; " if order == 2 and not report else " means=[]; covariance=[]; "

    with TemporaryDirectory() as d:
        work = Path(d)
        (work/"comparison.mod").write_text(f"{source}\nstoch_simul({options});\n")
        cmd = ("addpath('" + str(matlab.resolve()).replace("'", "''") + "');"
               "dynare comparison.mod nograph console nointeractive; "
               + evaluate + "save('-mat7-binary','response.mat','responses','means','covariance');")
        out = subprocess.run(["octave-cli", "-qf", "--eval", cmd], cwd=work, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        if out.returncode:
            raise RuntimeError(out.stdout[-1600:])
        oracle = loadmat(work/"response.mat", simplify_cells=True)
        reference = oracle["responses"]
    study = pm.dynare(path) if report else pm.dynare.theoretical(path)
    irfs = study.stoch_simul.irfs if report else study.irfs
    if path.name == "gali_2015.mod":
        # The source selects yhat only. The oracle requests the complete system.
        reference = {k: v for k, v in reference.items() if k.startswith("yhat_")}
    if not reference or set(reference) - irfs.keys():
        raise ValueError("Missing IRFs")
    comparisons = {}
    for key, values in reference.items():
        native = np.asarray(irfs[key])[:40]
        if native.shape != (40,) or values.shape != (40,):
            raise ValueError("Unmatched IRF horizons")
        comparisons[key] = float(np.max(abs(native - values)))
    final = dict(source=path.name, sha256=digest, reference_options=options,
                 response_values=len(reference)*40, max_error=max(comparisons.values()))
    if order == 2 and not report:
        mu = study.moments.moments["Mean"].to_numpy()
        var = study.moments.covariance.to_numpy()
        np.testing.assert_allclose(mu, oracle["means"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(var, oracle["covariance"], rtol=0, atol=1e-10)
        final.update(max_mean_error=float(np.max(abs(mu - oracle["means"]))),
                     max_covariance_error=float(np.max(abs(var - oracle["covariance"]))))
    if report:
        errors = []
        for table, shock in zip(study.report.tables, ("e", "u")):
            assert table.shape == (9, 6) and str(table.index[0]) == "2022Q1"
            for column in table:
                actual = table[column].to_numpy()
                expected = reference[f"{column}_{shock}"][30:39]
                errors.extend(abs(actual - expected))
        assert len(errors) == 108
        final.update(table_values=len(errors), max_table_error=float(max(errors)))
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("--matlab", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = [compare(args.examples/name, digest, args.matlab) for name, digest in CASES.items()]
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if max(max(r["max_error"], r.get("max_table_error", 0)) for r in results) > 1e-10:
        raise SystemExit("IRF comparison exceeded tolerance")


if __name__ == "__main__":
    main()

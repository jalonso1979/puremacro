"""Compare the unmodified Dynare 7.2 Schorfheide trend example on named variables.

From the checkout, after reviewing the model and installation, run

    PYTHONPATH=. python tools/reference_validation/compare_dynare_trends.py \
        /path/to/dynare-7.2/examples/stochastic_simulations \
        --dynare /path/to/dynare/matlab --trusted --outdir trend-review

Octave and Dynare are only used to obtain the independent reference. Compare
second-order theoretical statistics, excluding stochastic IRF averaging and
the automatically generated, engine-specific auxiliary variable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import puremacro as pm
from tools.reference_validation.compare_dynare_collard import EXPORT, compare

MODEL = "schorfheide_2000_nonstationary.mod"
SHA256 = "50def1ae1b5892e427045b927ce69ed0bf0a1bcfe75c66a8a79ab050d1d21d11"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--trusted", action="store_true", required=True)
    parser.add_argument("--dynare", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    source = (args.folder / MODEL).read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError("expected the reviewed Dynare 7.2 source")
    if not (args.dynare / "dynare.m").is_file():
        raise ValueError("--dynare must contain dynare.m")
    args.outdir.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as scratch:
        folder = Path(scratch)
        path = folder / MODEL
        path.write_bytes(source)
        run = pm.dynare(path)
        r = run.stoch_simul
        if not run.check.is_determinate or r.order != 2 or r.simulated_moments is not None:
            raise ValueError("unexpected determinacy, perturbation order or generated observations")
        env = dict(os.environ, DYNARE_MATLAB=str(args.dynare.resolve()), OCTAVE_HISTFILE=os.devnull)
        with (args.outdir / "octave.log").open("w") as log:
            subprocess.run(["octave-cli", "-qf", "--eval", EXPORT.replace("MODEL_NAME", MODEL)],
                           stdout=log, stderr=subprocess.STDOUT, cwd=folder,
                           env=env, timeout=150, check=True)
        host = json.loads((folder / "versions.json").read_text())
        names = "gM gA k c y P W l d R n".split()
        shocks = ["e_a", "e_m"]
        if (host["endo"][:11] != names or host["exo"] != shocks
                or list(r.variable_names[:11]) != names or list(r.shock_names) != shocks):
            raise ValueError("variable or shock labels differ")
        m = r.theoretical_moments
        pure = {
            "steady": r.dr.ys.loc[names].to_numpy(),
            "mean": m.moments.loc[names, "Mean"].to_numpy(),
            "covariance": m.covariance.loc[names, names].to_numpy(),
            "fevd": m.fevd.xs("Infinity", level="Horizon").loc[names, shocks].to_numpy(),
        }
        for lag in range(1, 6):
            pure[f"acf{lag}"] = m.autocorr_matrix(lag).loc[names, names].to_numpy()
        oracle = {k: np.loadtxt(folder / f"{k}.csv", delimiter=",") for k in pure}
        oracle["steady"] = oracle["steady"][:len(names)]
    checks = compare(pure, oracle)
    report = dict(puremacro=pm.__version__, model=MODEL, order=2, periods=0, sha256=SHA256,
                  host=host, comparison=checks, dynare={k: v.tolist() for k, v in oracle.items()},
                  python={k: v.tolist() for k, v in pure.items()})
    (args.outdir / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(checks, indent=2))
    if any(r["max_abs_error"] > 1e-9 for r in checks.values()):
        raise SystemExit("absolute difference exceeds 1e-9")


if __name__ == "__main__":
    main()

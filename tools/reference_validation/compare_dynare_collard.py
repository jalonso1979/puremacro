"""Verify two original Collard examples against installed Dynare 7.2.

Run from a checkout after reviewing the model, scalar helper and engine:
    PYTHONPATH=. python tools/reference_validation/compare_dynare_collard.py \
        /path/to/dynare-7.2/examples/stochastic_simulations \
        --dynare /path/to/dynare/matlab --trusted --outdir collard-review

Both models request theoretical moments at order two, with periods=0.
The reference uses native Octave. No source or driver is edited. Dynare's
random averaging convention for higher-order IRFs is outside this check.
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

CASES = {
    "analytical": "collard_2001_analytical_steady_state.mod",
    "theoretical": "collard_2001_theoretical_moments.mod",
}
HASHES = {
    CASES["analytical"]: "1dfc7259b90fd5c104bf47de2ea3fd5be5cec28cb55c8f2efa83cb4ba001c786",
    "collard_2001_analytical_steady_state_helper.m": "510176ea9253d6a53e87295222c32db5019bec3690f3161abcf66887e6bee3c3",
    CASES["theoretical"]: "510160122632b831f834a08cf0b6347dc39d0e06606bbec5054e917efc6cbd66",
}
EXPORT = """addpath(getenv('DYNARE_MATLAB'));
dynare('MODEL_NAME', 'noclearall', 'nolog', 'nograph');
assert(options_.periods==0 && options_.order==2 && options_.ar==5);
out = struct('dynare',dynare_version(),'octave',version(),'endo',{M_.endo_names},'exo',{M_.exo_names});
fid=fopen('versions.json','w'); fprintf(fid,'%s',jsonencode(out)); fclose(fid);
dlmwrite('steady.csv',oo_.dr.ys,'precision','%.17g');
dlmwrite('mean.csv',oo_.mean,'precision','%.17g');
dlmwrite('covariance.csv',oo_.var,'precision','%.17g');
dlmwrite('fevd.csv',oo_.variance_decomposition,'precision','%.17g');
for lag=1:5
    dlmwrite(sprintf('acf%d.csv',lag),oo_.autocorr{lag},'precision','%.17g');
end
"""


def compare(left, right):
    result = {}
    for key, v in left.items():
        if v.shape != right[key].shape:
            raise ValueError(f"{key} shape mismatch")
        error = np.abs(v - right[key])
        if not np.isfinite(error).all():
            raise ValueError(f"{key} contains nonfinite values")
        result[key] = {"count": int(error.size), "max_abs_error": float(error.max())}
    return result


def run_case(folder, source, log, env):
    for file, expected in HASHES.items():
        if hashlib.sha256((folder/file).read_bytes()).hexdigest() != expected:
            raise ValueError("input differs from the reviewed Dynare 7.2 source: " + file)
    # Use only the Python reader and solver for the first calculation.
    result = pm.load(folder/source).run().stoch_simul
    if result.order != 2 or result.simulated_moments is not None:
        raise ValueError("the comparison requires theoretical order-2 moments")
    names, shocks = list(result.variable_names), list(result.shock_names)
    moments = result.theoretical_moments
    pure = {
        "steady": result.dr.ys.loc[names].to_numpy(),
        "mean": moments.moments.loc[names, "Mean"].to_numpy(),
        "covariance": moments.covariance.loc[names, names].to_numpy(),
        "fevd": moments.fevd.xs("Infinity", level="Horizon").loc[names, shocks].to_numpy(),
    }
    for lag in range(1, 6):
        pure[f"acf{lag}"] = moments.autocorr_matrix(lag).loc[names, names].to_numpy()
    with log.open("w") as stream:
        subprocess.run(["octave-cli", "-qf", "--eval", EXPORT.replace("MODEL_NAME", source)],
                       cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT,
                       check=True, timeout=150)
    meta = json.loads((folder/"versions.json").read_text())
    if meta["endo"] != names or meta["exo"] != shocks:
        raise ValueError("reported endogenous or shock labels differ")
    native = {k: np.loadtxt(folder/(k+".csv"), delimiter=",") for k in pure}
    return meta, pure, native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--trusted", action="store_true", required=True,
                        help="Authorize execution of reviewed files and installed host code.")
    parser.add_argument("--dynare", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if not (args.dynare/"dynare.m").is_file():
        raise ValueError("--dynare must contain dynare.m")
    env = dict(os.environ, DYNARE_MATLAB=str(args.dynare.resolve()), OCTAVE_HISTFILE=os.devnull)
    args.outdir.mkdir(parents=True, exist_ok=False)
    rows, saved, py, native = {}, {}, {}, {}
    for tag, source in CASES.items():
        with TemporaryDirectory() as scratch:
            folder = Path(scratch)
            for name in HASHES:
                (folder/name).write_bytes((args.folder/name).read_bytes())
            meta, p, n = run_case(folder, source, args.outdir/f"{tag}.log", env)
            saved[tag] = dict(host=meta, native={k: v.tolist() for k, v in n.items()},
                              python={k: v.tolist() for k, v in p.items()})
            py[tag], native[tag] = p, n
            rows[tag] = compare(p, n)
    rows["python_between_files"] = compare(py["analytical"], py["theoretical"])
    rows["dynare_between_files"] = compare(native["analytical"], native["theoretical"])
    report = dict(puremacro=pm.__version__, order=2, periods=0, sha256=HASHES,
                  comparison=rows, values=saved)
    (args.outdir/"comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for tag, checks in rows.items():
        print(tag, sum(r["count"] for r in checks.values()),
              max(r["max_abs_error"] for r in checks.values()))
    if any(r["max_abs_error"] > 1e-10 for checks in rows.values() for r in checks.values()):
        raise SystemExit("absolute difference above 1e-10, see comparison.json")


if __name__ == "__main__":
    main()

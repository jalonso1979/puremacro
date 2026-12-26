"""Export the archived U.S. inflation posterior directly from Dynare and Octave.

Requires the directory containing dynare.m. Writes only to a new output
directory. The model, dates and full observation vector are checked before
saving a reference. No PureMacro parser or numerical routines are imported.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import loadmat, savemat

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tests/fixtures/dynare_inflation_posterior/inflation.mod"
DATA = ROOT / "puremacro/dsge/_sw07_usmodel_data.csv"


def export(directory: Path, dynare: Path, octave: str):
    if not (dynare / "dynare.m").is_file():
        raise ValueError("--dynare must contain dynare.m")
    source, raw = MODEL.read_bytes(), DATA.read_bytes()
    reader = csv.DictReader(s for s in StringIO(raw.decode()) if not s.startswith("#"))
    history = [r for r in reader if "1966Q1" <= r["date"] <= "2004Q4"]
    dates = [f"{y}Q{q}" for y in range(1966, 2005) for q in range(1, 5)]
    observations = np.array([float(r["infl"]) for r in history])
    if ([r["date"] for r in history] != dates or not np.isfinite(observations).all()
            or source.count(b"estimation(") != 1):
        raise ValueError("invalid dates, inflation or number of commands")
    program = source.replace(b"estimation(", b"estimation(datafile=historical,")
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "dref.mod").write_bytes(program)
    savemat(directory / "historical.mat", {"infl": observations}, oned_as="column")
    path = str(dynare.resolve()).replace("'", "''")
    commands = (
        f"addpath('{path}'); dynare dref.mod nolog noclearall; "
        "assert(options_.mh_replic==0 && options_.mode_compute==8 && options_.lik_init==1); "
        "assert(options_.first_obs==41 && options_.nobs==116 && options_.presample==4); "
        "assert(options_.cova_compute==1); "
        "dynare_release=dynare_version; octave_release=version; "
        "save('versions.mat','dynare_release','octave_release','-v7');"
    )
    with (directory / "dynare.log").open("wb") as log:
        subprocess.run([octave, "-qf", "--no-history", "--eval", commands], cwd=directory,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    versions = loadmat(directory / "versions.mat", simplify_cells=True)
    output = directory / "dref/Output"
    mode = loadmat(output / "dref_mode.mat", simplify_cells=True)
    results = loadmat(output / "dref_results.mat", simplify_cells=True)
    names = list(mode["parameter_names"])
    if sorted(names) != ["mu", "rho", "stderr e"]:
        raise ValueError("unexpected estimated parameters")
    joint = -float(mode["fval"])
    evidence = float(results["oo_"]["MarginalDensity"]["LaplaceApproximation"])
    chol = np.linalg.cholesky(mode["hh"])
    logdet_half = np.log(np.diag(chol)).sum()
    np.testing.assert_allclose(evidence, joint + 1.5 * np.log(2*np.pi) - logdet_half,
                               rtol=0, atol=1e-9)
    report = dict(
        dynare=versions["dynare_release"], octave=versions["octave_release"],
        data_sha256=sha256(raw).hexdigest(), model_sha256=sha256(source).hexdigest(),
        program_sha256=sha256(program).hexdigest(),
        exporter_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        data_first=dates[0], sample_first=dates[40], score_first=dates[44], last=dates[-1],
        log_joint=joint, laplace_log_marginal_likelihood=evidence,
        estimates=dict(zip(names, mode["xparam1"])),
        curvature_order=names, curvature=mode["hh"].tolist(),
    )
    (directory / "reference.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dynare", type=Path, required=True)
    parser.add_argument("--octave", default="octave-cli")
    args = parser.parse_args()
    export(args.directory, args.dynare, args.octave)

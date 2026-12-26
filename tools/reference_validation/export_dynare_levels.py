"""Estimate gross US inflation in levels using Dynare 7.2 on historical data.

The fixed model and data are in the checkout. The optional reference
comparison needs Octave and Dynare. PureMacro is never imported here.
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
MODEL = ROOT / "tests/fixtures/dynare_inflation_levels/gross.mod"
DATA = ROOT / "puremacro/dsge/_sw07_usmodel_data.csv"


def export(directory: Path, dynare: Path, octave: str) -> None:
    source, raw = MODEL.read_bytes(), DATA.read_bytes()
    digest = sha256(source).hexdigest()
    if digest != "8e36cd551fdd4592c07770e146f4e7a412d5dd0b0ea7b030a8d49413425477c2":
        raise ValueError("Expected the reviewed gross inflation program")
    if not (dynare / "dynare.m").is_file():
        raise ValueError("--dynare must point to the directory containing dynare.m")
    rows = csv.DictReader(s for s in StringIO(raw.decode()) if not s.startswith("#"))
    selected = [row for row in rows if "1966Q1" <= row["date"] <= "2004Q4"]
    dates = [f"{y}Q{q}" for y in range(1966, 2005) for q in range(1, 5)]
    levels = np.exp(np.asarray([float(r["infl"]) for r in selected]) / 100)
    if [r["date"] for r in selected] != dates or not np.isfinite(levels).all():
        raise ValueError("Unexpected gross inflation dates or values")
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "dref.mod").write_bytes(source)
    savemat(directory / "historical.mat", {"gross": levels}, oned_as="column")
    path = str(dynare.resolve()).replace("'", "''")
    script = (
        f"addpath('{path}'); dynare dref.mod nolog noclearall; "
        "assert(options_.silent_optimizer && options_.mode_compute==5 && options_.order==1); "
        "assert(~options_.mh_replic && ~options_.loglinear && options_.lik_init==1); "
        "assert(options_.first_obs==41 && options_.nobs==100 && options_.presample==2); "
        "dynare_release=dynare_version; octave_release=version; "
        "save('versions.mat','dynare_release','octave_release','-v7');"
    )
    with (directory / "dynare.log").open("wb") as log:
        subprocess.run([octave, "-qf", "--no-history", "--eval", script], cwd=directory,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    versions = loadmat(directory / "versions.mat", simplify_cells=True)
    mode = loadmat(directory / "dref/Output/dref_mode.mat", simplify_cells=True)
    estimates = dict(zip(mode["parameter_names"], mode["xparam1"]))
    if set(estimates) != {"mu", "rho", "stderr innovation"}:
        raise ValueError("Unexpected Dynare estimates")
    result = dict(
        dynare=versions["dynare_release"], octave=versions["octave_release"],
        data_sha256=sha256(raw).hexdigest(), model_sha256=digest,
        exporter_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        data_first=dates[0], sample_first=dates[40], score_first=dates[42], last=dates[139],
        log_likelihood=-float(mode["fval"]), estimates=estimates,
    )
    (directory / "reference.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dynare", type=Path, required=True)
    parser.add_argument("--octave", default="octave-cli")
    args = parser.parse_args()
    export(args.directory, args.dynare, args.octave)

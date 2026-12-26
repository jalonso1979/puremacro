"""Run the unchanged price_signal.mod against observed SW07 inflation in Dynare.

Use a new output folder. Install Dynare and Octave and pass the directory
containing dynare.m. Independent of the PureMacro solver and data reader.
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
MODEL = ROOT / "puremacro/dsge/_references/price_signal.mod"
DATA = ROOT / "puremacro/dsge/_sw07_usmodel_data.csv"


def export(directory, dynare, octave):
    if not (dynare / "dynare.m").is_file():
        raise ValueError("--dynare must contain dynare.m")
    directory.mkdir(parents=True, exist_ok=False)
    source, raw = MODEL.read_bytes(), DATA.read_bytes()
    rows = csv.DictReader(line for line in StringIO(raw.decode()) if not line.startswith("#"))
    sample = [row for row in rows if "1966Q1" <= row["date"] <= "2004Q4"]
    dates = [f"{y}Q{q}" for y in range(1966, 2005) for q in range(1, 5)]
    if [r["date"] for r in sample] != dates:
        raise ValueError("unexpected inflation dates")
    values = np.asarray([float(r["infl"]) for r in sample])
    savemat(directory / "historical.mat", {"infl": values}, oned_as="column")
    (directory / MODEL.name).write_bytes(source)
    path = str(dynare.resolve()).replace("'", "''")
    commands = (
        f"addpath('{path}'); dynare price_signal.mod nolog noclearall; "
        "assert(options_.mh_replic==0 && options_.mode_compute==0 && options_.lik_init==1); "
        "assert(options_.first_obs==41 && options_.nobs==116 && options_.presample==4); "
        "assert(options_.forecast==8 && options_.filtered_vars && options_.smoother); "
        "dynare_release=dynare_version; octave_release=version; "
        "filtered_variables=oo_.FilteredVariables; updated_variables=oo_.UpdatedVariables; "
        "smoothed_variables=oo_.SmoothedVariables; smoothed_shocks=oo_.SmoothedShocks; "
        "smoothed_measurement_errors=oo_.SmoothedMeasurementErrors; "
        "forecast=oo_.forecast; probability=options_.forecasts.conf_sig; "
        "save('observed.mat','dynare_release','octave_release','filtered_variables',"
        "'updated_variables','smoothed_variables','smoothed_shocks',"
        "'smoothed_measurement_errors','forecast','probability','-v7');"
    )
    with (directory / "dynare.log").open("wb") as log:
        subprocess.run([octave, "-qf", "--no-history", "--eval", commands], cwd=directory,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    native = loadmat(directory / "observed.mat", simplify_cells=True)
    report = {
        "dynare": native.pop("dynare_release"), "octave": native.pop("octave_release"),
        "data_sha256": sha256(raw).hexdigest(), "model_sha256": sha256(source).hexdigest(),
        "exporter_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_first": dates[0], "sample_first": dates[40], "score_first": dates[44],
        "last": dates[-1], "probability": native.pop("probability"),
    }
    for field, series in native.items():
        if field.startswith("_"):
            continue
        if field == "forecast":
            report[field] = {k: {n: x.tolist() for n, x in table.items()} for k, table in series.items()}
        else:
            report[field] = {n: x.tolist() for n, x in series.items()}
    (directory / "reference.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dynare", type=Path, required=True)
    parser.add_argument("--octave", default="octave-cli")
    args = parser.parse_args()
    export(args.directory, args.dynare, args.octave)

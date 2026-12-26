"""Rebuild the observed-data SW07 references with GNU Octave and Dynare.

Run from a checkout, pointing --dynare at the folder containing dynare.m.
The destination must be new. Retain the raw exports and logs for review.
This script deliberately imports no PureMacro code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import loadmat, savemat


BASE = Path(__file__).resolve().parents[2] / "puremacro" / "dsge"
FILES = {"authors": "_sw07_usmodel_data.csv", "fred": "_sw07_data.csv"}
OBS = {
    "dy": "gdp_growth", "dc": "cons_growth", "dinve": "inv_growth",
    "dw": "wage_growth", "labobs": "log_hours", "pinfobs": "infl", "robs": "ffr",
}
SHOCKS = ("ea", "eb", "eg", "eqs", "em", "epinf", "ew")
DATES = [f"{y}Q{q}" for y in range(1966, 2005) for q in range(1, 5)]

# Each entry of FilteredVariables is dated by forecast origin. The first
# prior prediction is the unconditional mean. Drop the post-sample forecast.
# Compute the joint predictive density directly in Octave from the smoother
# output. Keep the native declaration order independent of Python's state order.
COMMANDS = r"""
varobs dy dc dinve labobs pinfobs dw robs;
options_.nograph=true;
options_.filter_covariance=true;
calib_smoother(datafile=historical, first_obs=1, nobs=156, filtered_vars);
assert(options_.order==1 && options_.lik_init==1 && options_.prefilter==0);
assert(all(M_.H(:)==0));
assert(isempty(oo_.endo_simul) || all(oo_.endo_simul(:)==0));
Y = load('historical.mat');
labels = {'dy','dc','dinve','dw','labobs','pinfobs','robs'};
[found,rows_obs] = ismember(labels,M_.endo_names);
assert(all(found));
labels_eps = {'ea','eb','eg','eqs','em','epinf','ew'};
[found,cols_eps] = ismember(labels_eps,M_.exo_names);
assert(all(found));
for j=1:7
    observations(:,j)=Y.(labels{j});
    first=oo_.Smoother.SteadyState(rows_obs(j));
    predicted(:,j)=[first; oo_.FilteredVariables.(labels{j})(1:end-1)];
    disturbances(:,j)=oo_.SmoothedShocks.(labels_eps{j});
end
for t=1:156
    Ft=oo_.Smoother.Variance(rows_obs,rows_obs,t);
    covariance(t,:,:)=Ft;
    L=chol(Ft, 'lower');
    residual=L\(observations(t,:)-predicted(t,:))';
    log_score(t,1)=-0.5*(7*log(2*pi)+2*sum(log(diag(L)))+residual'*residual);
end
shock_decomposition(parameter_set=calibration, datafile=historical, nograph);
assert(options_.shock_decomp.init_state==0);
contributions=permute(oo_.shock_decomposition(rows_obs,[cols_eps 8],:),[3 1 2]);
recovered=sum(contributions,3)+repmat(predicted(1,:),156,1);
assert(max(max(abs(recovered-observations))) < 1e-8);
dynare_release=dynare_version;
octave_release=version;
save('observed.mat', 'dynare_release','octave_release','predicted','disturbances','log_score','contributions','observations','covariance','-v7');
"""


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _program(original, mode):
    # Keep the complete authored model block including all equilibrium and
    # measurement equations. Linear steady states are solved by Dynare in
    # place of a partial steady_state_model block with 33 unassigned names.
    if original.count("\nsteady_state_model;") != 1 or len(mode) != 36:
        raise ValueError("Check SW07 .mod and archived mode files.")
    body = original.split("\nsteady_state_model;")[0] + "\n"
    body += "".join(f"{k}={v:.17g};\n" for k, v in mode.items() if k not in SHOCKS)
    body += "shocks;\n"
    body += "".join(f"var {k}; stderr {mode[k]:.17g};\n" for k in SHOCKS)
    return (body + "end;\n" + COMMANDS).encode()


def _data(source):
    reader = csv.DictReader(line for line in io.StringIO(source.decode()) if not line.startswith("#"))
    rows = [r for r in reader if "1966Q1" <= r["date"] <= "2004Q4"]
    if [r["date"] for r in rows] != DATES:
        raise ValueError("Expected a continuous 1966Q1 to 2004Q4 sample")
    return {k: np.array([float(r[v]) for r in rows]) for k, v in OBS.items()}


def export(destination: Path, dynare: Path, octave: str):
    if not (dynare / "dynare.m").is_file():
        raise ValueError("--dynare must contain dynare.m")
    destination.mkdir(parents=True, exist_ok=False)
    refs = BASE / "_references"
    source = (refs / "sw07_pfeifer.mod").read_bytes()
    mode = (refs / "sw07_usmodel_mode.json").read_bytes()
    generated = _program(source.decode(), json.loads(mode)["mode"])
    run = {
        "model_sha256": _digest(source), "mode_sha256": _digest(mode),
        "program_sha256": _digest(generated), "exporter_sha256": _digest(Path(__file__).read_bytes()),
        "dates": DATES, "observables": list(OBS.values()), "shocks": list(SHOCKS),
        "order": 1, "lik_init": 1, "presample": 0, "measurement_variance": 0,
        "cases": {},
    }
    # Use a new process and an empty output folder for each historical panel.
    for key, filename in FILES.items():
        work = destination / key
        work.mkdir()
        blob = (BASE / filename).read_bytes()
        sample = _data(blob)
        savemat(work / "historical.mat", sample, oned_as="column")
        (work / "swobs.mod").write_bytes(generated)
        path = str(dynare.resolve()).replace("'", "''")
        command = f"addpath('{path}'); dynare swobs.mod noclearall nolog;"
        with (work / "run.log").open("wb") as log:
            subprocess.run(
                [octave, "-qf", "--no-history", "--eval", command],
                cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300,
            )
        raw = loadmat(work / "observed.mat", simplify_cells=True)
        np.testing.assert_array_equal(raw["observations"], np.column_stack(list(sample.values())))
        # Fixed-parameter linear system, complete data and identical dates.
        # Verify both runs before storing the common covariance sequence once.
        cov = raw["covariance"]
        if cov.shape != (156, 7, 7) or not np.isrealobj(cov) or not np.isfinite(cov).all():
            raise ValueError(f"Invalid {key} covariance export")
        if "covariance" in run:
            np.testing.assert_allclose(cov, run["covariance"], atol=1e-12, rtol=0)
        else:
            run["covariance"] = cov.tolist()
        case = {
            "data_sha256": _digest(blob), "dynare": raw["dynare_release"],
            "octave": raw["octave_release"],
        }
        for name, shape in (
            ("predicted", (156, 7)), ("disturbances", (156, 7)),
            ("contributions", (156, 7, 8)), ("log_score", (156,)),
        ):
            values = raw[name]
            if values.shape != shape or not np.isrealobj(values) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {key} {name} export")
            case[name] = values.tolist()
        run["cases"][key] = case
    (destination / "sw07_observed.json").write_text(
        json.dumps(run, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--dynare", type=Path, required=True)
    parser.add_argument("--octave", default="octave-cli")
    args = parser.parse_args()
    export(args.destination, args.dynare, args.octave)

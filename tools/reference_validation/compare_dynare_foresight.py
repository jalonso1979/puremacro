"""Compare Python to the two byte-identical Dynare 7.2 perfect-foresight examples.

Point --examples to the official examples/perfect_foresight directory.
This optional developer tool runs reviewed source in Octave. Ordinary loading
and solution in PureMacro require neither Octave nor the upstream examples.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from puremacro import load


SOURCES = {
    "perfect_foresight_rbc": "dd3ab2e7517b23c745cee33172e655621c8c39b0c7408c1bf7f0674b54539a01",
    "perfect_foresight_expectation_errors": "0002cb9ee9606dbcd2e6231bfeb6d7effef655addf7dbe8350296ab000718c75",
}


def compare(examples: Path, output: Path):
    output.mkdir(parents=True, exist_ok=False)
    report = {}
    for name, digest in SOURCES.items():
        path = examples / (name + ".mod")
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Expected the reviewed Dynare 7.2 source {path}")
        folder = output / name
        folder.mkdir()
        (folder / path.name).write_bytes(data)
        script = f"""
addpath(getenv('DYNARE_MATLAB'));
graphics_status = 'completed';
try
    dynare('{name}.mod','noclearall','nograph','nolog');
catch err
    if isempty(strfind(err.message,'no graphics toolkits are available'))
        rethrow(err);
    end
    graphics_status = err.message;
end
assert(oo_.deterministic_simulation.status);
assert(M_.orig_endo_nbr==2 && M_.maximum_lag==1);
[found, ids] = ismember({{'c'; 'k'}}, M_.endo_names);
assert(all(found));
dlmwrite('levels.csv',oo_.endo_simul(ids,M_.maximum_lag+(1:200))','precision','%.17g');
info = struct('dynare',dynare_version(),'octave',version(),'graphics',graphics_status);
out = fopen('info.json','w');
fprintf(out,'%s',jsonencode(info));
fclose(out);
"""
        with (folder/"engine.log").open("w") as log:
            subprocess.run(["octave-cli", "-qf", "--eval", script],
                           cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, "OCTAVE_HISTFILE":os.devnull},
                           check=True, timeout=120)
        native = np.loadtxt(folder/"levels.csv", delimiter=",")
        result = load(path).run()
        solved = result.perfect_foresight
        python = solved.path[["c", "k"]]
        if not solved.converged or solved.residual_norm > 1.e-8:
            raise RuntimeError("Unverified conditional path")
        python.to_csv(folder/"python.csv")
        err = np.abs(python.to_numpy() - native)
        report[name] = dict(json.loads((folder/"info.json").read_text()),
                            sha256=digest, commands=result.commands_executed,
                            cells=int(err.size), max_abs_error=float(err.max()),
                            max_residual=float(solved.residual_norm),
                            information_dates=list(getattr(solved, "plans", {1: None})))
        (output/"comparison.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
        print(name, report[name], flush=True)
        np.testing.assert_allclose(python, native, rtol=0., atol=1e-7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--trusted", action="store_true", required=True)
    args = parser.parse_args()
    compare(args.examples, args.outdir)

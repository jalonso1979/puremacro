"""Check nonlinear OccBin examples directly against Dynare 7.2 in Octave.

From the repository root, set PYTHONPATH=. and DYNARE_MATLAB to the Dynare
matlab directory. Pass --trusted after reviewing both inputs. Pass --official
/path/to/dynare-7.2/examples/occbin/rbc_occbin.mod to include Dynare's original
GPL example, which is not redistributed here. The comparison saves the actual
solver workspace before rendering the plots in Python. During native execution
only a missing Octave graphics toolkit *after* completion of the solver and
inside occbin.graph is tolerated. It is recorded in the comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

import puremacro as pm

ROOT = Path(__file__).resolve().parents[2]
GROWTH = ROOT / "puremacro/dsge/_references/irreversible_growth.mod"
OFFICIAL = "76cbdbbf09a172653164c9c16fcdc9b0968873213a2228db547a31f57b55c8b3"


def _observed(history: list | dict, periods: int, suffix: str) -> np.ndarray:
    """Recover the realized regimes from the sequence of contingent forecasts."""
    rows = [history] if isinstance(history, dict) else history
    result = []
    for i in range(periods):
        date = min(i, len(rows) - 1)
        starts = np.atleast_1d(rows[date]["regimestart" + suffix])
        values = np.atleast_1d(rows[date]["regime" + suffix])
        result.append(values[np.searchsorted(starts, i - date + 1, side="right") - 1])
    return np.array(result, dtype=bool)


def compare(source: Path, output: Path, defines: dict[str, int], *, official: bool):
    output.mkdir(parents=True, exist_ok=False)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if official and (digest != OFFICIAL or source.name != "rbc_occbin.mod"):
        raise ValueError("Expected the original Dynare 7.2 rbc_occbin.mod example")
    (output / source.name).write_bytes(raw)
    # Do not interpolate user-controlled paths or arbitrary program text.
    flags = "".join(f",'-D{k}={v}'" for k, v in defines.items())
    script = f"""
addpath(getenv('DYNARE_MATLAB'));
graphics_issue = '';
try
    dynare('{source.name}','noclearall','nolog','nograph','nointeractive'{flags});
catch err
    if ~strcmp(err.message,'no graphics toolkits are available!') || ...
       ~any(strcmp({{err.stack.name}},'graph')) || ~isfield(oo_.occbin,'simul')
        rethrow(err);
    end
    graphics_issue = err.message;
end
result = oo_.occbin.simul;
assert(~result.error_flag);
data = struct('piecewise',result.piecewise,'linear',result.linear,'steady',result.ys, ...
              'regimes',result.regime_history,'shocks',result.shocks_sequence);
data.dynare = dynare_version();
data.octave = version();
data.variables = M_.endo_names;
data.graphics_issue = graphics_issue;
fid = fopen('native.json','w');
assert(fid>=0);
fprintf(fid,'%s',jsonencode(data));
assert(fclose(fid)==0);
"""
    with (output / "octave.log").open("wb") as log:
        subprocess.run(["octave-cli", "-qf", "--no-history", "--eval", script], check=True,
                       cwd=output, timeout=120, stdout=log, stderr=subprocess.STDOUT)
    data = json.loads((output / "native.json").read_text())
    spec = pm.load(source, defines=defines)
    result = spec.run()
    assert result.converged and result.max_residual < 1.e-10
    assert list(result.path.columns) == data["variables"]
    assert raw == source.read_bytes() == (output / source.name).read_bytes()
    errors = {}
    for name, path in (("piecewise", result.path), ("linear", result.linear_path),
                       ("steady", result.steady_state)):
        np.testing.assert_allclose(path, data[name], atol=1e-11, rtol=0)
        errors[name] = float(np.max(np.abs(np.asarray(path) - data[name])))
    names = spec.spec.constraint_names
    for k, label in enumerate(names, 1):
        observed = _observed(data["regimes"], len(result.path), str(k) if len(names)>1 else "")
        np.testing.assert_array_equal(result.binding_history[label], observed)
    if result.graph_variables:
        result.graph_frame().to_csv(output / "graph.csv")
        result.plot_declared().savefig(output / "graph.png")
    summary = dict(sha256=digest, defines=defines, dynare=data["dynare"], octave=data["octave"],
                   graph_warning=data["graphics_issue"], errors=errors, shape=list(result.path.shape),
                   binding_counts={k: int(v) for k, v in result.binding_history.sum().items()},
                   max_residual=result.max_residual, max_nonlinear_residual=result.max_nonlinear_residual)
    print(source.name, summary, flush=True)
    return data, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted", action="store_true", required=True)
    parser.add_argument("--official", type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    dest = args.outdir
    dest.mkdir(parents=True, exist_ok=False)
    fixture: dict[str, Any] = {"source_sha256": hashlib.sha256(GROWTH.read_bytes()).hexdigest()}
    cases = [("default", {}), ("replacement", {"REPLACEMENT": 1}),
             ("dated", {"REPLACEMENT": 1, "LATER": 1})]
    summaries = {}
    for key, flags in cases:
        fixture[key], summaries[key] = compare(GROWTH, dest/key, flags, official=False)
    (dest/"occbin_growth.json").write_text(json.dumps(fixture, allow_nan=False) + "\n")
    if args.official:
        _, summaries["official"] = compare(args.official, dest/"official", {}, official=True)
    (dest/"comparison.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

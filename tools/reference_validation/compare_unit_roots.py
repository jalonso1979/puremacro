"""Compare three real files under Dynare 7.2 and PureMacro, order 1, periods 0.

python -B compare_unit_roots.py /path/to/DSGE_mod /path/to/dynare/matlab --out summary.json

Only the .mod files are copied to temporary calculation directories. No accompanying
MATLAB files are loaded or invoked. A second run of a byte-identical prefix of
McCandless ch. 9 captures the first command before the second overwrites oo_.var.
The full, unmodified chapter is used on both sides for the second command.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
import platform
from pathlib import Path
import subprocess
import tempfile
import warnings
import numpy as np
from scipy.io import loadmat

URL = "https://github.com/JohannesPfeifer/DSGE_mod/tree/26c21f79e4c6a6b19b18e6330edc5b23489907a4"
CASES = {
    "McCandless_2008/McCandless_2008_Chapter_13.mod":
        "81fc05d6072a91e15bf61ae9eee47369ef9a955f9b4991737b679b47dbc0bc90",
    "McCandless_2008/McCandless_2008_Chapter_9.mod":
        "65eaa0ef64c4efb84a4ce09c1fbc5b03e1a94a603f9ebb3382884f70fa4f48eb",
    "Born_Pfeifer_2018/Monetary_Policy_IRFs/Born_Pfeifer_2018_MP.mod":
        "6b2d8c93a16c41957c83f4ae1989499aa4f99b1895c686861527e483ac1d4c1f",
}
BEFORE_OVERWRITE = "cd3f83e2746c940f3cfda3d01141164df7fafd8d264a098d10075cd509d3f6c4"


def reference(raw, matlab, octave, work):
    work.mkdir(exist_ok=False)
    (work / "dref.mod").write_bytes(raw)
    path = str(matlab.resolve()).replace("'", "''")
    script = f"""addpath('{path}');
dynare dref.mod nolog noclearall nograph;
assert(options_.order==1 && options_.periods==0 && isempty(oo_.endo_simul));
assert(strcmp(dynare_version,'7.2'));
dynare_release=dynare_version; octave_release=version;
names=oo_.var_list; exo=M_.exo_names; sigma=M_.Sigma_e;
irfs=oo_.irfs; covariance=oo_.var; acorr=oo_.autocorr;
avg=oo_.mean; horizon=options_.irf; shares=oo_.variance_decomposition;
save('-mat7-binary', 'ref.mat', 'dynare_release','octave_release','names','exo','sigma','irfs','covariance','acorr','avg','horizon','shares');
"""
    with (work / "dynare.log").open("wb") as log:
        completed = subprocess.run([octave,"-qf","--no-history","--eval",script], cwd=work,
                                   stdout=log, stderr=subprocess.STDOUT, timeout=180)
    if completed.returncode:
        raise ValueError((work/"dynare.log").read_text(errors="replace")[-1000:])
    return loadmat(work/"ref.mat", simplify_cells=True)


def sources(root):
    for rel, expected in CASES.items():
        path = root / rel
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("Unexpected model " + rel)
        if rel.endswith("_Chapter_9.mod"):
            prefix = raw.partition(b"shocks(overwrite);")[0]
            if sha256(prefix).hexdigest() != BEFORE_OVERWRITE:
                raise ValueError("Unexpected first command prefix")
            yield path, prefix, 0
            yield path, raw, 1
        else:
            yield path, raw, 0


def difference(actual, expected, tol):
    x, y = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    np.testing.assert_array_equal(np.isnan(x), np.isnan(y))
    valid = ~np.isnan(y)
    assert valid.any() and np.isfinite(y[valid]).all() and np.isfinite(x[valid]).all()
    np.testing.assert_allclose(x[valid], y[valid], rtol=0, atol=tol)
    return dict(values=int(valid.sum()), max_abs_error=float(np.max(np.abs(x[valid]-y[valid]))))


def compare(invocation, ref):
    chosen = invocation.selected_result
    assert invocation.status == "success" and invocation.effective_options["periods"] == 0
    assert chosen.simulated_moments is None and chosen.order == 1
    names, exo = ref["names"], ref["exo"]
    assert tuple(names) == chosen.variable_names and tuple(exo) == chosen.shock_names
    moments = chosen.theoretical_moments
    assert list(moments.moments.index) == list(names)
    assert list(moments.covariance.columns) == list(moments.covariance.index) == list(names)
    assert len(moments.autocorr_matrices) == len(ref["acorr"]) == 5

    # Under overwrite, Dynare retains previous oo_.irfs fields for inactive
    # innovations. Only compare shocks active in this particular command.
    active = exo[np.diag(ref["sigma"]) > 0]
    keys = [f"{v}_{s}" for s in active for v in names]
    assert all(len(chosen.irfs[k]) == int(ref["horizon"]) for k in keys)
    inactive = [k for k in chosen.irfs if k not in keys]
    assert all((chosen.irfs[k] == 0).all() for k in inactive)

    # Dynare reports inf or NaN for autocorrelations with zero variance.
    # A zero denominator does not identify a correlation or variance share.
    var = np.diag(ref["covariance"])
    mask = var > 0
    keep = np.ix_(mask, mask)
    decomposition = moments.fevd.xs("Infinity", level="Horizon").loc[list(names), list(exo)]
    assert decomposition.loc[list(names[~mask])].isna().all().all()
    assert all(x.loc[list(names[~mask])].isna().all().all() for x in moments.autocorr_matrices)
    checks = {
        "mean": difference(moments.moments["Mean"], ref["avg"], 1e-10),
        "covariance": difference(moments.covariance, ref["covariance"], 1e-10),
        "autocorrelation_lags_1_to_5": difference(
            [a.to_numpy()[keep] for a in moments.autocorr_matrices],
            [a[keep] for a in ref["acorr"]], 1e-10,
        ),
        "unconditional_fevd_percentage_points": difference(
            decomposition.to_numpy()[mask], ref["shares"][mask], 1e-8,
        ),
        "irf": difference([chosen.irfs[k] for k in keys], [ref["irfs"][k] for k in keys], 1e-10),
    }
    return dict(
        dynare=ref["dynare_release"], octave=ref["octave_release"],
        variables=list(names), active_shocks=list(active), horizon=int(ref["horizon"]),
        unit_root_exposure=list(names[np.isnan(var)]), zero_variance=list(names[var == 0]),
        command_line=int(invocation.source.line), checks=checks,
    )


def main():
    import puremacro as pm
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("matlab", type=Path)
    parser.add_argument("--octave", default="octave-cli")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    rows = []
    for path, raw, index in sources(root):
        rel = path.relative_to(root).as_posix()
        if index == 0:
            inspection = pm.dynare.inspect(path)
            commands = [s for s in inspection.statements if s.category == "command"]
            assert not inspection.exit_code and all(s.name in {"resid","steady","stoch_simul"} for s in commands)
            assert all(s.effective_options["order"] == 1 and s.effective_options["periods"] == 0
                       for s in commands if s.name == "stoch_simul")
            with warnings.catch_warnings(record=True) as captured:
                run = pm.dynare(path)
            simulations = [q for q in run.invocations if q.command == "stoch_simul"]
            assert len(simulations) == (2 if rel.endswith("_Chapter_9.mod") else 1)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
            ref = reference(raw, args.matlab, args.octave, Path(temp)/"study")
        assert sha256(path.read_bytes()).hexdigest() == CASES[rel]
        row = dict(path=rel, source_sha256=CASES[rel], oracle_sha256=sha256(raw).hexdigest(),
                   oracle_scope="full" if raw == path.read_bytes() else "prefix before overwrite",
                   native_warnings=sorted({w.category.__name__ for w in captured}),
                   **compare(simulations[index], ref))
        print(rel, index+1, row["checks"], flush=True)
        rows.append(row)
    totals = {
        k: dict(values=sum(r["checks"][k]["values"] for r in rows),
                max_abs_error=max(r["checks"][k]["max_abs_error"] for r in rows))
        for k in rows[0]["checks"]
    }
    result = dict(
        source=URL, puremacro=pm.__version__, python=platform.python_version(),
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope=("Three complete .mod files on both sides, four requested first-order commands, no sample. "
               "A separate Dynare prefix run captures chapter 9 before overwrite. "
               "Compare means and covariance matrices with exact nonstationary masks, "
               "lagged correlations and variance shares for positive variances only, "
               "and impulse responses for currently active shocks including nonstationary levels."),
        totals=totals, commands=rows,
    )
    args.out.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    print(totals)


if __name__ == "__main__":
    main()

"""Compare unchanged Galí files and isolated steady states against Dynare 7.2.

Run with PYTHONPATH=. python tools/reference_validation/compare_dynare_direct.py
/path/to/DSGE_mod /path/to/dynare/matlab --out direct.json. Only the reference
side uses Octave. It runs pinned files, including their reviewed .m helpers,
in temporary directories. Diagnostic copies select an Octave-compatible
solver branch or tighten solver tolerances in that environment alone.
No empirical input or random sample is used.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import warnings

import numpy as np
from scipy.io import loadmat
import puremacro as pm
from puremacro.dsge import read_mod

from audit_dynare_replications import REVISION, inventory

# Earlier commands are captured using original prefixes, since a subsequent
# stoch_simul overwrites part of the Dynare workspace.
PROGRAMS = {
    "Gali_2015/Gali_2015_chapter_3.mod": (226, 242, None),
    "Gali_2015/Gali_2015_chapter_3_nonlinear.mod": (267, 283, None),
    "Gali_2008/Gali_2008_chapter_3.mod": (185, None),
    "Gali_2010/Gali_2010.mod": (None,),
    "Gali_2010/Gali_2010_calib_target.mod": (None,),
}
STEADY_ONLY = {
    "Basu_Bundick_2017/Basu_Bundick_2017.mod": 285,
    "Ghironi_Melitz_2005/Ghironi_Melitz_2005.mod": 241,
    "RBC_baseline_welfare/RBC_baseline_welfare.mod": 145,
}


def stage(path, work, hashes, end):
    work.mkdir()
    files = [path]
    companion = path.with_name(path.stem + "_steadystate.m")
    if companion.exists():
        files.append(companion)
    if path.stem == "Gali_2010_calib_target":
        files.append(path.with_name("solve_calibration.m"))
    for f in files:
        data = f.read_bytes()
        if sha256(data).hexdigest() != hashes[f.relative_to(path.parents[1]).as_posix()]:
            raise ValueError(f"Changed input {f.name}")
        if f == path and end is not None:
            data = b"".join(data.splitlines(keepends=True)[:end])
        (work / f.name).write_bytes(data)
    return work / path.name


def reference(source, matlab, stochastic):
    extra = """
assert(options_.order==1 && options_.periods==0 && isempty(oo_.endo_simul));
names=oo_.var_list; exo=M_.exo_names; sigma=M_.Sigma_e;
irfs=oo_.irfs; horizon=options_.irf; threshold=options_.impulse_responses.plot_threshold;
row_names=M_.endo_names(oo_.dr.order_var);
state_names=M_.endo_names(oo_.dr.order_var(M_.nstatic+(1:M_.nspred)));
ghx=oo_.dr.ghx; ghu=oo_.dr.ghu;
save('-mat7-binary','irf.mat','names','exo','sigma','irfs','horizon','threshold','row_names','state_names','ghx','ghu');
""" if stochastic else ""
    script = f"""addpath('{str(matlab.resolve()).replace("'", "''")}');
dynare {source.name} nolog noclearall nograph;
assert(strcmp(dynare_version,'7.2'));
dynare_release=dynare_version; octave_release=version;
pnames=M_.param_names; params=M_.params; variables=M_.endo_names; levels=oo_.steady_state;
save('-mat7-binary','levels.mat','dynare_release','octave_release','pnames','params','variables','levels');
{extra}"""
    work = source.parent
    proc = subprocess.run(["octave-cli", "-qf", "--no-history", "--eval", script],
                          cwd=work, capture_output=True, text=True, errors="replace", timeout=180)
    if proc.returncode:
        raise RuntimeError((proc.stdout + proc.stderr)[-1200:].replace(str(work), "<work>"))
    ref = loadmat(work/"levels.mat", simplify_cells=True)
    if stochastic:
        ref.update(loadmat(work/"irf.mat", simplify_cells=True))
    return ref


def diagnostic_source(path, temp, hashes, end, before, after):
    diagnostic = stage(path, temp/"diagnostic", hashes, end)
    helper = diagnostic.with_name(path.stem + "_steadystate.m")
    body = helper.read_bytes()
    assert body.count(before) == 1
    helper.write_bytes(body.replace(before, after))
    return diagnostic, dict(original_sha256=sha256(body).hexdigest(),
                            modified_sha256=sha256(helper.read_bytes()).hexdigest(),
                            replace=before.decode(), with_text=after.decode())


def difference(x, y, tol=1e-9):
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)
    return dict(count=x.size, maximum=float(np.max(abs(x-y), initial=0.0)))


def impulses(inv, ref):
    from matplotlib import pyplot as plt
    result = inv.selected_result
    assert tuple(ref["names"]) == result.variable_names
    assert tuple(ref["exo"]) == result.shock_names
    assert result.simulated_moments is None and inv.effective_options["periods"] == 0
    threshold = ref["threshold"]
    assert inv.effective_options["irf_plot_threshold"] == threshold
    active = ref["exo"][np.diag(ref["sigma"]) > (5.e-7)**2]
    pairs = [(v, s) for s in active for v in result.variable_names]
    keys = [v+"_"+s for v, s in pairs]
    diffs = difference([result.irfs[k] for k in keys], [ref["irfs"][k] for k in keys])
    # Check the plots against the threshold rule on the Dynare vectors.
    expected = [(v, s) for v, s in pairs if max(abs(ref["irfs"][v+"_"+s])) >= threshold]
    fig = result.plot(shocks=result.shock_names)
    try:
        panels = [a for a in fig.axes if a.get_visible()] if fig else []
        assert len(panels) == len(expected)
        for panel, (v, s) in zip(panels, expected, strict=True):
            assert panel.get_title() == f"{v} to {s}"
            np.testing.assert_array_equal(panel.lines[0].get_xdata(), np.arange(1, ref["horizon"]+1))
            difference(panel.lines[0].get_ydata(), ref["irfs"][v+"_"+s])
    finally:
        if fig:
            plt.close(fig)
    rows = list(ref["row_names"])
    states = list(np.atleast_1d(ref["state_names"]))
    return dict(shocks=list(active), irfs=diffs, threshold=threshold, panels=len(expected),
                ghx=difference(result.dr.ghx.loc[rows, states], np.asarray(ref["ghx"]).reshape(len(rows), -1)),
                ghu=difference(result.dr.ghu.loc[rows, list(ref["exo"])], ref["ghu"]))


def verify(path, matlab, hashes, temp, ends, full):
    source = path if full else stage(path, temp/"native", hashes, ends[-1])
    spec = read_mod(source)
    if spec.steady_state is None:
        levels = dict.fromkeys(spec.variables, 0.)
    else:
        levels = spec.steady_state
    residual = float(max(abs(spec.static_residuals(levels))))
    assert residual < 1e-9
    run = pm.dynare(source)
    sims = [i for i in run.invocations if i.command == "stoch_simul"]
    assert len(sims) == (len(ends) if full else 0)
    checks = []
    diagnostic = None
    for i, end in enumerate(ends):
        original = stage(path, temp/f"ref{i}", hashes, end)
        digest = sha256(original.read_bytes()).hexdigest()
        try:
            ref = reference(original, matlab, full)
        except RuntimeError as exc:
            # The upstream version test asks Octave for a MATLAB package.
            if (path.stem != "Gali_2010_calib_target"
                    or 'verLessThan: package "matlab" is not installed' not in str(exc)):
                raise
            copy, diagnostic = diagnostic_source(
                path, temp, hashes, end, b"if matlab_ver_less_than('9.1')", b"if true")
            diagnostic["original_error"] = 'verLessThan: package "matlab" is not installed'
            try:
                ref = reference(copy, matlab, full)
            except RuntimeError as err:
                if "element number 2 undefined in return list" not in str(err):
                    raise
                # Octave's default trust region can miss the root at the
                # author's starting point. Use a coarse, independent seed in
                # the reference copy only. Retain both original failures.
                helper = copy.with_name(path.stem + "_steadystate.m")
                before = b"[0.041;15.5;0.7;0.05]"
                after = b"[2;8;0.04;0.7]"
                text = helper.read_bytes()
                assert text.count(before) == 1
                helper.write_bytes(text.replace(before, after))
                diagnostic.update(portable_error="element number 2 undefined in return list",
                                  original_seed=before.decode(), diagnostic_seed=after.decode(),
                                  reseeded_sha256=sha256(helper.read_bytes()).hexdigest())
                ref = reference(copy, matlab, full)
        if path.stem in {"RBC_baseline_welfare", "Ghironi_Melitz_2005"}:
            old, new = ((b"optimset('display','off')",
                         b"optimset('display','off','TolFun',1e-12,'TolX',1e-12)")
                        if path.stem == "RBC_baseline_welfare" else
                        (b"[],1e-6,1000", b"[],1e-12,1000"))
            copy, diagnostic = diagnostic_source(path, temp, hashes, end, old, new)
            original_levels = np.asarray(ref["levels"])
            delta = abs(np.array([levels[n] for n in ref["variables"]]) - original_levels)
            assert np.isfinite(delta).all()
            diagnostic["original_maximum"] = float(delta.max())
            diagnostic["original_worst"] = str(ref["variables"][delta.argmax()])
            diagnostic["original_within_1e_7"] = bool(delta.max() <= 1e-7)
            diagnostic["original_residual"] = float(max(abs(spec.static_residuals(
                dict(zip(ref["variables"], original_levels, strict=True))))))
            ref = reference(copy, matlab, full)
        check = dict(through_line=end, sha256=digest, dynare=ref["dynare_release"],
                     octave=ref["octave_release"])
        if full:
            check.update(impulses(sims[i], ref))
        checks.append(check)
    return dict(native_scope="original" if full else "through steady only",
                reference_helper_change=diagnostic,
                commands=list(run.commands_executed), residual=residual,
                parameters=difference([spec.parameter_values[n] for n in ref["pnames"]], ref["params"], 1e-7),
                levels=difference([levels[n] for n in ref["variables"]], ref["levels"], 1e-7),
                checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("matlab", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.out.resolve().is_relative_to(root):
        raise ValueError("Keep outputs outside the original checkout")
    hashes = inventory(root)
    rows = {}
    for name, ends in {**PROGRAMS, **{k: (v,) for k, v in STEADY_ONLY.items()}}.items():
        with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings(record=True):
            try:
                rows[name] = verify(root/name, args.matlab, hashes, Path(tmp), ends, name in PROGRAMS)
                print(name, "OK", flush=True)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                rows[name] = dict(error=str(exc).replace(str(root), "<root>"))
    assert inventory(root) == hashes
    args.out.write_text(json.dumps(dict(revision=REVISION, version=pm.__version__, results=rows),
                                   indent=2, allow_nan=False)+"\n", encoding="utf-8")
    if any("error" in r for r in rows.values()):
        raise SystemExit("One or more reference checks failed")


if __name__ == "__main__":
    main()

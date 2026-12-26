"""Inspect a pinned DSGE_mod checkout. Optional ordered tests generate no data.

Usage: PYTHONPATH=. python tools/reference_validation/audit_dynare_replications.py
    /path/to/clean/DSGE_mod --out /tmp/inventory.json
Fetch the revision below with Git, with newline conversion disabled. The upstream
repository contains examples and variants as well as replication files. Keep the
results separate from execution tests. No external model files are redistributed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import puremacro as pm

URL = "https://github.com/JohannesPfeifer/DSGE_mod"
REVISION = "26c21f79e4c6a6b19b18e6330edc5b23489907a4"
TREE_DIGEST = "bbe758a6394597633788bcb7a460b7847269897dd636ccf153a108b5a797994a"


def inventory(root: Path) -> dict[str, str]:
    hashes = {}
    for p in root.rglob("*"):
        name = p.relative_to(root)
        if ".git" in name.parts:
            continue
        if p.is_symlink():
            raise ValueError("Expected an unmodified checkout without symbolic links")
        if p.is_file():
            hashes[name.as_posix()] = sha256(p.read_bytes()).hexdigest()
    manifest = "".join(f"{hashes[k]}  {k}\n" for k in sorted(hashes))
    if sha256(manifest.encode()).hexdigest() != TREE_DIGEST:
        raise ValueError(f"Expected the exact files from {URL}/tree/{REVISION}")
    return hashes


# Locked before running the numerical comparison. One entry per original
# file, including the cases in which an unconditional covariance is undefined.
REVIEWED = {
    "Born_Pfeifer_2018/Monetary_Policy_IRFs/Born_Pfeifer_2018_MP.mod",
    "Collard_2001/Collard_2001_example1.mod",
    "Gali_2008/Gali_2008_chapter_2.mod",
    "Gali_2008/Gali_2008_chapter_3.mod",
    "Gali_2010/Gali_2010.mod",
    "Gali_2010/Gali_2010_calib_target.mod",
    "Gali_2015/Gali_2015_chapter_3.mod",
    "Gali_2015/Gali_2015_chapter_3_nonlinear.mod",
    "Gali_2015/Gali_2015_chapter_2.mod",
    "McCandless_2008/McCandless_2008_Chapter_13.mod",
    "McCandless_2008/McCandless_2008_Chapter_9.mod",
    "RBC_baseline/RBC_baseline.mod",
    "RBC_capitalstock_shock/RBC_capitalstock_shock.mod",
    "SGU_2004/SGU_2004.mod",
}


def check_classical(run) -> dict:
    """Galí ch. 2. Log utility fixes labor, hence log output follows technology.

    With gross rates R and inflation Pi, the log deviations satisfy
    r_t = 1.5 pi_t + nu_t = E_t[dc_{t+1} - dz_{t+1} + pi_{t+1}].
    Use unit innovations and coefficients from the pinned calibration.
    """
    beta, eta = .99, 3.77
    output = .75 ** (.75 / 6)
    ss = {"C": output, "Y": output, "Pi": 1., "R": 1 / beta,
          "realinterest": 1 / beta, "m_growth_ann": 0.}
    actual = run.steady.loc[list(ss)].to_numpy()
    np.testing.assert_allclose(actual, list(ss.values()), atol=1e-12, rtol=0)
    errors = []
    for shock, rho, pi_loading in (("eps_a", .9, -1/6), ("eps_z", .5, .5), ("eps_nu", .5, -1.)):
        impulse = rho ** np.arange(20)
        c = impulse if shock == "eps_a" else np.zeros_like(impulse)
        pi = pi_loading * impulse
        rate = 1.5 * pi + (impulse if shock == "eps_nu" else 0)
        growth = 4 * (np.diff(c, prepend=0) - eta * np.diff(rate, prepend=0) + pi)
        targets = (output*c, output*c, pi, rate/beta, (rate-rho*pi)/beta, growth)
        for variable, target in zip(ss, targets):
            series = np.asarray(run.invocations[-1].selected_result.irfs[f"{variable}_{shock}"])
            np.testing.assert_allclose(series, target, rtol=0, atol=1e-11)
            errors.extend(abs(series-target))
    return dict(steady_values=len(actual), irf_values=len(errors), max_error=float(max(errors)))


def execute(path, root, report):
    if report.exit_code or any(
        s.name not in {"stoch_simul", "resid", "steady", "check", "write_latex_dynamic_model",
                       "write_latex_parameter_table", "write_latex_definitions", "collect_latex_files"}
        or s.effective_options.get("periods", 0) != 0
        for s in report.statements if s.category == "command"
    ):
        return dict(status="excluded", completed=[])
    with warnings.catch_warnings(record=True) as captured:
        try:
            run = pm.dynare(path)
        except Exception as exc:
            partial = getattr(exc, "results", None)
            failure = dict(status="failed", error=str(exc).replace(str(root)+"/", "")[:450],
                           completed=list(getattr(partial, "commands_executed", ())),
                           warnings=[w.category.__name__ for w in captured])
            # A finite-horizon impulse may still exist despite a nominal unit
            # root. Preserve the failed command and withhold stationary moments.
            try:
                study = pm.dynare.theoretical(path)
                failure["structural"] = dict(
                    irfs=len(study.irfs), moments=study.moments is not None,
                    omissions=[m.replace(str(root)+"/", "") for m in study.omissions])
            except Exception as reason:
                failure["structural_error"] = str(reason).replace(str(root)+"/", "")[:300]
            return failure
    out = dict(status="executed", completed=list(run.commands_executed),
               warnings=[w.category.__name__ for w in captured])
    if path.name == "Gali_2015_chapter_2.mod":
        out["analytical"] = check_classical(run)
    return out


def audit(root: Path, *, numerical: bool = False) -> dict:
    root = root.resolve()
    hashes = inventory(root)
    rows = []
    for name, digest in sorted(hashes.items()):
        if not name.endswith(".mod"):
            continue
        path = root / name
        try:
            path.read_bytes().decode("utf-8")
            utf8 = True
        except UnicodeError:
            utf8 = False
        row = dict(path=name, sha256=digest, utf8=utf8, first_code="", source="",
                   line=None, commands=[], issues=[], declarations={})
        rows.append(row)
        report = None
        try:
            with warnings.catch_warnings(record=True) as caught:
                report = pm.dynare.inspect(path)
            info = report.compatibility()
            row.update(status=info["status"], entry=info["entry_point"],
                       commands=info["commands"], declarations=report.declarations,
                       warnings=[w.category.__name__ for w in caught])
            def position(issue):
                loc = issue.location
                return (loc.expanded_line, loc.expanded_column) if loc else (sys.maxsize, 0)
            issues = []
            for issue in sorted(report.issues, key=position):
                loc = issue.location
                label = loc.source.replace(str(root) + "/", "") if loc else ""
                issues.append(dict(code=issue.code, line=loc.line if loc else None, source=label,
                                   reason=issue.reason.replace(str(root) + "/", "")[:300]))
            row["issues"] = issues
            if issues:
                first = issues[0]
                row.update(first_code=first["code"], source=first["source"], line=first["line"])
        except Exception as exc:
            row.update(status="exception", first_code=type(exc).__name__,
                       error=str(exc).replace(str(root) + "/", "")[:300])
        if numerical and name in REVIEWED:
            row["run"] = (execute(path, root, report) if report is not None else
                          dict(status="excluded", completed=[]))
    if hashes != inventory(root):
        raise RuntimeError("Upstream checkout changed during audit")
    return dict(repository=URL, revision=REVISION, tree_sha256=TREE_DIGEST,
                license_file="LICENSE", manifest=hashes, version=pm.__version__,
                scope="Default macro branches. Only files with a run field were selected for numerical checks.",
                numerical=dict(Counter(r["run"]["status"] for r in rows if "run" in r)),
                files=rows, counts=dict(Counter(r["status"] for r in rows)))


def guard(event, args):
    if event in {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
                 "os.fork", "os.forkpty", "os.startfile", "socket.connect"}:
        raise RuntimeError(f"Offline inspection only ({event})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--numerical", action="store_true", help="Run the reviewed no-sample cases")
    args = parser.parse_args()
    sys.addaudithook(guard)
    results = audit(args.root, numerical=args.numerical)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    with args.out.with_suffix(".csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("file", "status", "first_code", "source", "line", "commands_found", "sha256"))
        for row in results["files"]:
            writer.writerow((row["path"], row["status"], row["first_code"], row["source"],
                             row["line"], " / ".join(row["commands"]), row["sha256"]))
    print(results["counts"], results["numerical"])

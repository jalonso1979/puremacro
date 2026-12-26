"""Audit untouched Dynare example files for native execution, without a reference engine.

    PYTHONPATH=. python -B tools/reference_validation/audit_dynare_native.py \
        /path/to/dynare-7.2/examples --out official.json

Use a local source tree. The CLI forbids launching child processes during
imports and runs. --local-inputs authorizes declared data within each model's
folder. --structural also attempts an explicitly partial solution for sample
requests and PAC scripts, without changing the program execution status. Execution
is a compatibility check only. Numerical agreement needs separate comparisons.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any
import warnings


def _no_processes(event: str, args: tuple[Any, ...]) -> None:
    if event in {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn",
                 "os.spawn", "os.fork", "os.forkpty", "os.startfile"}:
        raise RuntimeError(f"External process forbidden during native audit ({event})")


def _sample_request(expanded: str) -> str | None:
    """Also catch active sample requests beyond an unsupported parser statement."""
    text = re.sub(r"/\*.*?\*/", " ", expanded, flags=re.S)
    text = re.sub(r"(?m)(?://|%).*$", "", text)
    for match in re.finditer(r"\b(stoch_simul|heterogeneity_simulate)\s*\(([^;]*)", text, re.I):
        for value in re.findall(r"\bperiods\s*=\s*([^,)]*)", match[2], re.I):
            # Only a literal zero permits execution. Leave symbolic values unresolved.
            if not re.fullmatch(r"[+]?0+(?:\.0*)?", value.strip()):
                return f"{match[1]} requests periods={value.strip()}"
    return None


def _clean(message: object, root: Path) -> str:
    text = str(message).replace(str(root) + "/", "").replace(str(root), "<examples>")
    return re.sub(r"(?<![\w.])/(?:[^\s/:]+/)+", "<path>/", text)


def _run(root: Path, path: Path, record: dict[str, Any], local_inputs: bool) -> None:
    import puremacro as pm
    from puremacro.dsge import inspect_mod
    from puremacro.dsge._mod_text import _preprocess_with_provenance, decode_mod
    from puremacro.dynamic import _kind

    expanded, trace = _preprocess_with_provenance(
        decode_mod(path.read_bytes()), source=str(path), base_dir=path.parent)
    occbin = _kind(expanded) == "occbin"
    record["route"] = "occbin" if occbin else "ordered"
    data = None
    skip = _sample_request(expanded)
    if occbin:
        # The ordinary inspector cannot interpret regime-specific equations.
        hashes = trace.hashes()
    else:
        report = inspect_mod(path, ordered=True)
        # A PAC panel must be supplied explicitly. The directory of a sample
        # generator is not a table of recorded observations.
        if local_inputs and report.entry_point != "pac" and any(
                i.code == "DATA_REQUIRED" for i in report.issues):
            data = path.parent
            if not path.resolve().is_relative_to(root) or not data.resolve().is_relative_to(root):
                raise ValueError("Local inputs must be inside the audited tree")
            report = inspect_mod(path, ordered=True, data=data)
            record["local_inputs"] = True
        if report.entry_point in ("heterogeneity", "pac", "commitment"):
            record["route"] = report.entry_point
        hashes = report.source_hashes
        record["inspection"] = report.coverage
        record["declarations"] = report.declarations
        for issue in report.issues:
            finding: dict[str, Any] = dict(code=issue.code, reason=_clean(issue.reason, root))
            if issue.location:
                finding.update(source=_clean(issue.location.source, root),
                               line=issue.location.line)
            record["diagnostics"].append(finding)
        # Recheck parsed effective options independently of the lexical screen.
        for statement in report.statements:
            if statement.name == "stoch_simul":
                options = {**statement.options, **statement.effective_options}
                if options.get("periods", 0) != 0:
                    skip = skip or "stoch_simul sample length is nonzero or unresolved"

    record["dependencies"] = {_clean(name, root): digest for name, digest in hashes.items()
                              if name != str(path)}
    if skip:
        record["diagnostics"].append(dict(code="SAMPLE_EXCLUDED", reason=_clean(skip, root)))
        record["status"] = "skipped"
        return
    if record["diagnostics"]:
        record["status"] = "blocked"
        return
    record["attempted"] = True
    result = pm.dynare(path) if data is None else pm.dynare(path, data=data)
    if occbin:
        record["occbin"] = dict(converged=bool(result.converged), periods=len(result.path),
                               binding_periods=int(result.binding_periods),
                               max_residual=float(result.max_residual),
                               graph_variables=list(result.graph_variables))
        if not result.converged:
            raise ValueError("OccBin regime iteration did not converge")
    else:
        steps = record["invocations"] = []
        for item in result.invocations:
            step: dict[str, Any] = dict(command=item.command, status=item.status)
            steps.append(step)
            if item.status != "success":
                raise ValueError(item.error or f"{item.command} returned {item.status}")
            if item.command == "stoch_simul":
                step.update(order=int(item.result.order),
                            theoretical_moments=item.result.theoretical_moments is not None)
            if item.command == "report":
                step.update(pages=item.result.pages, tables=len(item.result.tables))
            if item.command == "method_of_moments":
                step.update(targets=len(item.result.targets),
                            identification=item.result.identification["global_identification"],
                            convergence=item.result.convergence["status"],
                            invariant_convergence=item.result.invariant_convergence.get("status"))
            if item.command == "estimation":
                step.update(log_likelihood=float(item.result.log_likelihood),
                            mode_is_local=bool(item.result.metadata.get("boundary_pole")),
                            convergence=item.result.metadata.get("convergence", {}).get("status"))
            if hasattr(item.result, "condition_lower_bound"):
                step.update(condition_lower_bound=float(item.result.condition_lower_bound),
                            linear_residual=float(item.result.linear_residual),
                            horizon_stable=getattr(item.result, "horizon_stable", None))
            if hasattr(item.result, "converged"):
                step.update(converged=bool(item.result.converged))
                if not item.result.converged:
                    raise ValueError(f"{item.command} did not converge")
        if not steps:
            raise ValueError("No commands executed")
    record["status"] = "executed"


def audit(root: Path, *, local_inputs: bool = False, structural: bool = False) -> dict[str, Any]:
    import puremacro as pm

    root = root.resolve()
    records = []
    for path in sorted(root.rglob("*.mod")):
        row: dict[str, Any] = dict(path=path.relative_to(root).as_posix(),
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   attempted=False, diagnostics=[])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                _run(root, path, row, local_inputs)
            except Exception as exc:
                row["status"] = "failed" if row["attempted"] else "blocked"
                row["diagnostics"].append(dict(code=type(exc).__name__, reason=_clean(exc, root)))
            if structural and (row["status"] == "skipped" or
                               (row["status"] == "blocked" and row["route"] == "pac") or any(
                    issue["code"] == "PAC_SCRIPT" for issue in row["diagnostics"])):
                try:
                    use_mat = row["route"] == "heterogeneity" and row.get("local_inputs")
                    study = pm.dynare.theoretical(path, data=path.parent if use_mat else None)
                    row["structural"] = dict(
                        status="solved", route=study.route, irfs=len(study.irfs),
                        requested_periods=study.requested_periods, order=study.order,
                        requested_order=study.requested_order, analytical_moments=study.moments is not None,
                        omissions=[_clean(x, root) for x in study.omissions],
                        inputs={_clean(k, root): v for k, v in study.source_hashes.items()})
                    if study.route == "heterogeneity":
                        row["structural"].update(horizon_stable=study.solution.horizon_stable,
                                                 finite_covariance=study.solution.covariance is not None)
                except Exception as exc:
                    row["structural"] = dict(status="failed", reason=_clean(exc, root))
        row["warnings"] = [dict(category=w.category.__name__, reason=_clean(w.message, root))
                           for w in caught]
        records.append(row)
    if not records:
        raise ValueError("No .mod files under the supplied examples root")
    return dict(puremacro_version=pm.__version__, python_version=sys.version.split()[0],
                scope="Native execution, default macro branches, no observation generation. "
                      "Structural solutions are partial. No cross-engine numerical comparison.",
                local_inputs=local_inputs,
                structural_counts=dict(Counter(r["structural"]["status"] for r in records
                                               if "structural" in r)),
                total=len(records), counts=dict(Counter(row["status"] for row in records)),
                files=records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local-inputs", action="store_true")
    parser.add_argument("--structural", action="store_true")
    args = parser.parse_args()
    sys.addaudithook(_no_processes)
    result = audit(args.examples, local_inputs=args.local_inputs, structural=args.structural)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
                        + "\n", encoding="utf-8")
    print(json.dumps(result["counts"], sort_keys=True))


if __name__ == "__main__":
    main()

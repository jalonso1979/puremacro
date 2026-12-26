"""puremacro-dynare — 100% pure-Python command-line runner for Dynare .mod models.

Executes Dynare .mod macroeconomic models natively in Python with zero MATLAB,
GNU Octave, or C++ preprocessor dependencies. Computes steady states, 1st-, 2nd-,
and 3rd-order decision rules, IRFs, FEVD, historical shock decompositions,
offline reference parity audits, and exports publication-ready LaTeX, Typst,
and Markdown tables.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Sequence, TypeVar, overload

import numpy as np
import pandas as pd

_N = TypeVar("_N")


def _add_defines_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-D",
        "--define",
        dest="defines",
        action="append",
        metavar="NAME=VALUE",
        help="Define a numeric Dynare macro (e.g. -D FLAG=1 or -DCASE=2). Repeatable.",
    )


class DynareParser(argparse.ArgumentParser):
    """Run model files or dispatch explicit inspection and comparison commands."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        compare = self._compare_parser = argparse.ArgumentParser(
            prog="puremacro-dynare local-global",
            description="Seed time iteration from perturbation and audit both policies on named CSV states.",
        )
        compare.add_argument("model", type=Path, help="PureMacro .pm companion referring to a Dynare model")
        compare.add_argument("--points", type=Path, required=True, help="Audit CSV with headers in observe order")
        grid = compare.add_mutually_exclusive_group(required=True)
        grid.add_argument("--orders", help="Grid orders in observe order, for example 8,4")
        grid.add_argument("--adaptive", choices=("auto", "sparse", "simplicial"), help="Residual-driven refinement")
        compare.add_argument("--max-nodes", type=int, help="Maximum collocation nodes")
        compare.add_argument("--innovations", type=Path, help="Replay a CSV with columns in source shock order")
        compare.add_argument("--baseline", type=Path, help="CSV for the alternative baseline innovations")
        compare.add_argument("--order", type=int, choices=(1, 2, 3), default=1, help="Order of the local seed")
        compare.add_argument("--tol", type=float, default=1.0e-8, help="Time-iteration tolerance")
        compare.add_argument("--audit-tol", type=float, default=1.0e-4)
        compare.add_argument("--quadrature", type=int, default=3)
        compare.add_argument("--audit-quadrature", type=int)
        compare.add_argument("--project-bounds", action="store_true", help="Project only the initial policy")
        compare.add_argument("--format", choices=("text", "json"), default="text")
        _add_defines_argument(compare)
        compare.set_defaults(command="local-global")

        replay = self._replay_parser = argparse.ArgumentParser(
            prog="puremacro-dynare replay",
            description="Replay a normalized order-1/2/3 Dynare perturbation experiment against PureMacro.",
        )
        replay.add_argument("case", help="Case in manifest.json, e.g. rbc_order3")
        replay.add_argument(
            "--directory", type=Path, help="Trusted export directory. Defaults to packaged cases."
        )
        replay.add_argument("--atol", type=float, default=1e-10)
        replay.add_argument("--rtol", type=float, default=1e-9)
        replay.add_argument("--format", choices=("text", "json"), default="text")
        replay.set_defaults(command="replay")

        self._parity_parser = argparse.ArgumentParser(
            prog="puremacro-dynare parity",
            description=(
                "Verify order 1, 2, or 3 decision rules, theoretical moments, and IRFs against "
                "an offline Dynare reference bundle (.json, .npz, or .mat), or run --self-check."
            ),
        )
        self._parity_parser.add_argument(
            "path",
            nargs="?",
            default=".",
            help="Path to one standalone .mod file.",
        )
        self._parity_parser.add_argument(
            "--reference",
            type=Path,
            help="Offline Dynare reference bundle (.json, .npz, or .mat).",
        )
        self._parity_parser.add_argument(
            "--self-check",
            action="store_true",
            help="Run a pure-Python steady-state and structural dynamic residual self-check without --reference.",
        )
        self._parity_parser.add_argument(
            "--order",
            type=int,
            choices=[1, 2, 3],
            default=1,
            help="Perturbation order to verify: 1, 2, or 3 (default: 1).",
        )
        self._parity_parser.add_argument(
            "--pruning",
            action="store_true",
            help="Compare order-2 theoretical moments under pruning.",
        )
        self._parity_parser.add_argument(
            "--tol",
            type=float,
            default=None,
            help="Maximum absolute deviation override.",
        )
        self._parity_parser.add_argument(
            "--format",
            choices=["markdown", "latex", "typst", "all", "text", "json"],
            default="text",
            help="Output format (default: text).",
        )
        self._parity_parser.add_argument(
            "--outdir",
            type=str,
            default=None,
            help="Optional directory to save parity scorecard exports.",
        )
        self._parity_parser.add_argument(
            "--out",
            type=Path,
            default=None,
            help="Optional file path to write JSON parity or self-check report.",
        )
        self._parity_parser.add_argument(
            "--quiet",
            action="store_true",
            help="Suppress terminal summary output.",
        )
        _add_defines_argument(self._parity_parser)
        self._parity_parser.set_defaults(command="parity")

        self._inspect_parser = argparse.ArgumentParser(
            prog="puremacro-dynare inspect",
            description="Inspect .mod compatibility without solving.",
        )
        self._inspect_parser.add_argument("model")
        self._inspect_parser.add_argument(
            "--entry-point",
            choices=["load_mod", "execute_mod_commands", "load_hank_mod"],
            default="execute_mod_commands",
        )
        self._inspect_parser.add_argument("--ordered", action="store_true")
        self._inspect_parser.add_argument("--format", choices=["text", "json"], default="text")
        self._inspect_parser.add_argument(
            "--output", help="Explicit path to write the report; default stdout only"
        )
        self._inspect_parser.add_argument("--macro-limit", type=int, default=100000)
        self._inspect_parser.set_defaults(command="inspect")

        self._execute_parser = argparse.ArgumentParser(
            prog="puremacro-dynare execute",
            description="Execute a source-ordered .mod program or a supported OccBin program.",
        )
        self._execute_parser.add_argument("model", help="Path to the Dynare .mod file.")
        mode = self._execute_parser.add_mutually_exclusive_group()
        mode.add_argument(
            "--observed-windows",
            metavar="DATAFILE",
            help="Score declared estimation windows on --data at the calibration, using this alias.",
        )
        self._execute_parser.add_argument(
            "--units",
            action="append",
            metavar="NAME=UNIT",
            help="Input unit for one bound observed series. Repeat for each series.",
        )
        self._execute_parser.add_argument(
            "--system-prior",
            action="append",
            metavar="LOCAL=MEAN,STD",
            help="Report a separate Gaussian prior factor on a parameter-only model local.",
        )
        mode.add_argument(
            "--observed",
            action="store_true",
            help="Score --data at the first-order calibration without generating a sample.",
        )
        self._execute_parser.add_argument(
            "--refine-steady-state",
            action="store_true",
            help="Re-solve a loaded household steady state and record both residuals.",
        )
        self._execute_parser.add_argument(
            "--order",
            dest="theory_order",
            type=int,
            choices=[1, 2, 3],
            help="Override the perturbation order for an ordinary --theoretical study.",
        )
        mode.add_argument(
            "--theoretical",
            action="store_true",
            help="Export structural IRFs or PAC weights and list omitted commands, without sampling.",
        )
        self._execute_parser.add_argument(
            "--outdir",
            type=str,
            default="./dynare_results",
            help="Directory for command outputs or dated OccBin paths and regimes. Default: ./dynare_results.",
        )
        self._execute_parser.add_argument(
            "--format",
            choices=["markdown", "latex", "typst", "all", "json"],
            default="all",
            help="Export format for summary tables. Default: all.",
        )
        self._execute_parser.add_argument(
            "--data",
            type=str,
            default=None,
            metavar="DATA_CSV",
            help="Optional dataset (.csv, .json, .npz, .mat) for supported ordered commands.",
        )
        self._execute_parser.add_argument(
            "--macro-limit",
            type=int,
            default=100000,
            help="Maximum macro expansion budget. Default: 100000.",
        )
        self._execute_parser.add_argument(
            "--plot",
            action="store_true",
            help="Save trajectory or IRF figures (PNG) in outdir.",
        )
        self._execute_parser.add_argument(
            "--quiet",
            action="store_true",
            help="Suppress terminal output.",
        )
        self._execute_parser.set_defaults(command="execute", ordered=True)

        # Deprecated pure-Python offline reference alias (zero MATLAB/Octave subprocess flags exposed)
        self._external_parser = argparse.ArgumentParser(
            prog="puremacro-dynare external",
            allow_abbrev=False,
            description=(
                "Deprecated alias: external MATLAB/Octave execution has been removed. "
                "Use puremacro-dynare execute or puremacro-dynare parity --reference."
            ),
        )
        host = self._external_parser
        host.add_argument("model", type=Path)
        host.add_argument("--reference", type=Path, help="Offline Dynare reference bundle (.json, .npz, .mat).")
        host.add_argument("--outdir", type=Path, default=None, help="Output directory for offline comparison.")
        host.add_argument("--compare", action="store_true", help="Compare first-order Python responses against --reference.")
        host.add_argument("--tol", type=float, default=1e-8, help="Absolute tolerance for --compare.")
        host.add_argument("--quiet", action="store_true", help="Suppress stdout status messages.")
        # Suppressed legacy flags caught cleanly so run_cli returns exit code 2 without spawning processes
        host.add_argument("--trusted", action="store_true", help=argparse.SUPPRESS)
        host.add_argument("--project-root", type=Path, default=None, help=argparse.SUPPRESS)
        host.add_argument("--timeout", type=float, default=300, help=argparse.SUPPRESS)
        host.add_argument("--engine", default=None, help=argparse.SUPPRESS)
        host.add_argument("--executable", default=None, help=argparse.SUPPRESS)
        host.add_argument("--dynare-path", default=None, help=argparse.SUPPRESS)
        host.set_defaults(command="external")

        for command in (self._execute_parser, self._inspect_parser):
            command.add_argument(
                "--data-root",
                type=Path,
                help="Allow declared data files (.csv, .m, .json, .npz, .mat) under this directory.",
            )
        for command in (self._execute_parser, self._inspect_parser, host):
            _add_defines_argument(command)

    @overload
    def parse_args(self, args: Iterable[str] | None = None, namespace: None = None) -> argparse.Namespace: ...

    @overload
    def parse_args(self, args: Iterable[str] | None, namespace: _N) -> _N: ...

    @overload
    def parse_args(self, *, namespace: _N) -> _N: ...

    def parse_args(self, args: Iterable[str] | None = None, namespace: Any = None) -> Any:
        arg_list: Sequence[str] = sys.argv[1:] if args is None else list(args)
        if arg_list and arg_list[0] == "local-global":
            return self._compare_parser.parse_args(arg_list[1:], namespace=namespace)
        if arg_list and arg_list[0] == "external":
            return self._external_parser.parse_args(arg_list[1:], namespace=namespace)
        if arg_list and arg_list[0] == "inspect":
            return self._inspect_parser.parse_args(arg_list[1:], namespace=namespace)
        if arg_list and arg_list[0] == "execute":
            return self._execute_parser.parse_args(arg_list[1:], namespace=namespace)
        if arg_list and arg_list[0] == "replay":
            return self._replay_parser.parse_args(arg_list[1:], namespace=namespace)
        if arg_list and arg_list[0] == "parity":
            return self._parity_parser.parse_args(arg_list[1:], namespace=namespace)
        ns = super().parse_args(arg_list, namespace=namespace)
        if not hasattr(ns, "command"):
            ns.command = "execute" if getattr(ns, "ordered", False) else "solve"
        return ns


def create_parser() -> argparse.ArgumentParser:
    parser = DynareParser(
        prog="puremacro-dynare",
        description=(
            "Run a Dynare .mod file natively in Python or use inspect, execute, parity, replay, or local-global. "
            "Run puremacro-dynare local-global --help for recursive policy comparisons."
        ),
    )
    parser.add_argument(
        "model",
        type=str,
        help="Path to the Dynare .mod file (e.g. model.mod or sw07.mod).",
    )
    parser.add_argument(
        "--order",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Perturbation order: 1 (linear Klein QZ), 2 (pruned 2nd order), or 3 (pruned 3rd order). Default: 1.",
    )
    parser.add_argument(
        "--irf",
        type=int,
        default=40,
        help="Impulse response horizon in periods. Default: 40.",
    )
    parser.add_argument(
        "--fevd",
        action="store_true",
        help="Compute and export Forecast Error Variance Decomposition (FEVD).",
    )
    parser.add_argument(
        "--shock-decomp",
        type=str,
        default=None,
        metavar="DATA_CSV",
        help="Compute historical shock decomposition using observed series in DATA_CSV.",
    )
    parser.add_argument(
        "--periods",
        type=int,
        default=0,
        help="Stochastic simulation length in periods (0 to skip stochastic simulation). Default: 0.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="./dynare_results",
        help="Directory to save generated tables and figures. Default: ./dynare_results.",
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "latex", "typst", "all"],
        default="all",
        help="Publication export format for tables. Default: all.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save IRF and FEVD figures (PNG) in outdir.",
    )
    parser.add_argument(
        "--steady-only",
        action="store_true",
        help="Compute and display steady state without solving dynamic perturbation.",
    )
    parser.add_argument(
        "--ordered",
        action="store_true",
        help="Execute the .mod file as a validated source-ordered command program via read_mod.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        metavar="DATA_CSV",
        help="Optional CSV dataset for ordered calib_smoother or shock_decomposition commands.",
    )
    parser.add_argument(
        "--macro-limit",
        type=int,
        default=100000,
        help="Maximum macro expansion budget when inspecting ordered programs.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress interactive terminal output.",
    )
    _add_defines_argument(parser)
    return parser


def _definitions(args: argparse.Namespace) -> dict[str, int | float]:
    """Read only decimal literals. Keep integers for loop bounds and indices."""
    values: dict[str, int | float] = {}
    for item in getattr(args, "defines", None) or ():
        name, sep, token = item.partition("=")
        name, token = name.strip(), token.strip()
        if (
            not sep
            or not re.fullmatch(r"[a-zA-Z_]\w*", name, re.ASCII)
            or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", token, re.ASCII)
            or not math.isfinite(float(token))
        ):
            raise ValueError("Use -D NAME=value with a valid macro name and a finite number")
        if name in values:
            raise ValueError(f"Duplicate -D definition for {name}")
        values[name] = int(token) if re.fullmatch(r"[+-]?\d+", token) else float(token)
    return values


def _is_legacy_irf_v1_json(ref_path: Path) -> bool:
    if ref_path.suffix.lower() != ".json" or not ref_path.is_file():
        return False
    try:
        doc = json.loads(ref_path.read_text(encoding="utf-8"))
        return isinstance(doc, dict) and doc.get("format") == "puremacro.dynare.irf.v1"
    except Exception:
        return False


def _run_self_check_parity(target_path: Path, args: argparse.Namespace, defines: dict[str, int | float]) -> int:
    """Pure-Python structural steady-state, BK determinacy, and perturbation self-check."""
    from .model import read_mod

    tol = 1e-8 if args.tol is None else float(args.tol)
    report: dict[str, Any]
    try:
        if not math.isfinite(tol) or tol < 0:
            raise ValueError("--tol must be finite and nonnegative")
        spec = read_mod(target_path, defines=defines)
        ss = spec.steady_state if spec.steady_state is not None else spec.steady()
        static_res = np.asarray(spec.static_residuals(ss), dtype=float)
        max_static = float(np.max(np.abs(static_res), initial=0.0))
        sol = spec.solve(order=args.order, steady_state=ss)
        dr = sol.decision_rules()
        first = getattr(sol, "first_order", sol)
        eu = tuple(getattr(getattr(first, "solution", None), "eu", (1, 1)))
        determinate = eu == (1, 1)
        passed = bool(determinate and np.isfinite(max_static) and max_static <= tol)
        report = {
            "status": "PASS" if passed else "FAIL",
            "passed": passed,
            "mode": "self_check",
            "model": target_path.name,
            "order": int(args.order),
            "determinate": determinate,
            "eu": list(eu),
            "n_vars": len(dr.variable_names),
            "n_states": len(dr.state_variables),
            "n_shocks": len(dr.shock_names),
            "max_static_residual": max_static,
            "tol": tol,
        }
    except Exception as exc:
        report = {"status": "UNAVAILABLE", "passed": False, "mode": "self_check", "reason": str(exc)}

    if getattr(args, "out", None) is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if not args.quiet:
        if args.format == "json":
            print(json.dumps(report, allow_nan=False))
        elif report["status"] == "UNAVAILABLE":
            print(f"UNAVAILABLE {report['reason']}", file=sys.stderr)
        else:
            print(
                f"{report['status']} self-check {report['model']} order {report['order']}, "
                f"determinate={report['determinate']}, max_static_residual={report['max_static_residual']:.6g}, "
                f"tol={report['tol']:.6g}"
            )
    return {"PASS": 0, "FAIL": 1, "UNAVAILABLE": 2}[report["status"]]


def run_parity_cli(args: argparse.Namespace) -> int:
    """Execute parity verification subcommand across orders 1, 2, and 3."""
    target_path = Path(args.path)
    try:
        defines = _definitions(args)
    except ValueError as exc:
        sys.stderr.write(f"Error parsing -D/--define: {exc}\n")
        return 2

    if getattr(args, "self_check", False):
        if not target_path.is_file() or target_path.suffix.lower() != ".mod":
            sys.stderr.write(f"Error: --self-check requires an existing .mod file, got '{target_path}'.\n")
            return 1
        return _run_self_check_parity(target_path, args, defines)

    if args.reference is not None:
        ref_path = Path(args.reference)
        if _is_legacy_irf_v1_json(ref_path):
            from ._irf_reference import compare_irf_reference

            try:
                if args.format not in {"text", "json"} or args.outdir is not None:
                    raise ValueError("irf.v1 JSON references require text or JSON stdout without --outdir")
                report = compare_irf_reference(
                    target_path,
                    ref_path,
                    1e-10 if args.tol is None else args.tol,
                    order=args.order,
                    defines=defines or None,
                )
            except (ValueError, OSError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
                report = {"status": "UNAVAILABLE", "reason": str(exc)}
            if not args.quiet:
                if args.format == "json":
                    print(json.dumps(report, allow_nan=False))
                elif report["status"] == "UNAVAILABLE":
                    print(f"UNAVAILABLE {report['reason']}", file=sys.stderr)
                else:
                    print(
                        f"{report['status']} Dynare {report['dynare_version']} order {report['order']}, "
                        f"{report['shock']}={report['shock_size']}, h=0..{report['periods'] - 1}, "
                        f"max_abs_error={report['max_abs_error']:.6g}, tol={report['tol']:.6g}"
                    )
                    diff = report["first_difference"]
                    if diff:
                        when = "steady state" if diff["horizon"] is None else f"h={diff['horizon']}"
                        print(
                            f"First difference in {diff['variable']} at {when}, "
                            f"PureMacro={diff['puremacro']}, Dynare={diff['dynare']}"
                        )
            return {"PASS": 0, "FAIL": 1, "UNAVAILABLE": 2}[report["status"]]

        # Full decision-rule + moment + IRF parity against .json, .npz, or .mat bundle
        from .parity import verify_dynare_parity

        if not target_path.is_file() or target_path.suffix.lower() != ".mod":
            err_msg = f"Expected an existing .mod file, got '{target_path}'"
            if not args.quiet:
                if args.format == "json":
                    print(json.dumps({"status": "UNAVAILABLE", "reason": err_msg}, allow_nan=False))
                else:
                    print(f"UNAVAILABLE {err_msg}", file=sys.stderr)
            return 2

        try:
            res = verify_dynare_parity(
                target_path,
                ref_path,
                order=args.order,
                tol=args.tol,
                pruning=bool(getattr(args, "pruning", False)),
                defines=defines or None,
            )
            status = str(res.details.get("status", "PASS" if res.passed else "FAIL"))
            payload: dict[str, Any] = {
                "status": status,
                "passed": bool(res.passed),
                "score": float(res.score),
                "model": res.model_name,
                "order": int(args.order),
                "max_dev_dr": None if not np.isfinite(res.max_dev_dr) else float(res.max_dev_dr),
                "max_dev_ghx": None if not np.isfinite(res.max_dev_ghx) else float(res.max_dev_ghx),
                "max_dev_ghu": None if not np.isfinite(res.max_dev_ghu) else float(res.max_dev_ghu),
                "max_dev_ghxx": None if not np.isfinite(res.max_dev_ghxx) else float(res.max_dev_ghxx),
                "max_dev_moments": (
                    None if not np.isfinite(res.max_dev_moments) else float(res.max_dev_moments)
                ),
                "max_deviations": {
                    k: (None if not math.isfinite(float(v)) else float(v))
                    for k, v in (res.details.get("max_deviations") or {}).items()
                },
            }
            if "error" in res.details:
                payload["reason"] = str(res.details["error"])
        except Exception as exc:
            status = "UNAVAILABLE"
            res = None
            payload = {"status": "UNAVAILABLE", "reason": str(exc)}

        if getattr(args, "out", None) is not None:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        if args.outdir is not None and res is not None and status != "UNAVAILABLE":
            out_dir = Path(args.outdir)
            out_dir.mkdir(parents=True, exist_ok=True)
            if args.format in ("markdown", "all"):
                (out_dir / "parity_scorecard.md").write_text(res.to_markdown(), encoding="utf-8")
            if args.format in ("latex", "all"):
                (out_dir / "parity_scorecard.tex").write_text(res.to_latex(), encoding="utf-8")
            if args.format in ("typst", "all"):
                (out_dir / "parity_scorecard.typ").write_text(res.to_typst(), encoding="utf-8")
            if args.format == "json":
                (out_dir / "parity_scorecard.json").write_text(
                    json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )

        if not args.quiet:
            if args.format == "json":
                print(json.dumps(payload, allow_nan=False))
            elif status == "UNAVAILABLE":
                print(f"UNAVAILABLE {payload.get('reason', 'invalid reference')}", file=sys.stderr)
            elif res is not None and args.format in ("markdown", "latex", "typst"):
                rendered = {
                    "markdown": res.to_markdown,
                    "latex": res.to_latex,
                    "typst": res.to_typst,
                }[args.format]()
                print(rendered)
            else:
                print(
                    f"{status} {payload.get('model', target_path.stem)} order {args.order}, "
                    f"score={payload.get('score', 0.0):.1f}%, max_dev_dr={payload.get('max_dev_dr')}"
                )
        return {"PASS": 0, "FAIL": 1, "UNAVAILABLE": 2}.get(status, 2)

    if args.format == "json":
        report = {"status": "UNAVAILABLE", "reason": "a trusted --reference bundle or --self-check is required"}
        if not args.quiet:
            print(json.dumps(report, allow_nan=False))
        return 2

    if not target_path.exists():
        sys.stderr.write(f"Error: Path '{target_path}' not found.\n")
        return 1

    if target_path.is_file() and target_path.suffix == ".mat":
        sys.stderr.write(
            "Error: puremacro 4.0.0 no longer reads MATLAB .mat files as model targets. "
            "Pass a .mod file with --reference <bundle.json|.npz|.mat> or call "
            "puremacro.dsge.verify_dynare_parity(model, reference).\n"
        )
        return 1
    if target_path.is_file() and target_path.suffix != ".mod":
        sys.stderr.write(f"Error: Unrecognized file type '{target_path.suffix}'; expected .mod\n")
        return 1

    sys.stderr.write(
        "Error: specify one model.mod with --reference <bundle.json|.npz|.mat> or --self-check.\n"
        "For batch suites in Python, use verify_dynare_parity or "
        "run_parity_suite(directory, dynare_results={'model_stem': reference}).\n"
    )
    return 1


def _bk_status_line(model: Any) -> str:
    """Blanchard-Kahn verdict read off the solved model, never assumed."""
    first = getattr(model, "first_order", None)
    src = first if first is not None else model
    solution = getattr(src, "solution", None)
    eu = tuple(getattr(solution, "eu", ())) if solution is not None else ()
    if eu == (1, 1):
        return "Blanchard-Kahn condition verified: unique stable rational expectations path."
    if eu == (1, 0):
        return "Blanchard-Kahn condition FAILED: indeterminacy (multiple stable solutions)."
    if eu == (0, 0):
        return "Blanchard-Kahn condition FAILED: no stable solution."
    return "Blanchard-Kahn status: not reported by this solution object."


def _write_diagnostics(results: Any, out_dir: Path) -> None:
    """Keep successful checks, including those preceding an unsuccessful solve."""
    for inv in results.invocations:
        if inv.status != "success":
            continue
        stem = out_dir / f"invocation_{inv.index}_{inv.command}"
        if inv.command in {"resid", "steady"}:
            inv.selected_result.to_csv(stem.with_suffix(".csv"), header=True)
            if inv.command == "steady":
                inv.result.to_csv(out_dir / "steady_state.csv", header=True)
            elif inv.effective_options.get("non_zero"):
                inv.result.to_csv(out_dir / f"{stem.name}_all.csv", header=True)
        elif inv.command in {"check", "model_diagnostics", "model_info"}:
            inv.result.to_frame().to_csv(stem.with_suffix(".csv"), index=True)
            stem.with_suffix(".txt").write_text(inv.result.summary() + "\n", encoding="utf-8")
            if inv.command == "model_info":
                if inv.effective_options.get("incidence"):
                    inv.result.incidence().to_csv(out_dir / f"{stem.name}_incidence.csv")
                    if inv.result.system == "dynamic":
                        for date, label in [(-1, "lag"), (1, "lead")]:
                            inv.result.incidence(date).to_csv(out_dir / f"{stem.name}_incidence_{label}.csv")
                stem.with_suffix(".json").write_text(
                    json.dumps(inv.result.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )


def _run_occbin_cli(
    args: argparse.Namespace,
    defines: dict[str, int | float],
    source_hashes: dict[str, str],
    data_df: Any = None,
) -> int:
    """Execute the checked OccBin grammar with its declared surprise, order, or smoother."""
    from .occbin_mod import read_occbin_mod

    if getattr(args, "shock_decomp", None) is not None:
        sys.stderr.write("OccBin uses the surprise declared in the file. Remove --shock-decomp.\n")
        return 2
    if (
        getattr(args, "steady_only", False)
        or getattr(args, "fevd", False)
        or getattr(args, "periods", 0)
        or getattr(args, "irf", 40) != 40
        or getattr(args, "order", 1) != 1
    ):
        sys.stderr.write("OccBin requires the solver options declared in the .mod file.\n")
        return 2
    source, out = Path(args.model), Path(args.outdir)
    try:
        spec = read_occbin_mod(source, defines=defines)
        if dict(spec.source_hashes) != source_hashes:
            raise ValueError("Source changed after inspection, reload the OccBin file")
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"Error reading OccBin program: {exc}\n")
        return 2

    data_arg = getattr(args, "data", None)
    if (data_df is not None or data_arg is not None) and not getattr(spec, "has_smoother", False):
        sys.stderr.write("OccBin uses the surprise declared in the file. Remove --data.\n")
        return 2
    if data_df is None and data_arg is not None:
        data_path = Path(data_arg)
        if not data_path.exists():
            sys.stderr.write(f"Error: Data file '{data_path}' not found.\n")
            return 1
        try:
            data_df = pd.read_csv(data_path, index_col=0)
        except Exception as exc:
            sys.stderr.write(f"Error reading data file '{data_path}': {exc}\n")
            return 2

    try:
        result = spec.run(data=data_df) if getattr(spec, "has_smoother", False) else spec.run()
        out.mkdir(parents=True, exist_ok=True)
        regimes = pd.DataFrame({"regime": result.regimes}, index=result.path.index)
        names = spec.constraint_names
        if len(names) > 1:
            regimes = pd.concat([regimes, result.binding_history.add_prefix("bind_")], axis=1)
        if result.expected_next is not None:
            result.expected_next.to_csv(out / "occbin_expected_next.csv", index_label="period")
        for label, frame in (
            ("piecewise", result.path),
            ("linear", result.linear_path),
            ("regimes", regimes),
        ):
            frame.to_csv(out / f"occbin_{label}.csv", index_label="period")
        smoother_res = getattr(result, "smoother_result", None)
        if smoother_res is not None:
            smoother_res.filtered_states.to_csv(out / "occbin_smoothed_states.csv", index=True)
        if args.plot:
            import matplotlib.pyplot as plt

            fig = result.plot()
            try:
                fig.savefig(out / "occbin_piecewise.png")
            finally:
                plt.close(fig)
        for fmt, extension, render in (
            ("markdown", "md", result.to_markdown),
            ("latex", "tex", result.to_latex),
            ("typst", "typ", result.to_typst),
        ):
            if args.format in (fmt, "all"):
                (out / f"occbin_piecewise.{extension}").write_text(render(), encoding="utf-8")
        payload: dict[str, Any] = {
            "model": source.name,
            "kind": "occbin",
            "defines": defines,
            "source_hashes": source_hashes,
            "status": "success" if result.converged else "failed",
            "converged": bool(result.converged),
            "iterations": int(result.iterations),
            "max_residual": float(result.max_residual),
            "parameters": dict(spec.parameter_values),
            "constraint": spec.constraint_name,
            "regimes": {"0": "reference", "1": "binding"},
            "binding_periods": int(result.binding_periods),
            "first_period": 1,
            "last_period": spec.horizon,
            "shock_period": 1,
            "shock": spec.shock,
            "shock_size": spec.shock_size,
            "commands_executed": ["steady", "occbin_setup", "occbin_solver"],
        }
        payload.update(
            linear=spec.linear,
            steady_state=result.steady_state.to_dict(),
            max_nonlinear_residual=float(result.max_nonlinear_residual),
            check_ahead=spec.check_ahead,
            graph_variables=list(spec.graph_variables),
        )
        if spec.graph_variables:
            import matplotlib.pyplot as plt

            payload["commands_executed"].append("occbin_graph")
            result.graph_frame().to_csv(out / "occbin_graph.csv", index_label="period")
            declared = result.plot_declared()
            try:
                declared.savefig(out / "occbin_graph.png", dpi=180, bbox_inches="tight")
            finally:
                plt.close(declared)
        if len(names) > 1:
            payload.pop("constraint")
            payload.update(
                constraints=list(names),
                regimes={
                    str(mask): [name for j, name in enumerate(names) if mask & (1 << j)]
                    for mask in range(1 << len(names))
                },
                binding_counts={k: int(v) for k, v in result.binding_history.sum().items()},
            )
        surprises = spec.surprises
        payload["surprises"] = [
            {"period": t, "shock": name, "value": size} for t, name, size in surprises
        ]
        if len(surprises) == 1:
            payload["shock_period"] = surprises[0][0]
        else:
            for key in ["shock_period", "shock", "shock_size"]:
                payload.pop(key)
        (out / "command_summary.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
    except Exception as exc:
        sys.stderr.write(f"Error executing or exporting OccBin program: {exc}\n")
        return 3
    if not args.quiet:
        sys.stdout.write(result.summary() + f"\nResults saved to {out.resolve()}\n")
    if not result.converged:
        sys.stderr.write("OccBin did not converge. Saved paths are diagnostic only.\n")
        return 3
    return 0


def _window_cli(args: Any, defines: dict[str, int | float], report: Any, panel: Any) -> int:
    from ..dynamic import dynare

    def declarations(items: Any) -> dict[str, str]:
        pairs: dict[str, str] = {}
        for raw in items or []:
            name, sep, text = raw.partition("=")
            if not sep or not name or not text or name in pairs:
                raise ValueError("Use each NAME=VALUE once")
            pairs[name] = text
        return pairs

    try:
        units = declarations(args.units)
        restrictions: Any = {
            k: tuple(float(x) for x in v.split(",")) for k, v in declarations(args.system_prior).items()
        }
        binding = dynare.bind(args.observed_windows, panel, units=units)
        fit = dynare.observed_windows(
            args.model, data=binding, defines=defines, system_priors=restrictions or None
        )
        if any(fit.source_hashes.get(k) != v for k, v in report.source_hashes.items()):
            raise ValueError("Source changed after inspection")
        info = dict(
            status="calibration",
            route="observed_windows",
            binding=fit.binding,
            source_hashes=fit.source_hashes,
            omissions=list(fit.omissions),
            calibration=fit.calibration,
            defines=fit.defines,
            windows=len(fit.windows),
        )
        out = Path(args.outdir)
        out.mkdir(parents=True, exist_ok=True)
        fit.windows.to_csv(out / "windows.csv", index_label="window")
        fit.restrictions.to_csv(out / "system_priors.csv")
        pd.concat(dict(enumerate(fit.contributions)), names=["window", "date"]).to_csv(out / "loglik.csv")
        (out / "command_summary.json").write_text(
            json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (ValueError, ArithmeticError, RuntimeError, OSError) as exc:
        sys.stderr.write(f"Window comparison error: {exc}\n")
        return 3
    if not args.quiet:
        print(fit.windows.to_string(index=False))
    return 0


def _structural_cli(args: Any, defines: dict[str, int | float], report: Any, data: Any) -> int:
    from ..dynamic import dynare

    out = Path(args.outdir)
    theoretical = getattr(args, "theoretical", False)
    refine = getattr(args, "refine_steady_state", False)
    observed = getattr(args, "observed", False)
    try:
        if observed:
            if not isinstance(data, pd.DataFrame):
                raise ValueError("--observed requires --data with an indexed CSV")
            result = dynare.observed(args.model, data=data, defines=defines)
            study = result.theory
            route, irfs = "observed", {}
            info: dict[str, Any] = dict(
                status="observed",
                route=route,
                source_hashes=study.source_hashes,
                order=study.order,
                requested_order=study.requested_order,
                requested_periods=study.requested_periods,
                observations=len(data),
                excluded_states=result.excluded_states,
                loglik=result.loglik,
                omissions=list(study.omissions),
            )
        elif theoretical:
            if isinstance(data, pd.DataFrame):
                raise ValueError("Structural extraction does not accept estimation data")
            study = dynare.theoretical(
                args.model,
                defines=defines,
                data=data,
                order=getattr(args, "theory_order", None),
                refine_steady_state=refine,
            )
            route, result = study.route, study.solution
            if route == "heterogeneity":
                result = study.results
            info = dict(
                status="structural",
                route=route,
                source_hashes=study.source_hashes,
                omissions=list(study.omissions),
                requested_periods=study.requested_periods,
            )
            info.update(order=study.order, requested_order=study.requested_order)
            irfs = study.irfs
        else:
            result = dynare(args.model, data=data, defines=defines, refine_steady_state=refine)
            route = report.entry_point
            info = dict(
                status="success",
                route=route,
                source_hashes=report.source_hashes,
                commands_executed=list(result.commands_executed),
            )
            if route == "commitment":
                route = "ramsey"
                result = result.ramsey
                irfs = result.irfs
            else:
                irfs = result.simulation.irfs if getattr(result, "simulation", None) else {}
        if any(info["source_hashes"].get(k) != v for k, v in report.source_hashes.items()):
            raise ValueError("Source changed after inspection")
        out.mkdir(parents=True, exist_ok=True)
        if irfs:
            pd.DataFrame(irfs).to_csv(out / "irfs.csv", index_label="h")
        if observed:
            result.forecasts.to_csv(out / "forecasts.csv")
            result.innovations.to_csv(out / "innovations.csv")
            result.contributions.to_csv(out / "loglik.csv")
            result.sample_covariance.to_csv(out / "sample_covariance.csv")
            result.model_covariance.to_csv(out / "model_covariance.csv")
        elif route == "stoch_simul" and study.moments is not None:
            study.moments.moments.to_csv(out / "moments.csv")
            study.moments.covariance.to_csv(out / "covariance.csv")
        elif route == "pac":
            pac = (
                result
                if theoretical
                else next(i.result for i in result.invocations if i.command == "pac.update.expectation")
            )
            pac.weights.to_csv(out / "weights.csv")
            pac.transition.to_csv(out / "transition.csv")
            pac.companion.to_csv(out / "companion.csv")
            pac.growth_corrections.to_csv(out / "growth_corrections.csv")
            pac.intercept.to_csv(out / "intercept.csv")
            pac.impact.to_csv(out / "impact.csv")
            pac.shock_covariance.to_csv(out / "shock_covariance.csv")
            if not theoretical and result.estimation is not None:
                fit = result.estimation
                pd.DataFrame(dict(estimate=fit.estimates, standard_error=fit.standard_errors)).to_csv(
                    out / "estimates.csv"
                )
                fit.residuals.to_csv(out / "residuals.csv")
                fit.covariance.to_csv(out / "covariance.csv")
                info.update(observations=fit.nobs, hac_bandwidth=fit.bandwidth)
        elif route == "ramsey":
            result.steady.to_csv(out / "steady.csv")
            result.multipliers.to_csv(out / "multipliers.csv")
            info.update(planner_objective=getattr(result, "planner_objective_value", None))
            if theoretical and study.moments is not None:
                study.moments.moments.to_csv(out / "moments.csv")
                study.moments.covariance.to_csv(out / "covariance.csv")
            info.update(
                max_steady_residual=result.max_steady_residual,
                max_policy_residual=result.max_policy_residual,
            )
        elif route == "heterogeneity":
            result.steady.to_csv(out / "steady.csv")
            info.update(refined=refine, household_residual=result.stationary.household_residual)
            if result.loaded_stationary is not None:
                info.update(loaded_household_residual=result.loaded_stationary.household_residual)
            if result.solution is not None:
                result.solution.horizon_diagnostics.to_csv(out / "horizon_diagnostics.csv")
                info.update(
                    linear_residual=result.solution.linear_residual,
                    horizon_stable=result.solution.horizon_stable,
                    warnings=list(result.solution.warnings),
                )
                if result.solution.covariance is not None:
                    result.solution.covariance.to_csv(out / "covariance.csv")
            if result.simulation is not None and result.simulation.levels is not None:
                result.simulation.levels.to_csv(out / "levels.csv")
        summary = json.dumps(info, sort_keys=True, indent=2, default=float, allow_nan=False)
        (out / "command_summary.json").write_text(summary + "\n", encoding="utf-8")
        if not args.quiet:
            print(summary)
    except (ValueError, ArithmeticError, RuntimeError, OSError) as exc:
        sys.stderr.write(f"Structural model error: {exc}\n")
        return 3
    return 0


def run_ordered_cli(args: argparse.Namespace) -> int:
    """Inspect and execute a source-ordered .mod command program without a QZ prerequisite."""
    from ..dynamic import _kind
    from ._mod_execution import ModCompatibilityError, ModExecutionError
    from .inspection import inspect_mod
    from .model import read_mod

    mod_path = Path(args.model)
    if not mod_path.exists():
        sys.stderr.write(f"Error: Model file '{mod_path}' not found.\n")
        return 1

    macro_limit = int(getattr(args, "macro_limit", 100000))
    try:
        defines = _definitions(args)
        report = inspect_mod(
            mod_path,
            entry_point="execute_mod_commands",
            ordered=True,
            macro_limit=macro_limit,
            defines=defines,
        )
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"Error inspecting model: {exc}\n")
        return 2
    inspected_sources = report.source_hashes
    data_root = getattr(args, "data_root", None)
    if data_root and (getattr(args, "data", None) or getattr(args, "shock_decomp", None)):
        sys.stderr.write("Choose either --data-root or an explicit data file.\n")
        return 2
    if getattr(args, "theory_order", None) is not None and not getattr(args, "theoretical", False):
        sys.stderr.write("--order requires --theoretical.\n")
        return 2
    if getattr(args, "refine_steady_state", False) and report.entry_point != "heterogeneity":
        sys.stderr.write("--refine-steady-state requires a heterogeneous model.\n")
        return 2

    windows = getattr(args, "observed_windows", None)
    if windows is not None and (not windows or not getattr(args, "data", None)):
        sys.stderr.write("--observed-windows requires a datafile name and --data.\n")
        return 2
    if windows is None and (getattr(args, "units", None) or getattr(args, "system_prior", None)):
        sys.stderr.write("--units and --system-prior require --observed-windows.\n")
        return 2
    structural = bool(windows) or getattr(args, "theoretical", False) or getattr(args, "observed", False)

    data_df: pd.DataFrame | Path | None = data_root
    data_arg = getattr(args, "data", None) or getattr(args, "shock_decomp", None)
    if not structural and _kind(getattr(report, "_expanded_source", "") or "") == "occbin":
        if data_root is not None:
            sys.stderr.write("--data-root requires an estimation command.\n")
            return 2
        return _run_occbin_cli(args, defines, report.source_hashes)

    if data_arg is not None:
        data_path = Path(data_arg)
        if not data_path.exists():
            sys.stderr.write(f"Error: Data file '{data_path}' not found.\n")
            return 1
        try:
            panel = pd.read_csv(data_path, index_col=0)
            if windows or report.entry_point == "pac" or getattr(args, "observed", False):
                dates = panel.index.astype(str)
                quarterly = dates.str.fullmatch(r"[0-9]{4}[Qq][1-4]")
                if quarterly.all():
                    panel.index = pd.PeriodIndex(dates.str.upper(), freq="Q-DEC")
                elif windows or report.entry_point == "pac" or quarterly.any():
                    raise ValueError("Expected quarterly dates such as 2005Q1 in the first CSV column")
            data_df = panel
        except Exception as exc:
            sys.stderr.write(f"Error reading data file '{data_path}': {exc}\n")
            return 2

    if windows:
        return _window_cli(args, defines, report, data_df)
    if data_df is not None:
        try:
            report = inspect_mod(
                mod_path,
                entry_point="execute_mod_commands",
                ordered=True,
                data=data_df,
                macro_limit=macro_limit,
                defines=defines,
            )
        except Exception as exc:
            sys.stderr.write(f"Error inspecting model: {exc}\n")
            return 2

    if getattr(args, "observed", False) and not isinstance(data_df, pd.DataFrame):
        sys.stderr.write("--observed requires --data with an indexed CSV.\n")
        return 2
    if structural:
        return _structural_cli(args, defines, report, data_df)
    if report.exit_code != 0:
        sys.stderr.write(report.summary() + "\n")
        return int(report.exit_code)

    if not args.quiet:
        sys.stdout.write("=" * 72 + "\n")
        sys.stdout.write(f"  puremacro-dynare: Executing ordered program {mod_path.name}\n")
        sys.stdout.write("=" * 72 + "\n")

    if report.entry_point in ("pac", "heterogeneity", "commitment"):
        return _structural_cli(args, defines, report, data_df)
    try:
        model = read_mod(mod_path, defines=defines)
        if inspected_sources != model.source_hashes:
            raise ValueError("Source changed after inspection, reload the model")
    except Exception as exc:
        sys.stderr.write(f"Error compiling model: {exc}\n")
        return 2

    def _serialize_invocations(res_obj: Any) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        for inv in getattr(res_obj, "invocations", ()):
            src = getattr(inv, "source", None)
            items.append(
                {
                    "index": int(inv.index),
                    "command": str(inv.command),
                    "status": str(inv.status),
                    "requested_variables": list(inv.requested_variables),
                    "explicit_options": dict(inv.explicit_options),
                    "effective_options": dict(inv.effective_options),
                    "input_fingerprint": str(inv.input_fingerprint),
                    "source": (
                        {
                            "source": str(src.source),
                            "line": int(src.line),
                            "column": None if src.column is None else int(src.column),
                        }
                        if src is not None and hasattr(src, "source")
                        else None
                    ),
                    "error": inv.error,
                }
            )
        return items

    out_dir = Path(getattr(args, "outdir", "./dynare_results"))

    try:
        results = model.execute_mod_commands(data=data_df, ordered=True)
        if data_root is not None:
            fitted = next(
                i for i in results.invocations if i.command in {"estimation", "method_of_moments"}
            )
            hashes = (
                fitted.result.source_hashes
                if fitted.command == "method_of_moments"
                else fitted.result.metadata["source_hashes"]
            )
            if hashes != report.source_hashes:
                raise ValueError("Estimation inputs changed during execution. Repeat the study.")
    except ModCompatibilityError as exc:
        sys.stderr.write(str(exc) + "\n")
        return int(exc.report.exit_code or 1)
    except ModExecutionError as exc:
        sys.stderr.write(f"Error executing model commands: {exc}\n")
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "model": mod_path.name,
                "status": "failed",
                "defines": defines,
                "source_hashes": dict(report.source_hashes),
                "commands_executed": list(exc.results.commands_executed),
                "invocations": _serialize_invocations(exc.results),
            }
            (out_dir / "command_summary.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                encoding="utf-8",
            )
            _write_diagnostics(exc.results, out_dir)
        except Exception as write_exc:
            sys.stderr.write(f"Could not save partial results: {write_exc}\n")
        return 3
    except ValueError as exc:
        sys.stderr.write(f"Error validating execution inputs: {exc}\n")
        return 2
    except Exception as exc:
        sys.stderr.write(f"Error executing model: {exc}\n")
        return 3

    out_dir.mkdir(parents=True, exist_ok=True)

    def write_exports(base_name: str, md_text: str, tex_text: str, typ_text: str) -> None:
        if args.format in ("markdown", "all"):
            (out_dir / f"{base_name}.md").write_text(md_text, encoding="utf-8")
        if args.format in ("latex", "all"):
            (out_dir / f"{base_name}.tex").write_text(tex_text, encoding="utf-8")
        if args.format in ("typst", "all"):
            (out_dir / f"{base_name}.typ").write_text(typ_text, encoding="utf-8")

    payload = {
        "model": mod_path.name,
        "status": "success",
        "defines": defines,
        "source_hashes": dict(report.source_hashes),
        "commands_executed": list(results.commands_executed),
        "invocations": _serialize_invocations(results),
    }
    estimates = []
    irf_studies = []
    for invocation in results.invocations:
        if invocation.command == "estimation":
            fit = invocation.result
            estimates.append(
                {
                    "invocation": invocation.index,
                    "metadata": fit.metadata,
                    "log_likelihood": fit.log_likelihood,
                    "log_joint": getattr(fit, "log_joint", None),
                    "laplace_log_marginal_likelihood": getattr(
                        fit, "laplace_log_marginal_likelihood", None
                    ),
                    "retained_draws": len(getattr(fit, "posterior_draws", ())),
                }
            )
        elif invocation.command == "method_of_moments":
            fit = invocation.result
            irf_studies.append(
                {
                    "invocation": invocation.index,
                    "estimate": fit.estimate_type,
                    "optimizers": fit.optimizers,
                    "targets": len(fit.targets),
                    "weighted_sse": fit.objective,
                    "jacobian_rank": fit.jacobian_rank,
                    "identification": fit.identification,
                    "convergence": fit.convergence,
                    "invariant_convergence": fit.invariant_convergence,
                    "log_posterior": fit.log_posterior,
                    "retained_draws": len(fit.posterior_draws),
                }
            )
    if estimates:
        payload["estimation"] = estimates
    if results.report is not None:
        results.report.save(out_dir / "report.pdf")
        for number, frame in enumerate(results.report.tables, 1):
            frame.to_csv(out_dir / f"report_table_{number}.csv")
        payload["report"] = {"pages": results.report.pages, "tables": len(results.report.tables)}
    if irf_studies:
        payload["irf_matching"] = irf_studies
    (out_dir / "command_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    write_exports(
        "command_summary",
        results.to_markdown(),
        results.to_latex(),
        results.to_typst(),
    )

    _write_diagnostics(results, out_dir)
    from ._parser import _TEX_COMMANDS

    for inv in results.invocations:
        if inv.status != "success" or inv.result is None:
            continue
        if inv.command == "rplot":
            import matplotlib.pyplot as plt

            inv.result.to_csv(out_dir / f"invocation_{inv.index}_rplot.csv")
            chart = inv.result.plot(xlabel="Period", ylabel="Level", grid=True).get_figure()
            try:
                chart.savefig(out_dir / f"invocation_{inv.index}_rplot.png", dpi=180, bbox_inches="tight")
            finally:
                plt.close(chart)
        elif inv.command in _TEX_COMMANDS:
            (out_dir / f"invocation_{inv.index}_{inv.command}.tex").write_text(
                inv.result, encoding="utf-8"
            )
        elif (
            inv.command
            in (
                "perfect_foresight_solver",
                "perfect_foresight_with_expectation_errors_solver",
                "simul",
            )
            and hasattr(inv.result, "path")
        ):
            if inv.command == "perfect_foresight_with_expectation_errors_solver":
                for label in ("plans", "exogenous_plans"):
                    pd.concat(getattr(inv.result, label), names=["learnt_in", "t"]).to_csv(
                        out_dir / f"invocation_{inv.index}_{label}.csv"
                    )
                for label in ("expected_next", "forecast_errors", "terminal_levels"):
                    getattr(inv.result, label).to_csv(out_dir / f"invocation_{inv.index}_{label}.csv")
            sel_df = (
                inv.selected_result
                if isinstance(inv.selected_result, pd.DataFrame)
                else inv.result.path
            )
            sel_df.to_csv(out_dir / f"invocation_{inv.index}_{inv.command}.csv", index=True)
            inv.result.path.to_csv(out_dir / "perfect_foresight_path.csv", index=True)
            write_exports(
                "perfect_foresight",
                inv.result.to_markdown(),
                inv.result.to_latex(),
                inv.result.to_typst(),
            )
            if getattr(args, "plot", False):
                try:
                    import matplotlib.pyplot as plt

                    fig = inv.result.plot(style="publication")
                    if fig is not None:
                        fig.savefig(out_dir / "perfect_foresight.png", dpi=300, bbox_inches="tight")
                        plt.close(fig)
                except Exception:
                    pass
        elif inv.command == "method_of_moments":
            inv.result.parameters.to_csv(out_dir / f"invocation_{inv.index}_parameters.csv")
            inv.result.targets.to_csv(out_dir / f"invocation_{inv.index}_targets.csv", index=False)
            for name in (
                "posterior_draws",
                "chain_diagnostics",
                "posterior_summary",
                "prior_densities",
                "invariant_draws",
                "invariant_summary",
            ):
                frame = getattr(inv.result, name)
                if not frame.empty:
                    frame.to_csv(out_dir / f"invocation_{inv.index}_{name}.csv")
            if getattr(args, "plot", False) and not inv.result.prior_densities.empty:
                import matplotlib.pyplot as plt

                fig = inv.result.plot_priors()
                fig.savefig(
                    out_dir / f"invocation_{inv.index}_priors.png", dpi=160, bbox_inches="tight"
                )
                plt.close(fig)
        elif inv.command == "estimation":
            inv.result.parameters.to_csv(out_dir / f"invocation_{inv.index}_estimation.csv")
            inv.result.log_scores.to_csv(out_dir / f"invocation_{inv.index}_log_scores.csv")
            fitted = inv.selected_result if inv.selected_result is not None else inv.result
            for name in (
                "posterior_draws",
                "chain_diagnostics",
                "posterior_summary",
                "filtered_variables",
                "updated_variables",
                "smoothed_variables",
                "smoothed_shocks",
                "smoothed_measurement_errors",
                "forecast_mean",
                "forecast_std",
                "forecast_std_me",
                "mode_check",
            ):
                frame = getattr(fitted, name, None)
                if frame is not None and not frame.empty:
                    frame.to_csv(out_dir / f"invocation_{inv.index}_{name}.csv")
        elif inv.command == "ramsey_model":
            inv.result.planner_foc().to_csv(out_dir / f"invocation_{inv.index}_planner_foc.csv")
        elif inv.command in {"osr", "stoch_simul"}:
            if inv.command == "osr":
                pd.DataFrame(
                    {"initial": inv.result.initial_params, "optimal": inv.result.optimal_params}
                ).to_csv(out_dir / f"invocation_{inv.index}_osr_parameters.csv")
                inv.result.variance_table.to_csv(out_dir / f"invocation_{inv.index}_osr_variances.csv")
            sim_res = inv.selected_result if inv.selected_result is not None else inv.result
            write_exports(
                "model_moments",
                sim_res.to_markdown(),
                sim_res.to_latex(),
                sim_res.to_typst(),
            )
            if getattr(sim_res, "irfs", None):
                pd.DataFrame(sim_res.irfs).to_csv(out_dir / "irfs.csv", index=True)
                pd.DataFrame(sim_res.irfs).to_csv(
                    out_dir / f"invocation_{inv.index}_irfs.csv", index=True
                )
        elif inv.command == "calib_smoother":
            sm_res = inv.selected_result if inv.selected_result is not None else inv.result
            if hasattr(sm_res, "states"):
                sm_res.states.to_csv(out_dir / "smoothed_states.csv", index=True)
                sm_res.states.to_csv(
                    out_dir / f"invocation_{inv.index}_calib_smoother.csv", index=True
                )
        elif inv.command == "shock_decomposition":
            sd_res = inv.selected_result if inv.selected_result is not None else inv.result
            write_exports(
                "shock_decomposition",
                sd_res.to_markdown(),
                sd_res.to_latex(),
                sd_res.to_typst(),
            )

    if not args.quiet:
        sys.stdout.write(results.summary() + "\n")
        sys.stdout.write(f"All results saved to: {out_dir.resolve()}\n")
        sys.stdout.write("=" * 72 + "\n")

    return 0


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    if getattr(args, "command", None) == "external":
        from ..dynamic import load
        from ._native_dynare import _EXTERNAL_ENGINE_REMOVED, run_dynare

        try:
            if not math.isfinite(args.tol) or args.tol < 0:
                raise ValueError("--tol must be finite and nonnegative")
            switches = _definitions(args)
            if (
                args.reference is None
                or getattr(args, "engine", None) is not None
                or getattr(args, "executable", None) is not None
                or getattr(args, "dynare_path", None) is not None
            ):
                raise ValueError(
                    _EXTERNAL_ENGINE_REMOVED
                    + " Use `puremacro-dynare execute` or `puremacro-dynare parity --reference <bundle>`."
                )
            native = run_dynare(
                args.model,
                reference=args.reference,
                project_root=args.project_root,
                defines=switches,
                timeout=args.timeout,
                outdir=args.outdir,
            )
            if args.compare:
                errors = native.compare(load(args.model, defines=switches))
                if args.outdir is not None:
                    errors.to_csv(Path(args.outdir) / "comparison.csv")
                print(errors.to_string())
                return 0 if errors.max_abs_error.max() <= args.tol else 1
            return 0
        except (ValueError, RuntimeError, ArithmeticError, OSError, NotImplementedError) as exc:
            sys.stderr.write(f"External Dynare subcommand removed: {exc}\n")
            return 2

    if getattr(args, "command", None) == "local-global":
        from .local_global import solve_local_global
        from .paths import simulate_local_global

        try:
            if args.baseline and not args.innovations:
                raise ValueError("--baseline requires --innovations")
            _ = _definitions(args)
            grid_options: dict[str, Any] = {}
            if args.adaptive:
                grid_options.update(adaptive=True, method=args.adaptive)
            else:
                grid_options["orders"] = tuple(int(token) for token in args.orders.split(","))
            if args.max_nodes is not None:
                grid_options["max_nodes"] = args.max_nodes
            result = solve_local_global(
                args.model,
                points=pd.read_csv(args.points),
                local_order=args.order,
                tol=args.tol,
                audit_tol=args.audit_tol,
                quadrature_order=args.quadrature,
                audit_quadrature_order=args.audit_quadrature,
                project_bounds=args.project_bounds,
                **grid_options,
            )
            paths = None
            if args.innovations:
                paths = simulate_local_global(
                    result,
                    pd.read_csv(args.innovations),
                    baseline=pd.read_csv(args.baseline) if args.baseline else None,
                )
            passed = result.passed if paths is None else paths.passed
            if args.format == "json":
                payload: dict[str, Any] = dict(
                    passed=passed,
                    projected_nodes=result.projected_nodes,
                    converged=bool(result.global_solution.converged),
                    comparison=json.loads(
                        result.comparison.to_json(orient="index", double_precision=15)
                    ),
                )
                if result.refinement is not None:
                    payload["refinement"] = json.loads(
                        result.refinement.history.to_json(orient="records")
                    )
                if paths is not None:
                    for name, frame in (
                        ("paths", paths.summary_frame),
                        ("responses", paths.responses),
                        ("binding", paths.binding_dates),
                    ):
                        payload[name] = json.loads(
                            frame.reset_index().to_json(orient="records", double_precision=15)
                        )
                print(json.dumps(payload, allow_nan=False))
            else:
                print(result.summary())
                if result.refinement is not None:
                    print(result.refinement.summary())
                if paths is not None:
                    print(paths.summary())
            return 0 if passed else 1
        except (ValueError, ArithmeticError, RuntimeError, OSError) as exc:
            sys.stderr.write(f"Error comparing policies: {exc}\n")
            return 2

    if getattr(args, "command", None) == "inspect":
        from ..dynamic import _kind
        from .inspection import inspect_mod

        try:
            defines = _definitions(args)
            report = inspect_mod(
                Path(args.model),
                entry_point=args.entry_point,
                data=args.data_root,
                ordered=args.ordered,
                macro_limit=args.macro_limit,
                defines=defines,
            )
            code = report.exit_code
            if (
                args.ordered
                and args.entry_point == "execute_mod_commands"
                and _kind(getattr(report, "_expanded_source", "") or "") == "occbin"
            ):
                from .occbin_mod import inspect_occbin, read_occbin_mod

                if args.data_root is not None:
                    raise ValueError("--data-root requires an estimation command.")
                occ_rep = inspect_occbin(Path(args.model), path=Path(args.model), defines=defines)
                if occ_rep.exit_code == 0:
                    spec = read_occbin_mod(Path(args.model), defines=defines)
                    if dict(spec.source_hashes) != report.source_hashes:
                        raise ValueError("Source changed after inspection, reload the OccBin file")
                    code = 0
                    info = dict(
                        kind="occbin",
                        model=Path(args.model).name,
                        exit_code=code,
                        source_hashes=report.source_hashes,
                        defines=report.defines,
                        constraints=list(spec.constraint_names),
                        horizon=spec.horizon,
                        linear=spec.linear,
                        check_ahead=spec.check_ahead,
                        graph_variables=list(spec.graph_variables),
                        surprises=[
                            dict(period=t, shock=k, value=v) for t, k, v in spec.surprises
                        ],
                    )
                    output = (
                        json.dumps(info, indent=2, sort_keys=True)
                        if args.format == "json"
                        else f"OccBin {args.model} | {', '.join(spec.constraint_names)} | "
                        f"{spec.horizon} periods | {len(spec.surprises)} innovations"
                    )
                else:
                    code = occ_rep.exit_code
                    output = occ_rep.to_json() if args.format == "json" else occ_rep.summary()
            else:
                output = report.to_json() if args.format == "json" else report.summary()
            if args.format == "text" and report.defines:
                output += "\nCommand-line macros " + json.dumps(report.defines, sort_keys=True)
            if args.output:
                Path(args.output).write_text(output + "\n", encoding="utf-8")
            else:
                sys.stdout.write(output + "\n")
            return code
        except (ValueError, OSError) as exc:
            sys.stderr.write(f"Error inspecting model: {exc}\n")
            return 2

    if getattr(args, "command", None) == "execute" or getattr(args, "ordered", False):
        return run_ordered_cli(args)
    if getattr(args, "command", None) == "replay":
        from ._dynare_replay import replay_dynare

        try:
            replay = replay_dynare(args.case, directory=args.directory, atol=args.atol, rtol=args.rtol)
        except ValueError as exc:
            sys.stderr.write(f"Invalid replay request: {exc}\n")
            return 2
        print(replay.to_json() if args.format == "json" else replay.summary())
        return {"PASS": 0, "FAIL": 1, "UNAVAILABLE": 2}[replay.status]
    if getattr(args, "command", None) == "parity":
        return run_parity_cli(args)

    mod_path = Path(args.model)
    if not mod_path.exists():
        sys.stderr.write(f"Error: Model file '{mod_path}' not found.\n")
        return 1

    try:
        defines = _definitions(args)
    except ValueError as exc:
        sys.stderr.write(f"Error parsing -D/--define: {exc}\n")
        return 2

    from puremacro.dsge.dynare import load_mod
    from puremacro.dsge.klein import BlanchardKahnError

    if not args.quiet:
        sys.stdout.write("=" * 72 + "\n")
        sys.stdout.write(f"  puremacro-dynare: Solving {mod_path.name}\n")
        sys.stdout.write("=" * 72 + "\n")

    try:
        if defines:
            from ._mod_text import _preprocess_with_provenance
            from .inspection import _read_source

            raw_txt, src_lbl, base_dir = _read_source(mod_path)
            expanded_txt, _ = _preprocess_with_provenance(
                raw_txt, source=src_lbl, base_dir=base_dir, defines=defines
            )
            model = load_mod(expanded_txt, order=1)
        else:
            model = load_mod(mod_path, order=1)
    except BlanchardKahnError as exc:
        sys.stderr.write(f"Error solving model: {exc}\n")
        sys.stderr.write(
            "The Blanchard-Kahn condition fails, so there is no unique stable "
            "rational-expectations solution to report.\n"
        )
        return 3
    except Exception as exc:
        sys.stderr.write(f"Error parsing model: {exc}\n")
        return 2

    if not args.quiet:
        vars_list = list(getattr(model, "variables", []))
        shocks_list = list(getattr(model, "shocks", []))
        params_dict = getattr(model, "parameters", None)
        if params_dict is None:
            params_dict = getattr(model, "params", None)
        if params_dict is None:
            params_dict = getattr(model, "_params", None)
        if params_dict is None:
            params_dict = {}
        n_eqs = len(getattr(model, "equations", vars_list))
        sys.stdout.write("Model Summary:\n")
        sys.stdout.write(f"  Equations   : {n_eqs}\n")
        sys.stdout.write(f"  Endogenous  : {len(vars_list)}\n")
        sys.stdout.write(f"  Exogenous   : {len(shocks_list)}\n")
        sys.stdout.write(f"  Parameters  : {len(params_dict)}\n\n")

        sys.stdout.write("Steady State:\n")
        ss = getattr(model, "steady_state", None)
        first_order_mod = getattr(model, "first_order", None)
        if ss is None and first_order_mod is not None:
            ss = getattr(first_order_mod, "steady_state", None)
        if ss is None:
            ss = {}
        if hasattr(ss, "items"):
            for var, val in sorted(ss.items(), key=lambda x: str(x[0])):
                sys.stdout.write(f"  {str(var):<20s} = {float(val):14.6f}\n")
        elif isinstance(ss, (list, tuple, np.ndarray)):
            for var, val in zip(vars_list, ss):
                sys.stdout.write(f"  {str(var):<20s} = {float(val):14.6f}\n")
        sys.stdout.write("\n")

    if args.steady_only:
        return 0

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.quiet:
        sys.stdout.write(f"Solving dynamic perturbation at order {args.order}...\n")

    try:
        sim_res = model.stoch_simul(
            order=args.order,
            periods=args.periods,
            irf=args.irf,
        )
    except Exception as exc:
        sys.stderr.write(f"Error solving model: {exc}\n")
        return 3

    if not args.quiet:
        sys.stdout.write(f"{_bk_status_line(model)}\n")
        sys.stdout.write("Decision rules computed successfully.\n\n")

    def write_exports(base_name: str, md_text: str, tex_text: str, typ_text: str) -> None:
        if args.format in ("markdown", "all"):
            (out_dir / f"{base_name}.md").write_text(md_text, encoding="utf-8")
        if args.format in ("latex", "all"):
            (out_dir / f"{base_name}.tex").write_text(tex_text, encoding="utf-8")
        if args.format in ("typst", "all"):
            (out_dir / f"{base_name}.typ").write_text(typ_text, encoding="utf-8")

    write_exports(
        "model_moments",
        sim_res.to_markdown(),
        sim_res.to_latex(),
        sim_res.to_typst(),
    )

    dr_obj = getattr(sim_res, "dr", None)
    if dr_obj is not None:
        for dr_field in (
            "ghx",
            "ghu",
            "ghxx",
            "ghxu",
            "ghuu",
            "ghs2",
            "ghxxx",
            "ghxxu",
            "ghxuu",
            "ghuuu",
            "ghxss",
            "ghuss",
        ):
            dr_val = getattr(dr_obj, dr_field, None)
            if dr_val is not None and hasattr(dr_val, "to_csv"):
                dr_val.to_csv(out_dir / f"{dr_field}.csv", index=True)

    if sim_res.irfs:
        irf_df = pd.DataFrame(sim_res.irfs)
        irf_df.to_csv(out_dir / "irfs.csv", index=True)
        if args.plot:
            try:
                import matplotlib.pyplot as plt

                fig = sim_res.plot(style="publication")
                if fig is not None:
                    fig.savefig(out_dir / "irfs.png", dpi=300, bbox_inches="tight")
                    plt.close(fig)
            except Exception as e:
                if not args.quiet:
                    sys.stdout.write(f"Warning saving plot: {e}\n")

    if args.fevd:
        if not args.quiet:
            sys.stdout.write("Computing Forecast Error Variance Decomposition (FEVD)...\n")
        try:
            from puremacro.dsge.decomposition import compute_fevd

            fevd_res = compute_fevd(model, horizons=[1, 4, 8, 16, 32, None])
            write_exports(
                "fevd",
                fevd_res.to_markdown(),
                fevd_res.to_latex(),
                fevd_res.to_typst(),
            )
            fevd_res.table.to_csv(out_dir / "fevd.csv")
            if args.plot:
                import matplotlib.pyplot as plt

                fig_fevd = fevd_res.plot(style="publication")
                if fig_fevd is not None:
                    fig_fevd.savefig(out_dir / "fevd.png", dpi=300, bbox_inches="tight")
                    plt.close(fig_fevd)
            if not args.quiet:
                sys.stdout.write("FEVD exported successfully.\n")
        except Exception as exc:
            sys.stderr.write(f"Warning: Failed to compute FEVD: {exc}\n")

    if args.shock_decomp:
        decomp_path = Path(args.shock_decomp)
        if not decomp_path.exists():
            sys.stderr.write(
                f"Warning: Data file for shock decomposition '{decomp_path}' not found.\n"
            )
        else:
            if not args.quiet:
                sys.stdout.write(
                    f"Computing historical shock decomposition from {decomp_path.name}...\n"
                )
            try:
                from puremacro.dsge.decomposition import compute_shock_decomposition

                data_df = pd.read_csv(decomp_path, index_col=0)
                decomp_res = compute_shock_decomposition(model, data_df)
                write_exports(
                    "shock_decomposition",
                    decomp_res.to_markdown(),
                    decomp_res.to_latex(),
                    decomp_res.to_typst(),
                )
                if not args.quiet:
                    sys.stdout.write("Historical shock decomposition exported successfully.\n")
            except Exception as exc:
                sys.stderr.write(f"Warning: Failed shock decomposition: {exc}\n")

    if not args.quiet:
        sys.stdout.write(f"\nAll results saved to: {out_dir.resolve()}\n")
        sys.stdout.write("=" * 72 + "\n")

    return 0


def main(argv: Sequence[str] | None = None) -> None:
    sys.exit(run_cli(argv))


if __name__ == "__main__":
    main()

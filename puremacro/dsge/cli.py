"""puremacro-dynare — Drop-in command-line runner for Dynare .mod models.

Executes Dynare .mod macroeconomic models in pure Python with zero C++ compilation.
Computes steady states, 1st and 2nd order decision rules, IRFs, FEVD, historical
shock decompositions, and exports publication-ready LaTeX, Typst, and Markdown tables.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .._csv_columns import read_named_columns


_FIRST_COLUMN = ("The first column holds the dates or other row labels, unless its header is a variable of the model: "
                 "then it is a series.")


class DynareParser(argparse.ArgumentParser):
    """Run model files or dispatch explicit inspection and comparison commands."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        compare = self._compare_parser = argparse.ArgumentParser(
            prog="puremacro-dynare local-global",
            description="Seed time iteration from perturbation and audit both policies on named CSV states.")
        compare.add_argument("model", type=Path, help="PureMacro .pm companion referring to a Dynare model")
        compare.add_argument("--points", type=Path, required=True, help="Audit CSV with headers in observe order")
        grid = compare.add_mutually_exclusive_group(required=True)
        grid.add_argument("--orders", help="Grid orders in observe order, for example 8,4")
        grid.add_argument("--adaptive", choices=("auto","sparse","simplicial"), help="Residual-driven refinement")
        compare.add_argument("--max-nodes", type=int, help="Maximum collocation nodes")
        compare.add_argument("--innovations", type=Path, help="Replay a CSV with columns in source shock order")
        compare.add_argument("--baseline", type=Path, help="CSV for the alternative baseline innovations")
        compare.add_argument("--order", type=int, choices=(1, 2), default=1, help="Order of the local seed")
        compare.add_argument("--tol", type=float, default=1.e-8, help="Time-iteration tolerance")
        compare.add_argument("--audit-tol", type=float, default=1.e-4)
        compare.add_argument("--quadrature", type=int, default=3)
        compare.add_argument("--audit-quadrature", type=int)
        compare.add_argument("--project-bounds", action="store_true", help="Project only the initial policy")
        compare.add_argument("--format", choices=("text", "json"), default="text")
        compare.set_defaults(command="local-global")
        self._parity_parser = argparse.ArgumentParser(
            prog="puremacro-dynare parity",
            description="Compare first-order steady states and IRFs with a trusted Dynare JSON export.",
        )
        self._parity_parser.add_argument(
            "path",
            nargs="?",
            default=".",
            help="Path to one standalone .mod file.",
        )
        self._parity_parser.add_argument(
            "--reference", type=Path,
            help="Trusted puremacro.dynare.irf.v1 JSON with labeled responses to one shock.",
        )
        self._parity_parser.add_argument(
            "--order",
            type=int,
            choices=[1, 2],
            default=1,
            help="JSON references support order 1 only (default).",
        )
        self._parity_parser.add_argument(
            "--tol",
            type=float,
            default=None,
            help="Maximum absolute deviation (default 1e-10).",
        )
        self._parity_parser.add_argument(
            "--format",
            choices=["markdown", "latex", "typst", "all", "text", "json"],
            default="text",
            help="Output text (default) or JSON to stdout.",
        )
        self._parity_parser.add_argument(
            "--outdir",
            type=str,
            default=None,
            help=argparse.SUPPRESS,
        )
        self._parity_parser.add_argument(
            "--quiet",
            action="store_true",
            help="Suppress terminal summary output.",
        )
        self._parity_parser.set_defaults(command="parity")
        self._inspect_parser = argparse.ArgumentParser(
            prog="puremacro-dynare inspect", description="Inspect .mod compatibility without solving.")
        self._inspect_parser.add_argument("model")
        self._inspect_parser.add_argument("--entry-point", choices=["load_mod", "execute_mod_commands", "load_hank_mod"], default="execute_mod_commands")
        self._inspect_parser.add_argument("--ordered", action="store_true")
        self._inspect_parser.add_argument("--format", choices=["text", "json"], default="text")
        self._inspect_parser.add_argument("--output", help="Explicit path to write the report; default stdout only")
        self._inspect_parser.add_argument("--macro-limit", type=int, default=100000)
        self._inspect_parser.set_defaults(command="inspect")
        self._execute_parser = argparse.ArgumentParser(
            prog="puremacro-dynare execute",
            description="Inspect and execute a source-ordered .mod command program without a QZ prerequisite.",
        )
        self._execute_parser.add_argument("model", help="Path to the Dynare .mod file.")
        self._execute_parser.add_argument(
            "--outdir",
            type=str,
            default="./dynare_results",
            help="Directory to save deterministic command outputs. Default: ./dynare_results.",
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
            help="Optional CSV dataset for calib_smoother or shock_decomposition commands. " + _FIRST_COLUMN,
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

    def parse_args(self, args=None, namespace=None):
        if args is None:
            args = sys.argv[1:]
        if args and args[0] == "local-global":
            return self._compare_parser.parse_args(args[1:], namespace=namespace)
        if args and args[0] == "inspect":
            return self._inspect_parser.parse_args(args[1:], namespace=namespace)
        if args and args[0] == "execute":
            return self._execute_parser.parse_args(args[1:], namespace=namespace)
        if args and args[0] == "parity":
            return self._parity_parser.parse_args(args[1:], namespace=namespace)
        ns = super().parse_args(args, namespace=namespace)
        if not hasattr(ns, "command"):
            ns.command = "execute" if getattr(ns, "ordered", False) else "solve"
        return ns


def create_parser() -> argparse.ArgumentParser:
    parser = DynareParser(
        prog="puremacro-dynare",
        description="Run a Dynare .mod file or use inspect, execute, parity or local-global. "
                    "Run puremacro-dynare local-global --help for recursive policy comparisons.",
    )
    parser.add_argument(
        "model",
        type=str,
        help="Path to the Dynare .mod file (e.g. model.mod or sw07.mod).",
    )
    parser.add_argument(
        "--order",
        type=int,
        choices=[1, 2],
        default=1,
        help="Perturbation order: 1 (linear Klein QZ) or 2 (pruned 2nd order). Default: 1.",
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
        help="Compute historical shock decomposition using the varobs series in DATA_CSV. " + _FIRST_COLUMN,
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
        help="Display the steady state and stop, without tables or responses. The model must have a stable solution.",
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
        help="Optional CSV dataset for ordered calib_smoother or shock_decomposition commands. " + _FIRST_COLUMN,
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
    return parser


def run_parity_cli(args: argparse.Namespace) -> int:
    """Execute parity verification subcommand."""
    target_path = Path(args.path)
    if args.reference is not None or args.format == "json":
        from ._irf_reference import compare_irf_reference

        try:
            if args.reference is None:
                raise ValueError("a trusted --reference results.json is required")
            if args.order != 1 or args.format not in {"text", "json"} or args.outdir is not None:
                raise ValueError("references require order 1 and text or JSON stdout")
            report = compare_irf_reference(
                target_path, args.reference, 1e-10 if args.tol is None else args.tol
            )
        except (ValueError, OSError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            report = {"status": "UNAVAILABLE", "reason": str(exc)}
        if not args.quiet:
            if args.format == "json":
                print(json.dumps(report, allow_nan=False))
            elif report["status"] == "UNAVAILABLE":
                print(f"UNAVAILABLE {report['reason']}", file=sys.stderr)
            else:
                print(f"{report['status']} Dynare {report['dynare_version']} order 1, "
                      f"{report['shock']}={report['shock_size']}, h=0..{report['periods'] - 1}, "
                      f"max_abs_error={report['max_abs_error']:.6g}, tol={report['tol']:.6g}")
                diff = report["first_difference"]
                if diff:
                    when = "steady state" if diff["horizon"] is None else f"h={diff['horizon']}"
                    print(f"First difference in {diff['variable']} at {when}, "
                          f"PureMacro={diff['puremacro']}, Dynare={diff['dynare']}")
        return {"PASS": 0, "FAIL": 1, "UNAVAILABLE": 2}[report["status"]]

    if not target_path.exists():
        sys.stderr.write(f"Error: Path '{target_path}' not found.\n")
        return 1

    if target_path.is_file() and target_path.suffix == ".mat":
        sys.stderr.write(
            "Error: puremacro 4.0.0 no longer reads MATLAB .mat files. Load the "
            "Dynare oo_ structure yourself and call "
            "puremacro.dsge.verify_dynare_parity(model, oo_dict).\n"
        )
        return 1
    if target_path.is_file() and target_path.suffix != ".mod":
        sys.stderr.write(
            f"Error: Unrecognized file type '{target_path.suffix}'; expected .mod\n"
        )
        return 1

    sys.stderr.write(
        "Error: specify one model.mod and --reference results.json for first-order IRFs.\n"
        "For decision rules or suites, use verify_dynare_parity or "
        "run_parity_suite(directory, dynare_results={'model_stem': oo_dict}) in Python.\n"
    )
    return 1


def _bk_status_line(model) -> str:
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


def _read_observations(path: Path, variables: Sequence[str]) -> pd.DataFrame:
    """Read a CSV of observed series.

    The first column labels the rows, unless its header is one of ``variables``:
    then it is a series, and the rows are numbered from zero.
    """
    header = pd.read_csv(path, nrows=0).columns
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        data = read_named_columns(path, index_col=None if header[0] in variables else 0)
    for note in notes:
        sys.stderr.write(f"{note.message}\n")
    return data


def _empty_series(path: Path, data: pd.DataFrame, varobs: Sequence[str]) -> str:
    """Say which series of ``varobs`` have a column in the file and no number in it."""
    empty = [name for name in varobs if name in data and data[name].isna().all()]
    if not empty:
        return ""
    return (f"Error: '{path}' has no number for {', '.join(empty)}. "
            "Complete the data or remove the series from varobs.\n")


def _decomposition_table(result: Any) -> pd.DataFrame:
    """The decompositions of a :class:`ShockDecompResult` in one table that names each variable."""
    tables = {v: result.to_frame(v) for v in result.variable_names if not v.startswith("AUX_")}
    table = pd.concat(tables)
    # A shock or the header of the data file may already have the usual name.
    names: list[str] = []
    for candidates in (("variable", "series"), (table.index.names[1], "period", "date", "row")):
        names.append(next(name for name in candidates if name and name not in [*table.columns, *names]))
    return table.rename_axis(names).reset_index()


def run_ordered_cli(args: argparse.Namespace) -> int:
    """Inspect and execute a source-ordered .mod command program without a QZ prerequisite."""
    from ._mod_execution import ModCompatibilityError, ModExecutionError
    from .inspection import inspect_mod
    from .model import read_mod
    from ..reports import _df_to_latex, _df_to_markdown, _df_to_typst

    mod_path = Path(args.model)
    if not mod_path.exists():
        sys.stderr.write(f"Error: Model file '{mod_path}' not found.\n")
        return 1

    data_df: pd.DataFrame | None = None
    data_arg = getattr(args, "data", None) or getattr(args, "shock_decomp", None)
    if data_arg is not None:
        data_path = Path(data_arg)
        if not data_path.exists():
            sys.stderr.write(f"Error: Data file '{data_path}' not found.\n")
            return 1
        try:
            try:
                declared = read_mod(mod_path)
                variables, varobs = declared.variables, getattr(declared._dag, "varobs", None) or ()
            except Exception:                            # The inspection below says what is wrong.
                variables, varobs = (), ()
            data_df = _read_observations(data_path, variables)
        except Exception as exc:
            sys.stderr.write(f"Error reading data file '{data_path}': {exc}\n")
            return 2
        if empty := _empty_series(data_path, data_df, varobs):
            sys.stderr.write(empty)
            return 1

    macro_limit = int(getattr(args, "macro_limit", 100000))
    try:
        report = inspect_mod(
            mod_path,
            entry_point="execute_mod_commands",
            ordered=True,
            data=data_df,
            macro_limit=macro_limit,
        )
    except Exception as exc:
        sys.stderr.write(f"Error inspecting model: {exc}\n")
        return 2

    if report.exit_code != 0:
        sys.stderr.write(report.summary() + "\n")
        return int(report.exit_code)

    if not args.quiet:
        sys.stdout.write("=" * 72 + "\n")
        sys.stdout.write(f"  puremacro-dynare: Executing ordered program {mod_path.name}\n")
        sys.stdout.write("=" * 72 + "\n")

    try:
        model = read_mod(mod_path)
    except Exception as exc:
        sys.stderr.write(f"Error compiling model: {exc}\n")
        return 2

    def _serialize_invocations(res_obj) -> list[dict[str, object]]:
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
                "error": str(exc),
                "source_hashes": dict(model.source_hashes),
                "commands_executed": list(exc.results.commands_executed),
                "invocations": _serialize_invocations(exc.results),
            }
            (out_dir / "command_summary.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass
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
        "source_hashes": dict(model.source_hashes),
        "commands_executed": list(results.commands_executed),
        "invocations": _serialize_invocations(results),
    }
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

    for inv in results.invocations:
        if inv.status != "success" or inv.result is None:
            continue
        if inv.command in ("perfect_foresight_solver", "simul") and hasattr(inv.result, "path"):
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
        elif inv.command == "steady" and isinstance(inv.result, pd.Series):
            inv.result.to_csv(out_dir / f"invocation_{inv.index}_steady.csv", header=True)
            inv.result.to_csv(out_dir / "steady_state.csv", header=True)
        elif inv.command == "stoch_simul":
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
            if getattr(sm_res, "smoothed_variables", None) is not None:
                # The variables at their own dates; the states above are the
                # ones that enter each period.
                sm_res.smoothed_variables.to_csv(out_dir / "smoothed_variables.csv", index=True)
        elif inv.command == "shock_decomposition":
            table = _decomposition_table(
                inv.selected_result if inv.selected_result is not None else inv.result)
            write_exports(
                "shock_decomposition",
                _df_to_markdown(table),
                _df_to_latex(table),
                _df_to_typst(table),
            )

    if not args.quiet:
        sys.stdout.write(results.summary() + "\n")
        sys.stdout.write(f"All results saved to: {out_dir.resolve()}\n")
        sys.stdout.write("=" * 72 + "\n")

    return 0


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    if getattr(args, "command", None) == "local-global":
        from .local_global import solve_local_global
        from .paths import simulate_local_global
        try:
            if args.baseline and not args.innovations:
                raise ValueError("--baseline requires --innovations")
            grid_options: dict[str, Any] = {}
            if args.adaptive:
                grid_options.update(adaptive=True, method=args.adaptive)
            else:
                grid_options["orders"] = tuple(int(token) for token in args.orders.split(","))
            if args.max_nodes is not None:
                grid_options["max_nodes"] = args.max_nodes
            result = solve_local_global(args.model, points=pd.read_csv(args.points),
                                        local_order=args.order, tol=args.tol, audit_tol=args.audit_tol,
                                        quadrature_order=args.quadrature,
                                        audit_quadrature_order=args.audit_quadrature,
                                        project_bounds=args.project_bounds, **grid_options)
            paths = None
            if args.innovations:
                paths = simulate_local_global(result, pd.read_csv(args.innovations),
                                              baseline=pd.read_csv(args.baseline) if args.baseline else None)
            passed = result.passed if paths is None else paths.passed
            if args.format == "json":
                payload = dict(passed=passed, projected_nodes=result.projected_nodes,
                               converged=bool(result.global_solution.converged),
                               comparison=json.loads(result.comparison.to_json(orient="index",double_precision=15)))
                if result.refinement is not None:
                    payload["refinement"] = json.loads(result.refinement.history.to_json(orient="records"))
                if paths is not None:
                    for name, frame in (("paths", paths.summary_frame), ("responses", paths.responses),
                                        ("binding", paths.binding_dates)):
                        payload[name] = json.loads(frame.reset_index().to_json(orient="records",double_precision=15))
                print(json.dumps(payload,allow_nan=False))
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
        from .inspection import inspect_mod
        try:
            report = inspect_mod(Path(args.model), entry_point=args.entry_point,
                                 ordered=args.ordered, macro_limit=args.macro_limit)
            output = report.to_json() if args.format == "json" else report.summary()
            if args.output:
                Path(args.output).write_text(output + "\n", encoding="utf-8")
            else:
                sys.stdout.write(output + "\n")
            return report.exit_code
        except (ValueError, OSError) as exc:
            sys.stderr.write(f"Error inspecting model: {exc}\n")
            return 2
    if getattr(args, "command", None) == "execute" or getattr(args, "ordered", False):
        return run_ordered_cli(args)
    if getattr(args, "command", None) == "parity":
        return run_parity_cli(args)

    mod_path = Path(args.model)
    if not mod_path.exists():
        sys.stderr.write(f"Error: Model file '{mod_path}' not found.\n")
        return 1

    decomp_path = Path(args.shock_decomp) if args.shock_decomp else None
    if decomp_path is not None and not decomp_path.exists():
        sys.stderr.write(f"Error: Data file '{decomp_path}' not found.\n")
        return 1

    from puremacro.dsge.build import SteadyStateError
    from puremacro.dsge.dynare import load_mod
    from puremacro.dsge.klein import BlanchardKahnError, KleinResidualError

    if not args.quiet:
        sys.stdout.write("=" * 72 + "\n")
        sys.stdout.write(f"  puremacro-dynare: Solving {mod_path.name}\n")
        sys.stdout.write("=" * 72 + "\n")

    try:
        model = load_mod(mod_path, order=args.order)
    except BlanchardKahnError as exc:
        sys.stderr.write(f"Error solving model: {exc}\n")
        sys.stderr.write(
            "The Blanchard-Kahn condition fails, so there is no unique stable "
            "rational-expectations solution to report.\n"
        )
        return 3
    except (SteadyStateError, KleinResidualError, ArithmeticError, np.linalg.LinAlgError) as exc:
        sys.stderr.write(f"Error solving model: {exc}\n")
        return 3
    except Exception as exc:
        sys.stderr.write(f"Error parsing model: {exc}\n")
        return 2

    # Display steady state
    if not args.quiet:
        vars_list = list(getattr(model, "variables", []))
        shocks_list = list(getattr(model, "shocks", []))
        params_dict = (
            getattr(model, "parameters", None)
            or getattr(model, "params", None)
            or getattr(model, "_params", None)
            or {}
        )
        n_eqs = len(getattr(model, "equations", vars_list))
        sys.stdout.write("Model Summary:\n")
        sys.stdout.write(f"  Equations   : {n_eqs}\n")
        sys.stdout.write(f"  Endogenous  : {len(vars_list)}\n")
        sys.stdout.write(f"  Exogenous   : {len(shocks_list)}\n")
        sys.stdout.write(f"  Parameters  : {len(params_dict)}\n\n")

        sys.stdout.write("Steady State:\n")
        ss = getattr(model, "steady_state", {})
        if hasattr(ss, "items"):
            for var, val in sorted(ss.items(), key=lambda x: str(x[0])):
                sys.stdout.write(f"  {str(var):<20s} = {float(val):14.6f}\n")
        elif isinstance(ss, (list, tuple, np.ndarray)):
            for var, val in zip(vars_list, ss):
                sys.stdout.write(f"  {str(var):<20s} = {float(val):14.6f}\n")
        sys.stdout.write("\n")

    if args.steady_only:
        return 0

    if decomp_path is not None:
        from puremacro.dsge.inspection import _data_schema_error

        # The observation equation is linear, so the decomposition is too.
        linear: Any = model if args.order == 1 else load_mod(mod_path, order=1)
        try:
            data_df = _read_observations(decomp_path, linear.variables)
        except Exception as exc:
            sys.stderr.write(f"Error reading data file '{decomp_path}': {exc}\n")
            return 2
        problem = _data_schema_error(data_df, list(linear.variables), list(linear._varobs or []))
        if problem:
            needed = " It needs one numeric column for each series in varobs." if linear._varobs else ""
            sys.stderr.write(f"Error: '{decomp_path}' cannot be used for the shock decomposition. "
                             f"{problem}.{needed}\n")
            return 1
        if empty := _empty_series(decomp_path, data_df, linear._varobs or ()):
            sys.stderr.write(empty)
            return 1

    status = 0
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Solve dynamic model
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

    # Export formats helper
    def write_exports(base_name: str, md_text: str, tex_text: str, typ_text: str):
        if args.format in ("markdown", "all"):
            (out_dir / f"{base_name}.md").write_text(md_text, encoding="utf-8")
        if args.format in ("latex", "all"):
            (out_dir / f"{base_name}.tex").write_text(tex_text, encoding="utf-8")
        if args.format in ("typst", "all"):
            (out_dir / f"{base_name}.typ").write_text(typ_text, encoding="utf-8")

    # 1. Summary tables
    write_exports(
        "model_moments",
        sim_res.to_markdown(),
        sim_res.to_latex(),
        sim_res.to_typst(),
    )

    # 2. IRF plots & data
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

    # 3. FEVD if requested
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
            sys.stderr.write(f"Error computing the variance decomposition: {exc}\n")
            status = 3

    # 4. Historical shock decomposition if requested
    if decomp_path is not None:
        observed = [v for v in linear._varobs or linear.variables if v in data_df.columns]
        if not args.quiet:
            sys.stdout.write(f"Computing historical shock decomposition from {decomp_path.name}. "
                             f"Observed series: {', '.join(observed)}.\n")
            if args.order != 1:
                sys.stdout.write("The decomposition uses the first-order solution.\n")
        try:
            from puremacro.dsge.decomposition import compute_shock_decomposition
            from puremacro.reports import _df_to_latex, _df_to_markdown, _df_to_typst
            linear._warn_unit_variance("--shock-decomp")
            table = _decomposition_table(compute_shock_decomposition(linear, data_df, varobs=observed))
            write_exports(
                "shock_decomposition",
                _df_to_markdown(table),
                _df_to_latex(table),
                _df_to_typst(table),
            )
            if not args.quiet:
                sys.stdout.write("Historical shock decomposition exported successfully.\n")
        except Exception as exc:
            sys.stderr.write(f"Error computing the shock decomposition: {exc}\n")
            status = 3

    if not args.quiet:
        sys.stdout.write(f"\nAll results saved to: {out_dir.resolve()}\n")
        sys.stdout.write("=" * 72 + "\n")

    return status


def main(argv: Sequence[str] | None = None) -> None:
    sys.exit(run_cli(argv))


if __name__ == "__main__":
    main()

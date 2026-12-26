"""Read-only compatibility inspection for Dynare-style sources.

Inspection collects syntax through the native parser, stopping before numerical
calibration and compilation. It does not establish economic or numerical validity.
"""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import asdict, dataclass, field
import hashlib
import inspect
import json
from pathlib import Path
import re
from typing import Any, Mapping
import math

import numpy as np
import pandas as pd

from puremacro import __version__
from ._ast import BinOp, Call, Const, Node, Param, UnaryOp, Var
from ._external_scalar import _ScalarRoot
from ._macro import _split_into_items
from ._mod_text import _MacroTrace, _preprocess_with_provenance
from ._parser import MATH_FUNCTIONS, Parser, Tokenizer, _DIAGNOSTICS, _TEX_COMMANDS, _LocalRef, _find_local_deps

# Partition command options into executed numerical options and benign display/output toggles.
EXECUTED_OPTIONS: dict[str, frozenset[str]] = {
    "stoch_simul": frozenset({
        "order", "irf", "periods", "ar", "drop", "hp_filter", "pruning",
        "loglinear", "qz_criterium", "qz_zero_threshold",
        "contemporaneous_correlation", "k_order_solver", "simul_replic", "dr",
    }),
    "estimation": frozenset({
        "order", "mode_compute", "lik_init", "diffuse_filter", "kalman_algo",
        "Harvey_scale_factor", "first_obs", "nobs", "presample", "prefilter",
        "mh_replic", "cova_compute", "mh_nblocks", "mh_drop", "mh_jscale",
        "datafile", "filtered_vars", "smoother", "forecast", "loglinear",
        "logdata", "mode_check", "optim", "mode_file", "posterior_sampling_method",
        "mcmc_jumping_covariance", "sampler", "qz_criterium", "qz_zero_threshold",
        "sub_draws", "mh_conf_sig", "irf", "xls_sheet", "xls_range",
    }),
    "calib_smoother": frozenset({
        "prefilter", "first_obs", "nobs", "datafile", "lik_init",
        "diffuse_filter", "kalman_algo", "Harvey_scale_factor",
        "loglinear", "logdata", "filtered_vars", "smoother",
        "qz_criterium", "xls_sheet", "xls_range",
    }),
    "shock_decomposition": frozenset({"first_obs", "nobs", "datafile", "steadystate"}),
    "perfect_foresight_setup": frozenset({"periods", "endval_steady"}),
    "perfect_foresight_solver": frozenset({
        "periods", "tol", "tolf", "maxit", "max_iter", "stack_solve_algo",
        "linear_solver", "mcp", "lmmcp", "no_homotopy",
        "endogenous_terminal_period", "markowitz",
    }),
    "simul": frozenset({
        "periods", "tol", "tolf", "maxit", "max_iter", "stack_solve_algo",
        "linear_solver", "endval_steady", "mcp", "lmmcp", "no_homotopy",
        "endogenous_terminal_period", "markowitz",
    }),
    "steady": frozenset({
        "tol", "tolf", "tolx", "solve_algo", "maxit",
        "homotopy_mode", "homotopy_steps", "markowitz", "nocheck",
    }),
    "check": frozenset({"qz_criterium", "qz_zero_threshold"}),
    "write_latex_dynamic_model": frozenset({"write_equation_tags"}),
    "write_latex_static_model": frozenset({"write_equation_tags"}),
    "write_latex_original_model": frozenset({"write_equation_tags"}),
}
NOOP_DISPLAY_OPTIONS: frozenset[str] = frozenset({
    "noprint", "nofunctions", "nomoments", "nocorr", "nodecomposition",
    "nodisplay", "nograph", "graph", "graph_format", "tex",
    "irf_plot_threshold", "nodiagnostic", "silent_optimizer", "plot_priors",
    "print", "bayesian_irf", "moments_varendo",
    "conditional_variance_decomposition", "selected_variables_only",
    "consider_all_endogenous", "filtered_step_ahead", "mh_recover",
    "load_mh_file", "colormap",
})
_STRING_VALUE_OPTIONS: frozenset[str] = frozenset({
    "datafile", "mode_file", "posterior_sampling_method",
    "mcmc_jumping_covariance", "sampler", "graph_format",
    "xls_sheet", "xls_range", "dr", "colormap",
})
_BACKEND_MODEL_HINTS: frozenset[str] = frozenset({
    "use_dll", "bytecode", "mfs", "cutoff", "kronecker", "parallel_local_files",
})

# Only arguments actually forwarded by the native runners belong here. The
# ordered adapter consumes these same descriptions (see _mod_execution.py).
_STOCH_DEFAULTS: dict[str, Any] = {
    "order": 2, "irf": 40, "periods": 0, "ar": 5, "drop": 100,
    "hp_filter": None, "pruning": None, "nograph": True, "irf_plot_threshold": 1e-10,
    "loglinear": False, "qz_criterium": None, "qz_zero_threshold": None,
    "contemporaneous_correlation": True, "k_order_solver": False,
    "simul_replic": 0, "dr": "default",
    "noprint": False, "nofunctions": False, "nomoments": False,
    "nocorr": False, "nodecomposition": False, "nodisplay": False,
    "graph": False, "graph_format": None, "tex": False,
}
_NEWS_SETUP = "perfect_foresight_with_expectation_errors_setup"
_NEWS_SOLVER = "perfect_foresight_with_expectation_errors_solver"
_OUTPUT_COMMANDS = _TEX_COMMANDS | {"rplot"}
_PF_COMMANDS = {"perfect_foresight_setup", "perfect_foresight_solver", "simul", _NEWS_SETUP, _NEWS_SOLVER}
_STATIC_COMMANDS = _DIAGNOSTICS | {"steady"}
_DIAGNOSTIC_DEFAULTS: dict[str, dict[str, Any]] = {
    "resid": {"non_zero": False},
    "check": {"qz_criterium": 1.0 + 1.e-6, "noprint": False, "qz_zero_threshold": 1e-6},
    "model_diagnostics": {},
    "model_info": {"block_static": False, "block_dynamic": False, "incidence": False},
}
_PF_DEFAULTS: dict[str, Any] = {
    "periods": 100, "tol": 1e-8, "tolf": None, "maxit": 50, "max_iter": None,
    "stack_solve_algo": 0, "linear_solver": "direct", "endval_steady": False, "mcp": False,
    "lmmcp": False, "print": False, "noprint": False, "no_homotopy": False,
    "endogenous_terminal_period": False, "markowitz": 0.5,
}
_TEX_OPTION_COMMANDS = {"write_latex_dynamic_model", "write_latex_static_model", "write_latex_original_model"}
_ORDERED_OPTIONS: dict[str, dict[str, Any]] = {
    "method_of_moments": {"mom_method": None, "order": 1, "mode_compute": 5,
                          "additional_optimizer_steps": (), "irf_matching_file": None,
                          "mh_replic": 0, "mh_nblocks": 2, "mh_drop": .5,
                          "posterior_sampling_method": None, "plot_priors": 0,
                          "noprint": False, "nodisplay": True, "nograph": True,
                          "tex": False, "graph_format": None},
    "stoch_simul": _STOCH_DEFAULTS,
    "osr": {"order": 1, "opt_algo": None, "irf": 40, "ar": 5, "nograph": True,
            "noprint": False, "nodisplay": False, "nomoments": False, "nocorr": False,
            "nodecomposition": False, "nofunctions": False, "tex": False, "graph_format": None},
    "ramsey_model": {"planner_discount": 1.0, "noprint": False},
    "calib_smoother": {
        "prefilter": False, "first_obs": 1, "nobs": None, "datafile": None,
        "lik_init": 1, "diffuse_filter": False, "kalman_algo": 0,
        "Harvey_scale_factor": 1e7, "loglinear": False, "logdata": False,
        "filtered_vars": False, "smoother": True, "qz_criterium": None,
        "nograph": True, "nodisplay": True, "noprint": False,
        "graph_format": None, "tex": False, "xls_sheet": None, "xls_range": None,
    },
    "shock_decomposition": {
        "first_obs": 1, "nobs": None, "datafile": None, "steadystate": False,
        "nograph": True, "nodisplay": True, "noprint": False,
        "graph_format": None, "tex": False, "colormap": None,
    },
    "estimation": {"order": 1, "mode_compute": None, "lik_init": 1,
                   "diffuse_filter": False, "kalman_algo": 0, "Harvey_scale_factor": 1e7,
                   "first_obs": 1, "nobs": None, "presample": 0, "prefilter": 0,
                   "mh_replic": 0, "cova_compute": 0, "nograph": True,
                   "mh_nblocks": 2, "mh_drop": .5, "mh_jscale": None,
                   "nodisplay": True, "nodiagnostic": False, "datafile": None,
                   "filtered_vars": False, "smoother": False, "forecast": 0,
                   "loglinear": False, "logdata": False, "mode_check": False,
                   "silent_optimizer": False, "noprint": False, "plot_priors": 0,
                   "tex": False, "graph_format": None, "bayesian_irf": False,
                   "moments_varendo": False, "conditional_variance_decomposition": None,
                   "selected_variables_only": False, "consider_all_endogenous": False,
                   "filtered_step_ahead": None, "mh_recover": False, "load_mh_file": False,
                   "optim": None, "mode_file": None, "posterior_sampling_method": None,
                   "mcmc_jumping_covariance": None, "sampler": None,
                   "qz_criterium": None, "qz_zero_threshold": None,
                   "sub_draws": None, "mh_conf_sig": None, "irf": 40,
                   "xls_sheet": None, "xls_range": None},
    "perfect_foresight_setup": {"periods": 100, "endval_steady": False},
    "perfect_foresight_solver": {key: value for key, value in _PF_DEFAULTS.items() if key != "endval_steady"},
    "simul": _PF_DEFAULTS,
    _NEWS_SETUP: {"periods": 100},
    _NEWS_SOLVER: {k: _PF_DEFAULTS[k] for k in ("periods", "tol", "tolf", "maxit", "max_iter", "linear_solver")},
    **{name: ({"write_equation_tags": False} if name in _TEX_OPTION_COMMANDS else {}) for name in _OUTPUT_COMMANDS},
}
_LEGACY_OPTIONS: dict[str, set[str]] = {
    "stoch_simul": {
        "order", "irf", "periods", "ar", "drop", "hp_filter", "pruning", "nograph",
        "loglinear", "qz_criterium", "qz_zero_threshold",
        "contemporaneous_correlation", "k_order_solver", "simul_replic", "dr",
        "noprint", "nofunctions", "nomoments", "nocorr", "nodecomposition",
        "nodisplay", "graph", "graph_format", "tex", "irf_plot_threshold",
    },
    "calib_smoother": set(), "shock_decomposition": set(),
    "osr": {"optimizer", "maxiter", "noprint", "nograph", "nodisplay"},
    "ramsey_policy": {"planner_discount", "instruments", "noprint"},
    "ramsey_model": {"planner_discount", "instruments", "noprint"},
    "perfect_foresight_setup": {"periods", "tol", "maxit", "max_iter"},
    "perfect_foresight_solver": {"periods", "tol", "maxit", "max_iter", "lmmcp", "print", "noprint", "no_homotopy"},
    "simul": {"periods", "tol", "maxit", "max_iter", "lmmcp", "print", "noprint", "no_homotopy"},
}
_SETUP = {"var", "varexo", "parameters", "predetermined_variables", "varobs", "model",
          "initval", "steady_state_model", "shocks", "shock_groups"}
_PARSED_ONLY = {"estimated_params", "estimated_params_init", "estimated_params_bounds",
                "markov_switching", "trend_var", "log_trend_var", "varexo_det"}
_STATEFUL = {"planner_objective", "optim_weights", "osr_params", "osr_params_bounds",
             "histval", "endval", "hetagent_block"}


@dataclass(frozen=True)
class ModSourceSpan:
    """Original line provenance and expanded coordinates; columns may be unknown."""
    source: str
    line: int
    column: int | None
    end_line: int | None
    end_column: int | None
    expanded_line: int
    expanded_column: int
    expanded_end_line: int
    expanded_end_column: int
    include_chain: tuple[str, ...] = ()
    expansion_instance: int | None = None
    origins: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ModStatement:
    """One collected statement; model block children have their own entries."""
    index: int
    name: str
    category: str
    status: str
    location: ModSourceSpan
    excerpt: str
    options: dict[str, Any] = field(default_factory=dict)
    variables: tuple[str, ...] = ()
    option_status: dict[str, str] = field(default_factory=dict)
    reason: str = ""
    remedy: str = ""
    preserves_invocation: bool | None = None
    effective_options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModIssue:
    """Stable compatibility finding, independent of numerical correctness."""
    code: str
    status: str
    reason: str
    remedy: str
    location: ModSourceSpan | None = None
    statement_index: int | None = None

    @property
    def severity(self) -> str:
        return "info" if self.status == "info" else "error"


@dataclass(frozen=True)
class ModInspectionReport(_TabularResultMixin):
    """Deterministic source inventory. Exit codes: 0 clear, 1 issues, 2 incomplete."""
    source_hashes: dict[str, str]
    entry_point: str
    ordered: bool
    coverage: str
    declarations: dict[str, int]
    statements: tuple[ModStatement, ...]
    issues: tuple[ModIssue, ...]
    package_version: str = __version__
    data_check: str = "not supplied"
    defines: dict[str, int | float | bool] = field(default_factory=dict)

    @property
    def _blocking_issues(self) -> tuple[ModIssue, ...]:
        return tuple(i for i in self.issues if i.status != "info")

    @property
    def exit_code(self) -> int:
        return 2 if self.coverage != "complete" else (1 if self._blocking_issues else 0)

    def compatibility(self) -> dict[str, Any]:
        """Summarize what the selected entry point can attempt, without solving."""
        blocking = self._blocking_issues
        return {
            "entry_point": self.entry_point, "ordered": self.ordered,
            "coverage": self.coverage, "exit_code": self.exit_code,
            "status": ("incomplete" if self.exit_code == 2 else
                       "input required" if blocking and all(
                           i.status == "requires caller input" for i in blocking) else
                       "blocked" if blocking else "clear"),
            "commands": [s.name for s in self.statements if s.category in ("command", "report")],
            "declarations": dict(self.declarations), "data": self.data_check,
            "findings": list(dict.fromkeys(i.code for i in self.issues)),
        }

    def suggestions(self) -> list[str]:
        """Return distinct actions in source order, including original file locations."""
        actions = []
        for issue in self.issues:
            loc = issue.location
            prefix = f"{loc.source}:{loc.line}: " if loc else ""
            actions.append(f"{prefix}{issue.code} — {issue.reason} {issue.remedy}".rstrip())
        return list(dict.fromkeys(actions))

    def to_dict(self) -> dict[str, Any]:
        def normalize(value: Any) -> Any:
            if isinstance(value, float) and not math.isfinite(value):
                return {"nonfinite_number": str(value)}
            if isinstance(value, dict):
                return {key: normalize(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [normalize(item) for item in value]
            return value
        return normalize({**asdict(self), "exit_code": self.exit_code})

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize deterministically without timestamps or runtime identifiers."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent, allow_nan=False)

    def summary(self) -> str:
        lines = [f".mod inspection: {self.coverage}; {len(self.issues)} finding(s)",
                 f"Entry point: {self.entry_point}; ordered={self.ordered}",
                 "Syntax and execution support only; no numerical validation was run."]
        for statement in self.statements:
            loc = statement.location
            lines.append(f"{statement.index}: {loc.source}:{loc.line}:{loc.column or '?'} "
                         f"{statement.category} {statement.name}: {statement.status}")
            if statement.options or statement.variables:
                lines.append(f"  options={json.dumps(statement.options, sort_keys=True)}; "
                             f"variables={list(statement.variables)}")
        for issue in self.issues:
            issue_loc = issue.location
            where = f"{issue_loc.source}:{issue_loc.line}: " if issue_loc else ""
            lines.append(f"{issue.code}: {where}{issue.reason} Remedy: {issue.remedy}")
        return "\n".join(lines)


def _read_source(path_or_text: str | Path) -> tuple[str, str, Path]:
    value = str(path_or_text)
    if isinstance(path_or_text, Path) or ("\n" not in value and "\r" not in value and ";" not in value):
        path = Path(path_or_text).resolve()
        if path.stat().st_size > 2_000_000:
            raise ValueError("Inspection source size limit exceeded (2 MB)")
        from ._mod_text import decode_mod
        raw = path.read_bytes()
        text = raw.decode("utf-8") if path.suffix.lower() == ".pm" else decode_mod(raw)
        return text, str(path), path.parent
    return value, "<text>", Path.cwd()


def _line_offsets(text: str) -> list[int]:
    out = [0]
    for line in text.splitlines(keepends=True):
        out.append(out[-1] + len(line))
    return out


def _span(record: dict[str, Any], expanded: str, trace: _MacroTrace) -> tuple[ModSourceSpan, str]:
    lines = _line_offsets(expanded)
    start = lines[record["line"] - 1] + record["col"] - 1
    end = lines[record["end_line"] - 1] + record["end_col"] - 1
    origins = [dict(x) for x in trace.spans if x["end"] > start and x["start"] < end]
    first = origins[0] if origins else {"source": trace.root, "line": record["line"],
                                      "exact_columns": True, "include_chain": [trace.root]}
    last = origins[-1] if origins else first
    # Whole original lines are mapped; an interpolation invalidates column precision.
    exact = first["exact_columns"] and last["exact_columns"]
    same = first["source"] == last["source"]
    location = ModSourceSpan(first["source"], first["line"], start - first.get("start", 0) + 1 if exact else None,
        last["line"] if same else None, end - last.get("start", 0) + 1 if same and exact else None,
        record["line"], record["col"], record["end_line"], record["end_col"],
        tuple(first["include_chain"]), first.get("expansion_instance"), tuple(origins))
    return location, expanded[start:end]


def _data_schema_error(data: Any, variables: list[str], varobs: list[str]) -> str | None:
    if not isinstance(data, pd.DataFrame):
        return "data must be a pandas DataFrame"
    if data.columns.has_duplicates:
        return "data columns must be unique"
    if data.empty:
        return "data must contain observations"
    expected = varobs or [name for name in variables if name in data.columns]
    missing = set(expected) - set(data.columns)
    if missing:
        return f"Missing observable columns: {sorted(missing)}"
    if not expected:
        return "data has no declared endogenous columns"
    try:
        values = data.loc[:, expected].to_numpy(dtype=float)
    except (TypeError, ValueError):
        return "observable data must contain numeric values (NaN is allowed)"
    if np.isinf(values).any():
        return "observable data cannot contain infinity (NaN is allowed)"
    return None


def _boundary_dates(parser: Parser) -> dict[str, tuple[int, int]]:
    """Extreme dates before auxiliary expansion, without evaluating locals."""
    stocks = set(parser.predetermined_variables)
    locals_seen: dict[str, dict[str, tuple[int, int]]] = {}

    result: dict[str, tuple[int, int]] = {}

    def include(target: dict[str, tuple[int, int]], name: str, lo: int, hi: int) -> None:
        first, last = target.get(name, (lo, hi))
        target[name] = min(first, lo), max(last, hi)

    stack = [(eq, result) for i, eq in enumerate(parser.equations)
             if 'static' not in parser.equation_tags.get(i, {})]
    while stack:
        node, dates = stack.pop()
        if isinstance(node, Var):
            date = node.lead - int(node.name in stocks)
            include(dates, node.name, date, date)
        elif isinstance(node, _LocalRef):
            if node.name not in locals_seen and node.name in parser.local_var_defs:
                # Visit each definition once before revisiting its reference.
                # The syntax walk reports cycles separately.
                locals_seen[node.name] = {}
                stack.append((node, dates))
                stack.append((parser.local_var_defs[node.name], locals_seen[node.name]))
                continue
            for name, (lo, hi) in locals_seen.get(node.name, {}).items():
                include(dates, name, lo + node.lead, hi + node.lead)
        elif isinstance(node, BinOp):
            stack.extend(((node.left, dates), (node.right, dates)))
        elif isinstance(node, UnaryOp):
            stack.append((node.expr, dates))
        elif isinstance(node, Call) and node.func.lower() != "steady_state":
            stack.extend((arg, dates) for arg in node.args)
    return result


def _inspect_calibration(parser: Parser, record: dict[str, Any], loc: ModSourceSpan,
                         issues: list[ModIssue]) -> None:
    """Check assignments and indirect local dependencies without evaluating them."""
    definitions = record.get("defs", {})
    pending = set(definitions).intersection(parser.parameters) if record["name"] == "steady_state_model" else set()
    locals_ = parser.local_var_defs
    for target, expr in definitions.items():
        dependencies = set(expr.parameters())
        stack = list(dependencies.intersection(locals_) - definitions.keys())
        visited: set[str] = set()
        while stack:
            name = stack.pop()
            if name in visited:
                continue
            visited.add(name)
            local = locals_[name]
            if local.variables():
                issues.append(ModIssue("DYNAMIC_CALIBRATION_LOCAL", "unsupported",
                    f"{record['name']} uses model local {name!r} which depends on a dated variable.",
                    "Use a parameter-only expression or define a helper in the block.", loc))
            dependencies.update(local.parameters())
            stack.extend(_find_local_deps(local, set(locals_)) - visited)
        if pending.intersection(dependencies):
            unresolved = sorted(pending.intersection(dependencies))
            issues.append(ModIssue("CALIBRATION_ORDER", "unsupported",
                f"{target!r} depends on unassigned steady_state_model outputs {unresolved}.",
                "Assign computed parameters before using them and remove circular dependencies.", loc))
        pending.discard(target)


def inspect_mod(
    path_or_text: str | Path,
    *,
    entry_point: str = "execute_mod_commands",
    ordered: bool = False,
    data: Any = None,
    household_model: Any = None,
    base_dir: str | Path | None = None,
    macro_limit: int = 100_000,
    defines: Mapping[str, int | float | bool] | None = None,
) -> ModInspectionReport:
    """Inspect source without evaluation, compilation, solving, plotting or writes.

    ``entry_point`` is ``load_mod``, ``execute_mod_commands``, or
    ``load_hank_mod``. ``ordered=True`` describes source-ordered execution at a
    fixed calibration, including deterministic boundary and shock blocks,
    or a terminal likelihood or posterior mode study on a linear model.
    Local macro includes are read, with bounded macro expansion.
    Supplied ``data`` is checked for column/schema compatibility and, for
    estimation, sample coverage. An explicit `data=Path(directory)` also
    authorizes an estimation CSV, literal .m or numeric MAT file, or the CSV targets and
    weights of a matching study, within that directory. Inspection never evaluates a likelihood.
    Calibration expressions and numerical option values are deliberately not
    evaluated; symbolic command options are unresolved in ordered mode.
    Ordinary inspections can resume after a delimited host statement. Such
    statements block execution even when the report covers the whole file.
    """
    if entry_point not in {"load_mod", "execute_mod_commands", "load_hank_mod"}:
        raise ValueError("entry_point must be load_mod, execute_mod_commands, or load_hank_mod")
    if macro_limit <= 0:
        raise ValueError("macro_limit must be positive")
    issues: list[ModIssue] = []
    statements: list[ModStatement] = []
    trace = _MacroTrace("<input>", limit=macro_limit)
    coverage = "complete"
    declarations: dict[str, int] = {}
    parser = None
    tokenizer = None
    expanded = ""
    dag = None
    sidecar: tuple[Any, ...] | None = None
    report_tail = ""
    try:
        text, source, source_dir = _read_source(path_or_text)
        trace = _MacroTrace(source, limit=macro_limit)
        trace.source(source, text)
        expanded, trace = _preprocess_with_provenance(text, source=source,
            base_dir=Path(base_dir).resolve() if base_dir is not None else source_dir,
            limit=macro_limit, defines=defines)
        if ordered and entry_point == "execute_mod_commands" and "heterogeneity_dimension" in expanded.lower():
            from ._heterogeneity import is_heterogeneous, inspect_heterogeneity
            if is_heterogeneous(expanded):
                return inspect_heterogeneity(expanded, trace, data=data, defines=defines)
        if ordered and "send_irfs_to_workspace" in expanded.lower():
            from ._reporting import split_report
            expanded, report_tail = split_report(expanded)
        from ._steady_file import discover, attach
        sidecar = discover(source)
        if sidecar:
            trace.source(str(sidecar[0]), sidecar[1])
        tokenizer = Tokenizer(expanded, strict=True, host_transpose=True)
        tokens = tokenizer.tokenize()
        if ordered and entry_point == "execute_mod_commands" and any(
            t.type == "IDENT" and t.value == "pac_model" and tokens[i + 1].type == "LPAREN"
            and (not i or tokens[i - 1].type == "SEMI") for i, t in enumerate(tokens)
        ):
            from ._pac_parse import inspect_pac

            if report_tail:
                raise ValueError("PAC programs cannot include dseries/report commands")
            return inspect_pac(expanded, trace, tokenizer, tokens, defines, data, sidecar)
        if ordered and entry_point == "execute_mod_commands" and not report_tail and "ramsey_model" in expanded:
            from ._commitment_parse import is_commitment, inspect_commitment
            if is_commitment(tokens):
                return inspect_commitment(expanded, trace, tokenizer, tokens, defines, data, sidecar)
        from ._inspection_scripts import InspectionParser
        from ._steady_file import SteadyFileUnsupportedError
        parser = InspectionParser(tokens, expanded)
        setattr(parser, "ordered_inspection", ordered)
        if base_dir is not None or source != "<text>":
            parser.external_dir = Path(base_dir) if base_dir is not None else source_dir
        dag = parser.parse()
        if sidecar:
            if parser.steady_state_defs:
                raise ValueError("Cannot combine external and inline steady states")
            # Preserve the exact helper text we inspected for later replays.
            sidecar = (*sidecar, parser.external_sources)
            try:
                attach(dag, sidecar)
            except SteadyFileUnsupportedError as sf_err:
                sf_loc = ModSourceSpan(str(sidecar[0]), 1, 1, None, None, 0, 0, 0, 0)
                issues.append(ModIssue(
                    "STEADY_FILE_UNSUPPORTED",
                    "unsupported",
                    str(sf_err),
                    "Rewrite external file I/O or host system calls in pure MATLAB/Dynare algebra.",
                    sf_loc,
                ))
        for helper, helper_text in parser.external_sources.items():
            trace.source(helper, helper_text)
        for p_issue in getattr(parser, "parser_issues", ()):
            p_line = int(p_issue.get("line") or 1)
            p_col = int(p_issue.get("col") or 1)
            p_loc = None
            if expanded and 1 <= p_line <= len(_line_offsets(expanded)):
                p_loc, _ = _span(
                    dict(line=p_line, col=p_col, end_line=p_line, end_col=p_col + 1),
                    expanded,
                    trace,
                )
            issues.append(ModIssue(
                str(p_issue["code"]),
                "unsupported",
                str(p_issue["reason"]),
                str(p_issue["remedy"]),
                p_loc,
            ))
        backend_flags = sorted(set(getattr(dag, "model_options", {}) or {}) & _BACKEND_MODEL_HINTS)
        if backend_flags:
            model_rec = next((r for r in parser.source_statements if r["name"] == "model" and r["category"] == "declaration"), None)
            m_loc = _span(model_rec, expanded, trace)[0] if model_rec else None
            issues.append(ModIssue(
                "MODEL_BACKEND_IGNORED",
                "info",
                f"Legacy C++/bytecode model options {backend_flags} are ignored by pure-Python execution.",
                "PureMacro compiles and solves the symbolic equations natively in Python.",
                m_loc,
            ))
        declarations = dict(variables=len(dag.variables), shocks=len(dag.shocks),
            parameters=len(dag.parameters),
            equations=len(dag.equations) - sum("static" in tags for tags in dag.equation_tags.values()),
            model_locals=len(dag.local_variables), observables=len(dag.varobs or []))
        if not dag.variables or not dag.equations:
            issues.append(ModIssue("MISSING_MODEL", "unsupported", "No endogenous variables or model equations were collected.", "Add var declarations and a model block."))
    except Exception as exc:
        coverage = "incomplete"
        trace = getattr(exc, "macro_trace", trace)
        error_location = None
        error_line = getattr(exc, "line", None)
        if error_line:
            error_source = getattr(exc, "macro_source", None)
            error_column = getattr(exc, "col", None) or 1
            if error_source is not None or not expanded:
                error_location = ModSourceSpan(error_source or trace.root, error_line, error_column,
                    None, None, 0, 0, 0, 0, tuple(getattr(exc, "macro_chain", ())))
            elif error_line <= len(_line_offsets(expanded)):
                error_location, _ = _span(dict(line=error_line, col=error_column,
                    end_line=error_line, end_col=error_column+1), expanded, trace)
        issues.append(ModIssue("INSPECTION_INCOMPLETE", "unresolved", str(exc),
            "Correct the input or increase macro_limit for a trusted bounded expansion.", error_location))

    records = sorted((parser.source_statements if parser else []) + (tokenizer.comments if tokenizer else []),
                     key=lambda r: (r["line"], r["col"], -r["end_line"], -r["end_col"]))
    # Only actual commands select the replay engine. A parameter called
    # "check", or an equation with that name, must not change execution.
    command_names = {r["name"] for r in records if r["category"] == "command"}
    from ._ordered_policy import OSR_DECLARATIONS
    policy_decls = OSR_DECLARATIONS if ordered and "osr" in command_names else set()
    if ordered and "ramsey_model" in command_names:
        policy_decls = policy_decls | {"planner_objective"}
    matches = "method_of_moments" in command_names or any("irf_targets" in r for r in records)
    irf_targets = None
    if matches and parser and coverage == "complete":
        from ._irf_matching import validate as validate_matching
        try:
            if data is not None and not isinstance(data, Path):
                raise ValueError("IRF matching accepts only an explicit CSV directory for importdata.")
            if not ordered:
                raise ValueError("IRF matching requires ordered execution")
            irf_targets = validate_matching(expanded, parser, records)
            for helper, helper_text in parser.external_sources.items():
                if helper not in trace.sources:
                    trace.source(helper, helper_text)
            if irf_targets.files and data is None:
                target = next(r for r in records if isinstance(r.get("irf_input"), str))
                issues.append(ModIssue("DATA_REQUIRED", "requires caller input",
                    "IRF matching requires the observed CSV files " + ", ".join(irf_targets.files),
                    "Pass data=Path(directory) containing the CSV inputs.", _span(target, expanded, trace)[0]))
        except (ValueError, ArithmeticError, TypeError, KeyError, OSError) as exc:
            target = next(r for r in records if "irf_targets" in r or r["name"] == "method_of_moments")
            issues.append(ModIssue("IRF_MATCHING_INPUT", "unsupported", str(exc),
                "Check matched_irfs, estimated_params and each "
                "method_of_moments(mom_method=irf_matching,order=1).", _span(target, expanded, trace)[0]))
    has_path = ordered and bool(command_names & _PF_COMMANDS)
    deterministic = has_path or (ordered and bool(command_names & (_STATIC_COMMANDS | {"set_param_value"})))
    # Inspection keeps inline definitions on the parser. External definitions
    # are attached to the DAG after the parser has finished.
    computed = set(parser.steady_state_defs).intersection(parser.parameters) if parser else set()
    if dag is not None:
        computed.update(dag.calibrated_parameters)
    estimates = ordered and any(r["name"] == "estimation" and r["category"] == "command"
                                for r in records)
    seen_commands: dict[str, int] = {}
    phase_started = False
    assigned_names: set[str] = set()
    option_state = {**_STOCH_DEFAULTS, **_ORDERED_OPTIONS["calib_smoother"]}
    pf_option_state = dict(_PF_DEFAULTS)
    steady_option_state: dict[str, Any] = {"tol": 1e-10}
    check_option_state: dict[str, Any] = dict(_DIAGNOSTIC_DEFAULTS["check"])
    sticky_options_order: int | None = None
    history_seen = False
    terminal_seen = False
    pf_setup_periods: Any = None
    news = [r["update"] for r in records if r.get("update") is not None]
    uses_news = _NEWS_SETUP in command_names or _NEWS_SOLVER in command_names
    if uses_news and not {_NEWS_SETUP, _NEWS_SOLVER} <= command_names:
        issues.append(ModIssue("INCOMPLETE_NEWS_PROGRAM", "unsupported",
            "Revised expectations require both setup and solver.",
            "Include one expectation-errors setup followed by its matching solver."))
    if uses_news and command_names & (_PF_COMMANDS - {_NEWS_SETUP, _NEWS_SOLVER}):
        issues.append(ModIssue("MIXED_INFORMATION_SETS", "unsupported",
            "Ordinary and revised-information path commands cannot be mixed.",
            "Use one setup and solver pair in a file."))
    shock_inputs: set[str] = set()
    if parser:
        for section in ("variances", "stderrs", "covariances", "correlations"):
            for expression in parser.shocks_config.get(section, {}).values():
                if isinstance(expression, Node):
                    shock_inputs.update(expression.parameters())
    seed = None
    for record in records:
        name, category = record["name"], record["category"]
        loc, excerpt = _span(record, expanded, trace)
        opts = {k: v for k, v in record.get("options", {}).items()
                if k != "var_list" or name == "estimation"}
        variables = tuple(record.get("variables", []))
        status, reason, remedy, code = "supported", "Collected syntax for the selected entry point.", "", ""
        option_status: dict[str, str] = {}
        effective_options: dict[str, Any] = {}
        is_static = category == "command" and name in _STATIC_COMMANDS
        is_command = is_static or name in _LEGACY_OPTIONS or (
            category == "command" and name in _ORDERED_OPTIONS)
        if category == "information update":
            if not ordered or not uses_news or seen_commands.get(_NEWS_SETUP):
                issues.append(ModIssue("NEWS_REQUIRES_SETUP", "unsupported",
                    "A learnt_in block needs a subsequent expectation-errors setup.",
                    "Declare all revisions before the setup and use the matching solver.", loc, len(statements)))
            reason = "Apply this revision from its information date only."
        if name in {_NEWS_SETUP, _NEWS_SOLVER} and seen_commands.get(name):
            issues.append(ModIssue("REPEATED_NEWS_PROGRAM", "unsupported",
                "A revised-information program has one setup and one solver.",
                "Run each information experiment in its own file.", loc, len(statements)))
        if uses_news and seen_commands.get(_NEWS_SETUP) and not seen_commands.get(_NEWS_SOLVER):
            if category in {"calibration assignment", "declaration"} or is_command and name != _NEWS_SOLVER:
                issues.append(ModIssue("NEWS_SETUP_CHANGED", "unsupported",
                    "The conditional setup must be followed directly by its solver.",
                    "Move state changes before the setup.", loc, len(statements)))
        if ordered and "estimation" in seen_commands and (is_command or (category == "command" and name == "set_param_value")):
            from ._ordered_estimation import _validate_program as _est_validator
            _est_multi_ok = (
                "statements" in inspect.signature(_est_validator).parameters
                and name in {"estimation", "stoch_simul", "calib_smoother", "shock_decomposition"}
            )
            if not _est_multi_ok:
                issues.append(ModIssue("ESTIMATION_MUST_BE_LAST", "unsupported",
                    "An estimation must be the final numerical command. Fitted values are returned separately.",
                    "Start a new model explicitly with the fitted parameters.", loc, len(statements)))
        preserves: bool | None = ordered if (is_command or (category == "command" and name == "set_param_value")) else None
        if deterministic and name == "initval":
            history_seen = terminal_seen = False
        elif deterministic and name in {"histval", "endval"}:
            history_seen |= name == "histval"
            terminal_seen |= name == "endval" and (category != "information update" or record["update"].date == 1)
            if history_seen and terminal_seen:
                issues.append(ModIssue("BOUNDARY_CONFLICT", "unsupported",
                    "The ordered Dynare subset cannot combine histval and endval within one initval experiment.",
                    "Use initval for initial conditions when specifying endval, or start a new initval experiment.", loc, len(statements)))
        if name == "predetermined_variables" and category == "declaration":
            reason = ("Model equations use beginning-of-period stocks. The solver shifts "
                      "their dates by -1 before inferring states from lagged variables.")
        if category == "calibration assignment":
            if name in assigned_names:
                status, code = "unsupported", "REPEATED_CALIBRATION_ASSIGNMENT"
                reason = "Repeated assignments are collapsed by the parser rather than evaluated sequentially."
                remedy = "Express the final fixed calibration once per parameter, or split the studies."
            assigned_names.add(name)
            if (parser and ordered and name not in parser.parameters and name in shock_inputs
                    and not phase_started and not code and name not in parser.variables + parser.shocks
                    and not record["expr"].variables()
                    and set(record["expr"].parameters()).issubset(set(parser.parameters) & assigned_names)):
                reason = "Evaluate a scalar workspace input used by the shocks block."
            elif parser and name not in parser.parameters:
                status, code = "parsed-only", "UNDECLARED_ASSIGNMENT"
                reason = "Assignment targets an undeclared parameter/script variable."
                remedy = "Declare the calibrated parameter explicitly, or move the script into Python."
            elif phase_started and deterministic and name in computed:
                status, code = "unsupported", "COMPUTED_PARAMETER_ASSIGNMENT"
                reason = f"{name!r} is computed by steady_state_model."
                remedy = "Change an input of the steady-state formula instead."
            elif phase_started and deterministic and not code:
                reason = "Update the calibration and dependent expressions for subsequent commands."
        if is_static and variables:
            issues.append(ModIssue("UNSUPPORTED_VARIABLE_SELECTION", "unsupported",
                f"{name} does not accept a variable list.", "Remove the output list.", loc, len(statements)))
        if name == "external_function" and category == "declaration" and "external_error" in opts:
            ext_err = str(opts.pop("external_error"))
            status, code = "unsupported", "EXTERNAL_FUNCTION_UNSUPPORTED"
            reason = ext_err
            remedy = "Provide a pure-Python scalar .m helper in the model directory or inline the expression."
        elif category == "options_assignment":
            opt_path = str(record.get("option_path", ""))
            opt_path_low = opt_path.lower()
            val_const = bool(record.get("value_is_const"))
            raw_val: Any = record.get("option_value")
            applied = False
            if val_const and not (isinstance(raw_val, float) and not math.isfinite(raw_val)):
                is_num = isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool)
                is_bool_like = raw_val in (True, False, 0, 1)
                is_int_like = is_num and int(raw_val) == raw_val
                if opt_path_low in {"noprint", "nodisplay", "tex", "silent_optimizer", "debug"} and is_bool_like:
                    bval = bool(raw_val)
                    key_map = {"tex": "tex"}.get(opt_path_low, opt_path_low)
                    if key_map in option_state:
                        option_state[key_map] = bval
                    if key_map == "noprint":
                        pf_option_state["noprint"] = bval
                        steady_option_state["noprint"] = bval
                        check_option_state["noprint"] = bval
                    applied = True
                elif opt_path_low == "nograph" and raw_val in (True, 1):
                    option_state["nograph"] = True
                    applied = True
                elif opt_path_low in {"plot_priors", "verbosity"} and (is_bool_like or (is_int_like and int(raw_val) >= 0)):
                    if opt_path_low == "plot_priors":
                        option_state["plot_priors"] = int(raw_val)
                    applied = True
                elif opt_path_low == "impulse_responses.plot_threshold" and is_num and float(raw_val) >= 0:
                    option_state["irf_plot_threshold"] = float(raw_val)
                    applied = True
                elif opt_path_low == "qz_criterium" and is_num and float(raw_val) > 0:
                    option_state["qz_criterium"] = float(raw_val)
                    check_option_state["qz_criterium"] = float(raw_val)
                    applied = True
                elif opt_path_low == "qz_zero_threshold" and is_num and float(raw_val) > 0:
                    option_state["qz_zero_threshold"] = float(raw_val)
                    check_option_state["qz_zero_threshold"] = float(raw_val)
                    applied = True
                elif opt_path_low in {"irf", "ar", "drop"} and is_int_like and int(raw_val) >= 0:
                    option_state[opt_path_low] = int(raw_val)
                    applied = True
                elif opt_path_low == "periods" and is_int_like and int(raw_val) >= 0:
                    option_state["periods"] = int(raw_val)
                    if int(raw_val) >= 1:
                        pf_option_state["periods"] = int(raw_val)
                    applied = True
                elif opt_path_low == "order" and is_int_like and int(raw_val) in {1, 2, 3}:
                    sticky_options_order = int(raw_val)
                    option_state["order"] = int(raw_val)
                    applied = True
                elif opt_path_low == "hp_filter" and is_num and float(raw_val) > 0:
                    option_state["hp_filter"] = float(raw_val)
                    applied = True
                elif opt_path_low in {"pruning", "loglinear"} and is_bool_like:
                    option_state[opt_path_low] = bool(raw_val)
                    applied = True
                elif opt_path_low == "lik_init" and is_int_like and int(raw_val) in {1, 2, 3}:
                    option_state["lik_init"] = int(raw_val)
                    applied = True
                elif opt_path_low == "diffuse_filter" and is_bool_like:
                    option_state["diffuse_filter"] = bool(raw_val)
                    if bool(raw_val):
                        option_state["lik_init"] = 3
                    applied = True
                elif opt_path_low == "harvey_scale_factor" and is_num and float(raw_val) > 0:
                    option_state["Harvey_scale_factor"] = float(raw_val)
                    applied = True
                elif opt_path_low == "kalman_algo" and is_int_like and int(raw_val) in {0, 1, 2, 3, 4}:
                    option_state["kalman_algo"] = int(raw_val)
                    applied = True
                elif opt_path_low == "prefilter" and is_bool_like:
                    option_state["prefilter"] = int(bool(raw_val))
                    applied = True
                elif opt_path_low == "solve_tolf" and is_num and float(raw_val) > 0:
                    steady_option_state["tol"] = float(raw_val)
                    pf_option_state["tol"] = float(raw_val)
                    applied = True
                elif opt_path_low == "solve_tolx" and is_num and float(raw_val) > 0:
                    steady_option_state["tolx"] = float(raw_val)
                    applied = True
                elif opt_path_low == "solve_algo" and is_int_like and 0 <= int(raw_val) <= 14:
                    steady_option_state["solve_algo"] = int(raw_val)
                    applied = True
                elif opt_path_low == "steady.maxit" and is_int_like and int(raw_val) >= 1:
                    steady_option_state["maxit"] = int(raw_val)
                    applied = True
                elif opt_path_low == "simul.maxit" and is_int_like and int(raw_val) >= 1:
                    pf_option_state["maxit"] = int(raw_val)
                    applied = True
                elif opt_path_low == "lmmcp.status" and is_bool_like:
                    pf_option_state["lmmcp"] = bool(raw_val)
                    applied = True
            if not applied:
                status, code = "unsupported", "UNSUPPORTED_OPTIONS_ASSIGNMENT"
                reason = f"options_.{opt_path} assignment is not supported or uses a non-literal expression."
                remedy = "Assign a supported literal option on options_ or pass it directly to the Dynare command."
            else:
                effective_options = {"path": opt_path, "value": raw_val}
                reason = f"Fold options_.{opt_path} into subsequent command option defaults."
        elif category == "command" and name == "set_param_value":
            pname = str(opts.get("parameter", ""))
            if not ordered or entry_point != "execute_mod_commands":
                status, code = "parsed-only", "COMMAND_NOT_EXECUTED"
                reason = "set_param_value requires ordered execution."
                remedy = "Use ordered=True or pm.dynare(path)."
            elif parser and pname not in parser.parameters:
                status, code = "unsupported", "UNDECLARED_ASSIGNMENT"
                reason = f"set_param_value targets undeclared parameter {pname!r}."
                remedy = "Declare the parameter in the parameters block before calling set_param_value."
            elif pname in computed:
                status, code = "unsupported", "COMPUTED_PARAMETER_ASSIGNMENT"
                reason = f"{pname!r} is computed by steady_state_model or steady-state file."
                remedy = "Update an independent input parameter instead."
            elif "osr" in seen_commands:
                status, code = "unsupported", "INTERLEAVED_STATE_CHANGE"
                reason = "set_param_value after osr is outside the supported ordered subset."
                remedy = "Run separate OSR studies."
            else:
                effective_options = dict(opts)
                reason = f"Update parameter {pname!r} and dependent expressions in source order."
                seen_commands[name] = seen_commands.get(name, 0) + 1
                phase_started = True
                assigned_names = set()
        elif category == "setting" and name == "set_dynare_seed":
            value = opts["seed"]
            seed_kind = record.get("seed_kind", "numeric")
            irf_sampling = matches and any(r["name"] == "method_of_moments"
                                           and r.get("options", {}).get("mh_replic") for r in records)
            stoch_or_det = ordered and not estimates and not matches and bool(
                command_names & ({"stoch_simul"} | _PF_COMMANDS)
            )
            valid_seed_num = (
                seed_kind in ("default", "reset", "numeric")
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and 0 <= value < 2**32
                and value == int(value)
            )
            if (not (estimates or irf_sampling or stoch_or_det) or "estimation" in seen_commands
                    or "method_of_moments" in seen_commands or seed is not None
                    or not valid_seed_num):
                status, code = "unsupported", "SEED_UNSUPPORTED"
                reason = "Only one integer or 'default' seed in [0, 2**32) before ordered simulation/estimation is supported."
                remedy = "Use set_dynare_seed(417) or set_dynare_seed('default') before estimation or simulation."
            else:
                seed = int(value)
                effective_options = dict(seed=seed)
                reason = "Set the deterministic RNG seed for subsequent sampling or simulation."
        elif is_static and name in _DIAGNOSTICS:
            defaults = check_option_state if name == "check" else _DIAGNOSTIC_DEFAULTS[name]
            if not ordered or entry_point != "execute_mod_commands":
                status, code = "parsed-only", "COMMAND_NOT_EXECUTED"
                reason = f"{name} requires ordered execution."
                remedy = "Use read_mod(source).execute_mod_commands()."
            else:
                reason = "Inspect model structure." if name == "model_info" else (
                    "Evaluate at the active levels without a perturbation solve.")
            for key, value in opts.items():
                valid = key in defaults
                if valid and key in {"qz_criterium", "qz_zero_threshold"}:
                    valid = (isinstance(value, (int, float)) and not isinstance(value, bool)
                             and math.isfinite(value) and value > 0)
                elif valid and key in {"non_zero", "block_static", "block_dynamic", "incidence", "noprint"}:
                    valid = value in (True, False, 0, 1) if key == "noprint" else value in (0, 1, True)
                    if key in {"non_zero", "block_static", "block_dynamic", "incidence"}:
                        valid = value in (0, 1)
                option_status[key] = "supported" if valid else "unsupported"
                if not valid:
                    issues.append(ModIssue("UNSUPPORTED_OPTION" if key not in defaults else "UNSUPPORTED_OPTION_VALUE",
                        "unsupported", f"Unsupported {name} option {key}={value!r}.",
                        "Use a bare command, resid(non_zero) or check(qz_criterium=positive_number).",
                        loc, len(statements)))
            if name == "model_info" and opts.get("block_static") and opts.get("block_dynamic"):
                issues.append(ModIssue("CONFLICTING_OPTIONS", "unsupported",
                    "model_info cannot select the static and dynamic blocks together.",
                    "Use separate model_info commands.", loc, len(statements)))
            effective_options = {**defaults, **opts}
            phase_started = True
            assigned_names = set()
        elif name == "steady" and deterministic:
            allowed_steady = set(EXECUTED_OPTIONS["steady"]) | {"noprint"}
            option_status = {key: "supported" if key in allowed_steady else "unsupported" for key in opts}
            for key, value in opts.items():
                if key not in allowed_steady:
                    issues.append(ModIssue("UNSUPPORTED_OPTION", "unsupported",
                        f"steady option {key}={value!r} is outside the supported subset.",
                        "Use steady(tolf=..., maxit=..., solve_algo=...) or steady;.", loc, len(statements)))
                elif key in {"tol", "tolf", "tolx", "markowitz"}:
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                        issues.append(ModIssue("UNSUPPORTED_OPTION_VALUE", "unsupported",
                            f"steady option {key}={value!r} must be a positive finite number.",
                            "Pass a positive finite tolerance.", loc, len(statements)))
                elif key in {"maxit", "homotopy_steps"}:
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value or int(value) < 1:
                        issues.append(ModIssue("UNSUPPORTED_OPTION_VALUE", "unsupported",
                            f"steady option {key}={value!r} must be a positive integer.",
                            "Pass an integer >= 1.", loc, len(statements)))
                elif key == "solve_algo":
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value or not 0 <= int(value) <= 14:
                        issues.append(ModIssue("UNSUPPORTED_OPTION_VALUE", "unsupported",
                            f"steady option solve_algo={value!r} must be an integer in 0..14.",
                            "Pass solve_algo in 0..14.", loc, len(statements)))
                elif key == "homotopy_mode":
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value or int(value) not in {0, 1, 2, 3}:
                        issues.append(ModIssue("UNSUPPORTED_OPTION_VALUE", "unsupported",
                            f"steady option homotopy_mode={value!r} must be 0, 1, 2, or 3.",
                            "Pass homotopy_mode in {0, 1, 2, 3}.", loc, len(statements)))
                elif key in {"noprint", "nocheck"}:
                    if value not in (True, False, 0, 1):
                        issues.append(ModIssue("UNSUPPORTED_OPTION_VALUE", "unsupported",
                            f"steady flag {key}={value!r} must be boolean (0 or 1).",
                            "Use a bare flag or 0/1.", loc, len(statements)))
            if "tol" in opts and "tolf" in opts:
                issues.append(ModIssue("CONFLICTING_OPTIONS", "unsupported", "Specify only one of tol and tolf.",
                    "Use a single tolerance spelling.", loc, len(statements)))
            effective_options = {
                **steady_option_state,
                **{k: v for k, v in opts.items() if k not in {"tol", "tolf"}},
                "tol": opts.get("tolf", opts.get("tol", steady_option_state.get("tol", 1e-10))),
            }
            reason = "Compute and verify the active initial or terminal steady state at this source position."
            phase_started = True
            assigned_names = set()
        elif name == "steady" and opts:
            status, code = "unsupported", "UNSUPPORTED_OPTION"
            reason, remedy = "Initial steady command options are not consumed by ordered loading.", "Pass supported solve options explicitly to load_mod."
        elif name == "steady" and phase_started:
            status, code = "unsupported", "ORDERED_STATE_UNSUPPORTED"
            reason, remedy = "A steady command after numerical execution is a state transition outside the ordered subset.", "Use a separate fixed-calibration study."
        elif category == "external/script statement":
            if record.get("host_syntax"):
                status, code = "unsupported", "HOST_SCRIPT"
                reason = "Host-language syntax. Inspection resumed after this statement without running it."
                remedy = "Move the host operation into Python and check its effects on subsequent commands."
            elif name == "steady" and not opts and excerpt.strip() == "steady;" and not phase_started:
                status, reason = "supported", "Initial steady state is computed by load_mod; this statement adds no separate solve."
            else:
                status, code = "unsupported", "UNSUPPORTED_STATEMENT"
                reason, remedy = "The native command runner cannot execute this statement.", "Review its effects and express the operation in Python."
        elif matches and category == "IRF input":
            reason = "Capture an empirical vector, a CSV reference or a column slice."
        elif matches and name in {"estimated_params", "matched_irfs"}:
            reason = "Parameters and empirical targets for minimum distance."
        elif estimates and name == "estimated_params":
            reason = "Likelihood targets or complete independent priors for a terminal estimation command."
        elif name in {"trend_var", "log_trend_var"} and record.get("growth_factor"):
            reason = "Normalize this trend at the equation date and propagate the declared dated growth."
        elif name in _PARSED_ONLY:
            status, code = "parsed-only", "PARSED_ONLY_DECLARATION"
            reason, remedy = "Declaration is not executed by this entry point.", "Use the relevant estimation, trend, or regime-switching Python API explicitly."
        elif name == "hetagent_block":
            status, code = "requires caller input", "HANK_EXTENSION"
            reason = "hetagent_block is a puremacro extension requiring the load_hank_mod entry point."
            remedy = "Use load_hank_mod; its built-in household is selected unless household_model is supplied."
            if entry_point == "load_hank_mod" and not ordered:
                status, code = "supported", ""
                reason += (" Caller household supplied; it was not evaluated." if household_model is not None
                           else " The configured built-in household is selected; it was not solved.")
            if parser:
                consumed = {"a_bar", "a_max", "assets", "b_max", "b_min", "chi_0", "chi_1", "model", "n_a", "n_b"}
                for key in sorted(set(parser.hetagent_config or {}) - consumed):
                    issues.append(ModIssue("HANK_OPTION_NOT_CONSUMED", "parsed-only",
                        f"hetagent_block field {key!r} is retained but not consumed by HANKModel.",
                        "Use the supported household configuration or pass a household_model explicitly.", loc, len(statements)))
        elif is_command:
            if name == "estimation" and not ordered:
                status, code = "unsupported", "UNSUPPORTED_STATEMENT"
                reason, remedy = "Legacy execution does not run estimation.", "Use ordered=True with the documented likelihood subset."
            elif ordered and name not in _ORDERED_OPTIONS:
                status, code = "unsupported", "ORDERED_COMMAND_UNSUPPORTED"
                reason, remedy = "The ordered subset does not implement this command's state transitions.", "Run it through its direct Python API in a separate study."
            elif entry_point == "load_mod" and name not in {"ramsey_policy", "ramsey_model", "stoch_simul"}:
                status, code = "parsed-only", "COMMAND_NOT_EXECUTED"
                reason, remedy = "load_mod builds/solves a model but does not execute this command.", "Call execute_mod_commands with the required inputs."
            elif entry_point == "load_mod" and name == "stoch_simul":
                status, code = "parsed-only", "COMMAND_NOT_EXECUTED"
                reason, remedy = "load_mod uses the approximation order but does not produce simulation results.", "Call execute_mod_commands or model.stoch_simul."
            elif entry_point == "load_hank_mod":
                status, code = "parsed-only", "COMMAND_NOT_EXECUTED"
                reason, remedy = "HANK loading does not execute native DSGE command programs.", "Use the returned HANK model's Python methods."
            allowed = (set(_ORDERED_OPTIONS.get(name, {})) if ordered else _LEGACY_OPTIONS.get(name, set()))
            if entry_point == "load_mod" and name == "stoch_simul":
                allowed = {"order"}
            for option, value in opts.items():
                supported = option in allowed
                option_status[option] = "supported" if supported else "unsupported"
                if not supported:
                    issues.append(ModIssue("UNSUPPORTED_OPTION", "unsupported",
                        f"{name} option {option!r} is parsed but is not consumed by this entry point.",
                        "Use a supported option or pass supported arguments directly to the Python method.", loc, len(statements)))
                elif ordered and isinstance(value, str) and not (
                    (option == "linear_solver" and value in {"direct", "krylov"})
                    or (name == "method_of_moments" and option in {
                        "mom_method", "posterior_sampling_method", "irf_matching_file"})
                    or (option in _STRING_VALUE_OPTIONS)
                    or (name == "ramsey_model" and option == "planner_discount")
                ):
                    option_status[option] = "unresolved"
                    issues.append(ModIssue("SYMBOLIC_OPTION", "unresolved",
                        f"Option {option!r} requires expression evaluation, which inspection never performs.",
                        "Use a literal value in the ordered subset.", loc, len(statements)))
            if ordered and name in _ORDERED_OPTIONS:
                state = pf_option_state if name in _PF_COMMANDS else option_state
                if name == "method_of_moments":
                    state = dict(_ORDERED_OPTIONS[name])
                    if opts.get("mh_replic"):
                        state["mode_compute"] = 0
                if name in {"osr", "ramsey_model"}:
                    state = {key: option_state.get(key, value) for key, value in _ORDERED_OPTIONS[name].items()}
                    if name == "osr":
                        state["order"] = 1
                if name == "estimation":
                    inherited_est_keys = (
                        "first_obs", "nobs", "prefilter", "lik_init", "diffuse_filter",
                        "kalman_algo", "Harvey_scale_factor", "loglinear",
                        "qz_criterium", "qz_zero_threshold", "noprint", "nodisplay",
                        "nograph", "tex", "plot_priors", "silent_optimizer",
                    )
                    state = {
                        **_ORDERED_OPTIONS[name],
                        **{key: option_state[key] for key in inherited_est_keys if key in option_state},
                    }
                if name in _TEX_OPTION_COMMANDS:
                    state = dict(_ORDERED_OPTIONS[name])
                state.update(opts)
                if name in {"estimation", "calib_smoother"} and state.get("diffuse_filter") and "lik_init" not in opts:
                    state["lik_init"] = 3
                if name == "stoch_simul":
                    # Dynare 7.0 generated driver resets this particular option
                    # per statement unless options_.order was explicitly set.
                    default_ord = sticky_options_order if sticky_options_order is not None else 2
                    option_state["order"] = opts.get("order", default_ord)
                    if seed is not None and state.get("periods"):
                        state = {**state, "seed": seed}
                elif name == "calib_smoother":
                    option_state["order"] = 1
                if name in _PF_COMMANDS:
                    if "tol" in opts:
                        state["tolf"] = None
                    if "tolf" in opts:
                        state["tol"] = opts["tolf"]
                    if "maxit" in opts:
                        state["max_iter"] = None
                    if "max_iter" in opts:
                        state["maxit"] = opts["max_iter"]
                    for left, right in (("tol", "tolf"), ("maxit", "max_iter")):
                        if left in opts and right in opts:
                            issues.append(ModIssue("CONFLICTING_OPTIONS", "unsupported",
                                f"Specify only one of {left} and {right}.", "Use one spelling per option.", loc, len(statements)))
                effective_options = {key: state.get(key, _ORDERED_OPTIONS[name][key]) for key in _ORDERED_OPTIONS[name]}
                if name == "stoch_simul" and "seed" in state:
                    effective_options["seed"] = state["seed"]
                if name in {"perfect_foresight_solver", "simul"} and (
                    effective_options.get("lmmcp") or effective_options.get("stack_solve_algo") == 7
                ):
                    has_mcp_tags_here = bool(
                        dag and any("mcp" in t for t in getattr(dag, "equation_tags", {}).values())
                    )
                    if has_mcp_tags_here:
                        effective_options["mcp"] = True
                if name == "method_of_moments" and state["mh_replic"]:
                    effective_options["seed"] = 0 if seed is None else seed
                if name in {"osr", "ramsey_model"} and parser and coverage == "complete":
                    from ._ordered_policy import validate_policy
                    try:
                        if name == "ramsey_model" and sidecar:
                            raise ValueError("Ordered Ramsey requires a zero-centered model without a steady-state file.")
                        validate_policy(parser, records, name, effective_options, variables)
                    except ValueError as exc:
                        issues.append(ModIssue("POLICY_UNSUPPORTED", "unsupported", str(exc),
                            "Use diagonal first-order OSR or a linear-quadratic commitment model.",
                            loc, len(statements)))
                if name == "estimation" and parser:
                    from ._ordered_estimation import _validate_program

                    # Dynare 7.2's default optimizer is 5. An omitted
                    # sampler count has different defaults across runtimes,
                    # so infer this mode only for an explicit no-draw fit.
                    if "mode_compute" not in opts and opts.get("mh_replic") == 0:
                        effective_options["mode_compute"] = 5
                    if effective_options["mode_compute"] in (4, 5) and "cova_compute" not in opts:
                        effective_options["cova_compute"] = 1
                    if state["mh_replic"] or seed is not None:
                        effective_options["seed"] = 0 if seed is None else seed
                    try:
                        val_sig = inspect.signature(_validate_program)
                        if "statements" in val_sig.parameters:
                            cand_stmt = ModStatement(
                                len(statements), name, category, status, loc, excerpt,
                                opts, variables, option_status, reason, remedy, preserves, effective_options,
                            )
                            c2_issues = _validate_program(
                                dag,
                                (*statements, cand_stmt),
                                path=None if source == "<text>" else Path(source),
                                data=data,
                                option_state=effective_options,
                            )
                            if c2_issues:
                                issues.extend(c2_issues)
                        else:
                            _validate_program(expanded, parser, records, effective_options, variables)
                    except ValueError as exc:
                        issues.append(ModIssue("ESTIMATION_UNSUPPORTED", "unsupported", str(exc),
                            "Use a terminal likelihood command with cova_compute=0 or complete priors with mode_compute=4, 5 or 8 and cova_compute=1.",
                            loc, len(statements)))
                if name == "collect_latex_files" and not ((_TEX_COMMANDS - {name}) & seen_commands.keys()):
                    issues.append(ModIssue("LATEX_OUTPUT_REQUIRED", "unsupported",
                        "No preceding LaTeX output in this run.", "Write a table or equations first.",
                        loc, len(statements)))
                if name == "rplot" and not ({"simul", "perfect_foresight_solver", _NEWS_SOLVER} & seen_commands.keys()):
                    issues.append(ModIssue("RPLOT_REQUIRES_PATH", "unsupported",
                        "rplot needs a preceding deterministic path.", "Solve the path before rplot.", loc, len(statements)))
                if variables and name in _TEX_COMMANDS | {_NEWS_SETUP, _NEWS_SOLVER}:
                    issues.append(ModIssue("UNSUPPORTED_VARIABLE_SELECTION", "unsupported",
                        f"{name} does not accept a variable list.", "Remove the list.", loc, len(statements)))
                if name in {"perfect_foresight_setup", "simul", _NEWS_SETUP}:
                    pf_setup_periods = effective_options["periods"]
                    if name == _NEWS_SETUP and isinstance(pf_setup_periods, (int, float)):
                        planned = sum(max(0, pf_setup_periods - d + 1) for d in {1, *(u.date for u in news)})
                        if (pf_setup_periods > 100_000 or (parser and
                                planned * (len(parser.variables) + len(parser.shocks)) > 5_000_000)):
                            issues.append(ModIssue("NEWS_WORK_LIMIT", "unsupported",
                                "Too many conditional plans or dates. Limit the horizon to 100000 and total entries to five million.",
                                "Shorten the horizon or reduce the number of revisions.", loc, len(statements)))
                        if any(t > pf_setup_periods for u in news for _, t, _, _ in u.changes):
                            issues.append(ModIssue("NEWS_OUTSIDE_HORIZON", "unsupported",
                                "A revision or shock falls outside the setup horizon.",
                                "Extend periods to include all affected dates.", loc, len(statements)))
                elif name in {"perfect_foresight_solver", _NEWS_SOLVER} and pf_setup_periods is None:
                    issues.append(ModIssue("PERFECT_FORESIGHT_SETUP_REQUIRED", "unsupported",
                        "perfect_foresight_solver has no preceding setup command.",
                        "Call perfect_foresight_setup first, or use simul.", loc, len(statements)))
                elif name in {"perfect_foresight_solver", _NEWS_SOLVER} and pf_setup_periods != effective_options["periods"]:
                    issues.append(ModIssue("PERFECT_FORESIGHT_SETUP_MISMATCH", "unsupported",
                        "Solver periods differ from the preceding setup.",
                        "Run perfect_foresight_setup with the new horizon first.", loc, len(statements)))
                if name in _PF_COMMANDS and opts.get("mcp"):
                    has_mcp_tags = bool(dag and any("mcp" in t for t in getattr(dag, "equation_tags", {}).values()))
                    if not has_mcp_tags:
                        issues.append(ModIssue("MCP_TAGS_REQUIRED", "unsupported",
                            "MCP deterministic execution requires at least one [mcp='...'] equation tag in the model block.",
                            "Add [mcp='...'] equation tags to the model block or pass mcp_bounds in Python.", loc, len(statements)))
                if name == "stoch_simul" and effective_options.get("loglinear") and effective_options.get("order") != 1:
                    issues.append(ModIssue("UNSUPPORTED_OPTION_VALUE", "unsupported",
                        "stoch_simul(loglinear) requires order=1.",
                        "Set order=1 when requesting loglinear decision rules.", loc, len(statements)))
                if name in _PF_COMMANDS and state["linear_solver"] == "krylov":
                    if "stack_solve_algo" in opts:
                        issues.append(ModIssue("CONFLICTING_OPTIONS", "unsupported",
                            "Native Krylov cannot be combined with an explicit Dynare stack_solve_algo.",
                            "Choose one backend option.", loc, len(statements)))
                if name == "shock_decomposition" and option_state["prefilter"]:
                    issues.append(ModIssue("INHERITED_OPTION_UNSUPPORTED", "unsupported",
                        "shock_decomposition inherits prefilter from calib_smoother, but its native handler does not implement prefilter.",
                        "Reset prefilter=0 on a preceding calib_smoother, or use a separate study.", loc, len(statements)))
                for key, value in effective_options.items():
                    invalid = False
                    if key in {"order", "irf", "periods", "ar", "drop", "first_obs", "nobs", "simul_replic", "sub_draws"} and value is not None:
                        invalid = (isinstance(value, bool) or not isinstance(value, (int, float))
                            or not math.isfinite(value) or int(value) != value
                            or value < (1 if key in {"order", "first_obs", "nobs", "sub_draws"} else 0))
                        if key == "order":
                            invalid = invalid or value not in {1, 2, 3}
                    elif key in {
                        "prefilter", "pruning", "loglinear", "logdata", "diffuse_filter",
                        "noprint", "nofunctions", "nomoments", "nocorr", "nodecomposition",
                        "nodisplay", "graph", "tex", "contemporaneous_correlation",
                        "k_order_solver", "lmmcp", "print", "no_homotopy",
                        "endogenous_terminal_period", "write_equation_tags",
                        "steadystate", "bayesian_irf", "moments_varendo",
                        "selected_variables_only", "consider_all_endogenous",
                        "mh_recover", "load_mh_file",
                    } and value is not None:
                        invalid = value not in (True, False, 0, 1)
                    elif key in {"qz_criterium", "qz_zero_threshold", "Harvey_scale_factor", "markowitz"} and value is not None:
                        invalid = (isinstance(value, bool) or not isinstance(value, (int, float))
                                   or not math.isfinite(value) or value <= 0)
                    elif key == "kalman_algo" and value is not None:
                        invalid = (isinstance(value, bool) or not isinstance(value, (int, float))
                                   or not math.isfinite(value) or int(value) != value
                                   or int(value) not in {0, 1, 2, 3, 4})
                    elif key == "irf_plot_threshold":
                        invalid = (isinstance(value, bool) or not isinstance(value, (int, float))
                                   or not math.isfinite(value) or value < 0)
                    elif key == "nograph":
                        invalid = value not in (True, 1)
                    elif key == "hp_filter" and value is not None:
                        invalid = not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0
                    elif key in {"tol", "tolf"} and value is not None:
                        invalid = isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
                    elif key in {"maxit", "max_iter"} and value is not None:
                        invalid = isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value or value < 1
                    elif key == "stack_solve_algo":
                        invalid = isinstance(value, bool) or value not in {0, 7}
                    elif key == "linear_solver":
                        invalid = value not in {"direct", "krylov"}
                    elif key in {"endval_steady", "mcp"}:
                        invalid = value not in (True, False, 0, 1)
                    if key == "periods" and name in _PF_COMMANDS:
                        invalid = invalid or not isinstance(value, (int, float)) or value < 1
                    if invalid:
                        issues.append(ModIssue("UNSUPPORTED_OPTION_VALUE", "unsupported",
                            f"{name} effective option {key}={value!r} is outside the supported subset.",
                            "Use a finite supported literal value (nograph must remain enabled).", loc, len(statements)))
            if variables and parser:
                if len(set(variables)) != len(variables):
                    issues.append(ModIssue("DUPLICATE_VARIABLE_SELECTION", "unsupported",
                        "Requested output variables contain duplicates.", "Select each variable once.", loc, len(statements)))
                unknown = sorted(set(variables) - set(parser.variables))
                if unknown:
                    issues.append(ModIssue("UNKNOWN_VARIABLE_SELECTION", "unsupported",
                        f"Unknown output variables: {unknown}.", "Select declared endogenous variables.", loc, len(statements)))
                elif not ordered:
                    issues.append(ModIssue("VARIABLE_SELECTION_IGNORED", "parsed-only",
                        "The legacy command runner does not preserve this output selection.",
                        "Use ordered=True for supported commands.", loc, len(statements)))
            seen_commands[name] = seen_commands.get(name, 0) + 1
            if seen_commands[name] > 1 and not ordered:
                issues.append(ModIssue("REPEATED_COMMAND_COLLAPSED", "unsupported",
                    "The legacy runner aggregates repeated commands and retains one result.",
                    "Use ordered=True for the supported fixed-calibration subset.", loc, len(statements)))
            if name in {"calib_smoother", "shock_decomposition", "estimation"} and data is None:
                issues.append(ModIssue("DATA_REQUIRED", "requires caller input",
                    f"{name} needs observations. A declared datafile requires an explicit data directory.",
                    "Pass data= with a DataFrame or a Path for estimation(datafile='file.csv').",
                    loc, len(statements)))
            phase_started = True
            if deterministic:
                assigned_names = set()
        elif name in policy_decls:
            reason = "Used by the following policy command."
        elif ordered and name in _STATEFUL and not (deterministic and name in {"histval", "endval"}):
            status, code = "unsupported", "ORDERED_STATE_UNSUPPORTED"
            reason, remedy = "This state-changing block is outside the ordered fixed-calibration subset.", "Use a separate explicit Python study."
        if phase_started and not is_command and category in {"declaration", "calibration assignment"} and not (
            (name in policy_decls and "osr" not in seen_commands and "ramsey_model" not in seen_commands)
            or (matches and (name in {"matched_irfs", "estimated_params"}
                 or name == "varobs" and "method_of_moments" not in seen_commands))
            or deterministic and "estimation" not in seen_commands and "osr" not in seen_commands and (
                name in {"initval", "shocks"}
                or (name in {"varobs", "estimated_params"} and not seen_commands)
                or (category == "calibration assignment" and entry_point != "load_mod" and not estimates)
            )
        ):
            status, code = "unsupported", "INTERLEAVED_STATE_CHANGE"
            reason = "Calibration/declarations after a numerical command cannot be replayed against the parser's final calibration."
            remedy = "Move the fixed calibration before all commands, or split the studies."
        if code:
            issues.append(ModIssue(code, status, reason, remedy, loc, len(statements)))
        stmt_obj = ModStatement(len(statements), name, category, status, loc, excerpt,
            opts, variables, option_status, reason, remedy, preserves, effective_options)
        if record.get("ast_expr") is not None:
            object.__setattr__(stmt_obj, "_ast_expr", record["ast_expr"])
        statements.append(stmt_obj)

    # Inspection is stricter about incomplete blocks than legacy parsing,
    # whose permissive skipped-token behavior is intentionally unchanged.
    if parser:
        # Boundary indices refer to normalized, end-of-period coordinates.
        dates = _boundary_dates(parser) if deterministic else {}
        max_var_lag = {v: -dates.get(v, (0, 0))[0] for v in parser.variables}
        max_var_lead = {v: dates.get(v, (0, 0))[1] for v in parser.variables}
        max_exo_lag = {v: -dates.get(v, (0, 0))[0] for v in parser.shocks}
        max_exo_lead = {v: dates.get(v, (0, 0))[1] for v in parser.shocks}

        blocks = {"model", "initval", "endval", "histval", "steady_state_model", "shocks",
                  "optim_weights", "osr_params_bounds", "estimated_params", "estimated_params_init",
                  "estimated_params_bounds", "shock_groups", "hetagent_block"}
        for record in records:
            if deterministic and record["name"] in {"initval", "histval", "endval"}:
                boundary_tokens = [t for t in parser.tokens if
                    (record["line"], record["col"]) <= (t.line, t.col) < (record["end_line"], record["end_col"])]
                loc, _ = _span(record, expanded, trace)
                for i, token in enumerate(boundary_tokens[:-1]):
                    if token.value in parser.parameters and boundary_tokens[i + 1].type == "ASSIGN":
                        issues.append(ModIssue("BOUNDARY_PARAMETER_ASSIGNMENT", "unsupported",
                            f"{record['name']} cannot change parameter {token.value!r}.",
                            "Set the fixed calibration before the experiment or use read_mod(params=...).", loc))
                    if token.value in parser.variables + parser.shocks and boundary_tokens[i + 1].type == "LPAREN":
                        tail = boundary_tokens[i + 2:]
                        closing = next((j for j, t in enumerate(tail) if t.type == "RPAREN"), None)
                        if closing is not None and closing + 1 < len(tail) and tail[closing + 1].type == "ASSIGN":
                            index_tokens = tail[:closing]
                            idx_val: int | None = None
                            if len(index_tokens) == 1 and index_tokens[0].type in ("NUMBER", "INT"):
                                raw_v = index_tokens[0].value
                                if isinstance(raw_v, (int, float)) and int(raw_v) == raw_v:
                                    idx_val = int(raw_v)
                            elif (len(index_tokens) == 2
                                  and index_tokens[0].type in ("MINUS", "PLUS")
                                  and index_tokens[1].type in ("NUMBER", "INT")):
                                raw_v = index_tokens[1].value
                                if isinstance(raw_v, (int, float)) and int(raw_v) == raw_v:
                                    idx_val = (-1 if index_tokens[0].type == "MINUS" else 1) * int(raw_v)

                            target_sym = str(token.value)
                            index_ok = False
                            if record["name"] == "histval" and target_sym in max_exo_lag:
                                if idx_val is not None and idx_val <= 0:
                                    index_ok = 1 <= abs(idx_val) + 1 <= max_exo_lag[target_sym]
                            elif idx_val == 0:
                                index_ok = True
                            elif idx_val is not None and record["name"] == "histval" and idx_val < 0:
                                if target_sym in max_var_lag:
                                    index_ok = 1 <= abs(idx_val) <= max_var_lag[target_sym] - 1
                            elif idx_val is not None and record["name"] == "endval" and idx_val > 0:
                                if target_sym in max_var_lead:
                                    index_ok = 1 <= idx_val <= max_var_lead[target_sym] - 1
                                elif target_sym in max_exo_lead:
                                    index_ok = 1 <= idx_val <= max_exo_lead[target_sym]
                            if not index_ok:
                                issues.append(ModIssue("HISTORICAL_INDEX_UNSUPPORTED", "unsupported",
                                    "The ordered boundary adapter supports only unindexed values, date zero, or declared model lag/lead depths.",
                                    "Match the variable's declared lag/lead depth or supply an explicitly augmented historical state.", loc))
            if record["name"] in {"var", "varexo", "parameters", "shocks", "shock_groups"} and record["category"] not in {"equation", "model-local", "comment"}:
                head_tokens = [t for t in parser.tokens if
                    (record["line"], record["col"]) <= (t.line, t.col) < (record["end_line"], record["end_col"])]
                first_semi = next((i for i, t in enumerate(head_tokens) if t.type == "SEMI"), len(head_tokens))
                declaration_options = [t for t in head_tokens[:first_semi] if t.type == "LPAREN"]
                overwrite = deterministic and record["name"] == "shocks" and [str(t.value) for t in head_tokens[:first_semi]] == ["shocks", "(", "overwrite", ")"]
                if record["category"] == "information update":
                    continue
                if record["name"] in {"var", "varexo", "parameters"}:
                    declaration_options = [token for i, token in enumerate(head_tokens[:first_semi])
                        if i >= record.get("deflator_end", 0) and token.type == "LPAREN" and not (i > 0 and i+4 < first_semi
                        and head_tokens[i-1].type in {"IDENT", "KEYWORD", "TEX"}
                        and head_tokens[i+1].value == "long_name"
                        and [t.type for t in head_tokens[i+2:i+5]] == ["ASSIGN", "STRING", "RPAREN"])]
                if declaration_options and not overwrite:
                    loc, _ = _span(record, expanded, trace)
                    issues.append(ModIssue("UNSUPPORTED_DECLARATION_OPTION", "unsupported",
                        f"Options on the {record['name']} declaration are not implemented by this execution route.",
                        "Use ordinary declarations or the explicit Python API for this feature.", loc))
            if record["name"] in blocks and record["category"] not in {"equation", "model-local"}:
                tokens = [t for t in parser.tokens if
                    (record["line"], record["col"]) <= (t.line, t.col) < (record["end_line"], record["end_col"])]
                if len(tokens) < 2 or tokens[-2].value != "end":
                    coverage = "incomplete"
                    loc, _ = _span(record, expanded, trace)
                    issues.append(ModIssue("UNCLOSED_BLOCK", "unresolved",
                        f"{record['name']} has no closing end;.", "Close the block before inspecting again.", loc))
        for index, tok in enumerate(parser.tokens):
            if parser.host_tokens[index]:
                continue
            if str(tok.value).lower() == "steady_state":
                depth = 0
                shock_names = []
                for inner in parser.tokens[index + 1:]:
                    if inner.type == "LPAREN":
                        depth += 1
                    elif inner.type == "RPAREN":
                        depth -= 1
                        if depth == 0:
                            break
                    elif inner.value in parser.shocks:
                        shock_names.append(inner.value)
                if shock_names:
                    loc, _ = _span(dict(line=tok.line, col=tok.col, end_line=tok.line,
                                        end_col=tok.col + len(str(tok.value))), expanded, trace)
                    issues.append(ModIssue("STEADY_STATE_EXOGENOUS", "unsupported",
                        f"STEADY_STATE cannot reference exogenous variables: {sorted(set(shock_names))}.",
                        "Represent the exogenous steady state with a calibrated parameter.", loc))
            if str(tok.value).lower() == "expectation":
                record = dict(line=tok.line, col=tok.col, end_line=tok.line, end_col=tok.col + len(str(tok.value)))
                loc, _ = _span(record, expanded, trace)
                issues.append(ModIssue("EXPECTATION_UNSUPPORTED", "unsupported",
                    "EXPECTATION is parsed but unsupported by compiled residuals.",
                    "Rewrite the information structure explicitly before solving.", loc))
            elif (tok.type == "IDENT" and index + 1 < len(parser.tokens)
                  and parser.tokens[index + 1].type == "LPAREN"
                  and str(tok.value).lower() not in MATH_FUNCTIONS
                  and tok.value not in parser.variables + parser.shocks
                  and tok.value not in parser.trend_growth
                  and tok.value not in parser.external_functions
                  and tok.value not in parser.local_var_names):
                # Unknown calls in recognized expressions are not external code
                # and must not be mislabeled as executable math.
                if (tok.value in {"add", "multiply", "values"} and index
                        and parser.tokens[index - 1].type == "SEMI" and any(
                            r["category"] == "information update" and r["name"] == "shocks"
                            and (r["line"], r["col"]) <= (tok.line, tok.col) < (r["end_line"], r["end_col"])
                            for r in records)):
                    continue
                if tok.value in parser.steady_helpers and any(
                    r["name"] == "steady_state_model" and
                    (r["line"], r["col"]) <= (tok.line, tok.col) < (r["end_line"], r["end_col"])
                    for r in records
                ):
                    continue
                in_expression = any((r["category"] in {"equation", "model-local", "calibration assignment"}
                    or r["name"] in {"initval", "steady_state_model", "histval", "endval", "shocks"})
                    and (r["line"], r["col"]) <= (tok.line, tok.col) < (r["end_line"], r["end_col"])
                    for r in records)
                if in_expression:
                    loc, _ = _span(dict(line=tok.line, col=tok.col, end_line=tok.line,
                                        end_col=tok.col + len(str(tok.value))), expanded, trace)
                    issues.append(ModIssue("UNSUPPORTED_FUNCTION", "unsupported",
                        f"Function {tok.value!r} is not implemented by the native expression evaluator.",
                        "Use supported algebra/math functions or a direct Python model.", loc))

    # Traverse the existing syntax DAG, without simplify/eval/diff. This finds
    # indirect exogenous STEADY_STATE references through model locals as well as
    # unsupported function arities hidden in assignment blocks.
    if parser:
        varobs_record = next((r for r in records if r["name"] == "varobs"), None)
        invalid_observables = sorted(set(parser.varobs) - set(parser.variables))
        if invalid_observables or len(set(parser.varobs)) != len(parser.varobs):
            observable_loc = _span(varobs_record, expanded, trace)[0] if varobs_record else None
            issues.append(ModIssue("INVALID_VAROBS", "unsupported",
                f"varobs must contain unique declared endogenous variables; unknown names: {invalid_observables}.",
                "Correct the observable declaration before loading or smoothing.", observable_loc))
        expression_groups: list[tuple[list[Node], dict[str, Any]]] = []
        eq_records = [r for r in records if r["category"] == "equation"]
        expression_groups.extend(([node], r) for node, r in zip(parser.equations, eq_records))
        local_records = [r for r in records if r["category"] == "model-local"]
        expression_groups.extend(([node], r) for node, r in zip(parser.local_var_defs.values(), local_records))
        block_defs = {"initval": parser.initval_defs, "steady_state_model": parser.steady_state_defs,
                      "histval": parser.histval_defs, "endval": parser.endval_defs}
        def _root_target(k: str) -> str:
            s_k = str(k)
            m_ss = re.match(r"^__ss_prev_(.+)_\d+$", s_k)
            if m_ss:
                s_k = m_ss.group(1)
            m = re.match(r"^AUX_(?:EXO_)?(?:LAG|LEAD)_(.+)_\d+$", s_k)
            return m.group(1) if m else s_k

        for record in records:
            if record["category"] == "information update":
                expression_groups.append(([c[3] for c in record["update"].changes], record))
            elif record["name"] in block_defs:
                defs_map = record.get("defs") or block_defs[record["name"]]
                expression_groups.append((list(defs_map.values()), record))
            elif record["category"] == "calibration assignment":
                expr_node = record.get("expr") or parser.param_assignments.get(record["name"])
                if expr_node is not None:
                    expression_groups.append(([expr_node], record))
            elif record["category"] == "command" and record["name"] == "set_param_value" and record.get("ast_expr") is not None:
                expression_groups.append(([record["ast_expr"]], record))
        for record in records:
            if record["name"] in block_defs and record["category"] not in {"equation", "model-local"}:
                definitions = record.get("defs") or block_defs[record["name"]]
                if record["name"] in {"steady_state_model", "initval"}:
                    _inspect_calibration(parser, record, _span(record, expanded, trace)[0], issues)
                used_names = set().union(*(node.parameters() for node in definitions.values())) if definitions else set()
                invalid_targets = {_root_target(k) for k in definitions} - set(parser.variables + parser.shocks + parser.parameters) - used_names
                # An explicit, complete steady-state calibration may compute
                # additional scalar diagnostics. All are evaluated in order,
                # even if later equations do not use their values.
                complete_calibration = (record["name"] == "steady_state_model"
                                       and set(parser.variables).issubset(definitions))
                if invalid_targets and not complete_calibration:
                    loc, _ = _span(record, expanded, trace)
                    issues.append(ModIssue("UNKNOWN_ASSIGNMENT_TARGET", "unsupported",
                        f"Unknown, unused assignment targets in {record['name']}: {sorted(invalid_targets)}.",
                        "Use declared variables/parameters or referenced local intermediates.", loc))
            if record["name"] == "shocks" and record["category"] not in {"equation", "model-local"}:
                loc, _ = _span(record, expanded, trace)
                shock_symbols: set[str] = set()
                for key in ("variances", "stderrs", "covariances", "correlations", "anticipated"):
                    for names in parser.shocks_config.get(key, {}):
                        shock_symbols.update(names if isinstance(names, tuple) else [names])
                unknown_shocks = shock_symbols - set(parser.shocks + parser.det_shocks)
                if unknown_shocks:
                    issues.append(ModIssue("UNKNOWN_SHOCK", "unsupported", f"Undeclared shocks: {sorted(unknown_shocks)}.",
                        "Declare each shock with varexo/varexo_det.", loc))
                if parser.shocks_config.get("anticipated") and ordered and not has_path:
                    issues.append(ModIssue("ANTICIPATED_SHOCKS_UNSUPPORTED", "unsupported",
                        "The ordered stochastic subset does not consume dated/anticipated shock paths.",
                        "Use a separate perfect-foresight or news-shock Python study.", loc))
        seen_findings: set[tuple[str, int, int]] = set()
        for roots, record in expression_groups:
            location, _ = _span(record, expanded, trace)
            stack: list[tuple[Node, bool, frozenset[str]]] = [(root, False, frozenset()) for root in roots]
            visited_nodes: set[tuple[int, bool]] = set()
            while stack:
                node, steady_context, visiting = stack.pop()
                visit_key = (id(node), steady_context)
                is_cycle = isinstance(node, _LocalRef) and node.name in visiting
                if visit_key in visited_nodes and not is_cycle:
                    continue
                visited_nodes.add(visit_key)
                finding = ""
                detail = ""
                if isinstance(node, _LocalRef):
                    if node.name in visiting:
                        finding, detail = "MODEL_LOCAL_CYCLE", f"Cyclic model-local definition involving {node.name!r}."
                    elif node.name in parser.local_var_defs:
                        stack.append((parser.local_var_defs[node.name], steady_context, visiting | {node.name}))
                elif isinstance(node, Var):
                    if record["category"] == "calibration assignment" or (
                        record["category"] == "command" and record["name"] == "set_param_value"
                    ):
                        finding, detail = "STATE_DEPENDENT_CALIBRATION", "Calibration references a model variable, requiring execution state that the fixed-calibration runner does not implement."
                    elif steady_context and node.name in parser.shocks:
                        finding, detail = "STEADY_STATE_EXOGENOUS", f"STEADY_STATE references exogenous variable {node.name!r}, possibly through a model-local definition."
                    elif node.name not in parser.variables + parser.shocks + parser.det_shocks:
                        finding, detail = "UNDECLARED_SYMBOL", f"Unknown variable or function {node.name!r} in expression."
                elif isinstance(node, Param):
                    active_defs = record.get("defs") or block_defs.get(record["name"], {})
                    if (node.name not in parser.parameters and node.name not in parser.param_assignments
                            and not (record["name"] in {"steady_state_model", "initval"}
                                     and node.name in parser.local_var_defs)
                            and node.name not in active_defs):
                        finding, detail = "UNDECLARED_SYMBOL", f"Undeclared parameter {node.name!r} in expression."
                elif isinstance(node, _ScalarRoot):
                    stack.extend((arg, steady_context, visiting) for arg in node.args)
                elif isinstance(node, Call):
                    fn = node.func.lower()
                    # A helper branch lowers to a lazy selector. Direct .mod
                    # calls to private operators are rejected by the token scan.
                    if (fn == "_select_max" and parser.external_sources and len(node.args) == 4
                            and isinstance(node.args[0], BinOp) and node.args[1] == Const(.5)):
                        pass
                    elif fn not in MATH_FUNCTIONS or fn in {"gamma", "lgamma"}:
                        finding, detail = "UNSUPPORTED_FUNCTION", f"Function {node.func!r} is not implemented by the native expression evaluator."
                    elif fn not in {"max", "min", "normcdf", "normpdf", "expectation"} and len(node.args) != 1:
                        finding, detail = "UNSUPPORTED_FUNCTION_ARITY", f"Function {node.func!r} expects one argument."
                    elif fn in {"normcdf", "normpdf"} and len(node.args) not in {1, 3}:
                        finding, detail = "UNSUPPORTED_FUNCTION_ARITY", f"Function {node.func!r} expects one or three arguments."
                    elif fn in {"max", "min"} and not node.args:
                        finding, detail = "UNSUPPORTED_FUNCTION_ARITY", f"Function {node.func!r} requires arguments."
                    elif record["category"] in {"equation", "model-local"} and (
                        (fn in {"max", "min"} and len(node.args) != 2)
                        or (fn in {"normcdf", "normpdf"} and len(node.args) != 1)
                    ):
                        finding, detail = "UNSUPPORTED_DERIVATIVE", f"The compiled symbolic derivative path does not implement this {node.func!r} call."
                    stack.extend((arg, steady_context or fn == "steady_state", visiting) for arg in node.args)
                elif isinstance(node, BinOp):
                    stack.extend([(node.left, steady_context, visiting), (node.right, steady_context, visiting)])
                elif isinstance(node, UnaryOp):
                    stack.append((node.expr, steady_context, visiting))
                finding_key = (finding, record["line"], record["col"])
                if finding and finding_key not in seen_findings:
                    seen_findings.add(finding_key)
                    issues.append(ModIssue(finding, "unsupported", detail,
                        "Use declared symbols and native supported functions before loading.", location))

    # Keep macro directives, including inactive branches, visible in original source.
    for source, text in trace.sources.items():
        if (parser and source in parser.external_sources) or (sidecar and source == str(sidecar[0])):
            continue
        for item in _split_into_items(text):
            if item.is_directive:
                loc = ModSourceSpan(source, item.line_num, item.col_num, item.line_num, None,
                                    0, 0, 0, 0)
                statements.append(ModStatement(len(statements), str(item.name), "macro directive",
                    "supported" if coverage == "complete" else "unresolved", loc, item.content,
                    reason="Macro preprocessing only; inactive directives are inventoried, not executed model commands."))
    data_check = "not supplied"
    data_hashes: dict[str, str] = {}
    from ._binding import ObservationBinding
    if isinstance(data, ObservationBinding) and parser:
        try:
            bound = data
            named = [s for s in statements if s.name == "estimation" and s.category == "command"]
            data = bound.resolve(named, parser.varobs)
            data_hashes = {"observations:" + bound.name: bound.sha256}
        except ValueError as exc:
            data_check = str(exc)
            issues.append(ModIssue("DATA_SCHEMA", "requires caller input", data_check,
                                   "Match the datafile and varobs declarations exactly."))
            data = None
    def _has_blocking(items: list[ModIssue]) -> bool:
        return any(i.status != "info" for i in items)

    if isinstance(data, str):
        data = Path(data)
    if matches and parser and isinstance(data, Path) and irf_targets and not _has_blocking(issues):
        try:
            irf_targets, data_hashes = irf_targets.bind(data, parser.external_dir or source_dir)
            data_check = "IRF targets and weights checked"
        except ValueError as exc:
            data_check = str(exc)
            issues.append(ModIssue("DATA_SCHEMA", "requires caller input", data_check,
                                   "Check the IRF data directory, slices and weights."))
    elif isinstance(data, Path) and parser and not _has_blocking(issues):
        from ._ordered_datafile import _read_estimation_data
        try:
            if data.is_file():
                est_stmt = next((s for s in statements if s.name in {"estimation", "calib_smoother"} and s.category == "command"), None)
                s_opts = dict(est_stmt.effective_options) if est_stmt is not None else {}
                data, digest_label = _read_estimation_data(
                    s_opts,
                    mod_path=None if source == "<text>" else Path(source),
                    data=data,
                    varobs=parser.varobs,
                )
                data_hashes = {str(digest_label): hashlib.sha256(Path(digest_label).read_bytes()).hexdigest()} if Path(str(digest_label)).is_file() else {}
            else:
                data, data_hashes = _read_estimation_data(
                    data, Path(base_dir) if base_dir is not None else source_dir, statements, parser.varobs
                )
        except ValueError as exc:
            data_check = str(exc)
            issues.append(ModIssue("DATA_SCHEMA", "requires caller input", data_check,
                                   "Select a data directory containing the declared CSV, literal .m or numeric MAT file."))
            data = None
    if isinstance(data, Mapping) and not isinstance(data, pd.DataFrame) and parser:
        from ._ordered_datafile import DataSchemaError, _read_estimation_data
        try:
            frames_checked = []
            for command in statements:
                if command.name in {"estimation", "calib_smoother"} and command.category == "command":
                    df_item, _ = _read_estimation_data(
                        command.effective_options,
                        mod_path=None if source == "<text>" else Path(source),
                        data=data,
                        varobs=parser.varobs,
                    )
                    frames_checked.append((command, df_item))
            if not frames_checked and len(data) == 1:
                only_val = next(iter(data.values()))
                if not isinstance(only_val, pd.DataFrame):
                    raise DataSchemaError("data mapping values must be pandas DataFrames")
                err = _data_schema_error(only_val, parser.variables, parser.varobs)
                if err:
                    raise DataSchemaError(err)
            for command, df_item in frames_checked:
                err = _data_schema_error(df_item, parser.variables, parser.varobs)
                if err:
                    raise DataSchemaError(err)
                if command.name == "estimation" and command.effective_options and not _has_blocking(issues):
                    from ._ordered_estimation import _sample
                    _sample(df_item, parser.varobs, command.effective_options)
            data_check = "schema checked; likelihood not evaluated"
        except ValueError as exc:
            data_check = str(exc)
            issues.append(ModIssue("DATA_SCHEMA", "requires caller input", data_check,
                                   "Supply a Mapping[str, pd.DataFrame] matching declared datafile and varobs."))
    elif data is not None and parser and not isinstance(data, Path):
        # Estimation inspects exactly the selected rows. Earlier smoothers
        # and decompositions retain their own full-frame preflight contract.
        only_likelihood = estimates and not _has_blocking(issues) and not any(
            s.name in {"calib_smoother", "shock_decomposition"} for s in statements
        )
        error = None if only_likelihood else _data_schema_error(data, parser.variables, parser.varobs)
        if not error and estimates:
            from ._ordered_estimation import _sample

            for command in statements:
                if command.name == "estimation" and command.effective_options and not _has_blocking(issues):
                    try:
                        _sample(data, parser.varobs, command.effective_options)
                    except ValueError as exc:
                        error = str(exc)
        data_check = error or "schema checked; likelihood not evaluated"
        if error:
            issues.append(ModIssue("DATA_SCHEMA", "requires caller input", error,
                "Supply a numeric DataFrame with the declared observable columns."))
    report_plan = None
    if report_tail and parser and coverage == "complete":
        from ._reporting import ReportPlan
        line = expanded.count("\n") + 1
        col = len(expanded.rsplit("\n", 1)[-1]) + 1
        loc, _ = _span(dict(line=line, col=col, end_line=line, end_col=col+22),
                       expanded + report_tail, trace)
        commands = [s for s in statements if s.category == "command"]
        try:
            if not commands or commands[-1].name != "stoch_simul" or not commands[-1].effective_options:
                raise ValueError("Report must follow an ordered stoch_simul command")
            report_plan = ReportPlan(report_tail, commands[-1], parser.variables, parser.shocks)
        except (ValueError, KeyError, TypeError) as exc:
            issues.append(ModIssue("REPORT_FORMAT", "unsupported", str(exc),
                "Use dated quarterly IRFs, graph and table sections, write() and compile().", loc))
        statements.append(ModStatement(len(statements), "report", "report",
            "supported" if report_plan else "unsupported", loc, report_tail.strip(),
            preserves_invocation=True))
    report = ModInspectionReport(
        trace.hashes() | data_hashes,
        entry_point, ordered, coverage, declarations, tuple(statements), tuple(issues), data_check=data_check,
        defines=dict(defines or {}) if coverage == 'complete' else {})
    # Internal immutable source snapshot: ordered loading consumes exactly the
    # text that was inspected, even if an included file subsequently changes.
    object.__setattr__(report, "_expanded_source", expanded)
    if parser:
        object.__setattr__(report, "_model_symbols", tuple(parser.variables) + tuple(parser.parameters)
                           + tuple(parser.shocks))
    object.__setattr__(report, "_varobs", tuple(parser.varobs or ()) if parser else ())
    object.__setattr__(report, "_report_plan", report_plan)
    object.__setattr__(report, "_steady_file", sidecar)
    object.__setattr__(report, "_irf_targets", irf_targets)
    return report

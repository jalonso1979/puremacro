"""Ordered Dynare heterogeneity commands. A restricted data grammar supplies grids."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from ._heterogeneity_expr import Equation, Expression, equation, expression
from ._results import DynareCommandInvocation, DynareCommandResults
from .inspection import ModInspectionReport, ModIssue, ModStatement, _span

_ID = r"[A-Za-z][A-Za-z0-9_]*"
_COMPUTE = "heterogeneity_compute_steady_state"
_LOAD = "heterogeneity_load_steady_state"
_SOLVE = "heterogeneity_solve"
_SIM = "heterogeneity_simulate"
_SIDECAR_EXTENSIONS = (".mat", ".npz", ".json")
_DEFAULTS: dict[str, dict[str, Any]] = {
    _LOAD: {"filename": None, "variable": "steady_state"},
    _COMPUTE: {
        "variable": None,
        "calibration_target_equations": (),
        "time_iteration_tol": 1.0e-10,
        "time_iteration_max_iter": 1000,
        "time_iteration_early_stopping": 0,
        "time_iteration_solver_tolf": 1.0e-11,
        "time_iteration_solver_tolx": 1.0e-13,
        "time_iteration_solver_stop_on_error": True,
    },
    _SOLVE: {"truncation_horizon": 300},
    _SIM: {"irf": 40, "periods": 0, "relative_irf": False},
}


def _clean(text: str) -> str:
    return re.sub(r"/\*.*?\*/|(?://|%)[^\n]*", lambda m: re.sub(r"[^\n]", " ", m[0]), text, flags=re.S)


def is_heterogeneous(expanded: str) -> bool:
    return bool(re.search(r"(?:^|;)\s*heterogeneity_dimension\b", _clean(expanded), re.I))


# Match complete declarations so a quoted ')' stays inside the label and
# malformed attributes cannot disappear during metadata removal.
_ATTRIBUTE = rf"""{_ID}\s*=\s*(?:'(?:[^']|'')*'|"(?:[^"]|"")*")"""
_DECLARED_NAME = re.compile(
    rf"({_ID})(?:\s*\$[^$]*\$)?"
    rf"(?:\s*\(\s*{_ATTRIBUTE}(?:\s*,\s*{_ATTRIBUTE})*\s*\))?"
    r"(?:$|(?:\s*,\s*|\s+)(?=[A-Za-z]))"
)


def _names(text: str) -> list[str]:
    names = []
    pos = 0
    while pos < len(text):
        match = _DECLARED_NAME.match(text, pos)
        if not match:
            raise ValueError(f"Expected a declared identifier near {text[pos:]!r}")
        names.append(match[1])
        pos = match.end()
    if not names:
        raise ValueError("Expected at least one declared identifier")
    return names


def _labels(text: str) -> tuple[str, ...]:
    if not re.fullmatch(r"\s*'[^']+'(?:\s*,\s*'[^']+')*\s*", text):
        raise ValueError("Expected a comma-separated list of quoted labels")
    return tuple(re.findall("'([^']+)'", text))


def _clean_filename_token(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        val = val[1:-1].strip()
    for ext in _SIDECAR_EXTENSIONS:
        if val.lower().endswith(ext):
            val = val[: -len(ext)]
            break
    if not re.fullmatch(_ID, val):
        raise ValueError(f"Expected a simple filename stem, got {raw!r}")
    return val


def _options(command: str, text: str | None) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if text:
        for arg in re.split(r",(?=[^\]]*(?:\[|$))", text):
            key, equal, value = arg.partition("=")
            key, value = key.strip(), value.strip()
            if key not in _DEFAULTS[command] or key in options:
                raise ValueError(f"Unknown or duplicate {command} option {key}")
            if key == "calibration_target_equations" and value.startswith("[") and value.endswith("]"):
                options[key] = _labels(value[1:-1])
            elif key == "filename":
                options[key] = _clean_filename_token(value)
            elif key == "variable" and re.fullmatch(_ID, value):
                options[key] = value
            elif key in {"time_iteration_solver_stop_on_error", "relative_irf"} and not equal:
                options[key] = True
            elif (
                key in {"irf", "periods", "truncation_horizon", "time_iteration_max_iter"} and value.isdigit()
            ):
                options[key] = int(value)
            elif key in {"time_iteration_tol", "time_iteration_solver_tolf", "time_iteration_solver_tolx"}:
                v = float(value)
                if not 0 < v < 1:
                    raise ValueError(f"Invalid {key} tolerance")
                options[key] = v
            elif key == "time_iteration_early_stopping" and value == "0":
                options[key] = 0
            else:
                raise ValueError(f"Unsupported value for {command} option {key}")
    if command == _COMPUTE and not 1 <= options.get("time_iteration_max_iter", 1000) <= 100_000:
        raise ValueError("time_iteration_max_iter must be between 1 and 100000")
    if command == _LOAD and "filename" not in options:
        raise ValueError("Specify a simple filename stem for the steady-state sidecar")
    if command == _COMPUTE and "variable" not in options:
        raise ValueError("Specify variable containing the initial guess")
    return options


_LOAD_STMT_RE = re.compile(
    r"^load(?:\s*\(\s*(['\"]?[^'\");]+['\"]?)\s*\)|\s+(['\"]?[^'\";\s]+['\"]?))\s*$"
)
_STR_VAR_ASSIGN_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)\s*=\s*'([^']+)'\s*$")


@dataclass
class Program:
    dimension: str = ""
    variables: list[str] = field(default_factory=list)
    shocks: list[str] = field(default_factory=list)
    parameters: list[str] = field(default_factory=list)
    controls: list[str] = field(default_factory=list)
    innovations: list[str] = field(default_factory=list)
    household: list[Equation] = field(default_factory=list)
    aggregate: list[Equation] = field(default_factory=list)
    terms: list[Expression] = field(default_factory=list)
    assignments: list[tuple[tuple[str, ...], Any]] = field(default_factory=list)
    structures: set[str] = field(default_factory=set)
    free_parameters: tuple[str, ...] = ()
    levels: dict[str, float] = field(default_factory=dict)
    news: list[tuple[str, int, int, float]] = field(default_factory=list)
    states: list[str] = field(default_factory=list)
    sums: list[str] = field(default_factory=list)
    targets: list[int] = field(default_factory=list)
    external_loads: list[str] = field(default_factory=list)
    string_bindings: dict[str, str] = field(default_factory=dict)
    host_scripts: list[tuple[int, int, str]] = field(default_factory=list)

    def supports_horizon(self, horizon: int) -> bool:
        return 0 < horizon <= 1000 and horizon * (len(self.variables) + len(self.shocks)) <= 9000

    def _assign(self, stmt: str, verbatim: bool) -> None:
        m_load = _LOAD_STMT_RE.match(stmt)
        if m_load:
            raw_arg = (m_load.group(1) or m_load.group(2) or "").strip()
            if raw_arg in self.string_bindings:
                raw_arg = self.string_bindings[raw_arg]
            stem = _clean_filename_token(raw_arg)
            if stem not in self.external_loads:
                self.external_loads.append(stem)
            return

        m_str = _STR_VAR_ASSIGN_RE.match(stmt)
        if m_str and m_str.group(1) not in (
            self.variables + self.shocks + self.controls + self.innovations
        ):
            self.string_bindings[m_str.group(1)] = m_str.group(2)
            if m_str.group(2).lower().endswith(_SIDECAR_EXTENSIONS):
                try:
                    stem = _clean_filename_token(m_str.group(2))
                    if stem not in self.external_loads:
                        self.external_loads.append(stem)
                except ValueError:
                    pass
            return

        target, eq, value = stmt.partition("=")
        target, value = target.strip(), value.strip()
        is_helper_ident = (
            bool(eq)
            and not verbatim
            and bool(re.fullmatch(_ID, target))
            and target not in (self.variables + self.shocks + self.controls + self.innovations)
        )
        if not eq or (not verbatim and target not in self.parameters and not is_helper_ident):
            raise ValueError(f"Expected numeric parameter or grid assignment: {stmt}")
        if verbatim and re.fullmatch(r"\[\s*(?:\w+|~)\s*,\s*(?:\w+|~)\s*,\s*(?:\w+|~)\s*\]", target):
            if not re.match(r"rouwenhorst\s*\(", value):
                raise ValueError("Only rouwenhorst can supply multiple assignment outputs")
            names = tuple(x.strip() for x in target[1:-1].split(","))
        elif re.fullmatch(_ID, target):
            names = (target,)
        else:
            root, _, tail = target.partition(".")
            if not (
                verbatim
                and root in self.structures
                and re.fullmatch(
                    r"(?:agg|shocks\.(?:grids|Pi)|pol\.(?:grids|values))\.\w+|pol\.order"
                    r"|free_parameters\.\w+\.(?:initial_guess|lower_bound|upper_bound)",
                    tail,
                )
            ):
                raise ValueError(f"Unknown initial-guess field or assignment: {target}")
            names = (target,)
        overwritten = self.structures.intersection(names)
        if overwritten:
            raise ValueError(f"Cannot reassign initial-guess structure {sorted(overwritten)}")
        if verbatim and value == "struct":
            if not re.fullmatch(_ID, target):
                raise ValueError("Expected a simple identifier for the initial-guess structure")
            self.structures.add(target)
            expr: Any = value
        elif target.endswith(".pol.order") and value.startswith("{") and value.endswith("}"):
            expr = _labels(value[1:-1])
        else:
            expr = expression(value, grid=True)
            available = {n for names0, _ in self.assignments for n in names0}
            if self.external_loads:
                available |= set(self.parameters)
            if expr.names - available:
                if self.external_loads:
                    # Workspace symbols loaded from external calibration sidecar
                    available |= expr.names
                else:
                    raise ValueError(f"Unassigned inputs {sorted(expr.names - available)} in {stmt}")
        self.assignments.append((names, expr))

    def initialize(self, external_env: Mapping[str, Any] | None = None) -> dict[str, Any]:
        env = dict(external_env or {})
        for names, expr in self.assignments:
            value = expr.value(env) if isinstance(expr, Expression) else expr
            for name, val in zip(names, value if len(names) > 1 else (value,), strict=True):
                if name != "~":
                    env[name] = val
        return env

    def parse(self, source: str, record: Any) -> None:
        block, shock, dates = "", None, None
        commands: list[tuple[str, dict[str, Any]]] = []
        clean = _clean(source)
        stripped = clean.rstrip()
        if stripped and not stripped.endswith(";"):
            last_semi = clean.rfind(";")
            if last_semi >= 0 and commands or (last_semi >= 0 and "heterogeneity_" in clean[:last_semi]):
                tail_start = last_semi + 1
                tail_text = clean[tail_start:].strip()
                if tail_text:
                    self.host_scripts.append((tail_start, len(clean), tail_text))
                clean = clean[: last_semi + 1]
            else:
                raise ValueError("Expected a trailing semicolon")

        for match in re.finditer(r"\s*([^;]*?);", clean):
            stmt = match[1].strip()
            if not stmt:
                continue
            if block:
                if stmt == "end":
                    if shock is not None:
                        raise ValueError("Incomplete shocks block")
                    block = ""
                elif block == "host_skip":
                    continue
                elif block == "verbatim":
                    m_load = _LOAD_STMT_RE.match(stmt)
                    if m_load:
                        self._assign(stmt, True)
                    else:
                        self._assign(stmt, True)
                elif block == "shocks":
                    parts = stmt.split(maxsplit=1)
                    if len(parts) != 2:
                        raise ValueError(f"Unsupported shock declaration {stmt}")
                    kind, spec = parts
                    if kind == "var" and shock is None and spec in self.shocks:
                        shock = spec
                    elif kind == "stderr" and shock and dates is None and shock not in self.levels:
                        self.levels[shock] = float(spec)
                        shock = None
                    elif kind == "periods" and shock and dates is None and re.fullmatch(r"\d+(:\d+)?", spec):
                        dates = [int(s) for s in spec.split(":")]
                    elif kind == "values" and shock and dates:
                        self.news.append((shock, dates[0], dates[-1], float(spec)))
                        shock, dates = None, None
                    else:
                        raise ValueError(f"Unsupported shock declaration {stmt}")
                else:
                    getattr(self, block).append(equation(stmt, self, block == "household"))
                continue
            m = re.fullmatch(
                r"(model|var|varexo|parameters)\b(?:\s*\(\s*heterogeneity\s*=\s*(\w+)\s*\))?\s*(.*)",
                stmt,
                re.S,
            )
            cmd = re.fullmatch(r"(heterogeneity_\w+)(?:\s*\((.*)\))?", stmt, re.S)
            if cmd and cmd[1] in _DEFAULTS:
                opts = _options(cmd[1], cmd[2])
                commands.append((cmd[1], _DEFAULTS[cmd[1]] | opts))
                record(cmd[1], opts, match.start(1), match.end())
            elif commands:
                if re.match(r"^(?:if|for|while|try|switch)\b", stmt):
                    block = "host_skip"
                self.host_scripts.append((match.start(1), match.end(), stmt))
            elif stmt in ("shocks", "verbatim"):
                block = stmt
            elif re.fullmatch(r"heterogeneity_dimension\s+" + _ID, stmt):
                if self.dimension:
                    raise ValueError("Only one heterogeneity dimension is supported")
                self.dimension = stmt.split()[1]
            elif m:
                kind, dim, body = m.groups()
                if dim and (dim != self.dimension or kind == "parameters"):
                    raise ValueError(f"Unexpected heterogeneity dimension {dim}")
                if kind == "model" and not body:
                    block = "household" if dim else "aggregate"
                elif kind != "model":
                    key = {
                        "parameters": "parameters",
                        "var": "controls" if dim else "variables",
                        "varexo": "innovations" if dim else "shocks",
                    }[kind]
                    getattr(self, key).extend(_names(body))
                else:
                    raise ValueError(f"Unsupported model options {body}")
            else:
                self._assign(stmt, False)
        if block and block != "host_skip":
            raise ValueError(f"Missing end in {block}")
        self._validate(commands)

    def _validate(self, commands: list[tuple[str, dict[str, Any]]]) -> None:
        all_names = self.variables + self.shocks + self.parameters + self.controls + self.innovations
        if len(set(all_names)) != len(all_names):
            raise ValueError("Duplicate variable, parameter or shock name")
        bounded = [eq.bound[0] for eq in self.household if eq.bound]
        if len(set(bounded)) != len(bounded):
            raise ValueError("A household variable may have only one lower-bound equation")
        if len(self.innovations) < 1 or not self.controls or not self.variables:
            raise ValueError("One Markov shock, household and aggregate variables required")
        if len(self.innovations) != 1 and not self.external_loads:
            raise ValueError("One Markov shock, household and aggregate variables required")
        if len(self.controls) != len(self.household) or len(self.variables) != len(self.aggregate):
            raise ValueError("Each model must have as many equations as endogenous variables")
        refs = {prefix + name for name in self.variables + self.shocks for prefix in ("", "-", "+")}
        params = set(self.parameters)
        h = set().union(*(eq.expr.names for eq in self.household))
        a = set().union(*(eq.expr.names for eq in self.aggregate))
        self.states = [n for n in self.controls if "-" + n in h]
        self.sums = [n for n in self.controls if "@" + n in a]
        if not (1 <= len(self.states) <= 2) or not self.sums:
            raise ValueError("One or two lagged household states and SUM(variable) are required")
        unknown = (a - refs - params - {"@" + n for n in self.sums}) | (
            h
            - refs
            - params
            - set(self.controls + self.innovations)
            - {"-" + n for n in self.states}
            - {f"?{i}" for i in range(len(self.terms))}
        )
        if unknown:
            raise ValueError(f"Undeclared or unsupported variables and timing: {sorted(unknown)}")
        if (
            not commands
            or commands[0][0] not in {_COMPUTE, _LOAD}
            or [x[0] for x in commands[1:]] not in ([], [_SOLVE], [_SOLVE, _SIM])
        ):
            if not (self.external_loads and commands):
                raise ValueError("Expected a steady state command, optionally followed by solve then simulate")
        assigned = {n for names, _ in self.assignments for n in names}
        if self.external_loads:
            assigned |= params
        if commands and commands[0][0] == _COMPUTE and not self.external_loads:
            opts = commands[0][1]
            root = opts["variable"] + "."
            fields = {
                name[len(root) :] for names, _ in self.assignments for name in names if name.startswith(root)
            }
            free = [k for k in fields if k.endswith(".initial_guess")]
            if not fields or not all(key.split(".")[1] in self.parameters for key in free):
                raise ValueError("Missing initial guess or undeclared free parameters")
            e = self.innovations[0]
            required = {"pol.order", "shocks.grids." + e, "shocks.Pi." + e}
            required.update("agg." + name for name in self.variables)
            required.update("pol.grids." + name for name in self.states)
            required.update("pol.values." + name for name in self.controls)
            if required - fields:
                raise ValueError(f"Missing initial guess fields: {sorted(required - fields)}")
            free_names = {k.split(".")[1] for k in free}
            for n in free_names:
                required.update(
                    f"free_parameters.{n}.{key}" for key in ("initial_guess", "lower_bound", "upper_bound")
                )
            if fields - required:
                raise ValueError(f"Unknown initial-guess fields: {sorted(fields - required)}")
            assigned.update(free_names)
            labels = opts["calibration_target_equations"]
            if len(set(labels)) != len(labels):
                raise ValueError("Duplicate calibration target")
            if labels:
                for label in labels:
                    matches = [i for i, eq in enumerate(self.aggregate) if eq.label == label]
                    if len(matches) != 1:
                        raise ValueError(f"Expected exactly one equation named {label!r}")
                    self.targets.append(matches[0])
                self.targets.sort()
            elif free:
                self.targets = [
                    i for i, eq in enumerate(self.aggregate) if any(n.startswith("@") for n in eq.expr.names)
                ]
            if len(self.targets) != len(free):
                raise ValueError("Provide one distinct target equation per free parameter")
            target_refs = h.union(
                *(t.names for t in self.terms), *(self.aggregate[i].expr.names for i in self.targets)
            )
            if free_names - target_refs:
                raise ValueError(f"Unused free parameters in calibration: {sorted(free_names - target_refs)}")
            self.free_parameters = tuple(n for n in self.parameters if n in free_names)
        used_params = params.intersection(h.union(a, *(t.names for t in self.terms)))
        if used_params - assigned:
            raise ValueError(f"Unassigned parameters: {sorted(used_params - assigned)}")
        if len(commands) > 1 and commands[1][0] == _SOLVE:
            T = commands[1][1]["truncation_horizon"]
            if not self.supports_horizon(T):
                raise ValueError("Truncation horizon or aggregate system exceeds the supported size")
            for i, (n, start, stop, _) in enumerate(self.news):
                if any(n == m and max(start, f) <= min(stop, t) for m, f, t, _ in self.news[:i]):
                    raise ValueError(f"Overlapping anticipated shock dates for {n}")
            if self.news and self.levels:
                raise ValueError("Use either stochastic or anticipated shocks")
            if any(not (1 <= start <= stop <= T and np.isfinite(v)) for _, start, stop, v in self.news):
                raise ValueError("Shock dates must be within the truncation horizon and levels finite")
            if any(not (v >= 0 and np.isfinite(v)) for v in self.levels.values()):
                raise ValueError("Standard deviations must be finite and nonnegative")
            if len(commands) == 3 and commands[2][0] == _SIM:
                opts = commands[2][1]
                if self.news and opts != _DEFAULTS[_SIM]:
                    raise ValueError(
                        "Anticipated news shocks are incompatible with stochastic simulation options"
                    )
                if not self.news and opts["irf"] > T:
                    raise ValueError("IRF horizon exceeds truncation horizon")


def _sidecar_bytes(data: Any, stem: str) -> tuple[Path, bytes]:
    if not re.fullmatch(_ID, stem):
        raise ValueError("Use a simple steady-state filename stem")
    if not isinstance(data, Path) or not data.is_dir():
        raise ValueError("Reading a stationary state requires data=Path(directory)")
    root = data.resolve()
    for ext in _SIDECAR_EXTENSIONS:
        candidate = root / f"{stem}{ext}"
        if candidate.exists() or candidate.is_symlink():
            if candidate.is_symlink():
                raise ValueError("Sidecar file must not be a symbolic link")
            path = candidate.resolve(strict=True)
            if path.parent != root or not path.is_file() or path.stat().st_size > 64 * 1024**2:
                raise ValueError("Expected a sidecar file (.mat, .npz, or .json) of at most 64 MiB within the data directory")
            return path, path.read_bytes()
    raise FileNotFoundError(
        f"Expected sidecar '{stem}.mat', '{stem}.npz', or '{stem}.json' within {root}"
    )


def _mat_bytes(data: Any, stem: str) -> tuple[Path, bytes]:
    """Backwards-compatible alias locating `.mat`, `.npz`, or `.json` sidecar bytes."""
    return _sidecar_bytes(data, stem)


def _coerce_json_leaf(key: str, val: Any) -> Any:
    if isinstance(val, list):
        if key.endswith(".order") or key == "order" or (val and all(isinstance(x, str) for x in val)):
            return np.array([str(x) for x in val], dtype=object)
        return np.asarray(val, dtype=float)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return val


def _load_sidecar_mapping(path: Path, payload: bytes, variable: str) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".mat":
        from scipy.io import loadmat

        mat = loadmat(BytesIO(payload), variable_names=[variable], simplify_cells=True)
        if variable not in mat:
            raise ValueError(f"Variable {variable!r} not found in {path.name}")
        return dict(_flatten(mat[variable]))

    if suffix == ".json":
        doc = json.loads(payload.decode("utf-8"))
        if not isinstance(doc, Mapping):
            raise ValueError(f"Expected a JSON object in {path.name}")
        inner = doc[variable] if (variable in doc and isinstance(doc[variable], Mapping)) else doc
        flat_raw = dict(_flatten(dict(inner)))
        return {k: _coerce_json_leaf(k, v) for k, v in flat_raw.items()}

    if suffix == ".npz":
        out: dict[str, Any] = {}
        prefix = f"{variable}."
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            for key in archive.files:
                if key == "__meta__":
                    meta_arr = archive["__meta__"]
                    meta_doc = json.loads(str(meta_arr.item() if meta_arr.ndim == 0 else meta_arr.ravel()[0]))
                    if isinstance(meta_doc, Mapping):
                        for mk, mv in _flatten(dict(meta_doc)):
                            norm_k = mk[len(prefix) :] if mk.startswith(prefix) else mk
                            out[norm_k] = _coerce_json_leaf(norm_k, mv)
                    continue
                arr = archive[key]
                norm_k = key[len(prefix) :] if key.startswith(prefix) else key
                if norm_k.endswith(".order"):
                    out[norm_k] = np.array([str(x) for x in arr.ravel().tolist()], dtype=object)
                elif arr.ndim == 0 and arr.dtype.kind in "iuf":
                    out[norm_k] = float(arr.item())
                else:
                    out[norm_k] = np.asarray(arr, dtype=float)
        if not out:
            raise ValueError(f"Empty steady-state archive {path.name}")
        return out

    raise ValueError(f"Unsupported sidecar format {suffix!r}")


def _load_external_workspace(data: Any, stems: list[str]) -> tuple[dict[str, Any], dict[str, str]]:
    """Load external workspace calibration files (.mat, .npz, .json) when ``data=Path(dir)`` is given."""
    env: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for stem in stems:
        path, payload = _sidecar_bytes(data, stem)
        hashes[str(path)] = hashlib.sha256(payload).hexdigest()
        suffix = path.suffix.lower()
        if suffix == ".mat":
            from scipy.io import loadmat

            mat = loadmat(BytesIO(payload), simplify_cells=True)
            for k, v in mat.items():
                if not k.startswith("__"):
                    if isinstance(v, dict):
                        for fk, fv in _flatten(v, f"{k}."):
                            env[fk] = fv
                    else:
                        env[k] = v
        elif suffix == ".json":
            doc = json.loads(payload.decode("utf-8"))
            if isinstance(doc, Mapping):
                for k, v in doc.items():
                    if isinstance(v, Mapping):
                        for fk, fv in _flatten(dict(v), f"{k}."):
                            env[fk] = _coerce_json_leaf(fk, fv)
                    else:
                        env[k] = _coerce_json_leaf(k, v)
        elif suffix == ".npz":
            with np.load(BytesIO(payload), allow_pickle=False) as archive:
                for k in archive.files:
                    arr = archive[k]
                    env[k] = float(arr.item()) if (arr.ndim == 0 and arr.dtype.kind in "iuf") else arr
    return env, hashes


def inspect_heterogeneity(expanded: str, trace: Any, *, data: Any = None, defines: Any = None) -> ModInspectionReport:
    issues: list[ModIssue] = []
    statements: list[ModStatement] = []
    hashes = trace.hashes()
    program = Program()
    coverage = "complete"
    data_check = "not supplied"

    def record(name: str, opts: dict[str, Any], start: int, end: int) -> None:
        loc, excerpt = _span(
            dict(
                line=expanded.count("\n", 0, start) + 1,
                col=start - expanded.rfind("\n", 0, start),
                end_line=expanded.count("\n", 0, end) + 1,
                end_col=end - expanded.rfind("\n", 0, end),
            ),
            expanded,
            trace,
        )
        stochastic = name == _SIM and opts.get("periods", 0) > 0
        status = "unsupported" if stochastic else "supported"
        statements.append(
            ModStatement(
                len(statements),
                name,
                "command",
                status,
                loc,
                excerpt,
                opts,
                option_status={
                    k: "unsupported" if stochastic and k == "periods" else "supported" for k in opts
                },
                effective_options=_DEFAULTS[name] | opts,
                preserves_invocation=True,
            )
        )
        if stochastic:
            issues.append(
                ModIssue(
                    "HETEROGENEITY_STOCHASTIC_PATH",
                    status,
                    "Generation of random time series is unavailable. The run stops after the sequence solution.",
                    "Use periods=0 for IRFs. The sequence solution also includes a theoretical covariance.",
                    loc,
                    len(statements) - 1,
                )
            )

    try:
        program.parse(expanded, record)
    except (ValueError, OverflowError, RecursionError) as exc:
        coverage = "incomplete"
        issues.append(
            ModIssue(
                "HETEROGENEITY_INPUT",
                "unsupported",
                str(exc),
                "Check the household equations, initial guess and ordered commands.",
            )
        )
    else:
        for start, end, stmt_text in program.host_scripts:
            loc, _ = _span(
                dict(
                    line=expanded.count("\n", 0, start) + 1,
                    col=start - expanded.rfind("\n", 0, start),
                    end_line=expanded.count("\n", 0, end) + 1,
                    end_col=end - expanded.rfind("\n", 0, end),
                ),
                expanded,
                trace,
            )
            issues.append(
                ModIssue(
                    "HOST_SCRIPT",
                    "unsupported",
                    f"Host statement after heterogeneity commands: {stmt_text[:80]}",
                    "Move post-processing or assertions into Python.",
                    loc,
                )
            )

        required_sidecars: list[str] = list(program.external_loads)
        if statements and statements[0].name == _LOAD:
            fn = statements[0].effective_options["filename"]
            if fn not in required_sidecars:
                required_sidecars.append(fn)

        if required_sidecars:
            located_all = True
            for stem in required_sidecars:
                try:
                    path, payload = _sidecar_bytes(data, stem)
                    hashes[str(path)] = hashlib.sha256(payload).hexdigest()
                except (OSError, ValueError) as exc:
                    located_all = False
                    data_check = str(exc)
                    issues.append(
                        ModIssue(
                            "DATA_REQUIRED",
                            "requires caller input",
                            f"External steady-state/calibration sidecar {stem!r}: {data_check}",
                            "Pass data=Path(directory) containing the declared .mat, .npz, or .json sidecar.",
                        )
                    )
            if located_all:
                data_check = "Sidecar file(s) located and hashed"
        elif data is not None:
            issues.append(
                ModIssue(
                    "HETEROGENEITY_DATA",
                    "unsupported",
                    "The initial guess is defined in the model.",
                    "Remove data=.",
                )
            )
    counts = dict(
        variables=len(program.variables),
        parameters=len(program.parameters),
        equations=len(program.aggregate),
        shocks=len(program.shocks),
        household_variables=len(program.controls),
        household_equations=len(program.household),
        markov_shocks=len(program.innovations),
        endogenous_states=len(program.states),
    )
    report = ModInspectionReport(
        hashes,
        "heterogeneity",
        True,
        coverage,
        counts,
        tuple(statements),
        tuple(issues),
        data_check=data_check,
        defines=dict(defines or {}),
    )
    object.__setattr__(report, "_expanded_source", expanded)
    object.__setattr__(report, "_heterogeneity_program", program)
    return report


def _flatten(values: Mapping[str, Any], prefix: str = ""):
    for name, value in values.items():
        key = prefix + str(name)
        if isinstance(value, dict):
            yield from _flatten(value, key + ".")
        else:
            yield key, value


def _steady(program: Program, statement: ModStatement, report: ModInspectionReport, data: Any, refine_steady_state: bool):
    import warnings
    from ._heterogeneity_solver import System

    ext_env: dict[str, Any] = {}
    if program.external_loads:
        ext_env, ext_hashes = _load_external_workspace(data, program.external_loads)
        for p_str, digest in ext_hashes.items():
            if p_str in report.source_hashes and report.source_hashes[p_str] != digest:
                raise ValueError("Calibration sidecar file changed after inspection")

    env = program.initialize(ext_env)
    opts = statement.effective_options
    if statement.name == _LOAD:
        path, payload = _sidecar_bytes(data, opts["filename"])
        if hashlib.sha256(payload).hexdigest() != report.source_hashes[str(path)]:
            raise ValueError("Sidecar file changed after inspection")
        guess = _load_sidecar_mapping(path, payload, opts["variable"])
        if any(k.partition(".")[0] == "free_parameters" for k in guess):
            raise ValueError("A loaded steady-state sidecar cannot specify free_parameters or override calibration")
        if any(k.startswith("d.grids.") for k in guess):
            raise ValueError("Only distributions on the policy grid are supported")
        if "d.order" in guess and list(guess["d.order"]) != list(guess["pol.order"]):
            raise ValueError("Use the same ordering for distribution and policy grids")
        system = System(program, env, guess)
        for name, value in system.params.items():
            declared = guess.get("params." + name, value)
            if not np.isclose(declared, value, atol=1.0e-12, rtol=1.0e-11):
                raise ValueError(f"Loaded parameter {name} differs from its declaration")
        d = system._grid(guess["d.hist"])
        if np.min(d) < 0 or abs(d.sum() - 1) > 1.0e-8:
            raise ValueError("Expected a nonnegative, normalized stationary histogram")
        if any(np.min(system.x[:, j]) < bound - 1.0e-10 for j, bound in system.bounds.values()):
            raise ValueError("Loaded policy violates a declared lower bound")
        state = system.stats(d, ())
        if not np.isfinite(state.scaled_household_residual) or state.scaled_household_residual > 0.01:
            raise ValueError(
                f"Loaded policies have scaled household residual {state.scaled_household_residual:g}"
            )
        if state.household_residual > 1.0e-6 and not refine_steady_state:
            warnings.warn(
                "Linearization uses the supplied approximate policies. "
                f"Maximum household residual {state.household_residual:.6g} "
                f"(scaled {state.scaled_household_residual:.6g}).",
                RuntimeWarning,
                stacklevel=3,
            )
    else:
        prefix = opts["variable"] + "."
        guess = {k[len(prefix) :]: v for k, v in env.items() if k.startswith(prefix)}
        system = System(program, env, guess)
        state = system.compute(guess, opts)
    if (
        not np.isfinite(
            [state.aggregate_residual, state.distribution_residual, state.household_residual]
        ).all()
        or state.aggregate_residual > 1.0e-7
        or state.distribution_residual > 1.0e-8
    ):
        raise ValueError(
            f"Invalid equilibrium. Aggregate residual {state.aggregate_residual:g}, "
            f"stationarity residual {state.distribution_residual:g}"
        )
    return system, state


@dataclass(frozen=True)
class HeterogeneityResults(DynareCommandResults):
    """Ordered command results including grid-level household policies."""

    stationary: Any = None
    loaded_stationary: Any = None
    solution: Any = None
    simulation: Any = None
    omissions: tuple[str, ...] = ()


def run_heterogeneity(
    report: ModInspectionReport,
    *,
    data: Any = None,
    params: Any = None,
    sigma: Any = None,
    theoretical_only: bool = False,
    refine_steady_state: bool = False,
) -> HeterogeneityResults:
    from ._heterogeneity_solver import responses, solve
    from ._mod_execution import ModCompatibilityError, ModExecutionError

    if report.coverage != "complete" or any(
        issue.code != "HETEROGENEITY_STOCHASTIC_PATH" for issue in report.issues
    ):
        raise ModCompatibilityError(report)
    if params or sigma is not None:
        raise ValueError("Set parameters and shock variances in the heterogeneous program")
    if refine_steady_state and report.statements[0].name != _LOAD:
        raise ValueError("refine_steady_state requires heterogeneity_load_steady_state and a sidecar file")
    program: Any = getattr(report, "_heterogeneity_program")
    fingerprint = hashlib.sha256(
        json.dumps(
            [report.source_hashes, report.defines, theoretical_only, refine_steady_state], sort_keys=True
        ).encode()
    ).hexdigest()
    invocations: list[DynareCommandInvocation] = []
    omissions: list[str] = []
    loaded = state = solution = simulation = None

    def results() -> HeterogeneityResults:
        return HeterogeneityResults(
            commands_executed=tuple(i.command for i in invocations if i.status == "success"),
            invocations=tuple(invocations),
            steady=None if state is None else pd.Series(state.aggregate),
            stationary=state,
            loaded_stationary=loaded,
            solution=solution,
            simulation=simulation,
            omissions=tuple(omissions),
        )

    for statement in report.statements:
        name, opts = statement.name, statement.effective_options
        common: dict[str, Any] = dict(
            index=statement.index,
            command=name,
            source=statement.location,
            requested_variables=(),
            explicit_options=statement.options,
            effective_options=opts,
            input_fingerprint=fingerprint,
        )
        status = "success"
        try:
            if name in {_LOAD, _COMPUTE}:
                system, candidate = _steady(program, statement, report, data, refine_steady_state)
                if name == _LOAD:
                    loaded = candidate
                if refine_steady_state:
                    common["effective_options"] = dict(opts, refine_steady_state=True)
                    candidate = system.refine(candidate)
                state = outcome = candidate
            elif name == _SOLVE:
                solution = outcome = solve(system, state, opts["truncation_horizon"])
            else:
                if opts["periods"] and not theoretical_only:
                    raise ValueError(
                        "Random time series unavailable. Access completed results via "
                        "exception.results, or use periods=0 for IRFs."
                    )
                if opts["periods"]:
                    status = "partial"
                    omissions.append(f"heterogeneity_simulate omitted {opts['periods']} random periods")
                    opts = dict(opts, periods=0)
                    common["effective_options"] = opts
                simulation = outcome = responses(program, state, solution, opts)
            invocations.append(
                DynareCommandInvocation(**common, status=status, result=outcome, selected_result=outcome)
            )
        except Exception as exc:
            invocations.append(DynareCommandInvocation(**common, status="failed", error=str(exc)))
            raise ModExecutionError(
                f"{statement.location.source}:{statement.location.line}: {name} failed: {exc}",
                results(),
                report,
            ) from exc
    return results()

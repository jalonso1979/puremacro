"""Zero-dependency stdio JSON-RPC 2.0 MCP server and tool registry for puremacro.

Exposes bounded, read-only computational workflows over the Model Context
Protocol (MCP) using either newline-delimited JSON or ``Content-Length``
framing on ``stdin``/``stdout`` (``python -m puremacro.mcp_server``).

Pyodide import invariant: module top-level imports are strictly Python stdlib;
all ``puremacro.*``, ``numpy``, and ``pandas`` imports happen lazily inside tool
handlers and serialization helpers.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import copy
import dataclasses
from datetime import date, datetime
import io
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import sys
from types import MappingProxyType
from typing import Any, BinaryIO, TextIO

MCP_PROTOCOL_VERSION = "2024-11-05"
_SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")

_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
_MAX_FILE_BYTES = 16 * 1024 * 1024
_MAX_TABLE_ROWS = 50_000
_MAX_TABLE_COLS = 200
_MAX_HORIZON = 120
_MAX_HANK_NA = 150
_MAX_MOMENT_DIM = 64
_MAX_GRID_NODES = 250
_MAX_LAGS = 40
_MAX_GRID_SPECS = 64
_MAX_TARIFF_SCENARIOS = 16
_MAX_COMPOSITE_DEPTH = 5
_MAX_TARIFF_RATE_PREVIEW = 500
_MAX_VAR_VARS = 16
_MAX_VAR_LAGS = 24
_MAX_SCENARIO_CONDITIONS = 200

_DATA_EXTENSIONS = frozenset({".csv", ".json", ".npz"})
_PMZ_EXTENSIONS = frozenset({".csv", ".json", ".npz", ".pmz"})
_STUDY_EXTENSIONS = frozenset({".pmstudy"})
_DB_EXTENSIONS = frozenset({".db", ".sqlite", ".sqlite3"})
_MOD_EXTENSIONS = frozenset({".mod", ".pm"})
_MAX_MOD_TEXT_BYTES = 512 * 1024
_MAX_DP_SIM_PERIODS = 500
_MAX_BIN_COLS = 20
_MAX_STUDY_SPECS = 16
_MAX_STRUCT_PARAMS = 16
_MAX_STRUCT_NFEV = 200


class UnknownToolError(KeyError, ValueError):
    """Raised when an unknown MCP tool name is requested."""

    def __str__(self) -> str:
        return ValueError.__str__(self)


class UnknownResourceError(KeyError, ValueError):
    """Raised when an unknown MCP resource URI is requested."""

    def __str__(self) -> str:
        return ValueError.__str__(self)


class UnknownPromptError(KeyError, ValueError):
    """Raised when an unknown MCP prompt name is requested."""

    def __str__(self) -> str:
        return ValueError.__str__(self)


def _puremacro_version() -> str:
    import puremacro

    return str(puremacro.__version__)


def _to_json_safe(value: Any) -> Any:
    """Recursively convert Python, NumPy, pandas, and dataclass values to JSON-safe types."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json_safe(v) for v in value]

    # Lazy check for numpy / pandas / dataclasses only on non-builtin objects.
    import numpy as np
    import pandas as pd

    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, np.ndarray):
        return _to_json_safe(value.tolist())
    if isinstance(value, (pd.Timestamp, pd.Period, pd.Timedelta)):
        return None if pd.isna(value) else str(value)
    if isinstance(value, pd.DataFrame):
        df = value
        has_named_index = not (isinstance(df.index, pd.RangeIndex) and df.index.name is None)
        if has_named_index:
            col_set = {str(c) for c in df.columns}
            idx_names = [n for n in df.index.names]
            if all(n is not None and str(n) not in col_set for n in idx_names):
                df = df.reset_index()
        records = df.to_dict(orient="records")
        return [_to_json_safe(rec) for rec in records]
    if isinstance(value, pd.Series):
        return [_to_json_safe(v) for v in value.tolist()]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _to_json_safe(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    return str(value)


def _json_dumps(payload: Any) -> str:
    return json.dumps(_to_json_safe(payload), allow_nan=False)


def _resolve_allowed_root(allowed_root: str | os.PathLike[str] | None) -> Path | None:
    raw = allowed_root
    if raw is None:
        env_val = os.environ.get("PUREMACRO_MCP_ALLOWED_ROOT", "").strip()
        if not env_val:
            return None
        raw = env_val
    root = Path(raw).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"allowed_root must be an existing directory, got {str(raw)!r}")
    return root


def _resolve_allowed_path(
    raw_path: Any,
    *,
    allowed_root: Path | None,
    allowed_extensions: frozenset[str],
    param_name: str = "data_path",
) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{param_name} must be a non-empty string path")
    if "\x00" in raw_path:
        raise ValueError(f"{param_name} contains an invalid NUL byte")
    if allowed_root is None:
        raise PermissionError(
            f"{param_name} requires an explicit allowed_root (--allowed-root or PUREMACRO_MCP_ALLOWED_ROOT)"
        )
    rel_or_abs = Path(raw_path).expanduser()
    candidate = (rel_or_abs if rel_or_abs.is_absolute() else (allowed_root / rel_or_abs)).resolve()
    if not candidate.is_relative_to(allowed_root):
        raise PermissionError(f"{param_name} {raw_path!r} escapes allowed_root {str(allowed_root)!r}")
    if not candidate.exists() or not candidate.is_file():
        raise FileNotFoundError(f"{param_name} {raw_path!r} does not exist or is not a regular file")
    suffix = candidate.suffix.lower()
    if suffix not in allowed_extensions:
        raise ValueError(
            f"{param_name} extension {suffix!r} not permitted; allowed: {sorted(allowed_extensions)}"
        )
    if candidate.stat().st_size > _MAX_FILE_BYTES:
        raise ValueError(
            f"{param_name} exceeds maximum allowed size of {_MAX_FILE_BYTES} bytes"
        )
    return candidate


def _read_json_file(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc


def _frame_from_tabular_payload(payload: Any, *, source_name: str = "data") -> Any:
    import pandas as pd

    if isinstance(payload, list):
        if not payload:
            raise ValueError(f"{source_name} rows list must be non-empty")
        if len(payload) > _MAX_TABLE_ROWS:
            raise ValueError(f"{source_name} exceeds maximum of {_MAX_TABLE_ROWS} rows")
        if not all(isinstance(row, Mapping) for row in payload):
            raise ValueError(f"{source_name} rows must be JSON objects")
        df = pd.DataFrame(payload)
    elif isinstance(payload, Mapping):
        if "rows" in payload and len(payload) == 1:
            return _frame_from_tabular_payload(payload["rows"], source_name=source_name)
        if "columns" in payload and len(payload) == 1:
            return _frame_from_tabular_payload(payload["columns"], source_name=source_name)
        if not payload:
            raise ValueError(f"{source_name} columns mapping must be non-empty")
        lengths: set[int] = set()
        for col, vals in payload.items():
            if not isinstance(col, str) or not col:
                raise ValueError(f"{source_name} column names must be non-empty strings")
            if isinstance(vals, (str, bytes)) or not isinstance(vals, Sequence):
                raise ValueError(f"{source_name} column {col!r} must be a sequence")
            lengths.add(len(vals))
        if len(lengths) != 1:
            raise ValueError(f"{source_name} columns must all have equal length")
        n_rows = next(iter(lengths))
        if n_rows == 0:
            raise ValueError(f"{source_name} must contain at least one row")
        if n_rows > _MAX_TABLE_ROWS:
            raise ValueError(f"{source_name} exceeds maximum of {_MAX_TABLE_ROWS} rows")
        df = pd.DataFrame(dict(payload))
    else:
        raise ValueError(f"{source_name} must be a list of row objects or a column mapping")

    if df.empty:
        raise ValueError(f"{source_name} produced an empty DataFrame")
    if len(df) > _MAX_TABLE_ROWS:
        raise ValueError(f"{source_name} exceeds maximum of {_MAX_TABLE_ROWS} rows")
    if len(df.columns) > _MAX_TABLE_COLS:
        raise ValueError(f"{source_name} exceeds maximum of {_MAX_TABLE_COLS} columns")
    if not df.columns.is_unique:
        raise ValueError(f"{source_name} contains duplicate column names")
    return df


def _read_bounded_csv(path: Path, *, param_name: str = "data_path") -> Any:
    import pandas as pd

    try:
        df = pd.read_csv(path, nrows=_MAX_TABLE_ROWS + 1)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{param_name} CSV file is empty") from exc
    if len(df) > _MAX_TABLE_ROWS:
        raise ValueError(f"{param_name} exceeds maximum of {_MAX_TABLE_ROWS} rows")
    if len(df.columns) > _MAX_TABLE_COLS:
        raise ValueError(f"{param_name} exceeds maximum of {_MAX_TABLE_COLS} columns")
    if df.empty:
        raise ValueError(f"{param_name} CSV file is empty")
    return df


def _load_dataframe_from_args(
    args: Mapping[str, Any],
    *,
    allowed_root: Path | None,
) -> Any:
    has_rows = args.get("rows") is not None
    has_columns = args.get("columns") is not None
    has_path = args.get("data_path") is not None
    n_sources = int(has_rows) + int(has_columns) + int(has_path)
    if n_sources == 0:
        raise ValueError("Provide exactly one of 'rows', 'columns', or 'data_path'")
    if n_sources > 1:
        raise ValueError("Pass only one of 'rows', 'columns', or 'data_path'")

    if has_rows:
        return _frame_from_tabular_payload(args["rows"], source_name="rows")
    if has_columns:
        return _frame_from_tabular_payload(args["columns"], source_name="columns")

    path = _resolve_allowed_path(
        args["data_path"],
        allowed_root=allowed_root,
        allowed_extensions=_DATA_EXTENSIONS,
        param_name="data_path",
    )
    if path.suffix.lower() == ".csv":
        return _read_bounded_csv(path, param_name="data_path")
    if path.suffix.lower() == ".npz":
        import numpy as np

        with np.load(path, allow_pickle=False) as archive:
            cols = {
                str(k): np.asarray(archive[k]).ravel().tolist()
                for k in archive.files
                if np.asarray(archive[k]).ndim <= 1
            }
        return _frame_from_tabular_payload(cols, source_name="data_path")

    payload = _read_json_file(path)
    return _frame_from_tabular_payload(payload, source_name="data_path")


def _apply_time_index(df: Any, time_col: str | None) -> Any:
    if time_col is None:
        return df
    if time_col not in df.columns:
        raise ValueError(f"time_col {time_col!r} not found in columns {list(df.columns)}")
    from puremacro.data import _coerce_time_column
    import pandas as pd

    parsed, is_dt = _coerce_time_column(df[time_col])
    if not is_dt:
        raise ValueError(f"time_col {time_col!r} could not be parsed as dates or periods")
    out = df.copy()
    out.index = pd.DatetimeIndex(parsed, name=time_col)
    return out


def _check_json_type(val: Any, schema: Mapping[str, Any], path: str) -> None:
    expected = schema.get("type")
    if isinstance(expected, list):
        if val is None and "null" in expected:
            return
        non_null = [t for t in expected if t != "null"]
        if len(non_null) == 1:
            expected = non_null[0]
        else:
            errors: list[str] = []
            for branch_type in non_null:
                try:
                    _check_json_type(val, {**schema, "type": branch_type}, path)
                    return
                except ValueError as exc:
                    errors.append(str(exc))
            raise ValueError(f"{path}: value did not match allowed types {expected}: {'; '.join(errors)}")

    if val is None:
        if expected == "null":
            return
        raise ValueError(f"{path} must not be null")

    if expected == "string":
        if not isinstance(val, str):
            raise ValueError(f"{path} must be a string, got {type(val).__name__}")
    elif expected == "boolean":
        if not isinstance(val, bool):
            raise ValueError(f"{path} must be a boolean, got {type(val).__name__}")
    elif expected == "integer":
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{path} must be an integer, got {type(val).__name__}")
    elif expected == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{path} must be a finite number, got {val!r}")
    elif expected == "array":
        if not isinstance(val, list):
            raise ValueError(f"{path} must be an array, got {type(val).__name__}")
        if "minItems" in schema and len(val) < int(schema["minItems"]):
            raise ValueError(f"{path} must contain at least {schema['minItems']} items")
        if "maxItems" in schema and len(val) > int(schema["maxItems"]):
            raise ValueError(f"{path} must contain at most {schema['maxItems']} items")
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for idx, item in enumerate(val):
                _check_json_type(item, item_schema, f"{path}[{idx}]")
    elif expected == "object":
        if not isinstance(val, Mapping):
            raise ValueError(f"{path} must be an object, got {type(val).__name__}")
        _validate_object(val, schema, path)

    if "enum" in schema and val not in schema["enum"]:
        raise ValueError(f"{path} must be one of {schema['enum']}, got {val!r}")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if "minimum" in schema and val < schema["minimum"]:
            raise ValueError(f"{path} must be >= {schema['minimum']}, got {val}")
        if "exclusiveMinimum" in schema and val <= schema["exclusiveMinimum"]:
            raise ValueError(f"{path} must be > {schema['exclusiveMinimum']}, got {val}")
        if "maximum" in schema and val > schema["maximum"]:
            raise ValueError(f"{path} must be <= {schema['maximum']}, got {val}")
        if "exclusiveMaximum" in schema and val >= schema["exclusiveMaximum"]:
            raise ValueError(f"{path} must be < {schema['exclusiveMaximum']}, got {val}")


def _validate_object(obj: Mapping[str, Any], schema: Mapping[str, Any], path: str = "arguments") -> None:
    props = schema.get("properties")
    if isinstance(props, Mapping):
        if schema.get("additionalProperties") is False:
            unknown = sorted(str(k) for k in obj.keys() if k not in props)
            if unknown:
                raise ValueError(f"{path} contains unsupported field(s): {unknown}")
        for req_key in schema.get("required", ()):
            if req_key not in obj or obj[req_key] is None:
                raise ValueError(f"{path}.{req_key} is required")
        for key, val in obj.items():
            if key in props and isinstance(props[key], Mapping):
                _check_json_type(val, props[key], f"{path}.{key}")


def _validate_lp_horizons(
    horizons: Sequence[int] | None,
    horizon: int | None,
    n_lags: int | None,
    lags: int | None,
) -> None:
    if horizons is not None:
        h_list = [int(h) for h in horizons]
        if not h_list:
            raise ValueError("horizons must be non-empty")
        if len(h_list) > _MAX_HORIZON + 1 or any(h < 0 or h > _MAX_HORIZON for h in h_list):
            raise ValueError(f"horizons entries must lie in [0, {_MAX_HORIZON}]")
    if horizon is not None and (horizon < 0 or horizon > _MAX_HORIZON):
        raise ValueError(f"horizon must lie in [0, {_MAX_HORIZON}]")
    for label, lag_val in (("n_lags", n_lags), ("lags", lags)):
        if lag_val is not None and (lag_val < 0 or lag_val > _MAX_LAGS):
            raise ValueError(f"{label} must lie in [0, {_MAX_LAGS}]")


def _handle_preflight_panel(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.data import preflight_panel

    df = _load_dataframe_from_args(args, allowed_root=allowed_root)
    report = preflight_panel(
        df,
        unit_col=args.get("unit_col"),
        time_col=args.get("time_col"),
        variables=args.get("variables"),
        freq=args.get("freq"),
        min_obs=int(args.get("min_obs", 12)),
        max_missing_share=float(args.get("max_missing_share", 0.25)),
        alpha=float(args.get("alpha", 0.05)),
        run_stationarity=bool(args.get("run_stationarity", True)),
        run_seasonality=bool(args.get("run_seasonality", True)),
        digits=int(args.get("digits", 3)),
    )
    payload = json.loads(report.to_json())
    payload["summary"] = report.summary()
    if args.get("include_markdown"):
        payload["markdown"] = report.to_markdown()
    return payload


def _handle_lp_hac(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.lp import lp_hac

    df = _load_dataframe_from_args(args, allowed_root=allowed_root)
    df = _apply_time_index(df, args.get("time_col"))
    horizons = args.get("horizons")
    horizon = args.get("horizon")
    n_lags = args.get("n_lags")
    lags = args.get("lags")
    _validate_lp_horizons(horizons, horizon, n_lags, lags)

    kwargs: dict[str, Any] = {
        "y": str(args["y"]),
        "x": str(args["x"]),
        "controls": args.get("controls"),
        "allow_index_gaps": bool(args.get("allow_index_gaps", False)),
    }
    if horizons is not None:
        kwargs["horizons"] = [int(h) for h in horizons]
    if horizon is not None:
        kwargs["horizon"] = int(horizon)
    if n_lags is not None:
        kwargs["n_lags"] = int(n_lags)
    if lags is not None:
        kwargs["lags"] = int(lags)
    if args.get("alpha") is not None:
        kwargs["alpha"] = float(args["alpha"])
    if args.get("ci") is not None:
        kwargs["ci"] = float(args["ci"])

    res = lp_hac(df, **kwargs)
    horizons_out = [int(h) for h in res["h"].tolist()] if "h" in res.columns else []
    return {
        "y_name": getattr(res, "y_name", str(args["y"])),
        "x_name": getattr(res, "x_name", str(args["x"])),
        "method": getattr(res, "method", "LP-HAC"),
        "ci_level": getattr(res, "ci_level", None),
        "horizons": horizons_out,
        "table": _to_json_safe(res.reset_index(drop=True)),
        "specification": _to_json_safe(res.attrs.get("specification", {})),
        "summary": res.summary(),
    }


def _lp_estimator_map() -> dict[str, Callable[..., Any]]:
    from puremacro.lp import (
        la_lp,
        lp_did,
        lp_hac,
        lp_iv,
        panel_lp,
        panel_lp_dk,
        smooth_lp,
    )

    return {
        "lp_hac": lp_hac,
        "la_lp": la_lp,
        "smooth_lp": smooth_lp,
        "lp_iv": lp_iv,
        "panel_lp": panel_lp,
        "panel_lp_dk": panel_lp_dk,
        "lp_did": lp_did,
    }


def _resolve_lp_estimator(name: Any, est_map: Mapping[str, Callable[..., Any]]) -> Callable[..., Any]:
    if not isinstance(name, str) or name not in est_map:
        raise ValueError(
            f"Unknown LP estimator {name!r}; allowed estimators: {sorted(est_map)}"
        )
    return est_map[name]


def _handle_lp_sensitivity_grid(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.lp.sensitivity import lp_sensitivity_grid

    df = _load_dataframe_from_args(args, allowed_root=allowed_root)
    est_map = _lp_estimator_map()
    default_est_name = str(args.get("estimator", "lp_hac"))
    default_est = _resolve_lp_estimator(default_est_name, est_map)

    raw_grid = args["grid"]
    if not isinstance(raw_grid, Mapping) or not raw_grid:
        raise ValueError("grid must be a non-empty object mapping axis -> list of candidate values")

    n_combos = 1
    grid: dict[str, list[Any]] = {}
    for axis, vals in raw_grid.items():
        if not isinstance(vals, list) or not vals:
            raise ValueError(f"grid[{axis!r}] must be a non-empty array")
        n_combos *= len(vals)
        if n_combos > _MAX_GRID_SPECS:
            raise ValueError(f"grid size exceeds maximum of {_MAX_GRID_SPECS} specifications")
        if axis == "estimator":
            grid[axis] = [_resolve_lp_estimator(v, est_map) for v in vals]
        else:
            grid[axis] = list(vals)

    base_kwargs = dict(args.get("base_kwargs") or {})
    unit_col = args.get("unit_col")
    time_col = args.get("time_col")

    baseline_spec: dict[str, Any] | None = None
    selected_est_names: set[str] = set()
    if "estimator" in raw_grid:
        selected_est_names.update(str(v) for v in raw_grid["estimator"])
    else:
        selected_est_names.add(default_est_name)
    if args.get("baseline_spec") is not None:
        baseline_spec = dict(args["baseline_spec"])
        if "estimator" in baseline_spec:
            selected_est_names.add(str(baseline_spec["estimator"]))
            baseline_spec["estimator"] = _resolve_lp_estimator(baseline_spec["estimator"], est_map)

    uses_panel = bool(selected_est_names & {"panel_lp", "panel_lp_dk"})
    uses_lp_did = "lp_did" in selected_est_names
    uses_other_est = bool(selected_est_names - {"lp_did"})
    if uses_lp_did and uses_other_est:
        raise ValueError(
            "Cannot combine 'lp_did' (flat panel with unit/time columns) with "
            "other LP estimators in the same sensitivity grid"
        )

    if uses_panel and unit_col and time_col:
        if unit_col not in df.columns or time_col not in df.columns:
            raise ValueError("unit_col and time_col must exist in data for panel estimators")
        from puremacro.data import _coerce_time_column

        parsed_t, _ = _coerce_time_column(df[time_col])
        df = df.copy()
        df[time_col] = parsed_t
        df = df.set_index([unit_col, time_col])
        base_kwargs.setdefault("entity_level", unit_col)
        base_kwargs.setdefault("time_level", time_col)
    elif uses_lp_did:
        unit_name = unit_col or base_kwargs.get("unit")
        time_name = time_col or base_kwargs.get("time")
        if not unit_name or not time_name:
            raise ValueError(
                "estimator='lp_did' requires 'unit_col' and 'time_col' "
                "(or 'unit' and 'time' in base_kwargs)"
            )
        if unit_name not in df.columns or time_name not in df.columns:
            raise ValueError("unit_col and time_col must exist in data for lp_did")
        base_kwargs.setdefault("unit", unit_name)
        base_kwargs.setdefault("time", time_name)
    elif time_col:
        df = _apply_time_index(df, time_col)

    for axis_name in ("horizons", "horizon", "n_lags", "lags"):
        vals_to_check = grid.get(axis_name, [base_kwargs[axis_name]] if axis_name in base_kwargs else [])
        for v in vals_to_check:
            if axis_name == "horizons":
                _validate_lp_horizons(v, None, None, None)
            elif axis_name == "horizon":
                _validate_lp_horizons(None, int(v), None, None)
            elif axis_name == "n_lags":
                _validate_lp_horizons(None, None, int(v), None)
            elif axis_name == "lags":
                _validate_lp_horizons(None, None, None, int(v))

    cmp = lp_sensitivity_grid(
        df,
        y=str(args["y"]),
        x=str(args["x"]),
        grid=grid,
        estimator=default_est,
        baseline_spec=baseline_spec,
        base_kwargs=base_kwargs or None,
        on_error=args.get("on_error", "raise"),
        horizon_align=args.get("horizon_align", "exact"),
        band_compat=args.get("band_compat", "warn"),
    )
    return {
        "baseline": cmp.baseline,
        "horizons": list(cmp.horizons),
        "warnings": list(cmp.warnings),
        "errors": dict(cmp.errors),
        "metrics": _to_json_safe(cmp.metrics),
        "table": _to_json_safe(cmp.table),
        "summary": cmp.summary(),
    }


def _normalize_irf_frame(df: Any) -> Any:
    renames: dict[str, str] = {}
    if "h" not in df.columns and "horizon" in df.columns:
        renames["horizon"] = "h"
    if not any(col in df.columns for col in ("beta", "point", "response")) and "irf" in df.columns:
        renames["irf"] = "point"
    return df.rename(columns=renames) if renames else df


def _coerce_irf_spec_container(spec_payload: Any, label: str) -> Any:
    import numpy as np

    if isinstance(spec_payload, list):
        return _normalize_irf_frame(
            _frame_from_tabular_payload(spec_payload, source_name=f"results[{label!r}]")
        )
    if isinstance(spec_payload, Mapping):
        if "rows" in spec_payload:
            df = _normalize_irf_frame(
                _frame_from_tabular_payload(spec_payload["rows"], source_name=f"results[{label!r}]")
            )
            if spec_payload.get("method") is not None:
                df.attrs["method"] = str(spec_payload["method"])
            if spec_payload.get("ci_level") is not None:
                df.attrs["ci_level"] = float(spec_payload["ci_level"])
            if spec_payload.get("alpha") is not None:
                df.attrs["alpha"] = float(spec_payload["alpha"])
            if spec_payload.get("is_cumulative") is not None:
                df.attrs["is_cumulative"] = bool(spec_payload["is_cumulative"])
            return df
        if "beta" in spec_payload or "response" in spec_payload or (
            "se" in spec_payload and ("point" in spec_payload or "irf" in spec_payload)
        ):
            return _normalize_irf_frame(
                _frame_from_tabular_payload(spec_payload, source_name=f"results[{label!r}]")
            )
        out_dict = dict(spec_payload)
        if "h" not in out_dict and "horizon" in out_dict:
            out_dict["h"] = out_dict.pop("horizon")
        if "point" not in out_dict and "irf_point" not in out_dict and "irf" in out_dict:
            out_dict["point"] = out_dict.pop("irf")
        for arr_key in ("point", "irf_point", "lower", "irf_lower", "upper", "irf_upper", "h"):
            if arr_key in out_dict and out_dict[arr_key] is not None:
                out_dict[arr_key] = np.asarray(out_dict[arr_key], dtype=int if arr_key == "h" else float)
        return out_dict
    raise ValueError(f"results[{label!r}] must be a list of records or an object")


def _handle_compare_irfs(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.reports import compare_irfs

    raw_results = args.get("results")
    raw_path = args.get("data_path")
    if (raw_results is None) == (raw_path is None):
        raise ValueError("Provide exactly one of 'results' or 'data_path'")

    prepared: dict[str, Any] = {}
    if raw_path is not None:
        path = _resolve_allowed_path(
            raw_path,
            allowed_root=allowed_root,
            allowed_extensions=_DATA_EXTENSIONS,
            param_name="data_path",
        )
        if path.suffix.lower() == ".csv":
            df = _read_bounded_csv(path, param_name="data_path")
            if "spec" not in df.columns:
                raise ValueError("CSV input for compare_irfs requires a 'spec' column")
            for spec_name in dict.fromkeys(df["spec"].astype(str).tolist()):
                prepared[spec_name] = _normalize_irf_frame(
                    df[df["spec"].astype(str) == spec_name].drop(columns=["spec"])
                )
        else:
            loaded = _read_json_file(path)
            if not isinstance(loaded, Mapping) or not loaded:
                raise ValueError("JSON file for compare_irfs must be a non-empty object keyed by spec label")
            for k, v in loaded.items():
                prepared[str(k)] = _coerce_irf_spec_container(v, str(k))
    else:
        if not isinstance(raw_results, Mapping) or not raw_results:
            raise ValueError("results must be a non-empty mapping of spec label -> IRF data")
        for k, v in raw_results.items():
            prepared[str(k)] = _coerce_irf_spec_container(v, str(k))

    cmp = compare_irfs(
        prepared,
        baseline=args.get("baseline"),
        horizon_align=args.get("horizon_align", "exact"),
        target=args.get("target"),
        shock=args.get("shock"),
        regime=args.get("regime"),
        quantile=args.get("quantile"),
        ci=args.get("ci"),
        expand_groups=bool(args.get("expand_groups", False)),
        cumulative=bool(args.get("cumulative", False)),
        allow_mixed_cumulative=bool(args.get("allow_mixed_cumulative", False)),
        band_compat=args.get("band_compat", "warn"),
        digits=int(args.get("digits", 3)),
    )
    out: dict[str, Any] = {
        "baseline": cmp.baseline,
        "horizons": list(cmp.horizons),
        "warnings": list(cmp.warnings),
        "errors": dict(cmp.errors),
        "metrics": _to_json_safe(cmp.metrics),
        "table": _to_json_safe(cmp.table),
        "wide_table": _to_json_safe(cmp.to_frame("wide")),
        "summary": cmp.summary(),
    }
    if args.get("include_markdown"):
        out["markdown"] = cmp.to_markdown(digits=int(args.get("digits", 3)))
    return out


def _normalize_model_irf_frame(df: Any) -> Any:
    if "h" not in df.columns and "horizon" in df.columns:
        df = df.rename(columns={"horizon": "h"})
    if "variable" in df.columns and "h" in df.columns:
        val_col = next(
            (c for c in ("irf", "value", "response", "point", "beta") if c in df.columns),
            None,
        )
        if val_col is not None:
            if "shock" in df.columns and df["shock"].nunique() > 1:
                return {
                    str(shk): sub.pivot(index="h", columns="variable", values=val_col).reset_index()
                    for shk, sub in df.groupby("shock", sort=False)
                }
            return df.pivot(index="h", columns="variable", values=val_col).reset_index()
    return df


def _normalize_target_frame(df: Any) -> Any:
    renames: dict[str, str] = {}
    if "h" not in df.columns and "horizon" in df.columns:
        renames["horizon"] = "h"
    if (
        "variable" in df.columns
        and not any(c in df.columns for c in ("target", "value", "estimate", "point", "beta"))
        and "irf" in df.columns
    ):
        renames["irf"] = "value"
    return df.rename(columns=renames) if renames else df


def _coerce_model_irf(payload: Any) -> Any:
    if isinstance(payload, list):
        return _normalize_model_irf_frame(_frame_from_tabular_payload(payload, source_name="model_irf"))
    if isinstance(payload, Mapping):
        if any(isinstance(v, (list, Mapping)) and isinstance(v, Mapping) for v in payload.values()):
            return {
                str(shk): _normalize_model_irf_frame(
                    _frame_from_tabular_payload(val, source_name=f"model_irf[{shk!r}]")
                )
                for shk, val in payload.items()
            }
        # Mapping[str, list_of_row_dicts] vs single column-dict {h: [...], y: [...]}
        if all(isinstance(v, list) and v and isinstance(v[0], Mapping) for v in payload.values()):
            return {
                str(shk): _normalize_model_irf_frame(
                    _frame_from_tabular_payload(val, source_name=f"model_irf[{shk!r}]")
                )
                for shk, val in payload.items()
            }
        return _normalize_model_irf_frame(_frame_from_tabular_payload(payload, source_name="model_irf"))
    raise ValueError("model_irf must be a list of row records, column object, or shock->table mapping")


def _coerce_targets(payload: Any) -> Any:
    import numpy as np

    if isinstance(payload, list):
        return _normalize_target_frame(_frame_from_tabular_payload(payload, source_name="targets"))
    if isinstance(payload, Mapping):
        if "values" in payload and "labels" in payload and "covariance" in payload:
            from puremacro.structural.bridge import MomentTargets

            return MomentTargets(
                values=np.asarray(payload["values"], dtype=float),
                covariance=np.asarray(payload["covariance"], dtype=float),
                labels=tuple(str(lbl) for lbl in payload["labels"]),
                units=payload.get("units", "unspecified"),
                metadata=dict(payload.get("metadata") or {}),
            )
        if "rows" in payload and len(payload) == 1:
            return _normalize_target_frame(
                _frame_from_tabular_payload(payload["rows"], source_name="targets")
            )
        if all(isinstance(v, (list, Mapping)) for v in payload.values()) and any(
            (isinstance(v, list) and v and isinstance(v[0], Mapping)) or isinstance(v, Mapping)
            for v in payload.values()
        ):
            return {
                str(k): _normalize_target_frame(
                    _frame_from_tabular_payload(v, source_name=f"targets[{k!r}]")
                )
                for k, v in payload.items()
            }
        return _normalize_target_frame(_frame_from_tabular_payload(payload, source_name="targets"))
    raise ValueError("targets must be a MomentTargets object, long table, or variable->LP table mapping")


def _handle_score_irf_against_targets(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.dsge.validation_scorecard import score_irf_against_targets

    has_m_inline = args.get("model_irf") is not None
    has_m_path = args.get("model_irf_path") is not None
    if has_m_inline == has_m_path:
        raise ValueError("Provide exactly one of 'model_irf' or 'model_irf_path'")

    has_t_inline = args.get("targets") is not None
    has_t_path = args.get("targets_path") is not None
    if has_t_inline == has_t_path:
        raise ValueError("Provide exactly one of 'targets' or 'targets_path'")

    if has_m_path:
        m_path = _resolve_allowed_path(
            args["model_irf_path"],
            allowed_root=allowed_root,
            allowed_extensions=_DATA_EXTENSIONS,
            param_name="model_irf_path",
        )
        model_irf: Any = (
            _normalize_model_irf_frame(_read_bounded_csv(m_path, param_name="model_irf_path"))
            if m_path.suffix.lower() == ".csv"
            else _coerce_model_irf(_read_json_file(m_path))
        )
    else:
        model_irf = _coerce_model_irf(args["model_irf"])

    if has_t_path:
        t_path = _resolve_allowed_path(
            args["targets_path"],
            allowed_root=allowed_root,
            allowed_extensions=_DATA_EXTENSIONS,
            param_name="targets_path",
        )
        targets: Any = (
            _normalize_target_frame(_read_bounded_csv(t_path, param_name="targets_path"))
            if t_path.suffix.lower() == ".csv"
            else _coerce_targets(_read_json_file(t_path))
        )
    else:
        targets = _coerce_targets(args["targets"])

    res = score_irf_against_targets(
        model_irf,
        targets,
        shock=args.get("shock"),
        variables=args.get("variables"),
        horizons=args.get("horizons"),
        weight_mode=args.get("weight_mode", "auto"),
        ci_level=float(args.get("ci_level", 0.90)),
        cond_warn=float(args.get("cond_warn", 1e6)),
        hank_unit_mode=args.get("hank_unit_mode", "warn"),
        digits=int(args.get("digits", 3)),
    )
    out: dict[str, Any] = {
        "rmse": _to_json_safe(res.rmse),
        "mae": _to_json_safe(res.mae),
        "wse": _to_json_safe(res.wse),
        "chi2_stat": _to_json_safe(res.chi2_stat),
        "chi2_df": int(res.chi2_df),
        "chi2_pvalue": _to_json_safe(res.chi2_pvalue),
        "sign_concordance": _to_json_safe(res.sign_concordance),
        "band_coverage": _to_json_safe(res.band_coverage),
        "determinacy_rate": _to_json_safe(res.determinacy_rate),
        "weight_mode_used": res.weight_mode_used,
        "covariance_condition_number": _to_json_safe(res.covariance_condition_number),
        "warnings": list(res.warnings),
        "metrics": _to_json_safe(res.metrics),
        "table": _to_json_safe(res.table),
        "summary": res.summary(),
    }
    if args.get("include_markdown"):
        out["markdown"] = res.to_markdown(digits=int(args.get("digits", 3)))
    return out


def _parse_tariff_entries(raw_tariffs: Any) -> dict[tuple[str, str], float]:
    rates: dict[tuple[str, str], float] = {}
    if isinstance(raw_tariffs, list):
        if not raw_tariffs:
            raise ValueError("tariffs list must be non-empty")
        for idx, entry in enumerate(raw_tariffs):
            if not isinstance(entry, Mapping):
                raise ValueError(f"tariffs[{idx}] must be an object with exporter, sector, rate")
            exp = entry.get("exporter")
            sec = entry.get("sector", "*")
            rate = entry.get("rate")
            if not isinstance(exp, str) or not exp:
                raise ValueError(f"tariffs[{idx}].exporter must be a non-empty string")
            if not isinstance(sec, str) or not sec:
                raise ValueError(f"tariffs[{idx}].sector must be a non-empty string")
            if isinstance(rate, bool) or not isinstance(rate, (int, float)):
                raise ValueError(f"tariffs[{idx}].rate must be a non-negative number")
            rates[(exp, sec)] = float(rate)
        return rates

    if isinstance(raw_tariffs, Mapping):
        if not raw_tariffs:
            raise ValueError("tariffs mapping must be non-empty")
        for key, val in raw_tariffs.items():
            if isinstance(val, Mapping):
                for sec, rate in val.items():
                    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
                        raise ValueError(f"tariff rate for ({key!r}, {sec!r}) must be numeric")
                    rates[(str(key), str(sec))] = float(rate)
            else:
                k_str = str(key)
                if ":" in k_str:
                    exp, sec = k_str.split(":", 1)
                else:
                    exp, sec = k_str, "*"
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"tariff rate for {k_str!r} must be numeric")
                rates[(exp, sec)] = float(val)
        return rates

    raise ValueError("tariffs must be a list of {exporter, sector, rate} objects or a mapping")


def _build_tariff_scenario(spec: Any, *, depth: int = 0) -> Any:
    from puremacro.trade.scenarios import CompositeTariffScenario, TariffScenario

    if depth > _MAX_COMPOSITE_DEPTH:
        raise ValueError(f"CompositeTariffScenario nesting exceeds maximum depth {_MAX_COMPOSITE_DEPTH}")
    if not isinstance(spec, Mapping):
        raise ValueError("Each tariff scenario specification must be an object")

    name = str(spec.get("name", f"scenario_{depth}"))
    desc = str(spec.get("description", ""))
    if "scenarios" in spec:
        children = spec["scenarios"]
        if not isinstance(children, list) or not children:
            raise ValueError(f"Composite scenario {name!r} requires a non-empty 'scenarios' array")
        built_children = tuple(_build_tariff_scenario(ch, depth=depth + 1) for ch in children)
        return CompositeTariffScenario(
            scenarios=built_children,
            name=name,
            on_conflict=spec.get("on_conflict", "last_wins"),
            description=desc,
        )

    importer = spec.get("importer")
    if not isinstance(importer, str) or not importer:
        raise ValueError(f"Single tariff scenario {name!r} requires a non-empty 'importer' string")
    if "tariffs" not in spec:
        raise ValueError(f"Single tariff scenario {name!r} requires 'tariffs'")
    rates = _parse_tariff_entries(spec["tariffs"])
    return TariffScenario(
        importer=importer,
        tariffs=rates,
        name=name,
        description=desc,
    )


def _load_trade_calibration(args: Mapping[str, Any], allowed_root: Path | None) -> tuple[Any, str]:
    from puremacro.trade.calibration import calibrate_trade_model
    from puremacro.trade.data import ICIOData, load_icio_data, synthetic_codes, synthetic_icio_table
    import numpy as np

    source = str(args.get("model_source", "oecd_icio"))
    if source == "synthetic":
        nc = int(args.get("n_countries", 3))
        ns = int(args.get("n_sectors", 2))
        seed = int(args.get("seed", 0))
        tbl = synthetic_icio_table(nc, ns, seed=seed)
        c_codes, s_codes = synthetic_codes(nc, ns)
        c_override = args.get("country_codes")
        s_override = args.get("sector_codes")
        calib = calibrate_trade_model(
            tbl,
            country_codes=c_override or c_codes,
            sector_codes=s_override or s_codes,
        )
        return calib, "synthetic"

    if source == "oecd_icio":
        icio = load_icio_data(return_structured=True)
        if not isinstance(icio, ICIOData):
            raise TypeError("Expected structured ICIOData from load_icio_data")
        calib = calibrate_trade_model(
            icio.matrix,
            country_codes=icio.country_codes,
            sector_codes=icio.sector_codes,
        )
        return calib, "oecd_icio"

    if source == "file":
        if not args.get("data_path"):
            raise ValueError("model_source='file' requires 'data_path'")
        path = _resolve_allowed_path(
            args["data_path"],
            allowed_root=allowed_root,
            allowed_extensions=_DATA_EXTENSIONS,
            param_name="data_path",
        )
        if path.suffix.lower() == ".json":
            raw_json = _read_json_file(path)
            c_file_codes: list[str] | None
            s_file_codes: list[str] | None
            if isinstance(raw_json, Mapping):
                mat = np.asarray(raw_json["matrix"], dtype=float)
                c_file_codes = raw_json.get("country_codes")
                s_file_codes = raw_json.get("sector_codes")
            else:
                mat = np.asarray(raw_json, dtype=float)
                c_file_codes = args.get("country_codes")
                s_file_codes = args.get("sector_codes")
            calib = calibrate_trade_model(
                mat,
                country_codes=c_file_codes,
                sector_codes=s_file_codes,
            )
        else:
            icio = load_icio_data(
                path,
                return_structured=True,
                country_codes=args.get("country_codes"),
                sector_codes=args.get("sector_codes"),
            )
            if not isinstance(icio, ICIOData):
                raise TypeError("Expected structured ICIOData from load_icio_data")
            calib = calibrate_trade_model(
                icio.matrix,
                country_codes=icio.country_codes,
                sector_codes=icio.sector_codes,
            )
        return calib, "file"

    raise ValueError(f"Unsupported model_source {source!r}; expected 'oecd_icio', 'synthetic', or 'file'")


def _handle_tariff_scenario_batch(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.trade.scenarios import (
        CompositeTariffScenario,
        run_scenario_batch,
        summarize_scenario_batch,
    )

    raw_scenarios = args["scenarios"]
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise ValueError("scenarios must be a non-empty array of scenario specifications")
    if len(raw_scenarios) > _MAX_TARIFF_SCENARIOS:
        raise ValueError(f"scenarios exceeds maximum of {_MAX_TARIFF_SCENARIOS}")

    calib, resolved_source = _load_trade_calibration(args, allowed_root)
    built = [_build_tariff_scenario(spec) for spec in raw_scenarios]

    composite_conflicts: dict[str, list[dict[str, Any]]] = {}
    resolved_tariffs: dict[str, list[dict[str, Any]]] = {}
    for scen in built:
        if isinstance(scen, CompositeTariffScenario):
            conflicts_df = scen.conflicts(calib.country_codes, calib.sector_codes)
            composite_conflicts[scen.name] = _to_json_safe(conflicts_df)
            rates_df = scen.to_frame(calib.country_codes, calib.sector_codes, nonzero_only=True)
            resolved_tariffs[scen.name] = _to_json_safe(rates_df.head(_MAX_TARIFF_RATE_PREVIEW))
        else:
            # Validate codes/rates eagerly even in resolve_only mode.
            _ = scen.rate_matrix(calib.country_codes, calib.sector_codes)

    resolve_only = bool(args.get("resolve_only", False))
    base_out: dict[str, Any] = {
        "model_source": resolved_source,
        "country_codes": list(calib.country_codes),
        "sector_codes": list(calib.sector_codes),
        "resolve_only": resolve_only,
        "composite_conflicts": composite_conflicts,
        "resolved_tariffs": resolved_tariffs,
    }
    if resolve_only:
        return base_out

    method = str(args.get("method", "equilibrated_newton"))
    allowed_methods = {"equilibrated_newton", "newton", "krylov", "sparse_lu"}
    if method not in allowed_methods:
        raise ValueError(f"Unsupported trade solver method {method!r}; allowed: {sorted(allowed_methods)}")

    batch = run_scenario_batch(
        calib,
        built,
        baseline_name=str(args.get("baseline_name", "baseline")),
        warm_start=bool(args.get("warm_start", True)),
        numeraire=args.get("numeraire"),
        sigma=float(args.get("sigma", 0.0)),
        method=method,
        tol=float(args.get("tol", 1e-5)),
        foreign_saving_units=str(args.get("foreign_saving_units", "world_income")),
    )
    cmp = summarize_scenario_batch(
        batch,
        calib,
        countries=args.get("countries"),
        include_baseline=bool(args.get("include_baseline", True)),
        digits=int(args.get("digits", 3)),
    )
    base_out.update(
        {
            "baseline": cmp.baseline,
            "countries": list(cmp.countries),
            "scenarios": list(cmp.scenarios),
            "numeraire": cmp.numeraire,
            "warnings": list(cmp.warnings),
            "scenario_summary": _to_json_safe(cmp.scenario_summary),
            "table": _to_json_safe(cmp.table),
            "summary": cmp.summary(),
        }
    )
    if args.get("include_markdown"):
        base_out["markdown"] = cmp.to_markdown(digits=int(args.get("digits", 3)))
    return base_out


def _handle_connector_freshness_report(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.fetch.freshness import RateBudget, connector_freshness_report

    mode = str(args.get("mode", "cache")).strip().lower()
    db_path_arg = args.get("db_path")
    resolved_db: Path | None = None
    if db_path_arg is not None:
        resolved_db = _resolve_allowed_path(
            db_path_arg,
            allowed_root=allowed_root,
            allowed_extensions=_DB_EXTENSIONS,
            param_name="db_path",
        )

    budget: RateBudget | None = None
    if mode == "live":
        budget = RateBudget(
            max_requests=min(int(args.get("max_requests", 5)), 5),
            min_interval_seconds=float(args.get("min_interval_seconds", 0.5)),
            timeout_seconds=float(args.get("timeout_seconds", 10.0)),
        )

    lang = str(args.get("lang", "en"))
    report = connector_freshness_report(
        mode=mode,
        sources=args.get("sources"),
        as_of=args.get("as_of"),
        db_path=resolved_db,
        rate_budget=budget,
    )
    payload = _to_json_safe(report.to_dict())
    payload["summary"] = report.summary(lang=lang)
    if args.get("include_markdown"):
        payload["markdown"] = report.to_markdown(lang=lang)
    return payload


def _handle_validation_scorecard(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    del allowed_root
    from puremacro.validation._model import run as run_case
    from puremacro.validation.runner import _discover_cases, scorecard

    cases = _discover_cases()
    available_subsystems = sorted({c.subsystem for c in cases})
    subsystem_req = args.get("subsystem")
    resolved_subsystem: str | None = None
    if subsystem_req is not None:
        s_str = str(subsystem_req).strip()
        if s_str in available_subsystems:
            resolved_subsystem = s_str
        else:
            matches = [sub for sub in available_subsystems if sub.lower() == s_str.lower()]
            if not matches:
                raise ValueError(
                    f"Unknown validation subsystem {subsystem_req!r}; available: {available_subsystems}"
                )
            resolved_subsystem = matches[0]
        cases = [c for c in cases if c.subsystem == resolved_subsystem]

    case_ids_req = args.get("case_ids")
    if case_ids_req is not None:
        wanted = [str(cid) for cid in case_ids_req]
        by_id = {c.id: c for c in cases}
        unknown_ids = [cid for cid in wanted if cid not in by_id]
        if unknown_ids:
            raise ValueError(f"Unknown validation case_id(s): {unknown_ids}")
        cases = [by_id[cid] for cid in wanted]

    if args.get("list_only"):
        return {
            "subsystem": resolved_subsystem,
            "available_subsystems": available_subsystems,
            "n_cases": len(cases),
            "cases": [
                {
                    "id": c.id,
                    "subsystem": c.subsystem,
                    "mechanism": c.mechanism.value,
                    "tol": c.tol.value,
                    "title": c.title,
                    "citation": c.citation,
                }
                for c in cases
            ],
        }

    results = [run_case(c) for c in cases]
    df = scorecard(results)
    err_by_id = {r.id: r.error for r in results}
    records = _to_json_safe(df)
    for rec in records:
        rec["error"] = err_by_id.get(rec["id"], "")

    n_passed = sum(1 for r in results if r.passed)
    n_cases = len(results)
    return {
        "subsystem": resolved_subsystem,
        "available_subsystems": available_subsystems,
        "n_cases": n_cases,
        "n_passed": n_passed,
        "n_failed": n_cases - n_passed,
        "all_passed": n_passed == n_cases,
        "records": records,
    }


def _coerce_moment_targets_obj(payload: Mapping[str, Any]) -> Any:
    import numpy as np
    from puremacro.structural.bridge import MomentTargets

    vals = payload.get("values")
    cov = payload.get("covariance")
    if not isinstance(vals, list) or not vals:
        raise ValueError("targets.values must be a non-empty list of finite numbers")
    if len(vals) > _MAX_MOMENT_DIM:
        raise ValueError(f"targets.values exceeds maximum dimension of {_MAX_MOMENT_DIM}")
    if not isinstance(cov, list) or len(cov) != len(vals):
        raise ValueError("targets.covariance must be a square q x q matrix matching values")
    labels = payload.get("labels")
    if labels is None:
        labels = [f"m{i}" for i in range(len(vals))]
    return MomentTargets(
        values=np.asarray(vals, dtype=float),
        covariance=np.asarray(cov, dtype=float),
        labels=tuple(str(lbl) for lbl in labels),
        units=payload.get("units", "unspecified"),
        metadata=dict(payload.get("metadata") or {}),
    )


def _coerce_quadratic_curve_obj(payload: Mapping[str, Any], *, default_labels: tuple[str, ...]) -> Any:
    import numpy as np
    from puremacro.structural.robust import QuadraticMomentCurve

    offset = payload.get("offset")
    loading = payload.get("loading")
    if not isinstance(offset, list) or not isinstance(loading, list):
        raise ValueError("curve.offset and curve.loading must be numeric arrays")
    if len(offset) > _MAX_MOMENT_DIM or len(loading) > _MAX_MOMENT_DIM:
        raise ValueError(f"curve vectors exceed maximum dimension of {_MAX_MOMENT_DIM}")
    return QuadraticMomentCurve(
        offset=np.asarray(offset, dtype=float),
        loading=np.asarray(loading, dtype=float),
        labels=tuple(str(x) for x in payload.get("labels", default_labels)),
        definition_id=str(payload.get("definition_id", "mcp_quadratic_curve")),
        linear=float(payload.get("linear", 1.0)),
        quadratic=float(payload.get("quadratic", 0.0)),
        center=float(payload.get("center", 0.0)),
        scale=float(payload.get("scale", 1.0)),
        parameter_name=str(payload.get("parameter_name", "theta")),
        units=payload.get("units", "unspecified"),
    )


def _coerce_domain_pair(raw_domain: Any) -> tuple[float, float]:
    if raw_domain is None:
        return (-float("inf"), float("inf"))
    if not isinstance(raw_domain, list) or len(raw_domain) != 2:
        raise ValueError("domain must be a 2-element array [lower, upper]")
    lo = -float("inf") if raw_domain[0] is None else float(raw_domain[0])
    hi = float("inf") if raw_domain[1] is None else float(raw_domain[1])
    if math.isnan(lo) or math.isnan(hi) or lo >= hi:
        raise ValueError("domain bounds require lower < upper without NaN")
    return (lo, hi)


def _normalize_model_moments_payload(raw_mm: Any, *, target_labels: tuple[str, ...]) -> Any:
    if isinstance(raw_mm, Mapping):
        missing = [lbl for lbl in target_labels if lbl not in raw_mm]
        extra = [k for k in raw_mm if k not in target_labels]
        if missing or extra:
            raise ValueError(
                f"model_moments keys must match targets labels {list(target_labels)!r}"
            )
        return [float(raw_mm[lbl]) for lbl in target_labels]
    return raw_mm


def _handle_hank_fiscal_closures(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    del allowed_root
    from puremacro.models.hank_fiscal import compare_fiscal_closures
    from puremacro.reports import df_to_markdown

    horizon = int(args.get("horizon", 40))
    if horizon < 1 or horizon > _MAX_HORIZON:
        raise ValueError(f"horizon must lie in [1, {_MAX_HORIZON}], got {horizon}")
    n_a = int(args.get("n_a", 100))
    if n_a < 20 or n_a > _MAX_HANK_NA:
        raise ValueError(f"n_a must lie in [20, {_MAX_HANK_NA}], got {n_a}")
    a_max = float(args.get("a_max", 100.0))
    if not math.isfinite(a_max) or a_max <= 0.0:
        raise ValueError(f"a_max must be finite and positive, got {a_max}")
    phi_B = float(args.get("phi_B", 0.08))
    phi_G = float(args.get("phi_G", 0.0))
    g_ss = float(args.get("g_ss", 0.0))
    tol = float(args.get("tol", 1e-8))
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and positive, got {tol}")
    include_unfinanced = bool(args.get("include_unfinanced", True))

    shock_seq = args.get("shock_seq")
    if shock_seq is not None:
        if not isinstance(shock_seq, list) or not shock_seq or len(shock_seq) > _MAX_HORIZON:
            raise ValueError(f"shock_seq must be a list with 1..{_MAX_HORIZON} entries")
        shock_seq = [float(v) for v in shock_seq]

    df = compare_fiscal_closures(
        shock_seq=shock_seq,
        horizon=horizon,
        phi_B=phi_B,
        phi_G=phi_G,
        include_unfinanced=include_unfinanced,
        tol=tol,
        g_ss=g_ss,
        n_a=n_a,
        a_max=a_max,
    )
    reset_df = df.reset_index()
    out: dict[str, Any] = {
        "parameters": {
            "horizon": horizon,
            "n_a": n_a,
            "a_max": a_max,
            "phi_B": phi_B,
            "phi_G": phi_G,
            "g_ss": g_ss,
            "tol": tol,
            "include_unfinanced": include_unfinanced,
        },
        "table": _to_json_safe(reset_df),
    }
    if args.get("include_markdown"):
        out["markdown"] = df_to_markdown(
            reset_df,
            index=False,
            digits=int(args.get("digits", 3)),
        )
    return out


def _handle_cce_mg_panel_lp(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.data import _coerce_time_column
    from puremacro.lp.cce import cce_panel_lp
    from puremacro.reports import df_to_markdown

    df = _load_dataframe_from_args(args, allowed_root=allowed_root)
    unit_col = str(args["unit_col"])
    time_col = str(args["time_col"])
    if unit_col not in df.columns or time_col not in df.columns:
        raise ValueError(
            f"unit_col ({unit_col!r}) and time_col ({time_col!r}) must exist in columns {list(df.columns)}"
        )

    horizons = args.get("horizons")
    horizon = args.get("horizon")
    n_lags = args.get("n_lags")
    lags = args.get("lags")
    if horizons is not None and horizon is not None:
        raise ValueError("Pass either 'horizons' or 'horizon', not both")
    if n_lags is not None and lags is not None:
        raise ValueError("Pass either 'n_lags' or 'lags', not both")
    if args.get("alpha") is not None and args.get("ci") is not None:
        raise ValueError("Pass either 'alpha' or 'ci', not both")
    _validate_lp_horizons(horizons, horizon, n_lags, lags)

    parsed_t, is_dt = _coerce_time_column(df[time_col])
    work = df.copy()
    if is_dt:
        work[time_col] = parsed_t
    work = work.set_index([unit_col, time_col])

    kwargs: dict[str, Any] = {
        "y": str(args["y"]),
        "x": str(args["x"]),
        "controls": tuple(str(c) for c in (args.get("controls") or ())),
        "entity_level": unit_col,
        "time_level": time_col,
        "estimator": str(args.get("estimator", "mean_group")),
        "allow_index_gaps": bool(args.get("allow_index_gaps", False)),
    }
    if horizons is not None:
        kwargs["horizons"] = [int(h) for h in horizons]
    elif horizon is not None:
        kwargs["horizon"] = int(horizon)
    if n_lags is not None:
        kwargs["n_lags"] = int(n_lags)
    elif lags is not None:
        kwargs["lags"] = int(lags)
    if args.get("min_obs") is not None:
        kwargs["min_obs"] = int(args["min_obs"])
    if args.get("alpha") is not None:
        kwargs["alpha"] = float(args["alpha"])
    elif args.get("ci") is not None:
        kwargs["ci"] = float(args["ci"])

    res = cce_panel_lp(work, **kwargs)
    horizons_out = [int(h) for h in res["h"].tolist()] if "h" in res.columns else []
    out: dict[str, Any] = {
        "estimator": str(kwargs["estimator"]),
        "y_name": getattr(res, "y_name", str(args["y"])),
        "x_name": getattr(res, "x_name", str(args["x"])),
        "method": getattr(res, "method", "CCE-Panel-LP"),
        "ci_level": getattr(res, "ci_level", None),
        "horizons": horizons_out,
        "table": _to_json_safe(res.reset_index(drop=True)),
        "specification": _to_json_safe(res.attrs.get("specification", {})),
        "summary": res.summary(),
    }
    if args.get("include_markdown"):
        out["markdown"] = df_to_markdown(
            res.to_frame(),
            index=False,
            digits=int(args.get("digits", 3)),
        )
    return out


def _handle_identification_robust_set(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    del allowed_root
    import numpy as np
    from puremacro.reports import df_to_markdown
    from puremacro.structural.robust import (
        evaluate_moment_grid,
        invert_quadratic_moments,
        moment_restriction_test,
    )
    from puremacro.workbench import (
        _confidence_set_report_frame,
        _moment_confidence_set_to_dict,
        _moment_grid_to_dict,
        _moment_targets_to_dict,
        _moment_test_to_dict,
    )

    targets = _coerce_moment_targets_obj(args["targets"])
    cov_override = None
    if args.get("covariance") is not None:
        cov_override = np.asarray(args["covariance"], dtype=float)
    alpha = float(args.get("alpha", 0.05))
    calibration = str(args.get("calibration", "asymptotic"))

    raw_mm = args.get("model_moments")
    raw_curve = args.get("curve")
    raw_grid = args.get("grid")
    raw_grid_moments = args.get("grid_moments")

    if raw_mm is None and raw_curve is None and (raw_grid is None or raw_grid_moments is None):
        raise ValueError(
            "Provide at least one of 'model_moments', 'curve', or ('grid' with 'grid_moments')"
        )

    mt_res = None
    if raw_mm is not None:
        mm_norm = _normalize_model_moments_payload(raw_mm, target_labels=targets.labels)
        mt_res = moment_restriction_test(
            targets,
            mm_norm,
            covariance=cov_override,
            alpha=alpha,
            calibration=calibration,
        )

    curve_obj = None
    cs_res = None
    if raw_curve is not None:
        curve_obj = _coerce_quadratic_curve_obj(raw_curve, default_labels=targets.labels)
        domain = _coerce_domain_pair(args.get("domain"))
        cs_res = invert_quadratic_moments(
            curve_obj,
            targets,
            covariance=cov_override,
            domain=domain,
            alpha=alpha,
            calibration=calibration,
        )

    grid_res = None
    if raw_grid is not None:
        if len(raw_grid) > _MAX_GRID_NODES:
            raise ValueError(f"grid exceeds maximum of {_MAX_GRID_NODES} nodes")
        grid_arr = np.asarray(raw_grid, dtype=float)
        if raw_grid_moments is not None:
            if len(raw_grid_moments) != len(grid_arr):
                raise ValueError("grid_moments length must match grid length")
            moments_map = {
                float(g): _normalize_model_moments_payload(m, target_labels=targets.labels)
                for g, m in zip(grid_arr, raw_grid_moments)
            }
            pname = str(args.get("parameter_name", curve_obj.parameter_name if curve_obj is not None else "theta"))
            grid_res = evaluate_moment_grid(
                lambda th: moment_restriction_test(
                    targets,
                    moments_map[float(th)],
                    covariance=cov_override,
                    alpha=alpha,
                    calibration=calibration,
                ),
                grid_arr,
                parameter_name=pname,
            )
        elif curve_obj is not None:
            pname = str(args.get("parameter_name", curve_obj.parameter_name))
            grid_res = evaluate_moment_grid(
                lambda th: moment_restriction_test(
                    targets,
                    curve_obj(th),
                    covariance=cov_override,
                    alpha=alpha,
                    calibration=calibration,
                ),
                grid_arr,
                parameter_name=pname,
            )
        else:
            raise ValueError("grid requires either 'curve' or 'grid_moments'")

    out: dict[str, Any] = {
        "alpha": alpha,
        "calibration": calibration,
        "targets": _moment_targets_to_dict(targets),
        "moment_test": _moment_test_to_dict(mt_res) if mt_res is not None else None,
        "confidence_set": _moment_confidence_set_to_dict(cs_res) if cs_res is not None else None,
        "moment_grid": _moment_grid_to_dict(grid_res) if grid_res is not None else None,
    }
    if args.get("include_markdown"):
        digits = int(args.get("digits", 3))
        parts: list[str] = []
        if mt_res is not None:
            parts.append("## Moment Restriction Test\n\n" + df_to_markdown(mt_res.to_frame(), index=False, digits=digits))
        if cs_res is not None:
            parts.append("## Robust Confidence Set\n\n" + df_to_markdown(_confidence_set_report_frame(cs_res), index=False, digits=digits))
        if grid_res is not None:
            parts.append("## Moment Grid Tests (Sampled Nodes Only)\n\n" + df_to_markdown(grid_res.to_frame(), index=False, digits=digits))
        out["markdown"] = "\n\n".join(parts)
    return _to_json_safe(out)


def _handle_run_workbench_dossier(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    import numpy as np
    from puremacro.workbench import run_empirical_structural_workbench

    df = _load_dataframe_from_args(args, allowed_root=allowed_root)
    horizons = args.get("horizons")
    lags = args.get("lags", 2)
    _validate_lp_horizons(horizons, None, None, int(lags))

    est_fn = None
    if args.get("estimator") is not None:
        est_fn = _resolve_lp_estimator(str(args["estimator"]), _lp_estimator_map())

    model_irf = None
    if args.get("model_irf") is not None:
        model_irf = _coerce_model_irf(args["model_irf"])

    targets = None
    if args.get("targets") is not None:
        targets = _coerce_targets(args["targets"])

    wb_kwargs: dict[str, Any] = {
        "unit_col": args.get("unit_col"),
        "time_col": args.get("time_col"),
        "freq": args.get("freq"),
        "strict_preflight": bool(args.get("strict_preflight", True)),
        "run_stationarity": bool(args.get("run_stationarity", True)),
        "run_seasonality": bool(args.get("run_seasonality", True)),
        "horizons": [int(h) for h in horizons] if horizons is not None else tuple(range(9)),
        "lags": int(lags),
        "controls": tuple(str(c) for c in (args.get("controls") or ())),
        "ci": float(args.get("ci", 0.90)),
        "estimator": est_fn,
        "run_sensitivity": bool(args.get("run_sensitivity", True)),
        "model_irf": model_irf,
        "targets": targets,
        "lang": str(args.get("lang", "en")),
        "digits": int(args.get("digits", 3)),
    }

    if args.get("moment_test_targets") is not None:
        mt_obj = _coerce_moment_targets_obj(args["moment_test_targets"])
        wb_kwargs["moment_test_targets"] = mt_obj
    else:
        mt_obj = None

    if args.get("model_moments") is not None:
        raw_mm = args["model_moments"]
        if isinstance(raw_mm, Mapping) and mt_obj is not None:
            raw_mm = _normalize_model_moments_payload(raw_mm, target_labels=mt_obj.labels)
        wb_kwargs["model_moments"] = raw_mm
    if args.get("moment_covariance") is not None:
        wb_kwargs["moment_test_covariance"] = np.asarray(args["moment_covariance"], dtype=float)
    if args.get("moment_alpha") is not None:
        wb_kwargs["moment_test_alpha"] = float(args["moment_alpha"])
    if args.get("moment_calibration") is not None:
        wb_kwargs["moment_test_calibration"] = str(args["moment_calibration"])
    if args.get("moment_curve") is not None:
        default_lbls = mt_obj.labels if mt_obj is not None else ()
        wb_kwargs["moment_curve"] = _coerce_quadratic_curve_obj(
            args["moment_curve"],
            default_labels=default_lbls,
        )
    if args.get("moment_domain") is not None:
        wb_kwargs["moment_domain"] = _coerce_domain_pair(args["moment_domain"])
    if args.get("moment_grid") is not None:
        raw_g = args["moment_grid"]
        if len(raw_g) > _MAX_GRID_NODES:
            raise ValueError(f"moment_grid exceeds maximum of {_MAX_GRID_NODES} nodes")
        wb_kwargs["moment_grid_values"] = np.asarray(raw_g, dtype=float)

    dossier = run_empirical_structural_workbench(
        df,
        str(args["y"]),
        str(args["x"]),
        **wb_kwargs,
    )
    lang = str(args.get("lang", "en"))
    digits = int(args.get("digits", 3))
    out = _to_json_safe(dossier.to_dict())
    out["summary"] = dossier.summary(lang=lang)
    if args.get("include_markdown"):
        out["markdown"] = dossier.to_markdown(lang=lang, digits=digits)
    return out


def _resolve_var_columns(
    df: Any,
    variables: Any,
    *,
    context: str,
) -> list[str]:
    if not isinstance(variables, list) or not variables:
        raise ValueError(f"{context}: 'variables' must be a non-empty list of column names")
    if len(variables) > _MAX_VAR_VARS:
        raise ValueError(f"{context}: 'variables' exceeds maximum of {_MAX_VAR_VARS} variables")
    seen: set[str] = set()
    cols: list[str] = []
    for raw in variables:
        if not isinstance(raw, str) or not raw:
            raise ValueError(f"{context}: variable names must be non-empty strings")
        if raw in seen:
            raise ValueError(f"{context}: duplicate variable {raw!r} in 'variables'")
        if raw not in df.columns:
            raise ValueError(f"{context}: variable {raw!r} not found in columns {list(df.columns)}")
        seen.add(raw)
        cols.append(raw)
    return cols


def _resolve_var_selector(
    selector: str | int,
    var_names: Sequence[str],
    *,
    context: str,
) -> int:
    if isinstance(selector, bool):
        raise ValueError(f"{context}: variable selector must be a name or integer index, got bool")
    if isinstance(selector, int):
        if selector < 0 or selector >= len(var_names):
            raise ValueError(
                f"{context}: variable index {selector} out of range 0..{len(var_names) - 1}"
            )
        return int(selector)
    if isinstance(selector, str):
        if selector not in var_names:
            raise ValueError(
                f"{context}: variable {selector!r} not in VAR variables {list(var_names)}"
            )
        return int(var_names.index(selector))
    raise ValueError(f"{context}: invalid variable selector {selector!r}")


def _handle_var_conditional_forecast(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.lp._common import check_regular_index
    from puremacro.reports import df_to_markdown
    from puremacro.var import LinearPathCondition, conditional_forecast, fit_var

    df = _load_dataframe_from_args(args, allowed_root=allowed_root)
    df = _apply_time_index(df, args.get("time_col"))
    check_regular_index(df.index, "var_conditional_forecast", cumulative=False, allow_gaps=True)

    var_cols = _resolve_var_columns(df, args.get("variables"), context="var_conditional_forecast")
    lags = int(args.get("lags", 1))
    if lags < 1 or lags > _MAX_VAR_LAGS:
        raise ValueError(f"lags must lie in [1, {_MAX_VAR_LAGS}], got {lags}")
    horizon = int(args["horizon"])
    if horizon < 1 or horizon > _MAX_HORIZON:
        raise ValueError(f"horizon must lie in [1, {_MAX_HORIZON}], got {horizon}")

    raw_conditions = args.get("conditions", ())
    raw_linear = args.get("linear_conditions", ())
    if len(raw_conditions) + len(raw_linear) > _MAX_SCENARIO_CONDITIONS:
        raise ValueError(
            f"conditions and linear_conditions exceed the combined maximum of {_MAX_SCENARIO_CONDITIONS} entries"
        )
    cond_map: dict[tuple[str | int, int], float] = {}
    for idx, entry in enumerate(raw_conditions):
        if not isinstance(entry, Mapping):
            raise ValueError(f"conditions[{idx}] must be an object")
        v_sel = entry["variable"]
        v_idx = _resolve_var_selector(v_sel, var_cols, context=f"conditions[{idx}].variable")
        h_val = int(entry["h"])
        if h_val < 1 or h_val > horizon:
            raise ValueError(
                f"conditions[{idx}].h={h_val} must lie in [1, {horizon}]"
            )
        key = (var_cols[v_idx], h_val)
        if key in cond_map:
            raise ValueError(
                f"Duplicate condition for variable {key[0]!r} at horizon {key[1]}"
            )
        cond_map[key] = float(entry["value"])

    linear = []
    for idx, restriction in enumerate(raw_linear):
        weights: dict[tuple[str | int, int], float] = {}
        for term in restriction["terms"]:
            j = _resolve_var_selector(term["variable"], var_cols, context=f"linear_conditions[{idx}]")
            key = (var_cols[j], term["h"])
            if key in weights:
                raise ValueError(f"duplicate term {key!r} in linear_conditions[{idx}]")
            weights[key] = term["weight"]
        linear.append(LinearPathCondition(weights=weights, target=restriction["target"]))

    free_shocks_arg = args.get("free_shocks")
    free_shocks: list[int] | None = None
    if free_shocks_arg is not None:
        if len(free_shocks_arg) > len(var_cols):
            raise ValueError("free_shocks cannot exceed number of VAR variables")
        free_shocks = [
            _resolve_var_selector(s, var_cols, context="free_shocks")
            for s in free_shocks_arg
        ]

    bands_arg = args.get("bands", 0.68)
    non_driving = str(args.get("non_driving", "unconditional"))
    digits = int(args.get("digits", 4))

    var_df = df[var_cols]
    var_res = fit_var(var_df, p=lags)
    cf_res = conditional_forecast(
        var_res,
        var_df,
        horizon,
        cond_map,
        linear_conditions=linear,
        free_shocks=free_shocks,
        bands=float(bands_arg) if bands_arg is not None else None,
        non_driving=non_driving,
    )

    out: dict[str, Any] = {
        "variables": var_cols,
        "lags": lags,
        "horizon": horizon,
        "status": cf_res.status,
        "condition_residual": float(cf_res.condition_residual),
        "non_driving_residual": float(cf_res.non_driving_residual),
        "rank": int(cf_res.rank),
        "n_conditions": int(cf_res.n_conditions),
        "non_driving": cf_res.non_driving,
        "free_shocks": [var_cols[i] for i in cf_res.free_shocks],
        "conditional": _to_json_safe(cf_res.conditional),
        "unconditional": _to_json_safe(cf_res.unconditional),
        "implied_shocks": _to_json_safe(cf_res.implied_shocks),
        "conditional_sd": _to_json_safe(cf_res.conditional_sd),
        "bands": _to_json_safe(cf_res.bands) if cf_res.bands is not None else None,
        "modesty": _to_json_safe(cf_res.modesty),
        "table": _to_json_safe(cf_res.to_frame()),
        "summary": cf_res.summary(),
    }
    if args.get("include_markdown"):
        out["markdown"] = df_to_markdown(cf_res.to_frame(), index=False, digits=digits)
    return out


def _handle_proxy_svar_ar_set(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.lp._common import check_regular_index
    from puremacro.reports import df_to_markdown
    from puremacro.var.identify import proxy_svar_ar_set

    df = _load_dataframe_from_args(args, allowed_root=allowed_root)
    df = _apply_time_index(df, args.get("time_col"))
    check_regular_index(df.index, "proxy_svar_ar_set", cumulative=False, allow_gaps=True)

    var_cols = _resolve_var_columns(df, args.get("variables"), context="proxy_svar_ar_set")
    inst_col = str(args["instrument"])
    if inst_col not in df.columns:
        raise ValueError(
            f"proxy_svar_ar_set: instrument {inst_col!r} not found in columns {list(df.columns)}"
        )

    lags = int(args.get("lags", 1))
    if lags < 1 or lags > _MAX_VAR_LAGS:
        raise ValueError(f"lags must lie in [1, {_MAX_VAR_LAGS}], got {lags}")
    horizon = int(args.get("horizon", 12))
    if horizon < 0 or horizon > _MAX_HORIZON:
        raise ValueError(f"horizon must lie in [0, {_MAX_HORIZON}], got {horizon}")
    level = float(args.get("level", 0.95))
    hac = str(args.get("hac", "newey_west"))
    bandwidth_arg = args.get("bandwidth")
    bandwidth = int(bandwidth_arg) if bandwidth_arg is not None else None
    digits = int(args.get("digits", 4))

    norm_sel = args.get("normalize_var", 0)
    norm_idx = _resolve_var_selector(
        norm_sel if norm_sel is not None else 0,
        var_cols,
        context="normalize_var",
    )

    raw_targets = args.get("target_vars")
    if raw_targets is None:
        target_indices = list(range(len(var_cols)))
    else:
        target_indices = []
        seen_t: set[int] = set()
        for sel in raw_targets:
            t_idx = _resolve_var_selector(sel, var_cols, context="target_vars")
            if t_idx in seen_t:
                raise ValueError(f"Duplicate target variable {var_cols[t_idx]!r} in target_vars")
            seen_t.add(t_idx)
            target_indices.append(t_idx)

    var_df = df[var_cols]
    z_arr = df[inst_col].to_numpy(dtype=float)

    sets: list[dict[str, Any]] = []
    by_target: list[dict[str, Any]] = []
    summaries: list[str] = []
    md_parts: list[str] = []
    first_stage_f = 0.0
    bw_used = 0
    n_obs = 0
    n_proxy_obs = 0

    for k in target_indices:
        ar_res = proxy_svar_ar_set(
            var_df,
            z_arr,
            p=lags,
            horizon=horizon,
            target_var=k,
            normalize_var=norm_idx,
            level=level,
            hac=hac,
            bandwidth=bandwidth,
        )
        first_stage_f = float(ar_res.first_stage_F)
        bw_used = int(ar_res.bandwidth)
        n_obs = int(ar_res.n_obs)
        n_proxy_obs = int(ar_res.n_proxy_obs)
        t_name = var_cols[k]
        summaries.append(ar_res.summary())
        by_target.append(
            {
                "target_var": t_name,
                "target_idx": int(k),
                "status": ar_res.status,
                "set_type": list(ar_res.set_type),
                "endpoints": _to_json_safe(ar_res.endpoints),
                "intervals": _to_json_safe(ar_res.intervals),
                "table": _to_json_safe(ar_res.to_frame()),
                "summary": ar_res.summary(),
            }
        )
        for h_val in range(horizon + 1):
            sets.append(
                {
                    "target_var": t_name,
                    "target_idx": int(k),
                    "h": int(h_val),
                    "point": _to_json_safe(float(ar_res.point[h_val])),
                    "se": _to_json_safe(float(ar_res.se[h_val])),
                    "dm_lower": _to_json_safe(float(ar_res.dm_lower[h_val])),
                    "dm_upper": _to_json_safe(float(ar_res.dm_upper[h_val])),
                    "ar_lower": _to_json_safe(float(ar_res.ar_lower[h_val])),
                    "ar_upper": _to_json_safe(float(ar_res.ar_upper[h_val])),
                    "endpoints": _to_json_safe(ar_res.endpoints[h_val]),
                    "intervals": _to_json_safe(ar_res.intervals[h_val]),
                    "set_type": ar_res.set_type[h_val],
                    "a": _to_json_safe(float(ar_res.a[h_val])),
                    "b": _to_json_safe(float(ar_res.b[h_val])),
                    "c": _to_json_safe(float(ar_res.c[h_val])),
                }
            )
        if args.get("include_markdown"):
            md_parts.append(
                f"### Target: {t_name}\n\n"
                + df_to_markdown(ar_res.to_frame(digits=digits), index=False, digits=digits)
            )

    out: dict[str, Any] = {
        "variables": var_cols,
        "instrument": inst_col,
        "normalize_var": var_cols[norm_idx],
        "normalize_idx": int(norm_idx),
        "target_vars": [var_cols[k] for k in target_indices],
        "lags": lags,
        "horizon": horizon,
        "level": level,
        "hac": hac,
        "bandwidth": bw_used,
        "first_stage_F": first_stage_f,
        "n_obs": n_obs,
        "n_proxy_obs": n_proxy_obs,
        "sets": sets,
        "by_target": by_target,
        "summary": "\n\n".join(summaries),
    }
    if args.get("include_markdown"):
        out["markdown"] = "\n\n".join(md_parts)
    return out


def _resolve_mod_source_from_args(
    args: Mapping[str, Any],
    *,
    allowed_root: Path | None,
) -> str | Path:
    has_text = args.get("mod_text") is not None
    has_path = args.get("mod_path") is not None
    if has_text == has_path:
        raise ValueError("Provide exactly one of 'mod_text' or 'mod_path'")
    if has_text:
        text = args["mod_text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("mod_text must be a non-empty string")
        if len(text.encode("utf-8")) > _MAX_MOD_TEXT_BYTES:
            raise ValueError(f"mod_text exceeds maximum of {_MAX_MOD_TEXT_BYTES} bytes")
        return text
    return _resolve_allowed_path(
        args["mod_path"],
        allowed_root=allowed_root,
        allowed_extensions=_MOD_EXTENSIONS,
        param_name="mod_path",
    )


def _coerce_defines_dict(raw_defines: Any) -> dict[str, int | float | bool] | None:
    if raw_defines is None:
        return None
    if not isinstance(raw_defines, Mapping):
        raise ValueError("defines must be an object mapping macro names to scalar values")
    out: dict[str, int | float | bool] = {}
    for k, v in raw_defines.items():
        if not isinstance(k, str) or not k:
            raise ValueError("defines keys must be non-empty strings")
        if isinstance(v, bool):
            out[k] = v
        elif isinstance(v, int):
            out[k] = int(v)
        elif isinstance(v, float) and math.isfinite(v):
            out[k] = float(v)
        else:
            raise ValueError(f"defines[{k!r}] must be a finite int, float, or bool")
    return out


def _coerce_params_dict(raw_params: Any) -> dict[str, float] | None:
    if raw_params is None:
        return None
    if not isinstance(raw_params, Mapping):
        raise ValueError("params must be an object mapping parameter names to finite numbers")
    out: dict[str, float] = {}
    for k, v in raw_params.items():
        if not isinstance(k, str) or not k:
            raise ValueError("params keys must be non-empty strings")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"params[{k!r}] must be a finite number")
        out[k] = float(v)
    return out


def _optional_dataframe_from_args(args: Mapping[str, Any], *, allowed_root: Path | None) -> Any:
    has_any = any(args.get(k) is not None for k in ("rows", "columns", "data_path"))
    if not has_any:
        return None
    df = _load_dataframe_from_args(args, allowed_root=allowed_root)
    if args.get("time_col") is not None:
        tcol = str(args["time_col"])
        if tcol not in df.columns:
            raise ValueError(f"time_col {tcol!r} not found in columns {list(df.columns)}")
        import pandas as pd

        vals = df[tcol].astype(str)
        if vals.str.contains(r"^\d{4}[Qq][1-4]$", regex=True).all():
            out = df.drop(columns=[tcol]).copy()
            out.index = pd.PeriodIndex(vals.tolist(), freq="Q")
            return out
        df = _apply_time_index(df, tcol)
    return df


def _handle_dsge_inspect_mod(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.dsge.inspection import inspect_mod
    from puremacro.dynamic import _kind

    source = _resolve_mod_source_from_args(args, allowed_root=allowed_root)
    defines = _coerce_defines_dict(args.get("defines"))
    ordered = bool(args.get("ordered", True))
    entry_point = str(args.get("entry_point", "execute_mod_commands"))
    data_df = _optional_dataframe_from_args(args, allowed_root=allowed_root)

    report = inspect_mod(
        source,
        entry_point=entry_point,
        ordered=ordered,
        defines=defines,
        data=data_df,
    )
    expanded = getattr(report, "_expanded_source", "")
    detected_kind = _kind(expanded) if expanded else "dynare"
    if ordered and entry_point == "execute_mod_commands" and detected_kind == "occbin":
        from puremacro.dsge.occbin_mod import inspect_occbin

        report = inspect_occbin(
            source,
            path=source if isinstance(source, Path) else None,
            defines=defines,
            data=data_df,
        )

    payload = report.to_dict()
    payload["detected_kind"] = report.entry_point if report.entry_point in {"occbin", "pac", "commitment", "heterogeneity"} else detected_kind
    payload["compatibility"] = report.compatibility()
    payload["suggestions"] = report.suggestions()
    payload["summary"] = report.summary()
    return _to_json_safe(payload)


def _handle_dsge_solve_and_audit(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.dsge.inspection import inspect_mod
    from puremacro.dynamic import _kind

    source = _resolve_mod_source_from_args(args, allowed_root=allowed_root)
    defines = _coerce_defines_dict(args.get("defines"))
    params = _coerce_params_dict(args.get("params"))
    order = int(args.get("order", 1))
    if order not in (1, 2, 3):
        raise ValueError(f"order must be 1, 2, or 3, got {order}")
    irf_periods = int(args.get("irf_periods", 20))
    if irf_periods < 0 or irf_periods > _MAX_HORIZON:
        raise ValueError(f"irf_periods must lie in [0, {_MAX_HORIZON}]")
    run_audit = bool(args.get("audit", True))
    data_df = _optional_dataframe_from_args(args, allowed_root=allowed_root)

    report = inspect_mod(source, ordered=True, defines=defines, data=data_df)
    expanded = getattr(report, "_expanded_source", "")
    kind = _kind(expanded) if expanded else "dynare"

    # 1. OccBin route
    if kind == "occbin":
        from puremacro.dsge.occbin_mod import read_occbin_mod

        spec = read_occbin_mod(source, params=params, defines=defines)
        res = spec.run(data=data_df)
        audit_payload: dict[str, Any] | None = None
        if run_audit:
            audit_payload = {
                "passed": bool(res.converged and res.max_residual <= 1.0e-8),
                "converged": bool(res.converged),
                "max_residual": float(res.max_residual),
                "max_nonlinear_residual": float(res.max_nonlinear_residual),
                "binding_periods": int(res.binding_periods),
                "iterations": int(res.iterations),
            }
        return _to_json_safe(
            {
                "route": "occbin",
                "variables": list(spec.variables),
                "shocks": list(spec.shocks),
                "constraints": list(spec.constraint_names),
                "simul_order": int(res.simul_order),
                "simul_pruning": bool(res.simul_pruning),
                "converged": bool(res.converged),
                "binding_periods": int(res.binding_periods),
                "regimes": list(res.regimes),
                "max_residual": float(res.max_residual),
                "max_nonlinear_residual": float(res.max_nonlinear_residual),
                "steady_state": res.steady_state.to_dict(),
                "path": res.path,
                "linear_path": res.linear_path,
                "smoother_log_likelihood": (
                    float(res.smoother_result.log_likelihood)
                    if res.smoother_result is not None
                    else None
                ),
                "audit": audit_payload,
                "summary": res.summary(),
            }
        )

    # 2. PAC route
    if report.entry_point == "pac":
        from puremacro.dsge.pac import read_pac, run_pac

        sol = read_pac(source, params=params, defines=defines)
        est_payload = None
        if data_df is not None and report.exit_code == 0:
            cmd_res = run_pac(source, data=data_df, params=params, defines=defines)
            if cmd_res.estimation is not None:
                est = cmd_res.estimation
                est_payload = {
                    "method": est.method,
                    "estimates": est.estimates.to_dict(),
                    "standard_errors": est.standard_errors.to_dict(),
                    "r_squared": est.r_squared,
                    "dw": est.dw,
                    "ssr": est.ssr,
                    "nobs": est.nobs,
                }
        import numpy as np

        comp_eigs = np.abs(np.linalg.eigvals(sol.companion.to_numpy(dtype=float)))
        max_eig = float(np.max(comp_eigs)) if comp_eigs.size else 0.0
        audit_payload = (
            {
                "passed": bool(math.isfinite(max_eig)),
                "companion_max_abs_eigenvalue": max_eig,
                "companion_shape": list(sol.companion.shape),
                "n_components": len(sol.target_info.components) if sol.target_info else 1,
            }
            if run_audit
            else None
        )
        return _to_json_safe(
            {
                "route": "pac",
                "model_name": sol.name,
                "equation": sol.equation,
                "parameters": sol.parameters,
                "companion": sol.companion.to_dict(orient="split"),
                "weights": sol.weights.to_dict(orient="split"),
                "growth_corrections": sol.growth_corrections.to_dict(),
                "intercept": sol.intercept.to_dict(),
                "transition": sol.transition.to_dict(orient="split"),
                "impact": sol.impact.to_dict(orient="split"),
                "estimation": est_payload,
                "audit": audit_payload,
            }
        )

    # 3. Standard DSGE perturbation route (order 1, 2, or 3)
    from puremacro.dsge.model import read_mod

    nl = read_mod(source, params=params, defines=defines)
    sol = nl.solve(order=order)
    dr = sol.decision_rules()

    irf_payload: dict[str, Any] = {}
    if irf_periods > 0:
        for shk in nl.shocks:
            if order == 1:
                irf_df = sol.irf(shk, horizon=irf_periods)
            elif hasattr(sol, "irf"):
                irf_df = sol.irf(shock=shk, horizon=irf_periods)
            else:
                irf_df = sol.girf(shock=shk, horizon=irf_periods)
            irf_payload[str(shk)] = _to_json_safe(irf_df)

    if order == 1:
        tm = sol.theoretical_moments(ar=2)
    else:
        tm = sol.theoretical_moments(lags=2)

    if hasattr(tm, "moments") and hasattr(tm, "covariance"):
        mean_dict = tm.moments["Mean"].to_dict() if "Mean" in tm.moments.columns else {}
        std_dict = tm.moments["Std.Dev."].to_dict() if "Std.Dev." in tm.moments.columns else {}
        cov_dict = tm.covariance.to_dict(orient="split")
    else:
        _tm_mean = getattr(tm, "mean", None)
        _tm_std = getattr(tm, "std", None)
        _tm_var = getattr(tm, "variance", None)
        mean_dict = (
            _tm_mean
            if isinstance(_tm_mean, dict)
            else (_tm_mean.to_dict() if _tm_mean is not None and hasattr(_tm_mean, "to_dict") else {})
        )
        std_dict = (
            _tm_std
            if isinstance(_tm_std, dict)
            else (_tm_std.to_dict() if _tm_std is not None and hasattr(_tm_std, "to_dict") else {})
        )
        cov_dict = (
            _tm_var
            if isinstance(_tm_var, dict)
            else (_tm_var.to_dict(orient="split") if _tm_var is not None and hasattr(_tm_var, "to_dict") else {})
        )

    dr_payload: dict[str, Any] = {
        "ys": dr.ys.to_dict(),
        "state_variables": list(dr.state_variables),
        "ghx": dr.ghx.to_dict(orient="split"),
        "ghu": dr.ghu.to_dict(orient="split"),
    }
    if order >= 2:
        dr_payload["ghxx"] = dr.ghxx.to_dict(orient="split")
        dr_payload["ghxu"] = dr.ghxu.to_dict(orient="split")
        dr_payload["ghuu"] = dr.ghuu.to_dict(orient="split")
        dr_payload["ghs2"] = dr.ghs2.to_dict()
    if order == 3:
        dr_payload["ghxxx"] = dr.ghxxx.to_dict(orient="split")
        dr_payload["ghxxu"] = dr.ghxxu.to_dict(orient="split")
        dr_payload["ghxuu"] = dr.ghxuu.to_dict(orient="split")
        dr_payload["ghuuu"] = dr.ghuuu.to_dict(orient="split")
        dr_payload["ghxss"] = dr.ghxss.to_dict(orient="split")
        dr_payload["ghuss"] = dr.ghuss.to_dict(orient="split")

    audit_payload = None
    if run_audit:
        from puremacro.validation.audit import audit_result

        base_linear = sol if order == 1 else getattr(sol, "first_order", None)
        if base_linear is not None:
            rep = audit_result(base_linear, model=nl, checks=("solver", "equations"))
            checks_list = [
                {
                    "category": c.category,
                    "check": c.check,
                    "value": c.value,
                    "tolerance": c.tolerance,
                    "status": c.status,
                    "units": c.units,
                }
                for c in rep.records
            ]
            audit_payload = {
                "passed": all(c.status != "failed" for c in rep.records),
                "order": order,
                "checks": checks_list,
            }
        else:
            audit_payload = {
                "passed": bool(getattr(sol, "is_stable", True)),
                "order": order,
                "spectral_radius": getattr(sol, "spectral_radius", None),
            }

    return _to_json_safe(
        {
            "route": "dsge",
            "order": order,
            "variables": list(nl.variables),
            "shocks": list(nl.shocks),
            "states": list(dr.state_variables),
            "parameters": dict(nl.parameter_values),
            "decision_rules": dr_payload,
            "moments": {
                "mean": mean_dict,
                "std": std_dict,
                "variance": cov_dict,
            },
            "irfs": irf_payload,
            "audit": audit_payload,
        }
    )


def _handle_dp_solve_mod(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.dp.modfile import explain_mod, load_mod, solve_mod

    source = _resolve_mod_source_from_args(args, allowed_root=allowed_root)
    params = _coerce_params_dict(args.get("params"))
    explain_only = bool(args.get("explain_only", False))
    sim_periods = int(args.get("simulate_periods", 0))
    if sim_periods < 0 or sim_periods > _MAX_DP_SIM_PERIODS:
        raise ValueError(f"simulate_periods must lie in [0, {_MAX_DP_SIM_PERIODS}]")
    seed = int(args.get("seed", 0))

    explanation = explain_mod(source, params=params)
    dp_model = load_mod(source, params=params)
    states_meta = [
        {"name": s_name, "size": int(len(grid)), "min": float(grid[0]), "max": float(grid[-1])}
        for s_name, grid in dp_model._states
    ]
    shocks_meta = [
        {"name": sh_name, "process": type(proc).__name__}
        for sh_name, proc in dp_model._shocks
    ]
    if explain_only:
        return _to_json_safe(
            {
                "name": dp_model.name,
                "explain_only": True,
                "explanation": explanation,
                "states": states_meta,
                "shocks": shocks_meta,
                "parameters": dict(dp_model._params),
            }
        )

    sol = solve_mod(source, params=params)
    raw_sol = getattr(sol, "raw", sol)
    out: dict[str, Any] = {
        "name": dp_model.name,
        "explain_only": False,
        "explanation": explanation,
        "states": states_meta,
        "shocks": shocks_meta,
        "parameters": dict(dp_model._params),
        "converged": bool(getattr(sol, "converged", getattr(raw_sol, "converged", True))),
        "iterations": getattr(raw_sol, "n_iter", getattr(sol, "iterations", None)),
        "residual": getattr(raw_sol, "bellman_residual", getattr(sol, "residual", None)),
        "method": getattr(sol, "method", None),
        "aggregates": getattr(sol, "aggregates", {}),
    }
    if hasattr(sol, "V"):
        import numpy as np

        val_arr = np.asarray(sol.V, dtype=float)
        out["value_shape"] = list(val_arr.shape)
        out["value_min"] = float(np.min(val_arr))
        out["value_max"] = float(np.max(val_arr))
    if sim_periods > 0 and hasattr(sol, "simulate"):
        panel = sol.simulate(n_agents=1, periods=sim_periods, seed=seed)
        sim_df = panel.to_frame() if hasattr(panel, "to_frame") else getattr(panel, "data", panel)
        out["simulation"] = _to_json_safe(sim_df)
    return _to_json_safe(out)


def _load_frame_including_pmz(
    args: Mapping[str, Any],
    *,
    allowed_root: Path | None,
    path_param: str = "data_path",
) -> Any:
    has_rows = args.get("rows") is not None
    has_columns = args.get("columns") is not None
    has_path = args.get(path_param) is not None
    n_sources = int(has_rows) + int(has_columns) + int(has_path)
    if n_sources == 0:
        raise ValueError(f"Provide exactly one of 'rows', 'columns', or {path_param!r}")
    if n_sources > 1:
        raise ValueError(f"Pass only one of 'rows', 'columns', or {path_param!r}")
    if has_rows:
        return _frame_from_tabular_payload(args["rows"], source_name="rows")
    if has_columns:
        return _frame_from_tabular_payload(args["columns"], source_name="columns")

    path = _resolve_allowed_path(
        args[path_param],
        allowed_root=allowed_root,
        allowed_extensions=_PMZ_EXTENSIONS,
        param_name=path_param,
    )
    suffix = path.suffix.lower()
    if suffix == ".pmz":
        from puremacro import pocket

        cart = pocket.load(path)
        df = cart.frame()
        if len(df) > _MAX_TABLE_ROWS or df.shape[1] > _MAX_TABLE_COLS:
            raise ValueError(f"{path_param} .pmz frame exceeds maximum {_MAX_TABLE_ROWS}x{_MAX_TABLE_COLS} cap")
        return df
    if suffix == ".npz":
        import numpy as np
        from puremacro.runtime import store

        try:
            df = store.load_frame(path)
            if len(df) > _MAX_TABLE_ROWS or df.shape[1] > _MAX_TABLE_COLS:
                raise ValueError(f"{path_param} .npz frame exceeds maximum {_MAX_TABLE_ROWS}x{_MAX_TABLE_COLS} cap")
            return df
        except store.StoreError:
            with np.load(path, allow_pickle=False) as archive:
                cols = {
                    str(k): np.asarray(archive[k]).ravel().tolist()
                    for k in archive.files
                    if np.asarray(archive[k]).ndim <= 1
                }
            return _frame_from_tabular_payload(cols, source_name=path_param)
    if suffix == ".csv":
        return _read_bounded_csv(path, param_name=path_param)
    payload = _read_json_file(path)
    return _frame_from_tabular_payload(payload, source_name=path_param)


def _handle_hank_distributional_bridge(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    import numpy as np
    from puremacro.models.hank_distributional_bridge import (
        EmpiricalGroupTargets,
        bridge_hank_distributional,
        solve_hank_group_irf,
    )

    lang = str(args.get("lang", "en"))
    horizon = int(args.get("horizon", 20))
    n_a = int(args.get("n_a", 80))
    if not (1 <= horizon <= _MAX_HORIZON):
        raise ValueError(f"horizon must lie in [1, {_MAX_HORIZON}]")
    if not (20 <= n_a <= _MAX_HANK_NA):
        raise ValueError(f"n_a must lie in [20, {_MAX_HANK_NA}]")

    raw_targets = args.get("empirical_targets")
    has_data = any(args.get(k) is not None for k in ("rows", "columns", "data_path"))
    if (raw_targets is None) == (not has_data):
        raise ValueError(
            "Provide either 'empirical_targets' or tabular data ('rows', 'columns', or 'data_path') with 'shock' and 'bin_cols'"
        )

    emp_obj: Any
    lp_summary: dict[str, Any] | None = None
    if raw_targets is not None:
        if isinstance(raw_targets, list):
            emp_obj = _frame_from_tabular_payload(raw_targets, source_name="empirical_targets")
        elif isinstance(raw_targets, Mapping):
            if "irf_matrix" in raw_targets and "horizons" in raw_targets and "groups" in raw_targets:
                h_arr = np.asarray(raw_targets["horizons"], dtype=int)
                if len(h_arr) == 0 or len(h_arr) > _MAX_HORIZON + 1 or np.any((h_arr < 0) | (h_arr > _MAX_HORIZON)):
                    raise ValueError(f"empirical_targets.horizons must lie in [0, {_MAX_HORIZON}]")
                grps = tuple(str(g) for g in raw_targets["groups"])
                if len(grps) < 2 or len(grps) > _MAX_BIN_COLS:
                    raise ValueError(f"empirical_targets.groups length must lie in [2, {_MAX_BIN_COLS}]")
                emp_obj = EmpiricalGroupTargets(
                    horizons=h_arr,
                    groups=grps,
                    irf_matrix=np.asarray(raw_targets["irf_matrix"], dtype=float),
                    se_matrix=np.asarray(raw_targets["se_matrix"], dtype=float) if raw_targets.get("se_matrix") is not None else None,
                    ci_lower=np.asarray(raw_targets["ci_lower"], dtype=float) if raw_targets.get("ci_lower") is not None else None,
                    ci_upper=np.asarray(raw_targets["ci_upper"], dtype=float) if raw_targets.get("ci_upper") is not None else None,
                    ci_level=float(raw_targets.get("ci_level", args.get("ci_level", 0.90))),
                    distribution_type=str(raw_targets.get("distribution_type", "levels")),
                    shock_name=str(raw_targets.get("shock_name", "")),
                )
            else:
                emp_obj = dict(raw_targets)
        else:
            raise ValueError("empirical_targets must be an object or array of row records")
    else:
        from puremacro.lp.distributional import estimate_distributional_lp

        shock_col = args.get("shock")
        bin_cols = args.get("bin_cols")
        if not isinstance(shock_col, str) or not shock_col.strip():
            raise ValueError("'shock' column name is required when estimating distributional LP targets")
        if not isinstance(bin_cols, list) or not (2 <= len(bin_cols) <= _MAX_BIN_COLS):
            raise ValueError(f"'bin_cols' must be an array of 2..{_MAX_BIN_COLS} column names")
        df = _load_frame_including_pmz(args, allowed_root=allowed_root)
        unit_col = args.get("unit_col")
        time_col = args.get("time_col")
        if time_col and not unit_col:
            df = _apply_time_index(df, time_col)
        lp_lags = int(args.get("lags", 2))
        lp_hs = [int(h) for h in args["horizons"]] if args.get("horizons") is not None else list(range(min(horizon, 16)))
        _validate_lp_horizons(lp_hs, None, None, lp_lags)
        dist_res = estimate_distributional_lp(
            df,
            shock=shock_col,
            bin_cols=[str(c) for c in bin_cols],
            horizons=lp_hs,
            n_lags=lp_lags,
            controls=[str(c) for c in (args.get("controls") or ())],
            cov_type=str(args.get("cov_type", "driscoll_kraay" if unit_col else "hac")),
            time_col=time_col if unit_col else None,
            unit_col=unit_col,
            ci=float(args.get("ci_level", 0.90)),
            distribution_type=str(args.get("distribution_type", "shares")),
            enforce_adding_up=bool(args.get("enforce_adding_up", True)),
        )
        emp_obj = dist_res
        lp_summary = {
            "bins": list(dist_res.bins),
            "horizons": [int(h) for h in dist_res.horizons.tolist()],
            "distribution_type": dist_res.distribution_type,
            "cov_type": dist_res.cov_type,
            "adding_up_max_error": float(dist_res.adding_up_max_error),
        }

    groups_arg: Any = args.get("groups", "quintiles")
    if isinstance(groups_arg, int) and (groups_arg < 2 or groups_arg > _MAX_BIN_COLS):
        raise ValueError(f"integer groups must lie in [2, {_MAX_BIN_COLS}]")

    shock_seq = args.get("shock_seq")
    mon_seq = args.get("monetary_shock_seq")
    if shock_seq is not None and len(shock_seq) > _MAX_HORIZON:
        raise ValueError(f"shock_seq length exceeds {_MAX_HORIZON}")
    if mon_seq is not None and len(mon_seq) > _MAX_HORIZON:
        raise ValueError(f"monetary_shock_seq length exceeds {_MAX_HORIZON}")

    group_irf = solve_hank_group_irf(
        shock_seq=shock_seq,
        monetary_shock_seq=mon_seq,
        closure=str(args.get("closure", "balanced_budget")),
        tax_type=str(args.get("tax_type", "proportional")),
        horizon=horizon,
        phi_B=float(args.get("phi_B", 0.08)),
        phi_G=float(args.get("phi_G", 0.0)),
        g_ss=float(args.get("g_ss", 0.0)),
        beta=float(args.get("beta", 0.985)),
        gamma=float(args.get("gamma", 1.0)),
        r_ss=float(args.get("r_ss", 0.01)),
        phi_pi=float(args.get("phi_pi", 1.5)),
        kappa=float(args.get("kappa", 0.1)),
        n_a=n_a,
        a_max=float(args.get("a_max", 100.0)),
        tol=float(args.get("tol", 1e-8)),
        linear=bool(args.get("linear", False)),
        groups=groups_arg,
        tracking=str(args.get("tracking", "cohort")),  # type: ignore[arg-type]
        conservation_tol=float(args.get("conservation_tol", 1e-10)),
        strict_conservation=bool(args.get("strict_conservation", True)),
    )

    bridge = bridge_hank_distributional(
        group_irf,
        emp_obj,
        response_type=str(args.get("response_type", "auto")),  # type: ignore[arg-type]
        shock_scale=float(args.get("shock_scale", 1.0)),
        bin_mapping=args.get("bin_mapping"),
        horizons=[int(h) for h in args["horizons"]] if args.get("horizons") is not None else None,
        ci_level=float(args.get("ci_level", 0.90)),
        conservation_tol=float(args.get("conservation_tol", 1e-10)),
        strict_conservation=bool(args.get("strict_conservation", True)),
    )

    out: dict[str, Any] = {
        "groups": list(bridge.groups),
        "empirical_bins": list(bridge.empirical_bins),
        "aligned_horizons": [int(h) for h in bridge.aligned_horizons.tolist()],
        "response_type": bridge.response_type,
        "shock_scale": float(bridge.shock_scale),
        "rmse": float(bridge.rmse),
        "mae": float(bridge.mae),
        "weighted_rmse": bridge.weighted_rmse,
        "chi2_stat": bridge.chi2_stat,
        "chi2_df": int(bridge.chi2_df),
        "chi2_pvalue": bridge.chi2_pvalue,
        "sign_concordance": float(bridge.sign_concordance),
        "band_coverage": bridge.band_coverage,
        "mean_trajectory_correlation": bridge.mean_trajectory_correlation,
        "conservation_audit": dict(bridge.conservation_audit),
        "solver_diagnostics": bridge.solver_diagnostics.to_dict(),
        "gradient_metrics": _to_json_safe(bridge.gradient_metrics),
        "per_group_metrics": _to_json_safe(bridge.per_group_metrics.reset_index()),
        "aligned_table": _to_json_safe(bridge.aligned_table),
        "warnings": list(bridge.warnings),
        "empirical_lp": lp_summary,
        "summary": bridge.summary(lang=lang),
    }
    if args.get("include_markdown"):
        out["markdown"] = bridge.to_markdown(lang=lang)
    return _to_json_safe(out)


def _build_moment_targets_for_smd(args: Mapping[str, Any], allowed_root: Path | None) -> Any:
    import numpy as np
    from puremacro.structural.bridge import MomentTargets

    has_direct = args.get("targets") is not None
    has_lp_spec = args.get("lp_targets") is not None
    if has_direct == has_lp_spec:
        raise ValueError("Provide exactly one of 'targets' or 'lp_targets'")

    if has_direct:
        t_obj = args["targets"]
        vals = np.asarray(t_obj["values"], dtype=float)
        if vals.ndim != 1 or len(vals) == 0 or len(vals) > _MAX_MOMENT_DIM:
            raise ValueError(f"targets.values length must lie in [1, {_MAX_MOMENT_DIM}]")
        cov = np.asarray(t_obj["covariance"], dtype=float)
        labels = tuple(str(lbl) for lbl in (t_obj.get("labels") or [f"m{i}" for i in range(len(vals))]))
        units_raw = t_obj.get("units", "unspecified")
        units_arg = tuple(str(u) for u in units_raw) if isinstance(units_raw, list) else str(units_raw)
        return MomentTargets(
            values=vals,
            covariance=cov,
            labels=labels,
            units=units_arg,
            metadata=dict(t_obj.get("metadata") or {}),
        )

    from puremacro.structural.lp import lp_moment_targets

    lp_cfg = args["lp_targets"]
    df = _load_frame_including_pmz(args, allowed_root=allowed_root)
    df = _apply_time_index(df, args.get("time_col") or lp_cfg.get("time_col"))
    responses = [str(r) for r in lp_cfg["responses"]]
    horizons = [int(h) for h in lp_cfg["horizons"]]
    if len(responses) * len(horizons) > _MAX_MOMENT_DIM:
        raise ValueError(f"len(responses) * len(horizons) exceeds maximum moment dimension {_MAX_MOMENT_DIM}")
    lags = int(lp_cfg.get("lags", 2))
    _validate_lp_horizons(horizons, None, None, lags)
    return lp_moment_targets(
        df,
        responses=responses,
        shock=str(lp_cfg["shock"]),
        horizons=horizons,
        response_units={str(k): str(v) for k, v in lp_cfg["response_units"].items()},
        shock_unit=str(lp_cfg["shock_unit"]),
        frequency=str(lp_cfg["frequency"]),
        lags=lags,
        controls=[str(c) for c in (lp_cfg.get("controls") or ())],
        bandwidth=int(lp_cfg["bandwidth"]) if lp_cfg.get("bandwidth") is not None else None,
        shock_size=float(lp_cfg.get("shock_size", 1.0)),
    )


def _handle_structural_minimum_distance(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    from puremacro.reports import df_to_markdown
    from puremacro.structural.bridge import ags_sensitivity, fit_structural

    targets = _build_moment_targets_for_smd(args, allowed_root)
    q = len(targets.values)

    has_param_map = args.get("parametric_model") is not None
    has_grid = args.get("moment_grid") is not None
    has_dsge = args.get("dsge_model") is not None
    if int(has_param_map) + int(has_grid) + int(has_dsge) != 1:
        raise ValueError("Provide exactly one of 'parametric_model', 'moment_grid', or 'dsge_model'")

    max_nfev = min(int(args.get("max_nfev", 100)), _MAX_STRUCT_NFEV)
    tol = float(args.get("tol", 1e-8))
    assume_correct = bool(args.get("assume_correct_specification", False))
    grid_eval_table: list[dict[str, Any]] | None = None
    jac_fn: Callable[[np.ndarray], np.ndarray] | None = None

    if has_param_map:
        pm = args["parametric_model"]
        theta0 = np.asarray(pm["theta0"], dtype=float)
        p = len(theta0)
        if not (1 <= p <= _MAX_STRUCT_PARAMS):
            raise ValueError(f"theta0 length must lie in [1, {_MAX_STRUCT_PARAMS}]")
        param_names = [str(n) for n in (pm.get("parameter_names") or [f"theta_{i}" for i in range(p)])]
        bounds = (
            [(pair[0], pair[1]) for pair in pm["bounds"]]
            if pm.get("bounds") is not None
            else None
        )
        kind = str(pm.get("kind", "linear"))
        if kind == "irf_ar1":
            horizons = [int(h) for h in pm.get("horizons", list(range(q)))]
            if len(horizons) != q:
                raise ValueError(f"irf_ar1 horizons length ({len(horizons)}) must match moment count ({q})")
            if p != 2:
                raise ValueError("parametric_model kind='irf_ar1' requires 2 parameters [impact, rho]")
            h_vec = np.asarray(horizons, dtype=float)

            def _moments_at(th: np.ndarray) -> np.ndarray:
                imp, rho = float(th[0]), float(th[1])
                return imp * (rho ** h_vec)

            moments_at = _moments_at
        else:
            intercept = np.asarray(pm["intercept"], dtype=float)
            jac_mat = np.asarray(pm["jacobian"], dtype=float)
            if intercept.shape != (q,) or jac_mat.shape != (q, p):
                raise ValueError(f"intercept must have shape ({q},) and jacobian ({q}, {p})")
            center = np.asarray(pm.get("center", np.zeros(p)), dtype=float)
            if center.shape != (p,):
                raise ValueError(f"center must have shape ({p},)")
            quad_mat = (
                np.asarray(pm["quadratic_diag"], dtype=float)
                if pm.get("quadratic_diag") is not None
                else None
            )
            if quad_mat is not None and quad_mat.shape != (q, p):
                raise ValueError(f"quadratic_diag must have shape ({q}, {p})")

            def _poly_moments(th: np.ndarray) -> np.ndarray:
                d = th - center
                val = intercept + jac_mat @ d
                if quad_mat is not None:
                    val = val + 0.5 * (quad_mat @ (d ** 2))
                return val

            def _poly_jac(th: np.ndarray) -> np.ndarray:
                if quad_mat is None:
                    return jac_mat.copy()
                return jac_mat + quad_mat * (th - center)[None, :]

            moments_at = _poly_moments
            jac_fn = _poly_jac

    elif has_grid:
        mg = args["moment_grid"]
        pts = np.asarray(mg["grid_points"], dtype=float)
        if pts.ndim == 1:
            pts = pts[:, None]
        moms = np.asarray(mg["grid_moments"], dtype=float)
        if pts.ndim != 2 or not (2 <= pts.shape[0] <= _MAX_GRID_NODES):
            raise ValueError(f"grid_points must have 2..{_MAX_GRID_NODES} rows")
        p = pts.shape[1]
        if not (1 <= p <= _MAX_STRUCT_PARAMS):
            raise ValueError(f"grid parameter dimension must lie in [1, {_MAX_STRUCT_PARAMS}]")
        if moms.shape != (pts.shape[0], q):
            raise ValueError(f"grid_moments must have shape ({pts.shape[0]}, {q}), got {moms.shape}")
        param_names = [str(n) for n in (mg.get("parameter_names") or [f"theta_{i}" for i in range(p)])]

        w_inv = np.linalg.pinv(targets.covariance)
        diffs = moms - targets.values[None, :]
        objs = np.einsum("ni,ij,nj->n", diffs, w_inv, diffs)
        best_idx = int(np.argmin(objs))
        grid_eval_table = [
            {
                **{param_names[j]: float(pts[i, j]) for j in range(p)},
                "objective": float(objs[i]),
                "is_grid_min": bool(i == best_idx),
            }
            for i in range(pts.shape[0])
        ]
        # Fit local ridge-free OLS surrogate m(theta) ~ m0 + G (theta - theta_best) around best grid neighborhood
        theta_best = pts[best_idx].copy()
        dists = np.linalg.norm(pts - theta_best[None, :], axis=1)
        k_nb = min(pts.shape[0], max(p + 2, min(15, pts.shape[0])))
        nb_idx = np.argsort(dists)[:k_nb]
        X_nb = np.column_stack([np.ones(len(nb_idx)), pts[nb_idx] - theta_best[None, :]])
        if np.linalg.matrix_rank(X_nb) <= p:
            X_nb = np.column_stack([np.ones(pts.shape[0]), pts - theta_best[None, :]])
            Y_nb = moms
        else:
            Y_nb = moms[nb_idx]
        coef, *_ = np.linalg.lstsq(X_nb, Y_nb, rcond=None)
        m0_hat = coef[0]
        G_hat = coef[1:].T  # shape (q, p)
        lo_b = np.min(pts, axis=0)
        hi_b = np.max(pts, axis=0)
        bounds = [(float(lo_b[j]), float(hi_b[j])) for j in range(p)]
        theta0 = theta_best

        def _surrogate_moments(th: np.ndarray) -> np.ndarray:
            return m0_hat + G_hat @ (th - theta_best)

        def _surrogate_jac(_th: np.ndarray) -> np.ndarray:
            return G_hat.copy()

        moments_at = _surrogate_moments
        jac_fn = _surrogate_jac

    else:
        from puremacro.dsge.model import read_mod

        dm = args["dsge_model"]
        mod_source = _resolve_mod_source_from_args(dm, allowed_root=allowed_root)
        param_names = [str(n) for n in dm["parameter_names"]]
        theta0 = np.asarray(dm["theta0"], dtype=float)
        p = len(param_names)
        if p != len(theta0) or not (1 <= p <= _MAX_STRUCT_PARAMS):
            raise ValueError(f"dsge_model parameter_names/theta0 length must match and lie in [1, {_MAX_STRUCT_PARAMS}]")
        bounds = (
            [(pair[0], pair[1]) for pair in dm["bounds"]]
            if dm.get("bounds") is not None
            else None
        )
        shock_name = str(dm["shock"])
        resp_vars = [str(v) for v in dm["responses"]]
        horizons = [int(h) for h in dm["horizons"]]
        if len(resp_vars) * len(horizons) != q:
            raise ValueError(
                f"len(dsge_model.responses) * len(dsge_model.horizons) ({len(resp_vars) * len(horizons)}) "
                f"must match target moment count ({q})"
            )
        if any(h < 0 or h > _MAX_HORIZON for h in horizons):
            raise ValueError(f"dsge_model.horizons must lie in [0, {_MAX_HORIZON}]")
        max_h = max(horizons)
        shock_scale = float(dm.get("shock_scale", 1.0))
        base_params = _coerce_params_dict(dm.get("fixed_params")) or {}
        max_nfev = min(max_nfev, 60)

        def _dsge_moments(th: np.ndarray) -> np.ndarray:
            p_override = dict(base_params)
            for name_k, val_k in zip(param_names, th):
                p_override[name_k] = float(val_k)
            nl = read_mod(mod_source, params=p_override)
            sol = nl.solve(order=1)
            irf_df = sol.irf(shock_name, horizon=max_h + 1)
            vals_out: list[float] = []
            for rv in resp_vars:
                if rv not in irf_df.columns:
                    raise ValueError(f"DSGE response {rv!r} not in model variables {list(irf_df.columns)}")
                col_arr = irf_df[rv].to_numpy(dtype=float)
                for h_i in horizons:
                    vals_out.append(float(col_arr[h_i]) * shock_scale)
            return np.asarray(vals_out, dtype=float)

        moments_at = _dsge_moments

    fit = fit_structural(
        moments_at,
        targets,
        theta0,
        parameter_names=param_names,
        bounds=bounds,
        jac=jac_fn,
        max_nfev=max_nfev,
        tol=tol,
        assume_correct_specification=assume_correct,
    )
    ags = ags_sensitivity(fit)

    param_table = pd.DataFrame({
        "parameter": list(fit.parameter_names),
        "estimate": fit.theta,
        "std_error": fit.standard_errors,
        "on_boundary": getattr(fit, "boundary", np.zeros(len(fit.theta), dtype=bool)),
    })

    out: dict[str, Any] = {
        "parameter_names": list(fit.parameter_names),
        "theta": _to_json_safe(fit.theta),
        "standard_errors": _to_json_safe(fit.standard_errors),
        "covariance": _to_json_safe(fit.covariance),
        "objective": float(fit.objective),
        "success": bool(fit.success),
        "inference_valid": bool(fit.inference_valid),
        "identification_rank": int(fit.identification_rank),
        "condition_number": fit.condition_number,
        "j_statistic": fit.j_statistic,
        "j_df": int(fit.j_df),
        "j_pvalue": fit.j_pvalue,
        "nfev": int(fit.n_evals),
        "message": fit.message,
        "parameters_table": _to_json_safe(param_table),
        "targets": _to_json_safe(targets.to_frame()),
        "model_moments": _to_json_safe(fit.model_moments),
        "ags_sensitivity": {
            "lambda_matrix": _to_json_safe(ags.lambda_matrix),
            "standardized_sensitivity": _to_json_safe(ags.standardized_sensitivity),
            "top_identifying_moment": _to_json_safe(ags.metadata.get("top_identifying_moment", {})),
            "table": _to_json_safe(ags.to_dataframe(standardized=True).reset_index()),
        },
    }
    if grid_eval_table is not None:
        out["grid_evaluations"] = grid_eval_table
    if args.get("include_markdown"):
        digits = int(args.get("digits", 4))
        md_parts = [
            "## Structural Minimum-Distance Estimates",
            "",
            df_to_markdown(param_table, index=False, digits=digits),
            "",
            "## Andrews-Gentzkow-Shapiro (2017) Standardized Sensitivity",
            "",
            ags.to_markdown(standardized=True, digits=digits),
        ]
        out["markdown"] = "\n".join(md_parts)
    return _to_json_safe(out)


def _coerce_nowcast_panel_input(
    args: Mapping[str, Any],
    *,
    allowed_root: Path | None,
    country: str,
) -> tuple[Any, Path | None]:
    from puremacro.fetch.realtime import VINTAGE_COLUMNS, VintagePanel, load_realtime_cartridge

    has_cart = args.get("cartridge_path") is not None
    has_tab = any(args.get(k) is not None for k in ("rows", "columns", "data_path"))
    if has_cart and has_tab:
        raise ValueError("Pass either 'cartridge_path' or one of ('rows', 'columns', 'data_path'), not both")
    if has_cart:
        c_path = _resolve_allowed_path(
            args["cartridge_path"],
            allowed_root=allowed_root,
            allowed_extensions=frozenset({".pmz"}),
            param_name="cartridge_path",
        )
        return None, c_path
    if not has_tab:
        raise ValueError("Provide 'rows', 'columns', 'data_path', or 'cartridge_path' for bounded offline nowcasting")

    if args.get("data_path") is not None and str(args["data_path"]).lower().endswith(".pmz"):
        c_path = _resolve_allowed_path(
            args["data_path"],
            allowed_root=allowed_root,
            allowed_extensions=frozenset({".pmz"}),
            param_name="data_path",
        )
        try:
            vp = load_realtime_cartridge(c_path)
            return vp, None
        except Exception:
            pass

    df = _load_frame_including_pmz(args, allowed_root=allowed_root)
    cols_set = set(df.columns)
    if {"variable", "date", "vintage", "value"} <= cols_set:
        v_df = df.copy()
        if "country" not in v_df.columns:
            v_df["country"] = country.upper()
        if "provider" not in v_df.columns:
            v_df["provider"] = "alfred"
        if "series_id" not in v_df.columns:
            v_df["series_id"] = v_df["variable"].astype(str)
        if "units" not in v_df.columns:
            v_df["units"] = "level"
        return VintagePanel(v_df[VINTAGE_COLUMNS]), None

    time_col = args.get("time_col")
    if time_col is None and "date" in df.columns:
        time_col = "date"
    if time_col is not None:
        df = _apply_time_index(df, time_col).drop(columns=[time_col])
    return df, None


def _handle_realtime_nowcast_news(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    from puremacro.nowcast import realtime_nowcast

    country = str(args.get("country", "MEX")).upper()
    panel_obj, cart_path = _coerce_nowcast_panel_input(args, allowed_root=allowed_root, country=country)
    res = realtime_nowcast(
        country=country,
        target_variable=args.get("target_variable"),
        target_period=args.get("target_period"),
        method=str(args.get("method", "dfm")),
        panel=panel_obj,
        cartridge_path=cart_path,
        as_of=args.get("as_of"),
        previous_vintage=args.get("previous_vintage"),
        n_factors=int(args.get("n_factors", 1)),
        p=int(args.get("p", 1)),
        decompose_news=bool(args.get("decompose_news", True)),
        compute_news_vs_noise=bool(args.get("compute_news_vs_noise", False)),
    )

    news_payload: dict[str, Any] | None = None
    if res.news_decomposition is not None:
        nd = res.news_decomposition
        news_payload = {
            "target_variable": nd.target_variable,
            "target_period": str(nd.target_period),
            "forecast_old": float(nd.forecast_old),
            "forecast_new": float(nd.forecast_new),
            "revision": float(nd.revision),
            "total_impact": float(nd.total_impact),
            "decomposition_error": float(nd.decomposition_error),
            "impact_releases": dict(nd.impact_releases),
            "impact_revisions": dict(nd.impact_revisions),
            "table": _to_json_safe(nd.to_frame()),
        }

    out: dict[str, Any] = {
        "country": res.country,
        "target_variable": res.target_variable,
        "target_period": str(res.target_period),
        "method": res.method,
        "latest_vintage": str(res.latest_vintage),
        "previous_vintage": str(res.previous_vintage) if res.previous_vintage is not None else None,
        "nowcast": float(res.nowcast),
        "forecast_sd": float(res.forecast_sd),
        "ci_68": [float(res.nowcast - res.forecast_sd), float(res.nowcast + res.forecast_sd)],
        "ci_90": [float(res.nowcast - 1.645 * res.forecast_sd), float(res.nowcast + 1.645 * res.forecast_sd)],
        "factors": _to_json_safe(res.factors),
        "loadings": _to_json_safe(res.loadings),
        "vintage_history": _to_json_safe(res.vintage_history),
        "news_decomposition": news_payload,
        "summary": res.summary(),
    }
    if args.get("include_markdown"):
        lang = str(args.get("lang", "en"))
        head = (
            f"## Pronóstico en tiempo real (Nowcast): {res.country} — {res.target_variable}"
            if lang == "es"
            else f"## Real-Time Nowcast: {res.country} — {res.target_variable}"
        )
        md_lines = [head, "", res.to_markdown()]
        if res.news_decomposition is not None:
            n_head = (
                "### Descomposición de noticias y revisiones (Bańbura–Modugno)"
                if lang == "es"
                else "### Bańbura–Modugno News & Revisions Attribution"
            )
            md_lines.extend(["", n_head, "", res.news_decomposition.to_markdown()])
        out["markdown"] = "\n".join(md_lines)
    return _to_json_safe(out)


def _handle_registry_discover_sources(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    del allowed_root
    from puremacro.datasets import list_datasets
    from puremacro.fetch import registry
    from puremacro.fetch.realtime import vintage_catalog
    from puremacro.reports import df_to_markdown

    kind = args.get("kind")
    provider = args.get("provider")
    auth = args.get("auth")
    redist = args.get("redistributable")
    country = args.get("country")
    query = args.get("query")
    limit = int(args.get("limit", 200))

    df_src = registry.sources(kind=kind, provider=provider)
    if auth is not None:
        df_src = df_src[df_src["auth"] == str(auth)]
    if redist is not None:
        df_src = df_src[df_src["redistributable"] == bool(redist)]
    if query:
        q_low = str(query).strip().lower()
        mask = (
            df_src["id"].astype(str).str.lower().str.contains(q_low, regex=False)
            | df_src["provider"].astype(str).str.lower().str.contains(q_low, regex=False)
            | df_src["description"].astype(str).str.lower().str.contains(q_low, regex=False)
            | df_src["note"].astype(str).str.lower().str.contains(q_low, regex=False)
        )
        df_src = df_src[mask]
    if country and kind != "vintage":
        c_low = str(country).strip().lower()
        c_mask = (
            df_src["id"].astype(str).str.lower().str.contains(c_low, regex=False)
            | df_src["description"].astype(str).str.lower().str.contains(c_low, regex=False)
            | df_src["provider"].astype(str).str.lower().str.contains(c_low, regex=False)
        )
        if c_mask.any():
            df_src = df_src[c_mask]

    total_sources = int(len(df_src))
    df_src_limited = df_src.head(limit).reset_index(drop=True)

    vint_records: list[dict[str, Any]] = []
    n_vint = 0
    if bool(args.get("include_vintages", True)):
        vc_df = vintage_catalog(provider=str(provider) if provider else None)
        if country:
            vc_df = vc_df[vc_df["country"].astype(str).str.upper() == str(country).strip().upper()]
        if query:
            q_low = str(query).strip().lower()
            vmask = (
                vc_df["variable"].astype(str).str.lower().str.contains(q_low, regex=False)
                | vc_df["series_id"].astype(str).str.lower().str.contains(q_low, regex=False)
                | vc_df["provider"].astype(str).str.lower().str.contains(q_low, regex=False)
            )
            vc_df = vc_df[vmask]
        n_vint = int(len(vc_df))
        vint_records = _to_json_safe(vc_df.head(limit).reset_index(drop=True))

    ds_payload: Any = (
        _to_json_safe(list_datasets())
        if bool(args.get("include_datasets", True))
        else []
    )

    out: dict[str, Any] = {
        "n_sources": total_sources,
        "sources": _to_json_safe(df_src_limited),
        "n_vintage_series": n_vint,
        "vintage_catalog": vint_records,
        "datasets": ds_payload,
    }
    if args.get("include_markdown"):
        cols_keep = [c for c in ("id", "kind", "provider", "auth", "redistributable", "freq", "description") if c in df_src_limited.columns]
        out["markdown"] = (
            df_to_markdown(df_src_limited[cols_keep], index=False)
            if not df_src_limited.empty
            else "_No matching sources._"
        )
    return _to_json_safe(out)


def _prepare_study_frame_from_mcp_args(
    args: Mapping[str, Any],
    *,
    allowed_root: Path | None,
    frequency: str | None,
    is_panel: bool,
) -> Any:
    import pandas as pd

    df = _load_frame_including_pmz(args, allowed_root=allowed_root)
    if is_panel:
        return df
    time_col = args.get("time_col")
    if time_col is not None:
        if time_col not in df.columns:
            raise ValueError(f"time_col {time_col!r} not found in columns {list(df.columns)}")
        raw_t = df[time_col]
        first_str = str(raw_t.iloc[0]) if len(raw_t) else ""
        out = df.drop(columns=[time_col]).copy()
        if frequency and ("Q" in first_str.upper() and "-" not in first_str):
            out.index = pd.PeriodIndex(raw_t.astype(str), freq=frequency, name=time_col)
        else:
            from puremacro.data import _coerce_time_column

            parsed, is_dt = _coerce_time_column(raw_t)
            if not is_dt:
                raise ValueError(f"time_col {time_col!r} could not be parsed as dates or periods")
            out.index = pd.DatetimeIndex(parsed, name=time_col)
        return out
    return df


def _handle_study_run_and_compare(args: Mapping[str, Any], allowed_root: Path | None) -> dict[str, Any]:
    import hashlib
    from puremacro.study import StudySpec, compare_studies, load_study, run_study, save_study

    raw_specs = args.get("specs") or []
    study_paths = args.get("study_paths") or []
    if not raw_specs and not study_paths:
        raise ValueError("Provide at least one study specification in 'specs' or archive path in 'study_paths'")
    if len(raw_specs) + len(study_paths) > _MAX_STUDY_SPECS:
        raise ValueError(f"Total studies exceed maximum of {_MAX_STUDY_SPECS}")

    lang = str(args.get("lang", "en"))
    include_md = bool(args.get("include_markdown", False))
    evaluated: list[Any] = []
    study_summaries: list[dict[str, Any]] = []

    if raw_specs:
        parsed_specs = [StudySpec.from_dict(sp) for sp in raw_specs]
        df_cache: dict[tuple[bool, str], Any] = {}
        for sp in parsed_specs:
            key = (sp.is_panel, sp.frequency)
            if key not in df_cache:
                df_cache[key] = _prepare_study_frame_from_mcp_args(
                    args,
                    allowed_root=allowed_root,
                    frequency=sp.frequency,
                    is_panel=sp.is_panel,
                )
            res = run_study(df_cache[key], sp)
            evaluated.append(res)

    for spath in study_paths:
        resolved = _resolve_allowed_path(
            spath,
            allowed_root=allowed_root,
            allowed_extensions=_STUDY_EXTENSIONS,
            param_name="study_paths",
        )
        loaded = load_study(resolved, max_bytes=_MAX_FILE_BYTES)
        evaluated.append(loaded)

    for res in evaluated:
        archive_bytes = save_study(res)
        assert isinstance(archive_bytes, bytes)
        manifest = res.manifest
        entry: dict[str, Any] = {
            "name": res.spec.name,
            "format": manifest["format"],
            "schema_version": manifest["schema_version"],
            "method": getattr(res.spec, "method", getattr(res.spec, "model", "scenario")),
            "identification": res.spec.identification,
            "response_convention": res.spec.response_convention,
            "spec_sha256": manifest["spec_sha256"],
            "record_sha256": manifest["record_sha256"],
            "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
            "archive_bytes": len(archive_bytes),
            "frames": manifest["frames"],
            "sample": manifest.get("sample"),
            "assumptions": manifest["assumptions"],
            "numerical_diagnostics": manifest.get("numerical_diagnostics", {}),
            "results": _to_json_safe(res.to_frame()),
            "audits": _to_json_safe(res.audits),
        }
        if include_md:
            entry["markdown"] = res.to_markdown(lang=lang)  # type: ignore[arg-type]
        study_summaries.append(entry)

    do_compare = args.get("compare")
    if do_compare is None:
        do_compare = len(evaluated) >= 2

    comparison_payload: dict[str, Any] | None = None
    if do_compare:
        cmp = compare_studies(*evaluated, comparison_note=args.get("comparison_note"))
        comparison_payload = {
            "comparison_note": cmp.comparison_note,
            "studies": [s.spec.name for s in cmp.studies],
            "table": _to_json_safe(cmp.to_frame()),
        }
        if include_md:
            comparison_payload["markdown"] = cmp.to_markdown(lang=lang)  # type: ignore[arg-type]

    return _to_json_safe({
        "n_studies": len(evaluated),
        "studies": study_summaries,
        "comparison": comparison_payload,
    })


_READONLY_ANNOTATIONS: dict[str, Any] = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

_RAW_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "preflight_panel",
        "description": (
            "Audit a panel or time-series dataset for schema, duplicates, time gaps, "
            "missingness, zero variance, ADF/KPSS stationarity, and residual seasonality."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "rows": {"type": "array", "items": {"type": "object"}},
                "columns": {"type": "object"},
                "data_path": {"type": "string"},
                "unit_col": {"type": ["string", "null"]},
                "time_col": {"type": ["string", "null"]},
                "variables": {"type": ["array", "null"], "items": {"type": "string"}},
                "freq": {"type": ["string", "null"]},
                "min_obs": {"type": "integer", "minimum": 6},
                "max_missing_share": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "alpha": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "run_stationarity": {"type": "boolean"},
                "run_seasonality": {"type": "boolean"},
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "lp_hac",
        "description": (
            "Estimate a single-country Jorda (2005) local projection with Newey-West "
            "Bartlett HAC standard errors (bandwidth h+1)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["y", "x"],
            "properties": {
                "rows": {"type": "array", "items": {"type": "object"}},
                "columns": {"type": "object"},
                "data_path": {"type": "string"},
                "y": {"type": "string"},
                "x": {"type": "string"},
                "controls": {"type": ["array", "null"], "items": {"type": "string"}},
                "time_col": {"type": ["string", "null"]},
                "horizons": {"type": ["array", "null"], "items": {"type": "integer", "minimum": 0, "maximum": _MAX_HORIZON}},
                "horizon": {"type": ["integer", "null"], "minimum": 0, "maximum": _MAX_HORIZON},
                "n_lags": {"type": ["integer", "null"], "minimum": 0, "maximum": _MAX_LAGS},
                "lags": {"type": ["integer", "null"], "minimum": 0, "maximum": _MAX_LAGS},
                "alpha": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "ci": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "allow_index_gaps": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "lp_sensitivity_grid",
        "description": (
            "Run a bounded Local Projection specification grid across lag lengths, "
            "horizons, CI levels, or allowlisted LP estimators and align IRF comparisons."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["y", "x", "grid"],
            "properties": {
                "rows": {"type": "array", "items": {"type": "object"}},
                "columns": {"type": "object"},
                "data_path": {"type": "string"},
                "y": {"type": "string"},
                "x": {"type": "string"},
                "grid": {"type": "object"},
                "estimator": {
                    "type": "string",
                    "enum": ["lp_hac", "la_lp", "smooth_lp", "lp_iv", "panel_lp", "panel_lp_dk", "lp_did"],
                },
                "baseline_spec": {"type": ["object", "null"]},
                "base_kwargs": {"type": ["object", "null"]},
                "unit_col": {"type": ["string", "null"]},
                "time_col": {"type": ["string", "null"]},
                "on_error": {"type": "string", "enum": ["raise", "skip"]},
                "horizon_align": {"type": "string", "enum": ["exact", "intersection"]},
                "band_compat": {"type": "string", "enum": ["warn", "raise", "ignore"]},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "compare_irfs",
        "description": (
            "Align and compare impulse-response series across multiple specifications "
            "(point estimates, bands, peak horizons, cumulative sums, RMSE, sign agreement)."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "results": {"type": "object"},
                "data_path": {"type": "string"},
                "baseline": {"type": ["string", "null"]},
                "horizon_align": {"type": "string", "enum": ["exact", "intersection"]},
                "target": {"type": ["string", "integer", "object", "null"]},
                "shock": {"type": ["string", "integer", "object", "null"]},
                "regime": {"type": ["string", "object", "null"]},
                "quantile": {"type": ["number", "object", "null"]},
                "ci": {"type": ["number", "null"], "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "expand_groups": {"type": "boolean"},
                "cumulative": {"type": "boolean"},
                "allow_mixed_cumulative": {"type": "boolean"},
                "band_compat": {"type": "string", "enum": ["warn", "raise", "ignore"]},
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "score_irf_against_targets",
        "description": (
            "Score model impulse responses against empirical moment targets with "
            "rank-aware covariance or diagonal Wald chi2, RMSE, sign concordance, and band coverage."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "model_irf": {"type": ["array", "object"]},
                "model_irf_path": {"type": "string"},
                "targets": {"type": ["array", "object"]},
                "targets_path": {"type": "string"},
                "shock": {"type": ["string", "null"]},
                "variables": {"type": ["array", "null"], "items": {"type": "string"}},
                "horizons": {"type": ["array", "null"], "items": {"type": "integer", "minimum": 0, "maximum": _MAX_HORIZON}},
                "weight_mode": {"type": "string", "enum": ["auto", "covariance", "diagonal"]},
                "ci_level": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "cond_warn": {"type": "number", "exclusiveMinimum": 0.0},
                "hank_unit_mode": {"type": "string", "enum": ["warn", "raw", "scale_to_target"]},
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "tariff_scenario_batch",
        "description": (
            "Compose single and multi-importer CompositeTariffScenario packages, audit "
            "bilateral conflicts, solve general equilibrium, and compute Hicksian EV/CV welfare summaries."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["scenarios"],
            "properties": {
                "scenarios": {"type": "array", "minItems": 1, "maxItems": _MAX_TARIFF_SCENARIOS, "items": {"type": "object"}},
                "model_source": {"type": "string", "enum": ["oecd_icio", "synthetic", "file"]},
                "n_countries": {"type": "integer", "minimum": 2, "maximum": 12},
                "n_sectors": {"type": "integer", "minimum": 1, "maximum": 10},
                "seed": {"type": "integer", "minimum": 0},
                "data_path": {"type": "string"},
                "country_codes": {"type": ["array", "null"], "items": {"type": "string"}},
                "sector_codes": {"type": ["array", "null"], "items": {"type": "string"}},
                "baseline_name": {"type": "string"},
                "warm_start": {"type": "boolean"},
                "countries": {"type": ["array", "null"], "items": {"type": "string"}},
                "include_baseline": {"type": "boolean"},
                "sigma": {"type": "number", "minimum": 0.0, "maximum": 50.0},
                "method": {"type": "string", "enum": ["equilibrated_newton", "newton", "krylov", "sparse_lu"]},
                "tol": {"type": "number", "minimum": 1e-12, "maximum": 1e-2},
                "foreign_saving_units": {"type": "string", "enum": ["world_income", "numeraire"]},
                "numeraire": {"type": ["string", "null"]},
                "resolve_only": {"type": "boolean"},
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "connector_freshness_report",
        "description": (
            "Audit provenance, domain identities, revisions, and staleness for the "
            "supported connector cohort in cache, recorded, or rate-budgeted live mode."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "mode": {"type": "string", "enum": ["cache", "recorded", "live"]},
                "sources": {"type": ["array", "null"], "items": {"type": "string"}},
                "as_of": {"type": ["string", "null"]},
                "db_path": {"type": ["string", "null"]},
                "max_requests": {"type": "integer", "minimum": 1, "maximum": 5},
                "min_interval_seconds": {"type": "number", "minimum": 0.0, "maximum": 10.0},
                "timeout_seconds": {"type": "number", "minimum": 0.5, "maximum": 30.0},
                "lang": {"type": "string", "enum": ["en", "es"]},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": True,
        },
    },
    {
        "name": "validation_scorecard",
        "description": (
            "Discover or execute puremacro validation gallery cases by subsystem or case_id "
            "and return the tolerance-margin scorecard."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "subsystem": {"type": ["string", "null"]},
                "case_ids": {"type": ["array", "null"], "items": {"type": "string"}},
                "list_only": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "hank_fiscal_closures",
        "description": (
            "Compare non-linear sequence-space HANK fiscal transitions across "
            "balanced-budget and debt-rule closures with proportional vs lump-sum taxation."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "horizon": {"type": "integer", "minimum": 1, "maximum": _MAX_HORIZON},
                "n_a": {"type": "integer", "minimum": 20, "maximum": _MAX_HANK_NA},
                "a_max": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 10000.0},
                "phi_B": {"type": "number"},
                "phi_G": {"type": "number"},
                "g_ss": {"type": "number", "minimum": 0.0},
                "tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "include_unfinanced": {"type": "boolean"},
                "shock_seq": {
                    "type": ["array", "null"],
                    "minItems": 1,
                    "maxItems": _MAX_HORIZON,
                    "items": {"type": "number"},
                },
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "cce_mg_panel_lp",
        "description": (
            "Estimate Pesaran Common Correlated Effects Mean Group or Pooled panel "
            "local projections (cce_panel_lp) to control for unobserved common factors."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["y", "x", "unit_col", "time_col"],
            "properties": {
                "rows": {"type": "array", "items": {"type": "object"}},
                "columns": {"type": "object"},
                "data_path": {"type": "string"},
                "y": {"type": "string"},
                "x": {"type": "string"},
                "unit_col": {"type": "string"},
                "time_col": {"type": "string"},
                "controls": {"type": ["array", "null"], "items": {"type": "string"}},
                "estimator": {"type": "string", "enum": ["mean_group", "pooled"]},
                "horizons": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": _MAX_HORIZON + 1,
                    "items": {"type": "integer", "minimum": 0, "maximum": _MAX_HORIZON},
                },
                "horizon": {"type": "integer", "minimum": 0, "maximum": _MAX_HORIZON},
                "n_lags": {"type": "integer", "minimum": 0, "maximum": _MAX_LAGS},
                "lags": {"type": "integer", "minimum": 0, "maximum": _MAX_LAGS},
                "min_obs": {"type": ["integer", "null"], "minimum": 2},
                "alpha": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "ci": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "allow_index_gaps": {"type": "boolean"},
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "identification_robust_set",
        "description": (
            "Run weak-identification-robust moment restriction tests, exact quadratic "
            "confidence set inversions, or sampled grid moment evaluations."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["targets"],
            "properties": {
                "targets": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["values", "covariance"],
                    "properties": {
                        "values": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": _MAX_MOMENT_DIM,
                            "items": {"type": "number"},
                        },
                        "covariance": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": _MAX_MOMENT_DIM,
                            "items": {
                                "type": "array",
                                "items": {"type": "number"},
                            },
                        },
                        "labels": {
                            "type": ["array", "null"],
                            "items": {"type": "string"},
                        },
                        "units": {"type": ["string", "array"]},
                        "metadata": {"type": ["object", "null"]},
                    },
                },
                "model_moments": {
                    "type": ["array", "object", "null"],
                },
                "covariance": {
                    "type": ["array", "null"],
                    "items": {
                        "type": "array",
                        "items": {"type": "number"},
                    },
                },
                "curve": {
                    "type": ["object", "null"],
                    "additionalProperties": False,
                    "required": ["offset", "loading"],
                    "properties": {
                        "offset": {"type": "array", "items": {"type": "number"}},
                        "loading": {"type": "array", "items": {"type": "number"}},
                        "labels": {"type": ["array", "null"], "items": {"type": "string"}},
                        "definition_id": {"type": "string"},
                        "linear": {"type": "number"},
                        "quadratic": {"type": "number"},
                        "center": {"type": "number"},
                        "scale": {"type": "number"},
                        "parameter_name": {"type": "string"},
                        "units": {"type": ["string", "array"]},
                    },
                },
                "domain": {
                    "type": ["array", "null"],
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {"type": ["number", "null"]},
                },
                "grid": {
                    "type": ["array", "null"],
                    "minItems": 2,
                    "maxItems": _MAX_GRID_NODES,
                    "items": {"type": "number"},
                },
                "grid_moments": {
                    "type": ["array", "null"],
                    "minItems": 2,
                    "maxItems": _MAX_GRID_NODES,
                },
                "parameter_name": {"type": "string"},
                "alpha": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "calibration": {"type": "string", "enum": ["asymptotic", "gaussian_known"]},
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "run_workbench_dossier",
        "description": (
            "Run the unified preflight, LP/sensitivity, IRF comparison, optional structural "
            "scorecard, and identification-robust workbench pipeline returning a JSON/Markdown dossier."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["y", "x"],
            "properties": {
                "rows": {"type": "array", "items": {"type": "object"}},
                "columns": {"type": "object"},
                "data_path": {"type": "string"},
                "y": {"type": "string"},
                "x": {"type": "string"},
                "unit_col": {"type": ["string", "null"]},
                "time_col": {"type": ["string", "null"]},
                "freq": {"type": ["string", "null"]},
                "controls": {"type": ["array", "null"], "items": {"type": "string"}},
                "horizons": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": _MAX_HORIZON + 1,
                    "items": {"type": "integer", "minimum": 0, "maximum": _MAX_HORIZON},
                },
                "lags": {"type": "integer", "minimum": 0, "maximum": _MAX_LAGS},
                "ci": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "estimator": {"type": ["string", "null"]},
                "strict_preflight": {"type": "boolean"},
                "run_stationarity": {"type": "boolean"},
                "run_seasonality": {"type": "boolean"},
                "run_sensitivity": {"type": "boolean"},
                "model_irf": {"type": ["array", "object", "null"]},
                "targets": {"type": ["array", "object", "null"]},
                "moment_test_targets": {"type": ["object", "null"]},
                "model_moments": {"type": ["array", "object", "null"]},
                "moment_covariance": {"type": ["array", "null"]},
                "moment_alpha": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "moment_calibration": {"type": "string", "enum": ["asymptotic", "gaussian_known"]},
                "moment_curve": {"type": ["object", "null"]},
                "moment_domain": {
                    "type": ["array", "null"],
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {"type": ["number", "null"]},
                },
                "moment_grid": {
                    "type": ["array", "null"],
                    "minItems": 2,
                    "maxItems": _MAX_GRID_NODES,
                    "items": {"type": "number"},
                },
                "lang": {"type": "string", "enum": ["en", "es"]},
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "var_conditional_forecast",
        "description": (
            "Compute Waggoner-Zha (1999) Gaussian conditional VAR forecasts and "
            "Antolin-Diaz-Petrella-Rubio-Ramirez (2021) structural scenarios with "
            "driving vs. non-driving shocks and KL/q modesty diagnostics."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["variables", "horizon"],
            "properties": {
                "rows": {"type": "array", "items": {"type": "object"}},
                "columns": {"type": "object"},
                "data_path": {"type": "string"},
                "time_col": {"type": ["string", "null"]},
                "variables": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": _MAX_VAR_VARS,
                    "items": {"type": "string"},
                },
                "lags": {"type": "integer", "minimum": 1, "maximum": _MAX_VAR_LAGS},
                "horizon": {"type": "integer", "minimum": 1, "maximum": _MAX_HORIZON},
                "conditions": {
                    "type": "array",
                    "minItems": 0,
                    "maxItems": _MAX_SCENARIO_CONDITIONS,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["variable", "h", "value"],
                        "properties": {
                            "variable": {"type": ["string", "integer"]},
                            "h": {"type": "integer", "minimum": 1, "maximum": _MAX_HORIZON},
                            "value": {"type": "number"},
                        },
                    },
                },
                "linear_conditions": {
                    "description": "Exact restrictions on weighted sums of future VAR observations.",
                    "type": "array",
                    "maxItems": _MAX_SCENARIO_CONDITIONS,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["target", "terms"],
                        "properties": {
                            "target": {"type": "number"},
                            "terms": {
                                "type": "array", "minItems": 1,
                                "maxItems": _MAX_HORIZON * _MAX_VAR_VARS,
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["variable", "h", "weight"],
                                    "properties": {
                                        "variable": {"type": ["string", "integer"]},
                                        "h": {"type": "integer", "minimum": 1, "maximum": _MAX_HORIZON},
                                        "weight": {"type": "number"},
                                    },
                                },
                            },
                        },
                    },
                },
                "free_shocks": {
                    "type": ["array", "null"],
                    "maxItems": _MAX_VAR_VARS,
                    "items": {"type": ["string", "integer"]},
                },
                "non_driving": {"type": "string", "enum": ["unconditional", "zero"]},
                "bands": {
                    "type": ["number", "null"],
                    "exclusiveMinimum": 0.0,
                    "exclusiveMaximum": 1.0,
                },
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "proxy_svar_ar_set",
        "description": (
            "Compute weak-IV-robust Montiel Olea-Stock-Watson (2021) Anderson-Rubin "
            "confidence sets, exact quadratic endpoints/classifications, and "
            "Olea-Pflueger first-stage F for Proxy-SVAR impulse responses."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["variables", "instrument"],
            "properties": {
                "rows": {"type": "array", "items": {"type": "object"}},
                "columns": {"type": "object"},
                "data_path": {"type": "string"},
                "time_col": {"type": ["string", "null"]},
                "variables": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": _MAX_VAR_VARS,
                    "items": {"type": "string"},
                },
                "instrument": {"type": "string"},
                "lags": {"type": "integer", "minimum": 1, "maximum": _MAX_VAR_LAGS},
                "horizon": {"type": "integer", "minimum": 0, "maximum": _MAX_HORIZON},
                "target_vars": {
                    "type": ["array", "null"],
                    "minItems": 1,
                    "maxItems": _MAX_VAR_VARS,
                    "items": {"type": ["string", "integer"]},
                },
                "normalize_var": {"type": ["string", "integer", "null"]},
                "level": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "exclusiveMaximum": 1.0,
                },
                "hac": {"type": "string", "enum": ["newey_west", "ehw"]},
                "bandwidth": {"type": ["integer", "null"], "minimum": 0, "maximum": _MAX_HORIZON},
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "dsge_inspect_mod",
        "description": (
            "Run read-only syntax, macro, command, and data-requirement compatibility "
            "inspection on a Dynare .mod source string or allowed_root file without solving."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "mod_text": {"type": ["string", "null"]},
                "mod_path": {"type": ["string", "null"]},
                "defines": {"type": ["object", "null"]},
                "ordered": {"type": "boolean"},
                "entry_point": {
                    "type": "string",
                    "enum": ["execute_mod_commands", "load_mod", "load_hank_mod"],
                },
                "rows": {"type": ["array", "null"], "items": {"type": "object"}},
                "columns": {"type": ["object", "null"]},
                "data_path": {"type": ["string", "null"]},
                "time_col": {"type": ["string", "null"]},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "dsge_solve_and_audit",
        "description": (
            "Solve a native Dynare .mod model in pure Python (perturbation order 1-3, "
            "OccBin, or PAC) and return decision rules, moments/IRFs, and numerical quality audit."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "mod_text": {"type": ["string", "null"]},
                "mod_path": {"type": ["string", "null"]},
                "defines": {"type": ["object", "null"]},
                "params": {"type": ["object", "null"]},
                "order": {"type": "integer", "enum": [1, 2, 3]},
                "irf_periods": {"type": "integer", "minimum": 0, "maximum": _MAX_HORIZON},
                "rows": {"type": ["array", "null"], "items": {"type": "object"}},
                "columns": {"type": ["object", "null"]},
                "data_path": {"type": ["string", "null"]},
                "time_col": {"type": ["string", "null"]},
                "audit": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "dp_solve_mod",
        "description": (
            "Inspect, explain, or solve a PureMacro Dynamic Programming (.mod) "
            "specification in pure Python and optionally simulate trajectories."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "mod_text": {"type": ["string", "null"]},
                "mod_path": {"type": ["string", "null"]},
                "params": {"type": ["object", "null"]},
                "explain_only": {"type": "boolean"},
                "simulate_periods": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": _MAX_DP_SIM_PERIODS,
                },
                "seed": {"type": "integer", "minimum": 0},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "hank_distributional_bridge",
        "description": (
            "Solve a bounded one-asset HANK household transition with <1e-10 cross-sectional "
            "adding-up conservation auditing and align/score group consumption and asset IRFs "
            "against empirical distributional local projections."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "empirical_targets": {"type": ["object", "array", "null"]},
                "rows": {"type": ["array", "null"], "items": {"type": "object"}},
                "columns": {"type": ["object", "null"]},
                "data_path": {"type": ["string", "null"]},
                "shock": {"type": ["string", "null"]},
                "bin_cols": {
                    "type": ["array", "null"],
                    "minItems": 2,
                    "maxItems": _MAX_BIN_COLS,
                    "items": {"type": "string"},
                },
                "controls": {"type": ["array", "null"], "items": {"type": "string"}},
                "lags": {"type": "integer", "minimum": 0, "maximum": _MAX_LAGS},
                "unit_col": {"type": ["string", "null"]},
                "time_col": {"type": ["string", "null"]},
                "cov_type": {"type": "string", "enum": ["hac", "driscoll_kraay"]},
                "distribution_type": {"type": "string", "enum": ["shares", "density", "quantiles"]},
                "enforce_adding_up": {"type": "boolean"},
                "groups": {"type": ["string", "integer"]},
                "closure": {"type": "string", "enum": ["balanced_budget", "debt_rule"]},
                "tax_type": {"type": "string", "enum": ["proportional", "lump_sum"]},
                "tracking": {"type": "string", "enum": ["cohort", "cross_section", "fixed_bins"]},
                "response_type": {
                    "type": "string",
                    "enum": ["auto", "level", "percent", "share", "asset_level", "asset_share"],
                },
                "horizon": {"type": "integer", "minimum": 1, "maximum": _MAX_HORIZON},
                "horizons": {
                    "type": ["array", "null"],
                    "minItems": 1,
                    "maxItems": _MAX_HORIZON + 1,
                    "items": {"type": "integer", "minimum": 0, "maximum": _MAX_HORIZON},
                },
                "n_a": {"type": "integer", "minimum": 20, "maximum": _MAX_HANK_NA},
                "a_max": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 10000.0},
                "beta": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "gamma": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 50.0},
                "r_ss": {"type": "number", "minimum": -0.5, "maximum": 1.0},
                "phi_pi": {"type": "number"},
                "kappa": {"type": "number", "minimum": 0.0},
                "phi_B": {"type": "number"},
                "phi_G": {"type": "number"},
                "g_ss": {"type": "number", "minimum": 0.0},
                "tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0},
                "linear": {"type": "boolean"},
                "shock_scale": {"type": "number"},
                "shock_seq": {
                    "type": ["array", "null"],
                    "minItems": 1,
                    "maxItems": _MAX_HORIZON,
                    "items": {"type": "number"},
                },
                "monetary_shock_seq": {
                    "type": ["array", "null"],
                    "minItems": 1,
                    "maxItems": _MAX_HORIZON,
                    "items": {"type": "number"},
                },
                "bin_mapping": {"type": ["object", "null"]},
                "ci_level": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
                "conservation_tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1e-3},
                "strict_conservation": {"type": "boolean"},
                "lang": {"type": "string", "enum": ["en", "es"]},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "structural_minimum_distance",
        "description": (
            "Fit structural parameters by optimal covariance minimum distance against "
            "empirical MomentTargets or joint-HAC LP targets and compute Andrews-Gentzkow-Shapiro "
            "(2017) sensitivity matrices across parametric, pre-evaluated grid, or native DSGE .mod models."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "targets": {"type": ["object", "null"]},
                "lp_targets": {"type": ["object", "null"]},
                "rows": {"type": ["array", "null"], "items": {"type": "object"}},
                "columns": {"type": ["object", "null"]},
                "data_path": {"type": ["string", "null"]},
                "time_col": {"type": ["string", "null"]},
                "parametric_model": {"type": ["object", "null"]},
                "moment_grid": {"type": ["object", "null"]},
                "dsge_model": {"type": ["object", "null"]},
                "max_nfev": {"type": "integer", "minimum": 1, "maximum": _MAX_STRUCT_NFEV},
                "tol": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1e-2},
                "assume_correct_specification": {"type": "boolean"},
                "digits": {"type": "integer", "minimum": 0, "maximum": 12},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "realtime_nowcast_news",
        "description": (
            "Run real-time Kalman Dynamic Factor Model (DFM) or Mixed-Frequency VAR "
            "macroeconomic nowcasting on VintagePanel or .pmz data with exact analytical "
            "Banbura-Modugno (2014) news and revision attribution."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "country": {"type": "string"},
                "target_variable": {"type": ["string", "null"]},
                "target_period": {"type": ["string", "integer", "null"]},
                "method": {"type": "string", "enum": ["dfm", "mfvar"]},
                "rows": {"type": ["array", "null"], "items": {"type": "object"}},
                "columns": {"type": ["object", "null"]},
                "data_path": {"type": ["string", "null"]},
                "cartridge_path": {"type": ["string", "null"]},
                "time_col": {"type": ["string", "null"]},
                "as_of": {"type": ["string", "null"]},
                "previous_vintage": {"type": ["string", "null"]},
                "n_factors": {"type": "integer", "minimum": 1, "maximum": 8},
                "p": {"type": "integer", "minimum": 1, "maximum": 12},
                "decompose_news": {"type": "boolean"},
                "compute_news_vs_noise": {"type": "boolean"},
                "lang": {"type": "string", "enum": ["en", "es"]},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "registry_discover_sources",
        "description": (
            "Query PureMacro's declarative external data connector registry, real-time "
            "vintage series catalog, and offline benchmark datasets by kind, country, "
            "provider, authentication level, redistribution license, or search term."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "kind": {
                    "type": ["string", "null"],
                    "enum": ["series", "panel", "vintage", "micro", "text"],
                },
                "provider": {"type": ["string", "null"]},
                "country": {"type": ["string", "null"]},
                "auth": {
                    "type": ["string", "null"],
                    "enum": ["none", "key_optional", "key", "registration", "approval", "unaudited"],
                },
                "redistributable": {"type": ["boolean", "null"]},
                "query": {"type": ["string", "null"]},
                "include_vintages": {"type": "boolean"},
                "include_datasets": {"type": "boolean"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
    {
        "name": "study_run_and_compare",
        "description": (
            "Execute declarative reproducible macroeconometric studies across all 14 "
            "allowlisted LP/SVAR StudySpec methods, verify .pmstudy v3 archives, and "
            "enforce estimand-compatible multi-study comparisons with SHA-256 checksums."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "specs": {
                    "type": ["array", "null"],
                    "minItems": 1,
                    "maxItems": _MAX_STUDY_SPECS,
                    "items": {"type": "object"},
                },
                "study_paths": {
                    "type": ["array", "null"],
                    "minItems": 1,
                    "maxItems": _MAX_STUDY_SPECS,
                    "items": {"type": "string"},
                },
                "rows": {"type": ["array", "null"], "items": {"type": "object"}},
                "columns": {"type": ["object", "null"]},
                "data_path": {"type": ["string", "null"]},
                "time_col": {"type": ["string", "null"]},
                "compare": {"type": ["boolean", "null"]},
                "comparison_note": {"type": ["string", "null"]},
                "lang": {"type": "string", "enum": ["en", "es"]},
                "include_markdown": {"type": "boolean"},
            },
        },
        "annotations": dict(_READONLY_ANNOTATIONS),
    },
)

PUREMACRO_MCP_TOOLS: Mapping[str, dict[str, Any]] = MappingProxyType(
    {spec["name"]: spec for spec in _RAW_TOOLS}
)

_TOOL_HANDLERS: dict[str, Callable[[Mapping[str, Any], Path | None], dict[str, Any]]] = {
    "preflight_panel": _handle_preflight_panel,
    "lp_hac": _handle_lp_hac,
    "lp_sensitivity_grid": _handle_lp_sensitivity_grid,
    "compare_irfs": _handle_compare_irfs,
    "score_irf_against_targets": _handle_score_irf_against_targets,
    "tariff_scenario_batch": _handle_tariff_scenario_batch,
    "connector_freshness_report": _handle_connector_freshness_report,
    "validation_scorecard": _handle_validation_scorecard,
    "hank_fiscal_closures": _handle_hank_fiscal_closures,
    "cce_mg_panel_lp": _handle_cce_mg_panel_lp,
    "identification_robust_set": _handle_identification_robust_set,
    "run_workbench_dossier": _handle_run_workbench_dossier,
    "var_conditional_forecast": _handle_var_conditional_forecast,
    "proxy_svar_ar_set": _handle_proxy_svar_ar_set,
    "dsge_inspect_mod": _handle_dsge_inspect_mod,
    "dsge_solve_and_audit": _handle_dsge_solve_and_audit,
    "dp_solve_mod": _handle_dp_solve_mod,
    "hank_distributional_bridge": _handle_hank_distributional_bridge,
    "structural_minimum_distance": _handle_structural_minimum_distance,
    "realtime_nowcast_news": _handle_realtime_nowcast_news,
    "registry_discover_sources": _handle_registry_discover_sources,
    "study_run_and_compare": _handle_study_run_and_compare,
}


_RAW_RESOURCES: tuple[dict[str, str], ...] = (
    {
        "uri": "puremacro://dsge/references",
        "name": "Packaged Native Dynare Reference Models",
        "description": (
            "Catalog of bundled pure-Python Dynare .mod and .pm reference programs "
            "(DSGE, OccBin, PAC, Ramsey, and IRF matching)."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "puremacro://registry/sources",
        "name": "External Data Connector Registry",
        "description": (
            "Declarative catalog of macro, real-time vintage, microdata, and text "
            "data sources with authentication and redistribution metadata."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "puremacro://datasets/catalog",
        "name": "Offline Benchmark Datasets Catalog",
        "description": (
            "Bundled offline macroeconomic, narrative shock, trade ICIO, and DSGE "
            "benchmark datasets requiring zero network access."
        ),
        "mimeType": "application/json",
    },
    {
        "uri": "puremacro://docs/signal_contract",
        "name": "PureMacro Narrative & Numerical Signal Contract",
        "description": (
            "Specification of RiskIndex SignalQualityReport, document-draw uncertainty "
            "propagation, and non-silent numerical quality verification."
        ),
        "mimeType": "text/markdown",
    },
)

PUREMACRO_MCP_RESOURCES: Mapping[str, dict[str, str]] = MappingProxyType(
    {spec["uri"]: spec for spec in _RAW_RESOURCES}
)

_RAW_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "name": "dynare_migration_audit",
        "description": (
            "Audit a legacy MATLAB/Octave Dynare .mod file and produce a zero-subprocess, "
            "100% pure-Python puremacro migration and verification plan."
        ),
        "arguments": [
            {
                "name": "mod_text",
                "description": "Raw Dynare .mod source text to inspect and migrate.",
                "required": True,
            },
        ],
    },
    {
        "name": "empirical_to_structural_bridge",
        "description": (
            "Design an empirical-to-structural macro workflow bridging Local Projections / "
            "Proxy-SVAR impulse responses to DSGE/HANK moment scoring and robust confidence sets."
        ),
        "arguments": [
            {
                "name": "shock",
                "description": "Identified structural shock name (e.g. monetary_policy, tax, tfp).",
                "required": True,
            },
            {
                "name": "target_vars",
                "description": "Comma-separated target macroeconomic variables (e.g. gdp, inflation, rate).",
                "required": True,
            },
        ],
    },
    {
        "name": "empirical_to_hank_validation",
        "description": (
            "Validate cross-sectional household incidence from empirical distributional Local "
            "Projections against a financed sequence-space HANK transition with <1e-10 conservation auditing."
        ),
        "arguments": [
            {
                "name": "shock",
                "description": "Fiscal or monetary shock column name (e.g. fiscal_shock, mp_shock).",
                "required": True,
            },
            {
                "name": "bin_cols",
                "description": "Comma-separated household wealth/consumption bin columns (e.g. q1,q2,q3,q4,q5).",
                "required": True,
            },
            {
                "name": "closure",
                "description": "Optional HANK fiscal financing closure ('balanced_budget' or 'debt_rule').",
                "required": False,
            },
        ],
    },
    {
        "name": "proxy_svar_weak_iv_audit",
        "description": (
            "Audit external-instrument Proxy-SVAR and LP-IV impulse responses for weak-instrument "
            "bias using Montiel Olea-Stock-Watson (2021) quadratic Anderson-Rubin sets and Olea-Pflueger F_eff."
        ),
        "arguments": [
            {
                "name": "variables",
                "description": "Comma-separated endogenous VAR variables (e.g. policy_rate,gdp,cpi).",
                "required": True,
            },
            {
                "name": "instrument",
                "description": "External proxy/instrument column name (e.g. gk_surprise, rr_tax).",
                "required": True,
            },
            {
                "name": "normalize_var",
                "description": "Optional variable whose impact response is normalized to 1 unit.",
                "required": False,
            },
        ],
    },
    {
        "name": "latam_realtime_nowcast_brief",
        "description": (
            "Produce a real-time macroeconomic nowcasting and Banbura-Modugno news attribution "
            "policy briefing for a Latin American or G7 economy."
        ),
        "arguments": [
            {
                "name": "country",
                "description": "ISO3 country code (e.g. MEX, BRA, CHL, USA).",
                "required": True,
            },
            {
                "name": "as_of",
                "description": "Optional historical information cutoff date (YYYY-MM-DD).",
                "required": False,
            },
            {
                "name": "lang",
                "description": "Optional output language ('en' or 'es').",
                "required": False,
            },
        ],
    },
)

PUREMACRO_MCP_PROMPTS: Mapping[str, dict[str, Any]] = MappingProxyType(
    {spec["name"]: spec for spec in _RAW_PROMPTS}
)


def list_resources() -> list[dict[str, str]]:
    """Return deep copies of the declarative MCP resource descriptors."""
    return [copy.deepcopy(spec) for spec in PUREMACRO_MCP_RESOURCES.values()]


def read_resource(uri: str) -> dict[str, Any]:
    """Read a registered puremacro MCP resource by URI."""
    if not isinstance(uri, str) or uri not in PUREMACRO_MCP_RESOURCES:
        raise UnknownResourceError(
            f"Unknown MCP resource URI {uri!r}; available resources: {sorted(PUREMACRO_MCP_RESOURCES)}"
        )
    meta = PUREMACRO_MCP_RESOURCES[uri]
    mime = meta["mimeType"]

    if uri == "puremacro://dsge/references":
        from importlib.resources import files
        from puremacro.dynamic import _kind

        ref_root = files("puremacro.dsge").joinpath("_references")
        entries: list[dict[str, Any]] = []
        for item in sorted(ref_root.iterdir(), key=lambda p: p.name):
            if not item.name.endswith((".mod", ".pm")):
                continue
            raw_bytes = item.read_bytes()
            txt = raw_bytes.decode("utf-8", errors="replace")
            first_line = next(
                (ln.strip().lstrip("/%* ").strip() for ln in txt.splitlines() if ln.strip()),
                "",
            )
            route = "pac" if "pac_model" in txt else ("companion_pm" if item.name.endswith(".pm") else _kind(txt))
            entries.append(
                {
                    "name": item.name,
                    "route": route,
                    "size_bytes": len(raw_bytes),
                    "header": first_line[:160],
                }
            )
        text_body = json.dumps({"n_references": len(entries), "references": entries}, indent=2, allow_nan=False)
    elif uri == "puremacro://registry/sources":
        from puremacro.fetch import registry

        df = registry.sources()
        records = _to_json_safe(df)
        text_body = json.dumps({"n_sources": len(records), "sources": records}, indent=2, allow_nan=False)
    elif uri == "puremacro://datasets/catalog":
        from puremacro.datasets import list_datasets

        catalog = _to_json_safe(list_datasets())
        text_body = json.dumps({"datasets": catalog}, indent=2, allow_nan=False)
    else:
        doc_candidate = Path(__file__).resolve().parents[1] / "docs" / "signal_contract.md"
        if doc_candidate.is_file():
            text_body = doc_candidate.read_text(encoding="utf-8")
        else:
            text_body = (
                "# PureMacro Signal Contract\n\n"
                "RiskIndex carries optional `quality: SignalQualityReport` and "
                "`draws: pd.DataFrame` fields enabling uncertainty propagation into "
                "downstream Local Projections and SVAR estimators.\n"
            )

    return {
        "contents": [
            {
                "uri": uri,
                "mimeType": mime,
                "text": text_body,
            }
        ]
    }


def list_prompts() -> list[dict[str, Any]]:
    """Return deep copies of the declarative MCP prompt templates."""
    return [copy.deepcopy(spec) for spec in PUREMACRO_MCP_PROMPTS.values()]


def get_prompt(name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Render a registered puremacro MCP prompt with caller arguments."""
    if not isinstance(name, str) or name not in PUREMACRO_MCP_PROMPTS:
        raise UnknownPromptError(
            f"Unknown MCP prompt {name!r}; available prompts: {sorted(PUREMACRO_MCP_PROMPTS)}"
        )
    spec = PUREMACRO_MCP_PROMPTS[name]
    args = dict(arguments or {})
    for arg_spec in spec.get("arguments", ()):
        req_name = arg_spec["name"]
        if arg_spec.get("required") and (req_name not in args or args[req_name] is None or not str(args[req_name]).strip()):
            raise ValueError(f"Missing required prompt argument {req_name!r} for prompt {name!r}")

    if name == "dynare_migration_audit":
        mod_text = str(args["mod_text"])
        prompt_text = (
            "Audit the following Dynare `.mod` specification for 100% pure-Python execution "
            "in `puremacro` (zero MATLAB/Octave dependency):\n\n"
            "1. Call `dsge_inspect_mod` with `ordered=true` on `mod_text` to check syntax coverage, "
            "detected route (`dynare`, `occbin`, `pac`, `commitment`, or `heterogeneity`), and any "
            "`DATA_REQUIRED` or `HOST_SCRIPT` findings.\n"
            "2. Call `dsge_solve_and_audit` (selecting `order` 1, 2, or 3 as declared) to verify "
            "Blanchard-Kahn determinacy, decision rules, moments/IRFs, and equation residuals.\n"
            "3. Report any host-script tail statements that should be replaced with native Python "
            "`puremacro` calls (`pm.dynare`, `read_mod`, `read_occbin_mod`, or `puremacro.dsge.pac`).\n\n"
            f"```dynare\n{mod_text}\n```"
        )
    elif name == "empirical_to_hank_validation":
        shock = str(args["shock"]).strip()
        bin_cols = str(args["bin_cols"]).strip()
        closure = str(args.get("closure") or "balanced_budget").strip()
        prompt_text = (
            f"Run an end-to-end empirical distributional LP to HANK incidence validation for "
            f"shock `{shock}` across household bins `{bin_cols}` (fiscal closure `{closure}`):\n\n"
            "1. Run `preflight_panel` on the dataset to verify regular frequency, finiteness, and stationarity.\n"
            f"2. Call `hank_distributional_bridge` with `shock='{shock}'`, `bin_cols=[...]` (`{bin_cols}`), "
            f"and `closure='{closure}'` to estimate adding-up-constrained distributional LPs (`< 1e-12` error), "
            "solve the HANK group transition (`< 1e-10` population-weighted conservation check), and score "
            "cross-group inequality gradients.\n"
            "3. Call `hank_fiscal_closures` to check aggregate multiplier sensitivity across tax rules.\n"
            "4. Archive the empirical distributional LP specification via `study_run_and_compare` "
            "(`method='distributional_lp'`) and report SHA-256 provenance checksums."
        )
    elif name == "proxy_svar_weak_iv_audit":
        variables = str(args["variables"]).strip()
        instrument = str(args["instrument"]).strip()
        norm_var = str(args.get("normalize_var") or variables.split(",")[0]).strip()
        prompt_text = (
            f"Execute a weak-instrument-robust audit for endogenous variables `{variables}` "
            f"instrumented by external proxy `{instrument}` (normalized on `{norm_var}`):\n\n"
            "1. Run `preflight_panel` on all endogenous variables and the proxy column.\n"
            f"2. Call `proxy_svar_ar_set` with `variables=[...]` (`{variables}`), "
            f"`instrument='{instrument}'`, and `normalize_var='{norm_var}'` to evaluate the Olea-Pflueger "
            "first-stage effective F against the 23.11 cutoff and classify every horizon's exact quadratic "
            "Anderson-Rubin set (`bounded`, `union_of_rays`, `real_line`, or `empty`).\n"
            "3. Cross-check direct 2SLS local projections using `lp_sensitivity_grid` (`estimator='lp_iv'`) "
            "across lag specifications.\n"
            "4. Archive reproducible `proxy_svar_ar` and `lp_iv` records via `study_run_and_compare` "
            "(noting their distinct response conventions: level SVAR IRFs vs. `y[t+h]-y[t-1]` LP-IV)."
        )
    elif name == "latam_realtime_nowcast_brief":
        country = str(args["country"]).strip().upper()
        as_of = str(args.get("as_of") or "latest").strip()
        lang = str(args.get("lang") or "en").strip().lower()
        prompt_text = (
            f"Prepare a real-time macroeconomic nowcast and news-decomposition brief for `{country}` "
            f"(cutoff: `{as_of}`, language: `{lang}`):\n\n"
            f"1. Call `registry_discover_sources` with `kind='vintage'` and `country='{country}'` "
            "to inspect catalogued real-time indicators, units, and vintage semantics.\n"
            "2. Run `connector_freshness_report` (`mode='cache'` or `'recorded'`) to verify provenance "
            "and staleness diagnostics.\n"
            f"3. Call `realtime_nowcast_news` with `country='{country}'`, `decompose_news=true`, and "
            f"`lang='{lang}'` (passing `as_of` if historical) to compute the Kalman DFM point nowcast, "
            "uncertainty bands, and exact Banbura-Modugno (`< 1e-10` identity error) release vs. revision impacts.\n"
            f"4. Synthesize the point nowcast, 68%/90% intervals, and top data-release drivers in `{lang}`."
        )
    else:
        shock = str(args["shock"]).strip()
        target_vars = str(args["target_vars"]).strip()
        prompt_text = (
            f"Execute a complete empirical-to-structural macro bridge for shock `{shock}` "
            f"targeting `{target_vars}` using `puremacro` MCP tools:\n\n"
            "1. Run `preflight_panel` to validate stationarity, missingness, and frequency.\n"
            f"2. Estimate empirical impulse responses for `{target_vars}` to `{shock}` using "
            "`lp_hac` / `lp_sensitivity_grid` (or `proxy_svar_ar_set` for weak-IV-robust SVAR sets).\n"
            "3. Solve the candidate structural `.mod` model via `dsge_solve_and_audit`.\n"
            "4. Align and score structural IRFs against the empirical targets with "
            "`compare_irfs`, `score_irf_against_targets`, `structural_minimum_distance`, and "
            "`identification_robust_set`."
        )

    return {
        "description": spec["description"],
        "messages": [
            {
                "role": "user",
                "content": {
                    "type": "text",
                    "text": prompt_text,
                },
            }
        ],
    }


def list_tools() -> list[dict[str, Any]]:
    """Return deep copies of the declarative MCP tool descriptors."""
    return [copy.deepcopy(spec) for spec in PUREMACRO_MCP_TOOLS.values()]


def call_tool(
    name: str,
    arguments: Mapping[str, Any] | None = None,
    *,
    allowed_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Validate arguments and invoke a registered puremacro MCP tool.

    Returns a JSON-safe dictionary containing no ``NaN`` or ``Inf`` values.
    """
    if not isinstance(name, str) or name not in PUREMACRO_MCP_TOOLS:
        raise UnknownToolError(
            f"Unknown MCP tool {name!r}; available tools: {sorted(PUREMACRO_MCP_TOOLS)}"
        )
    if arguments is None:
        args: Mapping[str, Any] = {}
    elif isinstance(arguments, Mapping):
        args = arguments
    else:
        raise ValueError(f"arguments must be an object/mapping, got {type(arguments).__name__}")

    schema = PUREMACRO_MCP_TOOLS[name]["inputSchema"]
    _validate_object(args, schema, path=f"tools.{name}.arguments")

    resolved_root = _resolve_allowed_root(allowed_root)
    handler = _TOOL_HANDLERS[name]
    raw_result = handler(args, resolved_root)
    return _to_json_safe(raw_result)


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = _to_json_safe(data)
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": _to_json_safe(result)}


def _handle_jsonrpc_message(
    msg: Any,
    *,
    allowed_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(msg, Mapping):
        return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")

    has_id = "id" in msg
    req_id = msg.get("id")
    if has_id and (isinstance(req_id, bool) or (req_id is not None and not isinstance(req_id, (str, int)))):
        return _jsonrpc_error(None, -32600, "Invalid Request: 'id' must be string, integer, or null")

    if msg.get("jsonrpc") != "2.0":
        return _jsonrpc_error(req_id if has_id else None, -32600, "Invalid Request: jsonrpc must be '2.0'")

    method = msg.get("method")
    if not isinstance(method, str) or not method:
        return _jsonrpc_error(req_id if has_id else None, -32600, "Invalid Request: missing method string")

    params = msg.get("params")
    is_notification = not has_id or method.startswith("notifications/")

    if method == "notifications/initialized" or method.startswith("notifications/"):
        return None if not has_id else _jsonrpc_result(req_id, {})

    if not has_id:
        return None

    if method == "initialize":
        req_proto = params.get("protocolVersion") if isinstance(params, Mapping) else None
        negotiated = (
            req_proto
            if isinstance(req_proto, str) and req_proto in _SUPPORTED_PROTOCOL_VERSIONS
            else MCP_PROTOCOL_VERSION
        )
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "serverInfo": {"name": "puremacro", "version": _puremacro_version()},
                "instructions": (
                    "Bounded, read-only computational MCP server for puremacro econometric "
                    "diagnostics, local projections, CCE panel LP, IRF comparison, Native Dynare "
                    "(.mod/.pm) inspection/solving/auditing (orders 1-3, OccBin, PAC, DP), "
                    "DSGE validation scorecards, HANK fiscal closures, identification-robust "
                    "confidence sets, unified workbench dossiers, tariff scenarios, connector "
                    "freshness, and library validation."
                ),
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": list_tools()})

    if method == "resources/list":
        return _jsonrpc_result(req_id, {"resources": list_resources()})

    if method == "resources/read":
        if not isinstance(params, Mapping):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected object for resources/read")
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'uri' must be a non-empty string")
        try:
            return _jsonrpc_result(req_id, read_resource(uri))
        except UnknownResourceError as exc:
            return _jsonrpc_error(req_id, -32602, str(exc))
        except Exception as exc:
            return _jsonrpc_error(req_id, -32603, f"Resource read failed: {exc}")

    if method == "prompts/list":
        return _jsonrpc_result(req_id, {"prompts": list_prompts()})

    if method == "prompts/get":
        if not isinstance(params, Mapping):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected object for prompts/get")
        p_name = params.get("name")
        if not isinstance(p_name, str) or not p_name:
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' must be a non-empty string")
        p_args = params.get("arguments")
        if p_args is not None and not isinstance(p_args, Mapping):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object")
        try:
            return _jsonrpc_result(req_id, get_prompt(p_name, p_args))
        except (UnknownPromptError, ValueError) as exc:
            return _jsonrpc_error(req_id, -32602, str(exc))
        except Exception as exc:
            return _jsonrpc_error(req_id, -32603, f"Prompt rendering failed: {exc}")

    if method == "tools/call":
        if not isinstance(params, Mapping):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected object for tools/call")
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' must be a non-empty string")
        if tool_name not in PUREMACRO_MCP_TOOLS:
            return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}")
        tool_args = params.get("arguments")
        if tool_args is not None and not isinstance(tool_args, Mapping):
            return _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object")

        try:
            payload = call_tool(tool_name, tool_args, allowed_root=allowed_root)
            return _jsonrpc_result(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, allow_nan=False)}],
                    "structuredContent": payload,
                    "isError": False,
                },
            )
        except Exception as exc:
            err_payload = {"error": str(exc), "error_type": type(exc).__name__}
            return _jsonrpc_result(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps(err_payload, allow_nan=False)}],
                    "structuredContent": err_payload,
                    "isError": True,
                },
            )

    if is_notification:
        return None
    return _jsonrpc_error(req_id, -32601, f"Method not found: {method!r}")


class _FramingError(ValueError):
    """Internal sentinel for malformed transport framing or invalid UTF-8."""


def _is_binary_stream(stream: Any) -> bool:
    return not isinstance(stream, io.TextIOBase) and not hasattr(stream, "encoding")


def _read_exact_text_utf8_bytes(stream: Any, n_bytes: int) -> str:
    if n_bytes == 0:
        return ""
    chars: list[str] = []
    total_bytes = 0
    while total_bytes < n_bytes:
        ch = stream.read(1)
        if not ch:
            raise _FramingError("Unexpected EOF while reading Content-Length payload")
        chars.append(ch)
        total_bytes += len(ch.encode("utf-8"))
    if total_bytes != n_bytes:
        raise _FramingError("Content-Length byte boundary split a multi-byte UTF-8 character")
    return "".join(chars)


def _read_exact_bytes(stream: Any, n_bytes: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise _FramingError("Unexpected EOF while reading Content-Length payload")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_next_frame(stdin: Any, binary_in: bool) -> tuple[str | None, str]:
    while True:
        raw_line = stdin.readline()
        if raw_line == (b"" if binary_in else ""):
            return None, "ndjson"
        if binary_in:
            if not isinstance(raw_line, (bytes, bytearray)):
                raise _FramingError("Binary stream returned non-bytes")
            try:
                line_text = bytes(raw_line).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise _FramingError(f"Invalid UTF-8 input: {exc}") from exc
        else:
            line_text = str(raw_line)

        stripped = line_text.strip()
        if not stripped:
            continue
        if stripped.startswith("{") or stripped.startswith("["):
            return stripped, "ndjson"

        # Possible Content-Length header block
        if ":" in stripped:
            headers: dict[str, str] = {}
            cur_line = line_text
            while True:
                k, sep, v = cur_line.partition(":")
                if not sep:
                    raise _FramingError(f"Malformed header line: {cur_line!r}")
                headers[k.strip().lower()] = v.strip()
                nxt = stdin.readline()
                if nxt == (b"" if binary_in else ""):
                    raise _FramingError("Unexpected EOF inside header block")
                nxt_text = bytes(nxt).decode("utf-8") if binary_in else str(nxt)
                if nxt_text.strip() == "":
                    break
                cur_line = nxt_text

            if "content-length" not in headers:
                raise _FramingError("Missing Content-Length header")
            try:
                length = int(headers["content-length"])
            except ValueError as exc:
                raise _FramingError(f"Invalid Content-Length: {headers['content-length']!r}") from exc
            if length < 0 or length > _MAX_MESSAGE_BYTES:
                raise _FramingError(f"Content-Length out of bounds: {length}")

            if binary_in:
                raw_body = _read_exact_bytes(stdin, length)
                try:
                    return raw_body.decode("utf-8"), "content-length"
                except UnicodeDecodeError as exc:
                    raise _FramingError(f"Invalid UTF-8 body: {exc}") from exc
            return _read_exact_text_utf8_bytes(stdin, length), "content-length"

        return stripped, "ndjson"


def _write_frame(stdout: Any, payload: Any, framing: str, binary_out: bool) -> None:
    text = _json_dumps(payload)
    if framing == "content-length":
        body_bytes = text.encode("utf-8")
        header = f"Content-Length: {len(body_bytes)}\r\n\r\n"
        if binary_out:
            stdout.write(header.encode("ascii") + body_bytes)
        else:
            stdout.write(header + text)
    else:
        if binary_out:
            stdout.write((text + "\n").encode("utf-8"))
        else:
            stdout.write(text + "\n")
    stdout.flush()


def serve_stdio(
    stdin: TextIO | BinaryIO | None = None,
    stdout: TextIO | BinaryIO | None = None,
    *,
    allowed_root: str | os.PathLike[str] | None = None,
) -> int:
    """Serve JSON-RPC 2.0 MCP requests over stdio until EOF.

    Automatically detects and preserves per-message framing for both
    newline-delimited JSON and ``Content-Length`` headers.
    """
    in_stream: Any = (
        stdin
        if stdin is not None
        else (getattr(sys.stdin, "buffer", None) or sys.stdin)
    )
    out_stream: Any = (
        stdout
        if stdout is not None
        else (getattr(sys.stdout, "buffer", None) or sys.stdout)
    )
    binary_in = _is_binary_stream(in_stream)
    binary_out = _is_binary_stream(out_stream)

    while True:
        try:
            raw_payload, framing = _read_next_frame(in_stream, binary_in)
        except _FramingError as exc:
            _write_frame(
                out_stream,
                _jsonrpc_error(None, -32700, f"Parse error: {exc}"),
                "content-length",
                binary_out,
            )
            continue

        if raw_payload is None:
            break

        try:
            parsed = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            _write_frame(
                out_stream,
                _jsonrpc_error(None, -32700, f"Parse error: {exc}"),
                framing,
                binary_out,
            )
            continue

        if isinstance(parsed, list):
            if not parsed:
                _write_frame(
                    out_stream,
                    _jsonrpc_error(None, -32600, "Invalid Request: empty batch"),
                    framing,
                    binary_out,
                )
                continue
            responses = [
                resp
                for item in parsed
                if (resp := _handle_jsonrpc_message(item, allowed_root=allowed_root)) is not None
            ]
            if responses:
                _write_frame(out_stream, responses, framing, binary_out)
            continue

        response = _handle_jsonrpc_message(parsed, allowed_root=allowed_root)
        if response is not None:
            _write_frame(out_stream, response, framing, binary_out)

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m puremacro.mcp_server``."""
    parser = argparse.ArgumentParser(
        prog="puremacro.mcp_server",
        description="Read-only computational MCP stdio server for puremacro.",
    )
    parser.add_argument(
        "--allowed-root",
        type=str,
        default=None,
        help="Directory root permitted for read-only CSV/JSON/SQLite path inputs.",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="Print available MCP tools as JSON and exit.",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio"],
        default="stdio",
        help="Transport protocol (only 'stdio' is supported).",
    )
    parsed = parser.parse_args(list(argv) if argv is not None else None)
    if parsed.allowed_root is not None:
        _resolve_allowed_root(parsed.allowed_root)
    if parsed.list_tools:
        print(json.dumps({"tools": list_tools()}, indent=2, allow_nan=False))
        return 0
    return serve_stdio(allowed_root=parsed.allowed_root)


__all__ = [
    "MCP_PROTOCOL_VERSION",
    "PUREMACRO_MCP_PROMPTS",
    "PUREMACRO_MCP_RESOURCES",
    "PUREMACRO_MCP_TOOLS",
    "UnknownPromptError",
    "UnknownResourceError",
    "UnknownToolError",
    "call_tool",
    "get_prompt",
    "list_prompts",
    "list_resources",
    "list_tools",
    "main",
    "read_resource",
    "serve_stdio",
]


if __name__ == "__main__":
    raise SystemExit(main())

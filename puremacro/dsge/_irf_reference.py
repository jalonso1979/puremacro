"""Compare labeled first-order levels and IRFs to a caller-supplied Dynare export."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .inspection import _read_source, inspect_mod
from .model import read_mod


_FIELDS = {"format", "dynare_version", "source_sha256", "order", "impact", "periods",
           "shock", "shock_size", "steady_state", "irfs"}


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _number(value: Any, field: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{field} must contain finite numbers")
    return float(value)


def _reference(path: Path, source: str) -> dict[str, Any]:
    if path.suffix.lower() != ".json":
        raise ValueError("expected a .json reference")
    ref = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(ref, dict) or ref.keys() != _FIELDS or ref["format"] != "puremacro.dynare.irf.v1":
        raise ValueError("expected the fields of puremacro.dynare.irf.v1")
    if ref["source_sha256"] != hashlib.sha256(source.encode("utf-8")).hexdigest():
        raise ValueError("source_sha256 does not match the .mod file")
    for key in ("shock", "dynare_version"):
        if not isinstance(ref[key], str) or not ref[key].strip():
            raise ValueError(f"expected a nonempty {key}")
    if any(type(ref[key]) is not int for key in ("order", "impact", "periods")) or (
        ref["order"] != 1 or ref["impact"] != 0 or ref["periods"] < 1
    ):
        raise ValueError("expected order=1, impact=0 and a positive integer number of periods")
    if _number(ref["shock_size"], "shock_size") <= 0:
        raise ValueError("shock_size must be positive")
    return ref


def _values(ref: dict[str, Any], names: tuple[str, ...]) -> np.ndarray:
    """Row zero is the steady state. Subsequent rows are dates in impact order."""
    for key in ("steady_state", "irfs"):
        if not names or not isinstance(ref[key], dict) or ref[key].keys() != set(names):
            raise ValueError(f"{key} must name every endogenous variable exactly once")
    columns = []
    for name in names:
        values = ref["irfs"][name]
        if not isinstance(values, list) or len(values) != ref["periods"]:
            raise ValueError(f"wrong number of IRF periods for {name}")
        columns.append([_number(ref["steady_state"][name], f"steady_state.{name}"),
                        *(_number(value, f"irfs.{name}") for value in values)])
    return np.asarray(columns).T


def compare_irf_reference(model: Path, reference: Path, tol: float) -> dict[str, Any]:
    """Require one self-contained .mod and a matching one-shock experiment."""
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("--tol must be finite and nonnegative")
    if model.suffix != ".mod" or not model.is_file():
        raise ValueError("expected one .mod file")
    source, _, _ = _read_source(model)
    if ";" not in source or "@#" in source or "@{" in source:
        raise ValueError("expected standalone .mod source without macros or includes")
    ref = _reference(reference, source)
    # Reject scripts and unsupported commands before compiling any equations.
    inspection = inspect_mod(source, ordered=True)
    if inspection.exit_code != 0:
        raise ValueError(inspection.summary())
    commands = [s for s in inspection.statements if s.category == "command"]
    if len(commands) != 1 or commands[0].name != "stoch_simul" or commands[0].variables:
        raise ValueError("expected a single stoch_simul command covering all variables")
    options = commands[0].effective_options
    periods, shock, size = ref["periods"], ref["shock"], ref["shock_size"]
    if options["order"] != 1 or options["irf"] != periods:
        raise ValueError("stoch_simul order or IRF length disagrees with reference")
    spec = read_mod(source)
    cov = spec.shock_cov
    if shock not in spec.shocks or cov is None:
        raise ValueError("expected the reference shock and its variance in the .mod file")
    if not np.array_equal(cov, np.diag(np.diag(cov))) or not np.isfinite(cov).all() or (cov < 0).any():
        raise ValueError("only finite, diagonal shock covariance matrices are supported")
    index = spec.shocks.index(shock)
    if not math.isclose(size, math.sqrt(cov[index, index]), rel_tol=1e-12):
        raise ValueError("shock_size must equal one declared shock standard deviation")

    names = spec.variables
    expected = _values(ref, names)
    solved = spec.solve(order=1)
    irf = solved.irf(shock, horizon=periods - 1, size=size)
    actual = np.vstack([solved.steady_state.loc[list(names)], irf.loc[range(periods), list(names)]])
    with np.errstate(over="ignore", invalid="ignore"):
        errors = np.abs(actual - expected)
    if not np.isfinite(errors).all():
        raise ValueError("non-finite model output or discrepancy")
    # Scan the steady state first, then dates, breaking ties in declaration order.
    first = None
    if np.any(errors > tol):
        row, col = np.unravel_index((errors > tol).argmax(), errors.shape)
        first = dict(quantity="steady_state" if row == 0 else "irf", variable=names[col],
                     horizon=None if row == 0 else int(row - 1), puremacro=float(actual[row, col]),
                     dynare=float(expected[row, col]), abs_error=float(errors[row, col]))
    return dict(status="PASS" if first is None else "FAIL", dynare_version=ref["dynare_version"],
                source_sha256=ref["source_sha256"], order=1, impact=0, periods=periods,
                variables=list(names), shock=shock, shock_size=size, tol=tol,
                max_abs_error=float(errors.max()), first_difference=first)

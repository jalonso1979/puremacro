r"""Translate a small affine fixed point in an external steady-state routine.

Accept only a column b, a square P, s = (eye(n,n) - P) \ b and one
scalar assignment per component of s. Arrays never enter the scalar scope.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import math
import re

import numpy as np

from ._ast import Node

_Rows = tuple[tuple[Node, ...], ...]
_LIMIT = 8
_NAME = r"[A-Za-z][A-Za-z0-9_]{0,62}"
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_OPEN = re.compile(rf"({_NAME})\s*=\s*\[")
_SOLVE = re.compile(
    rf"({_NAME})\s*=\s*\(\s*eye\s*\(\s*([1-9])\s*(?:,\s*\2\s*)?\)"
    rf"\s*-\s*({_NAME})\s*\)\s*\\\s*({_NAME})\s*;"
)
_READ = re.compile(rf"({_NAME})\s*=\s*({_NAME})\s*\(\s*([1-9])\s*\)\s*;")


@dataclass(frozen=True, slots=True)
class _FixedPointEntry(Node):
    """One coordinate, evaluated afresh for each calibration."""

    intercept: tuple[Node, ...]
    transition: _Rows
    index: int

    def variables(self) -> set[tuple[str, int]]:
        return set()

    def parameters(self) -> set[str]:
        return {name for row in (*self.transition, self.intercept)
                for cell in row for name in cell.parameters()}

    def eval(
        self,
        var_values: Mapping[tuple[str, int] | str, float],
        param_values: Mapping[str, float],
    ) -> float:
        n = len(self.intercept)
        b = np.array([v.eval(var_values, param_values) for v in self.intercept], dtype=float)
        a = np.eye(n) - np.array([[v.eval(var_values, param_values) for v in row]
                                  for row in self.transition], dtype=float)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("nonfinite affine steady-state input")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                if np.linalg.cond(a) * np.finfo(float).eps * n >= 1:
                    raise ValueError("singular affine steady-state system")
                x = np.linalg.solve(a, b)
                error = np.abs(a @ x - b)
                scale = np.abs(a) @ np.abs(x) + np.abs(b)
                if not (np.isfinite(x).all() and np.isfinite(scale).all()
                        and (error <= 64 * n * np.finfo(float).eps * scale).all()):
                    raise ValueError("invalid affine steady-state residual")
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            raise ValueError("failed affine steady-state solve") from exc
        return float(x[self.index])


def _literal(
    lines: list[str], start: int, scalar: Callable[[str], Node], forbidden: set[str],
) -> tuple[str, _Rows, int]:
    """Read a literal of scalar names or numbers, preserving row boundaries."""
    match = start < len(lines) and _OPEN.match(lines[start])
    if not match:
        raise ValueError("expected an affine steady-state array")
    parts = []
    for i in range(start, min(len(lines), start + _LIMIT + 2)):
        line = lines[i][match.end():] if i == start else lines[i]
        close = re.search(r"\]\s*;$", line)
        parts.append(line[:close.start()] if close else line)
        if close:
            break
    else:
        raise ValueError("unterminated or oversized affine steady-state array")
    rows = re.split(r";[ \t]*\n?|\n", "\n".join(parts).strip())
    if len(rows) > _LIMIT:
        raise ValueError("oversized affine steady-state array")
    result = []
    for row in rows:
        cells = re.split(r"[ \t]*,[ \t]*|[ \t]+", row.strip())
        if len(cells) > _LIMIT:
            raise ValueError("oversized affine steady-state array")
        for cell in cells:
            if re.fullmatch(_NUMBER, cell):
                if not math.isfinite(float(cell)):
                    raise ValueError("nonfinite affine steady-state constant")
            elif not re.fullmatch(_NAME, cell) or cell in forbidden:
                raise ValueError("expected a scalar name or number in steady-state array")
        result.append(tuple(map(scalar, cells)))
    return match[1], tuple(result), i + 1


def consume_linear(
    lines: list[str], defs: dict[str, Node], scalar: Callable[[str], Node], *,
    reserved: Iterable[str] = (),
) -> bool:
    """Consume the entire fixed point or leave both caller collections untouched.

    The caller passes model symbol names in reserved to protect them from
    temporary arrays. The usual scalar dependency checks still apply.
    """
    if not lines or not _OPEN.match(lines[0]):
        return False
    from ._steady_file import _RESERVED

    forbidden = _RESERVED | {"eye", "Inf", "inf", "nan", "end"}
    b, column, pos = _literal(lines, 0, scalar, forbidden)
    p, rows, pos = _literal(lines, pos, scalar, forbidden)
    n = len(column)
    if any(len(r) != 1 for r in column) or len(rows) != n or any(len(r) != n for r in rows):
        raise ValueError("expected a column and matching square transition matrix")
    solve = pos < len(lines) and _SOLVE.fullmatch(lines[pos])
    if not solve or solve.groups()[1:] != (str(n), p, b):
        raise ValueError("expected a conformable (eye(n,n)-P) solve")
    temporary = {b, p, solve[1]}
    occupied = set(reserved) | defs.keys()
    if len(temporary) != 3 or temporary & (forbidden | occupied) or "eye" in occupied:
        raise ValueError("conflicting temporary in affine steady state")
    intercept = tuple(r[0] for r in column)
    entries: dict[str, _FixedPointEntry] = {}
    used: set[int] = set()
    for _ in range(n):
        pos += 1
        read = pos < len(lines) and _READ.fullmatch(lines[pos])
        if not read or read[2] != solve[1]:
            raise ValueError("expected one scalar export per steady-state component")
        name, index = read[1], int(read[3]) - 1
        if (index >= n or index in used or name in forbidden | temporary
                or name in entries or name in defs):
            raise ValueError("invalid or duplicate affine steady-state export")
        entries[name] = _FixedPointEntry(intercept, rows, index)
        used.add(index)
    # All entries depend on the same scalar inputs.
    if next(iter(entries.values())).parameters() & (temporary | entries.keys()):
        raise ValueError("affine steady-state inputs cannot reference outputs")
    defs.update(entries)
    del lines[:pos + 1]
    return True

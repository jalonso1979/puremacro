"""Narrow calibration diagnostics for external steady-state routines.

The display expression is checked at every calibration. The format string is
never interpreted and the host's console/file I/O is never invoked.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

from ._ast import Node


_DISPLAY = re.compile(
    r"fprintf\s*\(\s*'[a-zA-Z0-9_ .,:=+/-]*%[0-9]{0,2}(?:\.[0-9]{1,2})?[eEfgG]"
    r"(?:\\n)?'\s*,([^,;']+)\)\s*;?"
)
_VECTOR = re.compile(r"([a-zA-Z][a-zA-Z0-9_]{0,62})\s*=\s*NaN\s*\(\s*([1-9][0-9]?)\s*,\s*1\s*\)\s*;")
_TOL = r"([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)"


@dataclass(frozen=True, slots=True)
class _Residuals(Node):
    entries: tuple[Node, ...]
    tolerance: float

    def variables(self):
        return set()

    def parameters(self):
        return set().union(*(entry.parameters() for entry in self.entries))

    def eval(self, var_values, param_values):
        for index, entry in enumerate(self.entries, 1):
            value = float(entry.eval(var_values, param_values))
            if not math.isfinite(value) or abs(value) > self.tolerance:
                raise ValueError(f"steady-state residual {index} returned check=1 "
                                 f"(value {value:g}, tolerance {self.tolerance:g})")
        return 0.0


def consume_checks(lines, defs, scalar, protected):
    """Consume a display or a complete final guarded column of residuals."""
    if not lines:
        return False
    display = _DISPLAY.fullmatch(lines[0])
    if display:
        if {"fprintf", "ans"} & (protected | defs.keys()):
            raise ValueError("ambiguous steady-state display")
        defs[f"$display{len(defs)}"] = scalar(display[1].strip())
        lines.pop(0)
        return True

    vector = _VECTOR.fullmatch(lines[0])
    if not vector:
        return False
    name, size = vector[1], int(vector[2])
    if (name in protected or name in defs or name in {"max", "abs", "if", "end", "return"}
            or {"max", "abs"} & (protected | defs.keys())):
        raise ValueError("ambiguous steady-state residual name")
    if size > 64 or len(lines) != size + 5:
        raise ValueError("expected a final block of 1 to 64 steady-state residuals")
    entries = []
    for i in range(1, size + 1):
        row = re.fullmatch(rf"{name}\s*\(\s*{i}\s*\)\s*=\s*([^;]+);", lines[i])
        if not row:
            raise ValueError(f"expected steady-state residual {name}({i})")
        entries.append(scalar(row[1]))
    guard = re.fullmatch(
        rf"if\s+max\s*\(\s*abs\s*\(\s*{name}\s*\)\s*>\s*{_TOL}\s*\)", lines[-4]
    )
    if (not guard or not math.isfinite(float(guard[1]))
            or not re.fullmatch(r"check\s*=\s*1\s*;", lines[-3])
            or lines[-2:] != ["return;", "end"]):
        raise ValueError("expected a complete max(abs(...)) residual guard with check=1")
    defs[f"$residuals{len(defs)}"] = _Residuals(tuple(entries), float(guard[1]))
    lines.clear()
    return True

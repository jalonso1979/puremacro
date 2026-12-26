"""Bounded square fsolve calibrations with one checked sibling routine.

The accepted version switch only chooses solver tolerances. Native calibration
uses the portable optimset branch, with explicit checks on every residual.
No host version check, function handle, host options or helper code runs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
import stat

from ._ast import Node

_NAME = r"[a-zA-Z][a-zA-Z0-9_]{0,62}"
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_OPTIONS = (
    "if matlab_ver_less_than('9.1')",
    "options=optimset('TolFun',1e-10,'TolX',1e-10);",
    "else",
    "options=optimoptions('fsolve','FunctionTolerance',1e-15,'OptimalityTolerance',1e-15);",
    "end",
)
_FAILED = ("if exitflag<1", "check=1;", "return;", "end")
_CALL = re.compile(
    rf"\[\s*({_NAME})\s*,\s*fval\s*,\s*exitflag\s*\]\s*=\s*fsolve\s*\(\s*"
    rf"@\(\s*({_NAME})\s*\)\s*({_NAME})\s*\(([^()]*)\)\s*,\s*"
    r"\[([^\[\]]+)\]\s*,\s*options\s*\)\s*;"
)
_MAX_BYTES = 32768
_TOL = 1e-10


@dataclass(frozen=True, slots=True)
class _SystemEntry(Node):
    arguments: tuple[str, ...]
    coordinates: tuple[str, ...]
    equations: tuple[Node, ...]
    seed: tuple[float, ...]
    index: int

    def variables(self):
        return set()

    def parameters(self):
        return set(self.arguments)

    def eval(self, var_values, param_values):
        from ._steady_fsolve import solve_nonlinear_system

        inputs = {name: float(param_values[name]) for name in self.arguments}
        if not all(map(math.isfinite, inputs.values())):
            raise ValueError("nonfinite fsolve system input")

        def residual(x):
            if not all(map(math.isfinite, x)):
                raise ValueError("nonfinite fsolve system candidate")
            scope = {**inputs, **dict(zip(self.coordinates, map(float, x), strict=True))}
            values = [float(eq.eval({}, scope)) for eq in self.equations]
            if not all(map(math.isfinite, values)):
                raise ValueError("nonfinite fsolve system residual")
            return values

        result, fval, flag, message = solve_nonlinear_system(
            residual, self.seed, tolf=_TOL, tolx=_TOL, maxfev=1000
        )
        error = float(max(map(abs, fval))) if all(map(math.isfinite, fval)) else math.inf
        if flag != 1 or error > _TOL:
            raise ValueError(f"fsolve system failed (max residual {error:g}): {message}")
        return float(result[self.index])


def _source(path, sources):
    """Reuse the exact inspected bytes when attaching a model for a solve."""
    key = str(path)
    if key not in sources:
        if (len(sources) >= 32 or path.is_symlink() or not path.is_file()
                or path.stat().st_size > _MAX_BYTES):
            raise ValueError(f"expected regular fsolve sibling {path.name} (32 KiB maximum)")
        flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(os.open(path, flags), "rb") as file:
            if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                raise ValueError(f"expected regular fsolve sibling {path.name}")
            raw = file.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError(f"oversized fsolve sibling {path.name}")
        from ._mod_text import decode_mod

        sources[key] = decode_mod(raw)
    return sources[key]


def _names(raw):
    names = tuple(part.strip() for part in raw.split(","))
    if (not 2 <= len(names) <= 33 or len(set(names)) != len(names)
            or not all(re.fullmatch(_NAME, s) for s in names)):
        raise ValueError("expected a vector and 1 to 32 distinct named scalar inputs")
    return names


def _unpack(lines, vector, n):
    names = []
    for i in range(1, n + 1):
        match = re.fullmatch(rf"({_NAME})\s*=\s*{vector}\s*\(\s*{i}\s*\)\s*;", lines[i-1])
        if not match or match[1] in names:
            raise ValueError(f"expected a distinct name for {vector}({i})")
        names.append(match[1])
    return tuple(names)


def _equations(text, helper, inputs, coords, forbidden, scalar):
    from ._steady_file import _lines

    body = list(_lines(text))
    n = len(coords)
    if len(body) != 2*n+2 or body[-1] != "end":
        raise ValueError("expected only indexed input and residual assignments")
    header = re.fullmatch(rf"function\s+({_NAME})\s*=\s*{helper}\s*\(([^()]*)\)", body[0])
    if (not header or _names(header[2]) != inputs or header[1] in forbidden
            or _unpack(body[1:], inputs[0], n) != coords):
        raise ValueError("fsolve helper disagrees with solver inputs or output order")
    known = set(inputs[1:] + coords)
    equations = []
    used = set()
    for i in range(1, n + 1):
        row = re.fullmatch(rf"{header[1]}\s*\(\s*{i}\s*\)\s*=\s*([^;]+);", body[n+i])
        if not row:
            raise ValueError(f"missing fsolve equation {i}")
        expr = scalar(row[1])
        refs = expr.parameters()
        if refs - known or not refs.intersection(coords):
            raise ValueError(f"invalid symbols in fsolve equation {i}")
        used.update(refs)
        equations.append(expr)
    if set(coords) - used:
        raise ValueError("fsolve must constrain every coordinate")
    return tuple(equations)


def consume_system(lines, defs, scalar, protected, path, sources):
    """Consume a checked 2–4 equation root block or leave the statements intact."""
    from ._steady_file import _RESERVED, _compact

    if not lines or not re.match(r"if\s+matlab_ver_less_than\b", lines[0]):
        return False
    if tuple(map(_compact, lines[:5])) != _OPTIONS or tuple(map(_compact, lines[6:10])) != _FAILED:
        raise ValueError("unsupported fsolve options or failure return")
    call = _CALL.fullmatch(lines[5])
    if not call:
        raise ValueError("expected a named fsolve helper and a literal starting column")
    result, vector, helper, args, initial = call.groups()
    inputs = _names(args)
    values = [s.strip() for s in initial.split(";")]
    n = len(values)
    if (not 2 <= n <= 4 or len(lines) < 10 + n or
            not all(re.fullmatch(_NUMBER, s) and math.isfinite(float(s)) for s in values)):
        raise ValueError("expected 2 to 4 finite fsolve seeds and their scalar outputs")
    coords = _unpack(lines[10:], result, n)
    functions = {"matlab_ver_less_than", "fsolve", "optimoptions"}
    reserved = _RESERVED | functions | {"end", "if", "else", "return", "function", "for",
                                         "while", "global", "persistent", "inf", "Inf", "nan"}
    names = (result, helper, *inputs, *coords)
    occupied = protected | defs.keys()
    if (inputs[0] != vector or len(set(names)) != len(names) or reserved.intersection(names)
            or ({result, vector, helper} | (functions - _RESERVED)) & occupied
            or defs.keys() & set(coords)):
        raise ValueError("conflicting fsolve helper, input or output name")
    sibling = path.with_name(helper + ".m")
    try:
        equations = _equations(_source(sibling, sources), helper, inputs, coords,
                               reserved | {helper, *inputs, *coords}, scalar)
    except ValueError as exc:
        raise ValueError(f"{sibling.name}: {exc}") from exc
    seed = tuple(map(float, values))
    for i, name in enumerate(coords):
        defs[name] = _SystemEntry(inputs[1:], coords, equations, seed, i)
    del lines[:10+n]
    return True

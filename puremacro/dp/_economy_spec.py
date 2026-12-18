"""Compile a named market system using the existing DP expression grammar."""

from __future__ import annotations

import re
from types import MappingProxyType

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import _expr
from ._expr import ModelSpecError
from ._ha_spec import _match
from .modfile import _IDENT, _assignment, _count, _Numbers, _read_source, _statements
from .processes import Jump

_BLOCKS = (
    "inputs",
    "unknowns",
    "household",
    "model",
    "aggregates",
    "equilibrium",
    "checks",
    "transition",
    "terminal",
)
_RESERVED = {
    "a",
    "z",
    "income",
    "c",
    "date",
    "periods",
    "true",
    "false",
    "mean",
    "euler_max",
    "euler_mean",
    "constrained_share",
    "market_residual",
    "check_residual",
}
_OPTIONS = {"tol", "euler_tol", "egm_tol", "max_iter", "egm_max_iter", "tail_tol"}


def _number(value, name):
    arr = np.asarray(value)
    if arr.ndim != 0 or arr.dtype.kind not in "ifu" or not np.isfinite(arr):
        raise ModelSpecError(f"{name} must be a finite scalar")
    return float(arr)


def _equation(text, scope):
    """Compile identifiers as positional slots only after checking names and timing."""
    node = _expr.parse(text, variables=("a", "z", "c"))
    inputs: list[str] = []

    def resolve(name, lead):
        if lead and (name, lead) != ("a", 1):
            raise ModelSpecError(f"unsupported timing in {text!r}")
        key = "a(+1)" if lead else name
        if key not in scope:
            raise ModelSpecError(f"{key!r} not available in {text!r}")
        if key not in inputs:
            inputs.append(key)
        return f"x{inputs.index(key)}"

    body = _expr.emit(node, resolve)
    fn = _expr.compile_function("equation", [f"x{i}" for i in range(len(inputs))], [], body)

    def evaluate(values):
        try:
            result = np.asarray(fn(*(values[k] for k in inputs)))
            if not np.isrealobj(result) or not np.isfinite(result).all():
                raise ArithmeticError
            return result.astype(float, copy=False)
        except (ArithmeticError, ValueError, TypeError) as exc:
            raise ValueError(f"cannot evaluate {text!r} at these prices") from exc

    return evaluate


def _household(hh, numbers):
    if set(hh) != {"state a", "exogenous z", "choose", "income", "c", "maximize"}:
        raise ModelSpecError("household needs state a, exogenous z, choose, income, c and maximize")
    if not re.fullmatch(r"a\s*\(\s*\+1\s*\)", hh["choose"]):
        raise ModelSpecError("expected choose a(+1)")
    _match(hh["c"], "(1+r)*a+income-a(+1)", {})
    slots = {}
    if re.match(r"log\s*\(", hh["maximize"]):
        _match(hh["maximize"], "log(c)", slots)
        gamma = 1.0
    else:
        _match(hh["maximize"], "crra(c,_gamma)", slots)
        gamma = _number(numbers.visit(slots["_gamma"]), "risk aversion")
    if not 0 < numbers.parameters.get("beta", 0.0) < 1 or gamma <= 0:
        raise ModelSpecError("declare 0 < beta < 1 and positive risk aversion")
    assets = np.asarray(numbers.evaluate(hh["state a"]), dtype=float)
    if assets.ndim != 1 or len(assets) < 3 or np.any(np.diff(assets) <= 0):
        raise ModelSpecError("state a needs at least three increasing nodes")
    process = numbers.process(hh["exogenous z"])
    if isinstance(process, Jump):
        raise ModelSpecError("use discrete time Markov shocks")
    z, P = (np.array(x, dtype=float, copy=True) for x in process.discretize())
    if (
        z.ndim != 1
        or len(z) < 2
        or len(np.unique(z)) != len(z)
        or not np.isfinite(z).all()
        or P.shape != (len(z), len(z))
        or not np.isfinite(P).all()
        or np.any(P < 0)
        or np.max(np.abs(P.sum(1) - 1)) > 1e-12
        or connected_components(csr_matrix(P), connection="strong")[0] != 1
    ):
        raise ModelSpecError("require distinct states and an irreducible Markov chain")
    if len(assets) * len(z) ** 2 > 1_000_000 or len(assets) * len(z) > 50_000:
        raise ModelSpecError("asset and shock grids too large")
    for x in (assets, z, P):
        x.setflags(write=False)
    return assets, z, P, gamma


def _build(blocks, numbers, options):
    from .economy import Economy

    for required in ("unknowns", "household", "model", "aggregates", "equilibrium", "checks"):
        if not blocks.get(required):
            raise ModelSpecError(f"missing or empty {required} block")
    params = numbers.parameters
    names = set(_RESERVED)
    for group in (
        params,
        blocks.get("inputs", {}),
        blocks["unknowns"],
        blocks["model"],
        blocks["aggregates"],
        blocks["checks"],
    ):
        if names.intersection(group):
            raise ModelSpecError(f"reserved or repeated name {sorted(names.intersection(group))}")
        names.update(group)
    if set(blocks["unknowns"]) != set(blocks["equilibrium"]):
        raise ModelSpecError("each unknown needs exactly one matching equilibrium equation")
    if "r" not in blocks["model"] or "r" in params:
        raise ModelSpecError("model must define the net return r")
    inputs, guess = (
        {k: _number(numbers.evaluate(v), k) for k, v in blocks.get(b, {}).items()}
        for b in ("inputs", "unknowns")
    )
    if len(guess) > 20:
        raise ModelSpecError("at most 20 simultaneous unknowns")
    hh = blocks["household"]
    a, z, P, gamma = _household(hh, numbers)
    allowed = set(params) | set(inputs) | set(guess)
    macro = {}
    for name, text in blocks["model"].items():
        mean = re.fullmatch(r"mean\s*\((.*)\)", text, flags=re.DOTALL)
        if mean:
            macro[name] = (True, _equation(mean[1], allowed | {"z"}))
        else:
            macro[name] = (False, _equation(text, allowed))
        allowed.add(name)
    income = _equation(hh["income"], allowed | {"z"})
    totals = {
        k: _equation(v, allowed | {"a", "z", "a(+1)", "income", "c"})
        for k, v in blocks["aggregates"].items()
    }
    allowed.update(totals)
    markets = {k: _equation(blocks["equilibrium"][k], allowed) for k in guess}
    checks = {k: _equation(v, allowed) for k, v in blocks["checks"].items()}
    if options.pop("method", "egm") != "egm" or set(options) - _OPTIONS:
        raise ModelSpecError(f"use egm with options from {sorted(_OPTIONS)}")
    for k, x in options.items():
        if k.endswith("iter"):
            options[k] = _count(x)
        elif not 0 < _number(x, k) < 1:
            raise ModelSpecError(f"{k} must be in (0,1)")
    transition = blocks.get("transition", {})
    terminal = blocks.get("terminal", {})
    if "transition" in blocks and "periods" not in transition:
        raise ModelSpecError("transition needs periods")
    if "terminal" in blocks and "transition" not in blocks:
        raise ModelSpecError("terminal needs a transition")
    horizon = _count(numbers.evaluate(transition["periods"])) if transition else 0
    paths = {k: numbers.evaluate(v) for k, v in transition.items() if k != "periods"}
    end = {k: _number(numbers.evaluate(v), k) for k, v in terminal.items()}
    for x in paths.values():
        if isinstance(x, np.ndarray):
            x.setflags(write=False)
    wrap = MappingProxyType
    model = Economy(
        wrap(params),
        a,
        z,
        P,
        gamma,
        wrap(inputs),
        wrap(guess),
        wrap(macro),
        income,
        wrap(totals),
        wrap(markets),
        wrap(checks),
        horizon,
        wrap(paths),
        wrap(end),
        "\n".join(k + " = " + v for k, v in blocks["equilibrium"].items()),
        **options,
    )
    if horizon:
        model._schedule(horizon, paths, end)
    return model


def read_economy(source, params):
    text, label, _ = _read_source(source)
    declared: set[str] = set()
    overrides = dict(params or {})
    values: dict[str, float] = {}
    numbers = _Numbers(values)
    blocks: dict[str, dict[str, str]] = {}
    current = None
    options = None
    line = 1
    try:
        for stmt in _statements(text, label):
            line, s = stmt.line, stmt.text
            if s == "end":
                if current is None:
                    raise ModelSpecError("unexpected end")
                current = None
            elif current is not None:
                if current == "household" and re.match(r"(choose|maximize)\s", s):
                    key, value = s.split(None, 1)
                elif current == "household" and re.match(r"(state|exogenous)\s", s):
                    kind, equation = s.split(None, 1)
                    name, value = _assignment(equation)
                    key = kind + " " + name
                else:
                    key, value = _assignment(s)
                # A false comparison becomes 0.0 in the array compiler, which
                # would look like exact accounting. Keep comparisons (including
                # wrapped comparisons) in aggregates, where indicators are useful.
                if current == "checks" and re.search(r"[=<>]", value):
                    raise ModelSpecError(
                        f"accounting check {key!r} requires a signed residual. "
                        f"Replace the comparison {value!r} with a difference, "
                        f"for example {key} = (left_side) - (right_side)"
                    )
                if key in blocks[current]:
                    raise ModelSpecError(f"duplicate {key!r} in {current}")
                blocks[current][key] = value
            elif s in _BLOCKS:
                if s in blocks:
                    raise ModelSpecError(f"duplicate {s} block")
                current = s
                blocks[current] = {}
            elif re.match(r"solve\s*\(", s):
                _, args, kw = numbers.call(s, "solve")
                if args or options is not None:
                    raise ModelSpecError("one solve command with named options is supported")
                options = kw
            elif blocks or options is not None:
                raise ModelSpecError(f"unexpected declaration {s!r}")
            elif re.match(r"parameters\s+", s):
                for name in s.split()[1:]:
                    if not _IDENT.fullmatch(name) or name in declared:
                        raise ModelSpecError(f"invalid or repeated parameter {name!r}")
                    declared.add(name)
            else:
                name, expr = _assignment(s)
                if name in values or name not in declared:
                    raise ModelSpecError(f"undeclared or repeated parameter {name!r}")
                values[name] = _number(overrides.get(name, numbers.evaluate(expr)), name)
        if current is not None:
            raise ModelSpecError(f"unclosed block {current}")
        if set(overrides) - declared or declared - values.keys():
            raise ModelSpecError("unknown override or uncalibrated parameter")
        return _build(blocks, numbers, options or {})
    except (TypeError, ValueError, ArithmeticError, RecursionError) as exc:
        raise ModelSpecError(f"{label}:{line}: {exc}") from exc

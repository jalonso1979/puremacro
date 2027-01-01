"""Compile a named market system using the existing DP expression grammar."""

from __future__ import annotations

import ast
import re
from types import MappingProxyType

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import _expr
from ._economy_markets import _EquationError, compile_markets
from ._expr import ModelSpecError
from ._ha_spec import _match
from .modfile import _IDENT, _assignment, _count, _Numbers, _read_source, _statements
from .processes import Jump

_BLOCKS = (
    "inputs",
    "unknowns",
    "stocks",
    "types",
    "household",
    "model",
    "aggregates",
    "equilibrium",
    "targets",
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


def _equation(text, scope, parameters, *, dated=(), target=None):
    """Compile identifiers as positional slots only after checking names and timing."""
    # The shared parser expands diff(x) to x - x(-1). Mark all time-varying
    # names so an unsupported lag cannot silently become x - x.
    node = _expr.parse(text, variables=scope - parameters.keys())
    inputs: list[tuple[str, int]] = []
    if isinstance(node, _expr.Var) and node.name == target and abs(node.lead) == 1:
        raise ModelSpecError(
            f"unsupported identity {target} = {text}. This leaves the stationary level undetermined"
        )

    def resolve(name, lead):
        if (name, lead) == ("a", 1) and "a(+1)" in scope:
            # This is a household policy at t, never a shifted aggregate series.
            name, lead = "a(+1)", 0
        if lead and (name not in dated or abs(lead) != 1):
            raise ModelSpecError(
                f"unsupported timing {name}({lead:+d}) in {text!r}. "
                "Use (-1) or (+1) on inputs or unknowns in model, equilibrium or checks"
            )
        if name not in scope:
            raise ModelSpecError(f"{name!r} not available in {text!r}")
        key = name, lead
        if key not in inputs:
            inputs.append(key)
        return f"x{inputs.index(key)}"

    body = _expr.emit(node, resolve)
    fn = _expr.compile_function("equation", [f"x{i}" for i in range(len(inputs))], [], body)

    def evaluate(values):
        try:
            args = (values.shifted(k, lead) if lead else values[k] for k, lead in inputs)
            result = np.asarray(fn(*args))
            if not np.isrealobj(result) or not np.isfinite(result).all():
                raise ArithmeticError
            return result.astype(float, copy=False)
        except (ArithmeticError, ValueError, TypeError) as exc:
            raise ValueError(f"cannot evaluate {text!r} at these prices") from exc

    evaluate._node = node
    evaluate._uses_timing = any(lead for _, lead in inputs)
    return evaluate


def _conditional_mean(fn, kind, weight):
    # Retrieve the permanent type directly, so even labels like Inf cannot
    # be confused with mathematical tokens when the expression is compiled.
    def evaluate(values):
        return values[kind] * fn(values) / weight

    # The type indicator and its probability are fixed at this calibration.
    evaluate._node = fn._node
    evaluate._uses_timing = fn._uses_timing
    return evaluate


def _types(block, numbers):
    """Permanent population weights and discount factors, in declaration order."""
    if block is None:
        return {}
    if not 1 <= len(block) <= 50:
        raise ModelSpecError("the types block needs between 1 and 50 named households")
    types = {}
    for name, text in block.items():
        pair = numbers._parse(text)
        if not isinstance(pair, ast.List) or len(pair.elts) != 2:
            raise ModelSpecError(f"type {name} needs [population share, beta]")
        with np.errstate(all="raise"):
            share = _number(numbers.visit(pair.elts[0]), f"{name} share")
            beta = _number(numbers.visit(pair.elts[1]), f"{name} beta")
        if not 0 < share <= 1 or not 0 < beta < 1:
            raise ModelSpecError(f"type {name} needs a positive share and 0 < beta < 1")
        types[name] = (share, beta)
    if abs(sum(w for w, _ in types.values()) - 1) > 1e-12:
        raise ModelSpecError("type shares must sum to one")
    return types


def _household(hh, numbers, types):
    keys = {"state a", "exogenous z", "choose", "income", "c", "maximize"}
    endogenous = "net_wage" in hh or "transfer" in hh or "hours" in hh.get("choose", "")
    if endogenous:
        keys.update({"net_wage", "transfer"})
        if set(hh) != keys:
            raise ModelSpecError("labor choice needs net_wage, transfer, income, c and maximize")
    if set(hh) != keys:
        raise ModelSpecError("household needs state a, exogenous z, choose, income, c and maximize")
    choose = r"a\s*\(\s*\+1\s*\)" + (r"\s*,\s*hours" if endogenous else "")
    if not re.fullmatch(choose, hh["choose"]):
        raise ModelSpecError("expected choose a(+1), hours" if endogenous else "expected choose a(+1)")
    _match(hh["c"], "(1+r)*a+income-a(+1)", {})
    slots = {}
    log = re.match(r"log\s*\(", hh["maximize"])
    utility = "log(c)" if log else "crra(c,_gamma)"
    if endogenous:
        _match(hh["income"], "net_wage*hours+transfer", {})
        utility += "-_chi*hours^(1+_nu)/(1+_nu)"
    _match(hh["maximize"], utility, slots)
    gamma = 1.0 if log else _number(numbers.visit(slots["_gamma"]), "risk aversion")
    labor = None
    if endogenous:
        chi = _number(numbers.visit(slots["_chi"]), "hours disutility")
        nu = _number(numbers.visit(slots["_nu"]), "inverse Frisch elasticity")
        if chi <= 0 or nu <= 0:
            raise ModelSpecError("labor requires positive hours disutility and inverse Frisch elasticity")
        labor = (chi, nu)
    if (not types and not 0 < numbers.parameters.get("beta", 0.0) < 1) or gamma <= 0:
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
    size = max(1, len(types)) * len(assets) * len(z)
    if size * len(z) > 1_000_000 or size > 50_000:
        raise ModelSpecError("asset and shock grids too large")
    for x in (assets, z, P):
        x.setflags(write=False)
    return assets, z, P, gamma, labor


def _build(blocks, numbers, options, lines):
    from .economy import Economy

    for required in ("unknowns", "household", "model", "aggregates", "checks"):
        if not blocks.get(required):
            raise ModelSpecError(f"missing or empty {required} block")
    params = numbers.parameters
    names = set(_RESERVED)
    if "net_wage" in blocks["household"]:
        names.update({"net_wage", "hours", "transfer", "hours_error", "budget_error"})
    for group in (
        params,
        blocks.get("inputs", {}),
        blocks.get("types", {}),
        blocks["unknowns"],
        blocks["model"],
        blocks["aggregates"],
        blocks["checks"],
    ):
        if names.intersection(group):
            raise ModelSpecError(f"reserved or repeated name {sorted(names.intersection(group))}")
        names.update(group)
    if "r" not in blocks["model"] or "r" in params:
        raise ModelSpecError("model must define the net return r")
    inputs, guess = (
        {k: _number(numbers.evaluate(v), k) for k, v in blocks.get(b, {}).items()}
        for b in ("inputs", "unknowns")
    )
    if len(guess) > 20:
        raise ModelSpecError("at most 20 simultaneous unknowns")
    hh = blocks["household"]
    types = _types(blocks.get("types"), numbers)
    a, z, P, gamma, labor = _household(hh, numbers, types)
    dated = set(inputs) | set(guess)
    allowed = set(params) | dated

    def equation(block, key, scope, expr=None):
        text = blocks[block][key] if expr is None else expr
        try:
            return _equation(
                text, scope, params,
                dated=dated if block in ("model", "checks") else (),
            )
        except ModelSpecError as exc:
            raise _EquationError(lines[block, key], f"{block}.{key}: {exc}") from exc

    macro = {}
    for name, text in blocks["model"].items():
        mean = re.fullmatch(r"mean\s*\((.*)\)", text, flags=re.DOTALL)
        if mean:
            macro[name] = (True, equation("model", name, allowed | {"z"}, mean[1]))
        else:
            macro[name] = (False, equation("model", name, allowed))
        allowed.add(name)
    individual = allowed | set(types) | {"z"}
    # With endogenous labor the exogenous endowment is the transfer.
    # Labor income is added at the household's actual hours in _clear.
    income = equation("household", "transfer" if labor else "income", individual)
    net_wage = equation("household", "net_wage", individual) if labor else None
    if labor:
        individual |= {"hours", "net_wage", "transfer"}
    # Expand conditional means at compile time so they share the same market
    # dependencies, timing checks and derivative paths as written aggregates.
    totals = {}
    fields = individual | {"a", "a(+1)", "income", "c"}
    for key, text in blocks["aggregates"].items():
        grouped = re.fullmatch(r"by_type\s*\((.*)\)", text, flags=re.DOTALL)
        if grouped is None:
            totals[key] = equation("aggregates", key, fields)
            continue
        line = lines["aggregates", key]
        if not types:
            raise _EquationError(line, f"aggregates.{key}: by_type requires a types block")
        expr = grouped[1]
        totals[key] = equation("aggregates", key, fields, expr)
        for kind, (weight, _) in types.items():
            column = f"{key}_{kind}"
            if column in names:
                raise _EquationError(line, f"aggregates.{key}: repeated by_type name {column}")
            names.add(column)
            totals[column] = _conditional_mean(totals[key], kind, weight)
    allowed.update(totals)

    def market_side(text, target):
        return _equation(text, allowed, params, dated=dated, target=target)

    markets = compile_markets(
        blocks.get("equilibrium", {}), lines, guess, macro, income, net_wage, totals, market_side
    )
    stocks = blocks.get("stocks", {})
    if "stocks" in blocks and not stocks:
        raise _EquationError(lines["stocks", None], "stocks needs a closing stock = target input")
    for stock, target in stocks.items():
        line = lines["stocks", stock]
        if stock not in guess or target not in inputs:
            raise _EquationError(
                line, f"stocks requires a declared unknown = input, got {stock} = {target}"
            )
        equations = [fn for _, fn in macro.values()]
        equations.extend(side for row in markets.values() for side in (row.left, row.right))
        if not any((stock, -1) in fn._node.variables() for fn in equations):
            raise _EquationError(
                line, f"reference inherited {stock}(-1) in model or equilibrium"
            )
    checks = {k: equation("checks", k, allowed) for k in blocks["checks"]}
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
        "\n".join(
            f"{row.name} (line {row.line}, matched to {key}): {row.equation}"
            for key, row in markets.items()
        ),
        types=wrap(types),
        stock_targets=wrap(stocks),
        labor=labor,
        _net_wage=net_wage,
        _asset_expression=hh["state a"],
        **options,
    )
    if horizon:
        model._schedule(horizon, paths, end)
    return model


def read_economy(source, params, *, validate_only=False):
    text, label, _ = _read_source(source)
    declared: set[str] = set()
    overrides = dict(params or {})
    assignments = {}
    values: dict[str, float] = {}
    numbers = _Numbers(values)
    blocks: dict[str, dict[str, str]] = {}
    lines = {}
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
                if current in {"equilibrium", "targets"}:
                    # The two sides need not contain a bare unknown. Keep
                    # every row until its incidence can be resolved.
                    key, value = str(len(blocks[current])), s
                elif current == "household" and re.match(r"(choose|maximize)\s", s):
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
                lines[current, key] = line
            elif s in _BLOCKS:
                if s in blocks:
                    raise ModelSpecError(f"duplicate {s} block")
                current = s
                blocks[current] = {}
                lines[current, None] = line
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
                assignments[name] = expr
                values[name] = _number(overrides.get(name, numbers.evaluate(expr)), name)
        if current is not None:
            raise ModelSpecError(f"unclosed block {current}")
        if set(overrides) - declared or declared - values.keys():
            raise ModelSpecError("unknown override or uncalibrated parameter")

        def build(calibration):
            # Re-evaluate assignments in source order, including derived
            # parameters, type shares, grids, inputs and transition paths.
            updated = {}
            trial = _Numbers(updated)
            for name, expr in assignments.items():
                value = calibration[name] if name in calibration else trial.evaluate(expr)
                updated[name] = _number(value, name)
            return _build(blocks, trial, dict(options or {}), lines)

        model = _build(blocks, numbers, dict(options or {}), lines)
        if "targets" not in blocks:
            return model
        from ._economy_calibration import calibrate, parse_targets

        line = lines["targets", None]
        targets = parse_targets(model, blocks["targets"], lines, assignments, overrides)
        if validate_only:
            return model
        return calibrate(model, targets, overrides, build)
    except (TypeError, ValueError, ArithmeticError, RecursionError) as exc:
        if isinstance(exc, _EquationError):
            line = exc.line
        raise ModelSpecError(f"{label}:{line}: {exc}") from exc

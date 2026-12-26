"""Structural equation checks for the single-asset HA compiler."""
from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ._expr import ModelSpecError
from .ha import HAModel
from .ha_risk import RiskEconomy
from .modfile import _IDENT, _Numbers, _assignment, _linspace, _read_source, _statements
from .processes import Jump

_RESERVED = {"a", "z", "w", "r", "c", "K", "L", "Y", "true", "false"}
_SOLVE = {"method", "bracket", "tol", "egm_tol", "egm_max_iter", "euler_tol", "max_iter"}


def _match(text, pattern, bindings):
    """Unify a structural equation and its free coefficient expressions.

    Each _name in a template binds a subtree. A repeated slot must refer
    to the same expression even if two calibrations are equal today.
    """
    def equal(x, template):
        if isinstance(template, ast.Name) and template.id.startswith("_"):
            previous = bindings.setdefault(template.id, x)
            return ast.dump(previous) == ast.dump(x)
        if isinstance(template, ast.AST):
            return type(x) is type(template) and all(
                equal(getattr(x, name), value) for name, value in ast.iter_fields(template))
        if isinstance(template, list):
            return len(x) == len(template) and all(equal(i, j) for i, j in zip(x, template))
        return (type(x) is type(template) or not isinstance(x, bool)) and x == template

    if not equal(_Numbers._parse(text), _Numbers._parse(pattern)):
        raise ModelSpecError(f"unsupported or inconsistent equation {text!r}, expected {pattern}")


def _compile(blocks: dict[str, dict], numbers: _Numbers, options: dict[str, Any]) -> HAModel:
    if "household" not in blocks or "equilibrium" not in blocks:
        raise ModelSpecError("require household and equilibrium blocks")
    hh = blocks["household"]
    if set(hh) != {"state a", "exogenous z", "choose", "c", "maximize"}:
        raise ModelSpecError("household requires state a, exogenous z, choose a(+1), c and maximize")
    if not re.fullmatch(r"a\s*\(\s*\+1\s*\)", hh["choose"]):
        raise ModelSpecError("the household must choose a(+1)")
    if re.match(r"grid\s*\(", hh["state a"]):
        _, args, kw = numbers.call(hh["state a"], "grid")
        assets = _linspace(*args, **kw)
    else:
        assets = numbers.evaluate(hh["state a"])
    process = numbers.process(hh["exogenous z"])
    if isinstance(process, Jump):
        raise ModelSpecError("HA needs a discrete-time Markov income process")
    z, P = process.discretize()
    slots: dict[str, ast.AST] = {}
    if "beta" not in numbers.parameters:
        raise ModelSpecError("declare and calibrate beta")
    if re.match(r"log\s*\(", hh["maximize"]):
        _match(hh["maximize"], "log(c)", slots)
        gamma = 1.
    else:
        _match(hh["maximize"], "crra(c, _gamma)", slots)
        gamma = numbers.visit(slots["_gamma"])
    eq = blocks["equilibrium"]
    alpha = delta = None
    productivity = endowment = 1.
    if "firm" in blocks:
        firm = blocks["firm"]
        if set(firm) != {"Y", "r", "w"} or set(eq) != {"K", "L"}:
            raise ModelSpecError("production needs Y, r, w and the K, L market equations")
        _match(hh["c"], "(1+r)*a + w*_efficiency - a(+1)", slots)
        _match(eq["K"], "aggregate(a)", slots)
        _match(eq["L"], "aggregate(_efficiency)", slots)
        # Both factor shares must be consistent with the declared technology.
        _match(firm["r"], "_alpha*Y/K - _delta", slots)
        _match(firm["w"], "(1-_alpha)*Y/L", slots)
        alpha = numbers.visit(slots["_alpha"])
        delta = numbers.visit(slots["_delta"])
        try:
            _match(firm["Y"], "K^_alpha * L^(1-_alpha)", slots.copy())
        except ModelSpecError:
            _match(firm["Y"], "_productivity * K^_alpha * L^(1-_alpha)", slots)
            productivity = numbers.visit(slots["_productivity"])
    else:
        if set(eq) != {"0"}:
            raise ModelSpecError("without a firm require 0 = aggregate(a)")
        _match(eq["0"], "aggregate(a)", slots)
        _match(hh["c"], "(1+r)*a + _efficiency - a(+1)", slots)
        if isinstance(slots["_efficiency"], ast.BinOp):
            slots.pop("_efficiency")
            _match(hh["c"], "(1+r)*a + _scale*_efficiency - a(+1)", slots)
            endowment = numbers.visit(slots["_scale"])
    earnings = ast.dump(slots["_efficiency"])
    if earnings == ast.dump(_Numbers._parse("exp(z)")):
        z = np.exp(z)
    elif earnings != ast.dump(_Numbers._parse("z")):
        raise ModelSpecError("efficiency must be z or exp(z)")
    if set(options)-_SOLVE or options.pop("method", "egm") != "egm":
        raise ModelSpecError(f"use solve(method=egm) with options {sorted(_SOLVE)}")
    if "transition" in blocks:
        spec = blocks["transition"]
        exchange = alpha is None
        name = "endowment" if exchange else "productivity"
        terminal = "terminal_" + name
        allowed = {"periods", name, terminal, "tail_tol"}
        if exchange and name not in spec and terminal not in spec:
            raise ModelSpecError("declare an endowment path in exchange. Productivity paths require production")
        if "periods" not in spec or set(spec)-allowed:
            raise ModelSpecError(f"transition requires periods and accepts only {sorted(allowed)}")
        periods = spec["periods"]
        if (isinstance(periods, bool) or np.ndim(periods) or not 1 <= periods <= 1500
                or int(periods) != periods):
            raise ModelSpecError("periods must be an integer in [1,1500]")
        T = int(periods)
        final = spec.get(terminal, endowment if exchange else productivity)
        path = spec.get(name, final)
        if np.ndim(final) or isinstance(final, (str, bool)) or isinstance(path, (str, bool)):
            raise ModelSpecError(f"terminal {name} must be scalar and levels numeric")
        if np.ndim(path) == 0:
            series = np.full(T, path)
        elif np.ndim(path) == 1 and 0 < len(path) <= T:
            series = np.r_[path, np.full(T-len(path), final)]
        else:
            raise ModelSpecError(f"{name} must be a scalar or vector of length 1 through periods")
        options[name + "_path"] = series
        options[terminal] = final
        options["tail_tol"] = spec.get("tail_tol", .001)
    return HAModel(numbers.parameters["beta"], gamma, assets, z, P, alpha, delta,
                   productivity, endowment=endowment, **options)


def read_ha(source: str | Path, params: Mapping[str, Any] | None) -> HAModel:
    """Parse an ordered system. No declaration is passed through to Python."""
    return _read(source, params, risk=False)


def load_risk_ha(source: str | Path, *, params: Mapping[str, Any] | None = None) -> RiskEconomy:
    """Read a stationary Aiyagari model with an explicit risk_types block."""
    return _read(source, params, risk=True)


class _RiskNumbers(_Numbers):
    def visit(self, node, *, enums=False):
        value = super().visit(node, enums=enums)
        if isinstance(value, (str, bool)):
            raise ModelSpecError("risk_types fields must be numeric")
        return value


def _read(source, params, *, risk):
    text, label, _ = _read_source(source)
    statements = _statements(text, label)
    declared: set[str] = set()
    values: dict = {}
    overrides = dict(params or {})
    numbers = _Numbers(values)
    numeric = _RiskNumbers(values)
    blocks: dict[str, dict] = {}
    current: str | None = None
    options = None
    line = 1
    try:
        for row in statements:
            line, s = row.line, row.text
            if s == "end":
                if current is None:
                    raise ModelSpecError("unexpected end")
                current = None
            elif current is not None:
                content = blocks[current]
                if current == "household" and re.match(r"(choose|maximize)\s+", s):
                    key, value = s.split(None, 1)
                elif current == "household" and re.match(r"(state|exogenous)\s+", s):
                    kind, equation = s.split(None, 1)
                    name, value = _assignment(equation)
                    key = f"{kind} {name}"
                elif current == "equilibrium" and re.match(r"0\s*=(?!=)", s):
                    key, value = "0", s.split("=", 1)[1].strip()
                else:
                    key, value = _assignment(s)
                if key in content:
                    raise ModelSpecError(f"duplicate {current} definition of {key}")
                if current == "risk_types":
                    content[key] = numeric.evaluate(value)
                else:
                    content[key] = numbers.evaluate(value) if current == "transition" else value
            elif s == "risk_types":
                if not risk:
                    raise ModelSpecError("use load_risk_ha for a risk_types model")
                if options is not None or set(blocks) != {"household", "firm", "equilibrium"}:
                    raise ModelSpecError("declare risk_types once after equilibrium and before solve")
                current = s
                blocks[s] = {}
            elif s in ("household", "firm", "equilibrium", "transition"):
                if (s in blocks or (s == "household" and blocks)
                        or (s == "firm" and set(blocks) != {"household"})
                        or (s == "equilibrium" and "household" not in blocks)
                        or (s == "transition" and "equilibrium" not in blocks)):
                    raise ModelSpecError("expected household, optional firm, equilibrium, optional transition")
                current = s
                blocks[s] = {}
            elif re.match(r"(solve|transition)\s*\(", s):
                command, args, kw = numbers.call(s)
                if args or "equilibrium" not in blocks:
                    raise ModelSpecError("solve and transition take named options after equilibrium")
                if command == "solve":
                    if options is not None:
                        raise ModelSpecError("duplicate solve")
                    options = kw
                elif "transition" in blocks:
                    raise ModelSpecError("duplicate transition")
                else:
                    blocks["transition"] = kw
            elif blocks:
                raise ModelSpecError(f"unknown declaration {s!r}")
            elif re.match(r"parameters\s+", s):
                for name in s.split()[1:]:
                    if not _IDENT.fullmatch(name) or name in declared or name in _RESERVED:
                        raise ModelSpecError(f"duplicate, invalid or reserved parameter {name}")
                    declared.add(name)
            else:
                name, expr = _assignment(s)
                if name not in declared or name in values:
                    raise ModelSpecError(f"undeclared or duplicate calibration {name}")
                value = overrides.get(name, (numeric if risk else numbers).evaluate(expr))
                if risk and (np.asarray(value).dtype.kind not in "iuf" or
                             any(isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat)):
                    raise ModelSpecError("calibrations must be numeric")
                if isinstance(value, (bool, np.bool_, str)):
                    raise ModelSpecError("calibrations must be numeric")
                values[name] = _Numbers.checked(value)
        if current is not None:
            raise ModelSpecError(f"unclosed {current} block")
        if set(overrides)-declared or declared-values.keys():
            raise ModelSpecError("unknown override or uncalibrated parameter")
        with np.errstate(all="raise"):
            if risk:
                if "risk_types" not in blocks or "transition" in blocks:
                    raise ModelSpecError("require stationary production with risk_types and no transition")
                config = blocks.pop("risk_types")
                required = {"betas", "weights", "owner_share", "return_sd", "high_prob"}
                if set(config) != required:
                    raise ModelSpecError(f"risk_types requires exactly {sorted(required)}")
                return RiskEconomy(_compile(blocks, numbers, options or {}), **config)
            return _compile(blocks, numbers, options or {})
    except (ValueError, TypeError, ArithmeticError, RecursionError) as exc:
        raise ModelSpecError(f"{label}:{line}: {exc}") from exc

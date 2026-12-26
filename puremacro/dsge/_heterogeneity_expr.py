"""Small, closed expression grammar for heterogeneous models and grid literals.

Only numeric operations below are interpreted. No Python or MATLAB execution,
attribute access, arbitrary calls, file operations, or general statement blocks.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Expression:
    names: frozenset[str]
    value: Callable
    smooth: bool = True


def _literal(value):
    return Expression(frozenset(), lambda env: value)


def _name(name):
    return Expression(frozenset([name]), lambda env: env[name])


def _max_size(shape):
    if any(n < 1 for n in shape) or math.prod(shape) > 200_000:
        raise ValueError("Initial-guess arrays must have 1 to 200000 entries")


def _count(n):
    if int(n) != n or not 1 <= n <= 200_000:
        raise ValueError("Expected a positive integer grid size")
    return int(n)


def _ones(*shape):
    if len(shape) == 1:
        shape = shape[0] if isinstance(shape[0], tuple) else (_count(shape[0]),) * 2
    else:
        shape = tuple(map(_count, shape))
    _max_size(shape)
    return np.ones(shape)


def _chain(rho, sigma, n, tol, maxiter):
    from ..vfi.discretize import rouwenhorst

    n = _count(n)
    if n > 64 or abs(rho) >= 1 or sigma <= 0 or tol <= 0:
        raise ValueError("Invalid Rouwenhorst chain (2 to 64 states and stationary log process required)")
    x, P = rouwenhorst(n, rho, sigma * np.sqrt(1 - rho**2))
    p = np.ones(n) / n
    for _ in range(_count(maxiter)):
        q = p @ P
        if np.max(abs(q - p)) < tol:
            y = np.exp(x)
            return (y / (q @ y))[:, None], q[:, None], P
        p = q
    raise ValueError("Rouwenhorst invariant probabilities did not converge")


def _space(generator, a, b, n):
    if np.ndim(a) or np.ndim(b):
        raise ValueError("Grid endpoints must be scalar")
    return generator(a, b, _count(n))[None, :]


def _apply(function, *args, dotted=False):
    # Preserve MATLAB's scalar arithmetic and explicit singleton expansion.
    if not dotted and function in (operator.mul, operator.truediv, operator.pow):
        if (
            (function is operator.mul and all(np.ndim(a) for a in args))
            or (function is operator.truediv and np.ndim(args[1]))
            or (function is operator.pow and any(np.ndim(a) for a in args))
        ):
            raise ValueError("Matrix arithmetic is unavailable. Use explicit elementwise grid operations.")
    _max_size(np.broadcast_shapes(*(np.shape(a) for a in args)))
    return function(*args)


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_MATH = {"exp": np.exp, "log": np.log, "sqrt": np.sqrt, "log10": np.log10, "abs": np.abs, "sign": np.sign}
_GRID = {
    "logspace": lambda a, b, n: _space(np.logspace, a, b, n),
    "linspace": lambda a, b, n: _space(np.linspace, a, b, n),
    "ones": _ones,
    "size": np.shape,
    "reshape": lambda x, *s: np.reshape(x, tuple(-1 if i == -1 else _count(i) for i in s), order="F"),
    "max": lambda a, b: _apply(np.maximum, a, b),
    "rouwenhorst": _chain,
}


def expression(text, *, grid=False, future=None, terms=None):
    """Compile a numeric expression, extracting separable expectations.

    A subexpression depending only on next-period household variables and
    parameters is evaluated *at* the future nodes before interpolation and
    integration. Products of a current variable and such an expectation work,
    but a non-separable function like log(x + c(+1)) is rejected.
    """
    source = re.sub(r"\s+", " ", text.strip()).replace("^", "**")
    raw = source
    if grid:
        source = re.sub(r"\.(?=[*/])", " ", source)
    if "#" in source or "**" in text or re.search(r"\b(?:True|False|None)\b", source):
        raise ValueError(f"Unsupported syntax in {text}")
    try:
        root = ast.parse(source, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Invalid numeric expression: {text}") from exc

    def combine(fn, args, op=None):
        if future:
            names = frozenset().union(*(a.names for a in args))
            # Replace a future subtree only at its boundary with a current one.
            if names - future - parameters:
                args = [integrate(a) for a in args]
                expected = [any(n.startswith("?") for n in a.names) for a in args]
                if any(expected) and (
                    op not in (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd)
                    or (op is ast.Div and expected[1])
                    or (op is ast.Mult and all(expected))
                ):
                    raise ValueError(f"Nonseparable household expression in {text}")
        names = frozenset().union(*(a.names for a in args))
        smooth = fn not in (np.abs, np.sign) and all(a.smooth for a in args)
        return Expression(names, lambda env: fn(*(a.value(env) for a in args)), smooth)

    def integrate(arg):
        if arg.names & future:
            terms.append(arg)
            return _name(f"?{len(terms)-1}")
        return arg

    def visit(node):
        if isinstance(node, ast.Name):
            return _name(node.id)
        if (
            isinstance(node, ast.Constant)
            and type(node.value) in (int, float)
            and np.isfinite(float(node.value))
        ):
            return _literal(float(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return combine(
                operator.neg if isinstance(node.op, ast.USub) else operator.pos,
                [visit(node.operand)],
                type(node.op),
            )
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            fn = _OPS[type(node.op)]
            dotted = "." in raw[node.left.end_col_offset : node.right.col_offset]
            return combine(
                (lambda a, b: _apply(fn, a, b, dotted=dotted)) if grid else fn,
                [visit(node.left), visit(node.right)],
                type(node.op),
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if grid and name in _GRID:
                return combine(_GRID[name], [visit(a) for a in node.args])
            if len(node.args) == 1:
                arg = node.args[0]
                if name in _MATH:
                    return combine(_MATH[name], [visit(arg)])
                if not grid and name.lower() == "sum" and isinstance(arg, ast.Name):
                    return _name("@" + arg.id)
                if not grid and ast.unparse(arg) in ("-1", "1", "+1"):
                    return _name(("-" if ast.unparse(arg) == "-1" else "+") + name)
        if grid and isinstance(node, ast.List) and not node.elts:
            return _literal(-1)
        raise ValueError(f"Unsupported expression or function in {text}")

    if future:
        future, parameters = future
    result = visit(root)
    return integrate(result) if future else result


@dataclass
class Equation:
    label: str
    expr: Expression
    bound: tuple[str, float] | None


def equation(text, program, household):
    match = re.match(r"\[\s*name\s*=\s*'([^']+)'\s*\]\s*", text)
    label = match[1] if match else ""
    text = text[match.end() :] if match else text
    lhs, has_bound, constraint = text.partition("⟂")
    bound = None
    if has_bound:
        m = re.fullmatch(r"\s*(\w+)\s*>=\s*(-?\d+(?:\.\d*)?)\s*", constraint)
        if not household or not m or m[1] not in program.controls:
            raise ValueError("Only household lower bounds of the form ⟂ x >= number are supported")
        bound = m[1], float(m[2])
    left, equal, right = lhs.partition("=")
    args = (
        {"future": ({"+" + n for n in program.controls}, set(program.parameters)), "terms": program.terms}
        if household
        else {}
    )
    formula = expression(f"({left}) - ({right})" if equal else left, **args)
    return Equation(label, formula, bound)

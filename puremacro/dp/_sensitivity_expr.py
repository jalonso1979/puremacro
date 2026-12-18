"""Forward-mode evaluation of the scalar expressions in a finite stationary DP."""
from __future__ import annotations

import ast
import operator
import re

import numpy as np

from puremacro._autodiff import DualArray
from puremacro.dsge._ast import BinOp, Call, Const, Param, UnaryOp, Var

from ._expr import ModelSpecError
from .modfile import _Numbers, _assignment, _statements


def level(x) -> float:
    return float(x.val if isinstance(x, DualArray) else x)


def tangent(x, width):
    return x.der if isinstance(x, DualArray) else np.zeros(width)


def _at_contact(x, y=0.):
    a, b = level(x), level(y)
    return (isinstance(x, DualArray) or isinstance(y, DualArray)) and (
        abs(a-b) <= 1.e-12*max(1., abs(a), abs(b))
    )


_COMPARE = {"=": operator.eq, "==": operator.eq, "!=": operator.ne, "<": operator.lt,
            "<=": operator.le, ">": operator.gt, ">=": operator.ge}
_BINARY = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
_SCALAR = {"log": np.log, "ln": np.log, "exp": np.exp, "sqrt": np.sqrt}


def _apply(op, x, y=None):
    if op in _COMPARE:
        if _at_contact(x, y):
            raise ModelSpecError("a parameter-dependent comparison is at a switching point")
        return float(_COMPARE[op](level(x), level(y)))
    if op in _BINARY:
        return _BINARY[op](x, y)
    if op in _SCALAR:
        if op == "sqrt" and _at_contact(x):
            raise ModelSpecError("sqrt is not differentiable at zero")
        return _SCALAR[op](x)
    if op in ("abs", "min", "max"):
        if _at_contact(x, 0. if op == "abs" else y):
            raise ModelSpecError(f"{op} is at a kink")
        if op == "abs":
            return abs(x)
        return (min if op == "min" else max)(x, y, key=level)
    if op == "^":
        if level(x) <= 0:
            if isinstance(y, DualArray) or not level(y).is_integer():
                raise ModelSpecError("real power derivative requires a positive base or fixed integer exponent")
            # The x^1 tangent equals dx even at x=0.
            if level(y) == 1.:
                return x
            if level(y) == 0.:
                return 1.
        return x**y
    if op == "crra":
        if level(x) <= 0.:
            raise ModelSpecError("nonpositive consumption on a feasible action")
        if level(y) == 1.:
            # Continuous extension in risk aversion. This expression agrees to first order.
            log_x = np.log(x)
            return log_x - (y-1.)*log_x*log_x/2.
        if abs(level(y)-1.) < 1.e-6:
            raise ModelSpecError("crra risk aversion too close to one for reliable differentiation")
        return (x**(1.-y)-1.)/(1.-y)
    raise ModelSpecError(f"unsupported operation {op!r} in sensitivity calculation")


class Environment:
    """Lazy evaluation keeps infeasible payoffs out of the derivative calculation."""

    def __init__(self, compiled, inputs):
        self.inputs = inputs
        self.locals = dict(compiled.locals)

    def __call__(self, node):
        if isinstance(node, Const):
            return float(node.value)
        if isinstance(node, Var):
            return self.inputs[node.name, node.lead]
        if isinstance(node, Param):
            if node.name not in self.inputs:
                self.inputs[node.name] = self(self.locals[node.name])
            return self.inputs[node.name]
        if isinstance(node, UnaryOp):
            value = self(node.expr)
            return -value if node.op == "-" else value
        if isinstance(node, BinOp):
            return _apply(node.op, self(node.left), self(node.right))
        if isinstance(node, Call):
            return _apply(node.func.lower(), *(self(a) for a in node.args))
        raise ModelSpecError("unsupported dynamic program expression")


_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}


def _calibration(node, values):
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.UnaryOp):
        value = _calibration(node.operand, values)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        return _apply(_OPS[type(node.op)], _calibration(node.left, values),
                      _calibration(node.right, values))
    if isinstance(node, ast.Call) and not node.keywords:
        return _apply(node.func.id, *(_calibration(arg, values) for arg in node.args))
    raise ModelSpecError("sensitivity calculations require scalar calibrations")


def calibrate(model, seeds, overrides):
    """Replay the original calibration graph, treating explicit overrides as fixed inputs."""
    source = model._mod_source
    values = {}
    active = set()
    block = False
    for statement in _statements(source["text"], source["name"]):
        item = statement.text
        if item == "end":
            block = False
        elif re.match(r"^(?:model|bellman)\s*(?:\(|$)", item) or item in (
                "constraints", "transitions", "aggregates"):
            block = True
        elif not block:
            parts = item.split(maxsplit=1)
            if parts[0] in ("state", "discrete", "exogenous", "price", "continuous"):
                name, expr = _assignment(parts[1])
                grid = _Numbers._parse(expr)
                if any(isinstance(n, ast.Name) and n.id in active for n in ast.walk(grid)):
                    raise ModelSpecError(f"derivatives of moving grids, brackets or exogenous processes ({name}) "
                                         "are unsupported")
            elif "=" in item and not re.match(r"^solve\s*\(", item):
                name, expr = _assignment(item)
                if name not in model._params:
                    continue
                value = model._params[name]
                node = None if name in overrides else _Numbers._parse(expr)
                depends = node is not None and any(
                    isinstance(n, ast.Name) and n.id in active for n in ast.walk(node)
                )
                if name in seeds:
                    if depends:
                        raise ModelSpecError(f"{name!r} depends on another requested parameter. "
                                             "Give it an explicit override to vary both independently.")
                    values[name] = DualArray(value, seeds[name])
                    active.add(name)
                elif depends:
                    values[name] = _calibration(node, values)
                    if not np.isclose(level(values[name]), value, rtol=1.e-13, atol=1.e-14):
                        raise ModelSpecError(f"calibration mismatch for {name!r}")
                    active.add(name)
                else:
                    values[name] = value
    if set(values) != set(model._params):
        raise ModelSpecError("cannot track all calibrated parameters")
    return values

"""Check explicit Bellman equations and compile controls to next-state choices.

The Bellman kernels already apply the discount and joint transition once.
Accept a written continuation only if it describes exactly that operator.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable

import numpy as np

from puremacro.dsge._ast import BinOp, Call, Const, Node, Param, UnaryOp, Var

from ._expr import ModelSpecError, is_relational, parse, symbols
from .model import Model


def _expression(node: Node) -> str:
    """Return a fully parenthesized DP expression for the string-based Model API."""
    if isinstance(node, Const) and math.isfinite(node.value):
        return str(node.value)
    if isinstance(node, Param):
        return node.name
    if isinstance(node, Var):
        return node.name if node.lead == 0 else f"{node.name}({node.lead:+d})"
    if isinstance(node, UnaryOp):
        return f"({node.op}{_expression(node.expr)})"
    if isinstance(node, BinOp):
        return f"({_expression(node.left)} {node.op} {_expression(node.right)})"
    if isinstance(node, Call):
        return f"{node.func}({', '.join(_expression(arg) for arg in node.args)})"
    raise ModelSpecError("expected a finite DP expression")


def _timed(m: Model) -> list[str]:
    names = [n for n, _ in (*m._states, *m._shocks)]
    return names + [opt[0] for opt in (m._discrete, m._continuous) if opt is not None]


def compile_value(m: Model, text: str, *, explicit_discount: bool) -> None:
    """Check the current/future arguments, extract the flow and bind the discount."""
    if m._drift or m._controls or m._horizon is not None or m._taste is not None:
        raise ModelSpecError("value requires a stationary discrete-time problem without taste shocks")
    match = re.fullmatch(
        r"value\s+([A-Za-z]\w*)\s*\(([^()]*)\)\s*=\s*maximize\s+(.+)", text, re.S
    )
    if not match:
        raise ModelSpecError("expected value V(a,z) = maximize payoff + beta*expect(V(a(+1),z(+1)))")
    name, args, rhs = match.groups()
    states = [s for s, _ in (*m._states, *m._shocks)]
    if not m._states or [n.strip() for n in args.split(",")] != states:
        raise ModelSpecError(f"value arguments must list states then exogenous shocks in order: {states}")
    if name == "expect" or {name, "expect"} & m._functions.keys():
        raise ModelSpecError("expect and the value function must be distinct from registered functions")
    tree = parse(rhs, _timed(m), functions=set(m._functions) | {name, "expect"})
    future = Call("expect", (Call(name, tuple(Var(s, 1) for s in states)),))
    if not (isinstance(tree, BinOp) and tree.op == "+"
            and isinstance(tree.right, BinOp) and tree.right.op == "*"
            and isinstance(tree.right.left, Param) and tree.right.right == future):
        leads = ", ".join(f"{s}(+1)" for s in states)
        raise ModelSpecError(f"continuation must be + discount_parameter * expect({name}({leads}))")
    discount = tree.right.left.name
    if explicit_discount and m._beta != discount:
        raise ModelSpecError(f"discount {m._beta!r} conflicts with continuation factor {discount!r}")
    if discount not in m._params or np.ndim(m._params[discount]) or not 0 < m._params[discount] < 1:
        raise ModelSpecError("continuation requires a declared discount parameter strictly between 0 and 1")
    flow = _expression(tree.left)
    if re.search(rf"\b(?:{re.escape(name)}|expect)\s*\(", flow):
        raise ModelSpecError("value and expect may only occur in the final continuation term")
    m.discount(discount).reward(flow)
    m._mod_value = text


def compile_controls(m: Model, locate: Callable[[str], None]) -> None:
    """Invert x(+1) = resources +/- u, then evaluate u like any other local.

    Keep successor timing and stochastic laws out of resources, including
    through aliases. Move locals that depend on u after its definition.
    """
    if m._drift or m._controls:
        raise ModelSpecError("choose ... for requires discrete time")
    timed = _timed(m)
    controls = set(m._mod_controls.values())
    before, after = [], []
    pending = {n for n, _ in m._locals}
    dependent = set(controls)
    noncurrent: set[str] = set()
    for name, expr in m._locals:
        locate(name)
        refs = symbols(parse(expr, timed, functions=m._functions))
        names = {k for k, _ in refs}
        if names & pending:
            raise ModelSpecError(f"local {name!r} must use previously defined locals")
        pending.remove(name)
        if names & noncurrent or any(t != 0 for _, t in refs):
            noncurrent.add(name)
        if names & dependent:
            dependent.add(name)
            after.append((name, expr))
        else:
            before.append((name, expr))
    for state, control in m._mod_controls.items():
        locate(state)
        if state not in dict(m._states) or state not in m._transitions:
            raise ModelSpecError(f"choose {control} for {state}(+1) needs a state and deterministic transition")
        law = parse(m._transitions.pop(state), timed, functions=m._functions)
        if not (isinstance(law, BinOp) and law.op in ("+", "-") and law.right == Param(control)):
            raise ModelSpecError(f"write {state}(+1) = resources - {control} or resources + {control}")
        if is_relational(law.left) or any(
            k in dependent or k in noncurrent or t != 0 for k, t in symbols(law.left)
        ):
            raise ModelSpecError("resources must use current values independent of the inverted controls")
        successor = Var(state, 1)
        implied = law.left - successor if law.op == "-" else successor - law.left
        before.append((control, _expression(implied)))
    m._locals = before + after

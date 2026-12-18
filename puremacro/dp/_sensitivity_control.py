"""Analytic best response for bounded quadratic problems with affine probabilities."""
from __future__ import annotations

from puremacro.dsge._ast import BinOp, Const, Param, UnaryOp, Var

from ._expr import ModelSpecError
from ._sensitivity_expr import Environment, level


def check_control(c):
    """Prove conditional polynomial degrees from the AST, including local aliases."""
    name = c.model._continuous[0]
    degrees = {}

    def degree(node):
        if isinstance(node, Var):
            return int(node.name == name)
        if isinstance(node, Const):
            return 0
        if isinstance(node, Param):
            return degrees.get(node.name, 0)
        if isinstance(node, UnaryOp):
            return degree(node.expr)
        if isinstance(node, BinOp):
            a, b = degree(node.left), degree(node.right)
            if not (a or b):
                return 0
            if node.op in ("+", "-"):
                return max(a, b)
            if node.op == "*":
                return min(a+b, 3)
            if node.op == "/" and not b:
                return a
            if node.op == "^" and isinstance(node.right, Const) and node.right.value in (0, 1, 2):
                return a*int(node.right.value)
            return 3
        return 3 if (name, 0) in c._deps(node) else 0

    for local, expr in c.locals:
        degrees[local] = degree(expr)
    if degree(c.reward) > 2 or any(degree(expr) > 1 for expr in c.categorical_laws[c.state_names[0]]):
        raise ModelSpecError("continuous sensitivities require a quadratic payoff and affine probabilities "
                             "in the continuous control")


def best_response(c, inputs, V, i, beta, selected):
    """Differentiate the interior optimizer or hold a strictly binding endpoint fixed.

    After checking degrees, three flow evaluations recover exact quadratic
    coefficients. Only two endpoint evaluations of the affine transition law
    enter the slope of expected continuation.
    """
    name, lo, hi = c.model._continuous
    low, mid, high = [Environment(c, {**inputs, (name, 0): point}) for point in (lo, (lo+hi)/2., hi)]
    f0, fm, f1 = [env(c.reward) for env in (low, mid, high)]
    quadratic = 2.*((f1-fm)+(f0-fm))
    if level(quadratic) >= -1.e-10*max(1., abs(level(f0)), abs(level(f1))):
        raise ModelSpecError("strict negative curvature is required for a continuous sensitivity")
    slope = f1-f0-quadratic
    nz = len(c.P)
    for j, expr in enumerate(c.categorical_laws[c.state_names[0]]):
        drift = sum(p*(V[j*nz+zp]-V[i]) for zp,p in enumerate(c.P[i % nz]) if p)
        slope = slope + beta*(high(expr)-low(expr))*drift
    # Normalize the feasible interval to [0,1]. A weak bound can switch status.
    optimum = -slope/(2.*quadratic)
    t = level(optimum)
    if selected and min(abs(t), abs(t-1.)) <= 1.e-8:
        raise ModelSpecError("continuous control touches a switching bound. Check one-sided responses.")
    if t <= 0.:
        return lo
    if t >= 1.:
        return hi
    return lo+(hi-lo)*optimum

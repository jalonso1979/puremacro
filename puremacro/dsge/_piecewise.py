"""Branch consistency of ordinary perturbations for parsed piecewise equations."""
from __future__ import annotations

import math
import operator
from itertools import combinations_with_replacement, product
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping

import numpy as np

from ._ast import BinOp, Call, Const, Node, UnaryOp, Var

if TYPE_CHECKING:
    from ._symbolic import CompiledDerivatives


_RELATIONS = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt,
    ">=": operator.ge, "==": operator.eq, "!=": operator.ne,
}


def _children(node: Node) -> tuple[Node, ...]:
    if isinstance(node, Call):
        return node.args
    if isinstance(node, BinOp):
        return (node.left, node.right)
    if isinstance(node, UnaryOp):
        return (node.expr,)
    return ()


def _replace_children(node: Node, children: tuple[Node, ...]) -> Node:
    if isinstance(node, Call):
        return Call(node.func, children)
    if isinstance(node, BinOp):
        return BinOp(node.op, children[0], children[1])
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, children[0])
    return node


def _switches(node: Node, point: Mapping[tuple[str, int] | str, float] | None = None,
              params: Mapping[str, float] | None = None) -> Iterator[Call | BinOp]:
    if isinstance(node, BinOp) and node.op in _RELATIONS:
        yield node
    if isinstance(node, Call):
        if node.func.lower() == "steady_state":
            return  # a fixed reference for dynamic differentiation
        if node.func.lower() in ("abs", "sign", "min", "max"):
            yield node
        if (point is not None and params is not None and node.func == "_select_max"
                and isinstance(node.args[0], BinOp) and node.args[0].op in _RELATIONS):
            # A nested condition can be undefined outside its enclosing
            # branch, e.g. log(x) when an earlier test selected x <= 0.
            guard = node.args[0]
            surface = _surface(guard)
            if not _has_dynamic_input(surface) or surface.eval(point, params) != 0:
                yield from _switches(guard, point, params)
                selected = node.args[2] if guard.eval(point, params) else node.args[3]
                yield from _switches(selected, point, params)
                return
            # At a dynamic tie, both branch extensions must be certified.
    for child in _children(node):
        yield from _switches(child, point, params)


def _surface(call: Call | BinOp) -> Node:
    if isinstance(call, BinOp):
        return (call.left - call.right).simplify()
    if call.func.lower() in ("min", "max"):
        return (call.args[0] - call.args[1]).simplify()
    return call.args[0]


def _has_dynamic_input(node: Node) -> bool:
    if isinstance(node, Call) and node.func.lower() == "steady_state":
        return False
    return isinstance(node, Var) or any(_has_dynamic_input(child) for child in _children(node))


def _has_surface_factor(node: Node, surface: Node) -> bool:
    """A product containing the switching quantity vanishes on its zero set."""
    if node == surface:
        return True
    if isinstance(node, BinOp) and node.op == "*":
        return _has_surface_factor(node.left, surface) or _has_surface_factor(node.right, surface)
    if isinstance(node, BinOp) and node.op == "^" and isinstance(node.right, Const):
        return node.right.value > 0 and node.right.value % 1 == 0 and _has_surface_factor(node.left, surface)
    return False


def _point_indicators(node: Node) -> Node:
    if isinstance(node, Call) and node.func.lower() == "steady_state":
        return node
    children = tuple(_point_indicators(c) for c in _children(node))
    if isinstance(node, BinOp) and node.op == "*":
        for factor, condition in (children, children[::-1]):
            if isinstance(condition, BinOp) and condition.op in ("==", "!="):
                surface = _surface(condition)
                if _has_surface_factor(factor, surface) or _has_surface_factor(factor, (-surface).simplify()):
                    return Const(0) if condition.op == "==" else factor
    return _replace_children(node, children)


def prepare_equation(node: Node) -> tuple[Node, tuple[Call | BinOp, ...]]:
    if next(_switches(node), None) is None:
        return node, ()
    equation = _point_indicators(node.simplify()).simplify()
    switches = tuple(dict.fromkeys(c for c in _switches(equation) if _has_dynamic_input(_surface(c))))
    return equation, switches


def _branch(node: Node, signs: Mapping[Node, int]) -> Node:
    if isinstance(node, BinOp) and node.op in _RELATIONS:
        surface = _surface(node)
        if surface in signs:
            return Const(int(_RELATIONS[node.op](signs[surface], 0)))
    if isinstance(node, Call):
        if node.func.lower() == "steady_state":
            return node
        fn = node.func.lower()
        if fn in ("abs", "sign", "min", "max"):
            arg = _surface(node)
            if arg in signs:
                sign = signs[arg]
                if fn == "sign":
                    return Const(sign)
                if fn == "abs":
                    return Const(sign) * _branch(node.args[0], signs)
                choose_left = (sign > 0) == (fn == "max")
                return _branch(node.args[0 if choose_left else 1], signs)
    return _replace_children(node, tuple(_branch(c, signs) for c in _children(node)))


def _steady_point(dag: Any, steady: Any) -> dict[tuple[str, int] | str, float]:
    point: dict[tuple[str, int] | str, float] = {
        (v, t): float(y) for v, y in zip(dag.variables, steady) for t in (-1, 0, 1)
    }
    point.update({(s, 0): 0.0 for s in dag.shocks})
    return point


def refine_switching_steady(compiled: CompiledDerivatives, steady: np.ndarray,
                            params: Mapping[str, float],
                            residual: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Resolve a branch when the static residual permits a different choice.

    Compare each switching expression with its change over a local Newton
    correction. This comparison respects the units of that expression. Take
    a correction only when it improves the actual static equations. Exactly
    satisfied steady states, including very small interior ones, keep their
    supplied levels.
    """
    from .build import ModelError

    pieces = compiled._piecewise_equations
    if not pieces:
        return steady
    values = residual(steady)
    if not np.any(values):
        return steady
    dag = compiled.model_dag
    parameters = {**compiled.parameter_defaults, **params}
    for _ in range(8):
        jac = compiled.eval_first_order(steady, steady, steady, params=parameters)
        # A minimum-norm correction also permits redundant static equations.
        step = np.linalg.lstsq(jac[0] + jac[1] + jac[2], -values, rcond=None)[0]
        next_steady = steady + step
        current = _steady_point(dag, steady)
        trial = _steady_point(dag, next_steady)
        surfaces = {_surface(c): i for i, (eq, calls) in pieces.items()
                    for c in _switches(eq, current, parameters) if c in calls}
        at_trial = {_surface(c) for eq, calls in pieces.values()
                    for c in _switches(eq, trial, parameters) if c in calls}
        for surface, eq_index in surfaces.items():
            if surface not in at_trial:
                # A change of enclosing branch is tested by its own guard.
                continue
            a, b = surface.eval(current, parameters), surface.eval(trial, parameters)
            if a != b and abs(a) <= 2 * abs(b - a):
                break
        else:
            return steady
        next_values = residual(next_steady)
        if not np.all(np.isfinite(next_values)) or np.max(np.abs(next_values)) >= np.max(np.abs(values)):
            break
        steady, values = next_steady, next_values
        if not np.any(values):
            return steady
    name = dag.equation_tags.get(eq_index, {}).get("name")
    label = f"equation {eq_index + 1}" + (f" ({name})" if name else "")
    raise ModelError(f"Cannot resolve the switching surface {surface.to_latex()} of {label} "
                     "at the computed steady state. Supply a more accurate steady state.")


def validate_expansion(
    pieces: Mapping[int, tuple[Node, tuple[Call | BinOp, ...]]],
    dag: Any,
    steady: Any,
    params: Mapping[str, float],
    order: int,
) -> None:
    """Check the full equation's mixed derivatives against smooth branch extensions.

    Agreement for every sign assignment is sufficient, including dependent
    switches; when that sufficient test fails we conservatively decline the
    ordinary perturbation. Test the point value too (e.g. discontinuous sign).
    """
    if not pieces:
        return
    from .build import ModelError

    point = _steady_point(dag, steady)
    for i, (eq, calls) in pieces.items():
        name = dag.equation_tags.get(i, {}).get("name")
        label = f"equation {i + 1}" + (f" ({name})" if name else "")
        try:
            surfaces = dict.fromkeys(_surface(c) for c in _switches(eq, point, params) if c in calls)
            args = tuple(arg for arg in surfaces if arg.eval(point, params) == 0)
        except (ArithmeticError, ValueError) as error:
            raise ModelError(f"Cannot certify order {order} perturbation of {label}. "
                             f"Evaluating a switching surface failed: {error}") from error
        if not args:
            continue
        location = ", ".join(arg.to_latex() for arg in args)
        if len(args) > 6:
            raise ModelError(f"Cannot certify order {order} perturbation of {label}: "
                             f"{len(args)} simultaneous switching surfaces at the steady state.")
        # sign(0) is distinct from both limits. At intersections its value
        # on a switching surface can differ from every adjacent open regime.
        point_surfaces = {_surface(call) for call in calls
                          if isinstance(call, BinOp) or call.func.lower() == "sign"}
        choices = [(-1, 0, 1) if arg in point_surfaces else (-1, 1) for arg in args]
        branches = [_branch(eq, dict(zip(args, signs))).simplify()
                    for signs in product(*choices)]
        coords = sorted(eq.variables())
        # Test all tensor entries, including mixed terms (e.g. x*abs(y)).
        for degree in range(order + 1):
            for indices in combinations_with_replacement(coords, degree):
                def coefficient(expr: Node) -> float:
                    for coord in indices:
                        expr = expr.diff(*coord).simplify()
                    return expr.eval(point, params)

                try:
                    center = coefficient(eq)
                    values = [coefficient(branch) for branch in branches]
                except (ArithmeticError, ValueError) as error:
                    raise ModelError(f"Cannot certify order {order} perturbation of {label} at "
                                     f"{location} = 0. Evaluating the order {degree} derivative "
                                     f"{indices} failed: {error}") from error
                if not math.isfinite(center) or not all(math.isfinite(v) for v in values):
                    raise ModelError(f"Nonfinite order {degree} derivative {indices} in {label} "
                                     f"at switching surface {location} = 0.")
                if not all(math.isclose(v, center, rel_tol=8 * math.ulp(1.0), abs_tol=0.0) for v in values):
                    lo, hi = min(values), max(values)
                    digits = ".8g"
                    if len({lo, hi, center}) != len({format(x, digits) for x in (lo, hi, center)}):
                        digits = ".17g"
                    raise ModelError(f"Cannot certify order {order} perturbation of {label} at "
                                     f"{location} = 0. Order {degree} derivative {indices} "
                                     f"has branch values {lo:{digits}} and {hi:{digits}} "
                                     f"(ordinary evaluator {center:{digits}}). "
                                     "Use a smooth branch or a regime-specific solution.")

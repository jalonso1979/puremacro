"""Expression layer of puremacro.dp: parse model equations, emit xp-generic code.

Equations are written as strings in Dynare's expression syntax (``^`` for
powers, ``x(+1)`` for next-period values, ``exp``/``log``/``sqrt``/``abs``/
``max``/``min``) and parsed by the same lexer and recursive-descent parser as
``.mod`` files (``puremacro.dsge._parser``). The result is a ``dsge._ast`` tree,
so the model stays symbolic: it can be inspected, differentiated and rendered.

Code generation is done here rather than through ``Node.to_python`` because the
solvers need broadcastable array code on any backend namespace (``xp``), with
each symbol mapped to a positional argument the compiler controls.
"""
from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Collection, Mapping

import numpy as np

from puremacro.dsge._ast import BinOp, Call, Const, Node, Param, UnaryOp, Var
from puremacro.dsge._parser import DynareParseError, Parser, Tokenizer
from puremacro.vfi._scale import crra_constant, crra_net

_FUNCS = {
    "exp": "xp.exp",
    "log": "xp.log",
    "ln": "xp.log",
    "sqrt": "xp.sqrt",
    "abs": "xp.abs",
    "max": "xp.maximum",
    "min": "xp.minimum",
}
_BINOPS = {"+": "+", "-": "-", "*": "*", "/": "/", "^": "**",
           "<": "<", "<=": "<=", ">": ">", ">=": ">=", "==": "==", "=": "==", "!=": "!="}
_RELATIONAL = {"<", "<=", ">", ">=", "==", "=", "!="}
_ASSIGN = re.compile(r"^\s*([A-Za-z_]\w*)\s*=(?!=)(.*)$", re.DOTALL)


class ModelSpecError(ValueError):
    """A dp model is incomplete, inconsistent, or uses an unsupported construct."""


class _DPParser(Parser):
    """Expression parser that always parses registered custom function names as Call nodes."""

    custom_functions: set[str] = set()

    def _parse_primary(self) -> Node:
        t = self._curr()
        if (
            t.type in ("IDENT", "KEYWORD")
            and str(t.value) in self.custom_functions
            and self._peek_token(1).type == "LPAREN"
        ):
            ident = str(self._advance().value)
            self._advance()  # (
            args = []
            if self._curr().type != "RPAREN":
                args.append(self.parse_expression())
                while self._match("COMMA"):
                    args.append(self.parse_expression())
            self._expect("RPAREN")
            return Call(ident, tuple(args))
        return super()._parse_primary()


def crra(c, gamma, xp=np):
    """CRRA felicity ``(c^(1-gamma) - 1) / (1 - gamma)``, equal to ``log(c)`` at gamma = 1.

    The ``-1`` makes log utility the gamma -> 1 limit; it shifts the value
    function by a constant and leaves policies unchanged. Consumption at or
    below zero is worth ``-inf`` for every gamma (the power formula is finite
    there for integer gamma, e.g. ``-1/c`` at gamma = 2).

    The returned level is dominated by the constant when ``c^(1-gamma)`` is
    small: at gamma = 4 and c = 50000 the levels at 50000 and 50001 round to
    the same number. The solvers therefore maximize utility net of the
    constant and add its present value to the reported ``V``. To compare
    utilities at such consumption levels, use ``c^(1-gamma)/(1-gamma)``.
    """
    u = crra_net(c, gamma, xp) if crra_constant(gamma) == 0.0 else (c ** (1.0 - gamma) - 1.0) / (1.0 - gamma)
    return xp.where(c > 0, u, -np.inf)


# Internal function names in expression trees. The parser cannot produce them.
_CRRA_NET, _CRRA_CONSTANT = "crra:net", "crra:constant"


def _feasible_crra_net(c, gamma, xp=np):
    """``crra`` net of its additive constant, still ``-inf`` at nonpositive consumption."""
    return xp.where(c > 0, crra_net(c, gamma, xp), -np.inf)


def split_crra_constant(node: Node, exogenous: Callable[[Node], bool]) -> tuple[Node, Node | None]:
    """Write a payoff as ``net + constant``, the constant collecting every ``crra`` offset.

    An offset can be moved only when its weight in the payoff satisfies
    ``exogenous``, that is, when no decision affects it. A term such as
    ``d*crra(c, gamma)`` with a choice ``d`` keeps the offset, because there it
    changes the ranking of the choices. The constant is None when nothing moves.
    """
    if isinstance(node, Call) and node.func.lower() == "crra" and len(node.args) == 2:
        if exogenous(node.args[1]):
            return Call(_CRRA_NET, node.args), Call(_CRRA_CONSTANT, (node.args[1],))
    elif isinstance(node, UnaryOp) and node.op in ("+", "-"):
        net, k = split_crra_constant(node.expr, exogenous)
        if k is not None:
            return UnaryOp(node.op, net), UnaryOp(node.op, k)
    elif isinstance(node, BinOp) and node.op in ("+", "-"):
        left, kl = split_crra_constant(node.left, exogenous)
        right, kr = split_crra_constant(node.right, exogenous)
        if kl is not None or kr is not None:
            zero = Const(0.0)
            return BinOp(node.op, left, right), BinOp(node.op, kl or zero, kr or zero)
    elif isinstance(node, BinOp) and node.op in ("*", "/"):
        if exogenous(node.right):
            net, k = split_crra_constant(node.left, exogenous)
            if k is not None:
                return BinOp(node.op, net, node.right), BinOp(node.op, k, node.right)
        elif node.op == "*" and exogenous(node.left):
            net, k = split_crra_constant(node.right, exogenous)
            if k is not None:
                return BinOp("*", node.left, net), BinOp("*", node.left, k)
    return node, None


def parse(text: str, variables=(), functions: Collection[str] = ()) -> Node:
    """Parse one expression into a ``dsge._ast`` node.

    ``variables`` are the names that may carry a timing index (states, shocks,
    choices); ``functions`` are registered custom function names; every other
    identifier parses as a ``Param`` and is resolved by the compiler (parameter,
    price, local, aggregate or ``age``).
    """
    src = str(text).replace("**", "^")
    try:
        tokens = Tokenizer(src).tokenize()
        parser = _DPParser(tokens, src)
        parser.variables = list(variables)
        parser.custom_functions = set(functions)
        node = parser.parse_expression()
        if parser._curr().type != "EOF":
            tok = parser._curr()
            raise DynareParseError(f"unexpected {tok.value!r} after the expression", tok.line, tok.col)
    except DynareParseError as exc:
        raise ModelSpecError(f"cannot parse {text!r}: {exc}") from None
    return node


def split_assignment(text: str) -> tuple[str, str]:
    """Split ``"name = expr"`` into ``(name, expr)``; raise if it is not one."""
    m = _ASSIGN.match(str(text))
    if not m:
        raise ModelSpecError(f"expected 'name = expression', got {text!r}")
    return m.group(1), m.group(2).strip()


def is_relational(node: Node) -> bool:
    return isinstance(node, BinOp) and node.op in _RELATIONAL


def symbols(node: Node) -> set[tuple[str, int]]:
    """All (name, lead) symbols in ``node``; parameters appear with lead 0."""
    return set(node.variables()) | {(p, 0) for p in node.parameters()}


def emit(node: Node, resolve: Callable[[str, int], str],
         functions: Collection[str] | Mapping[str, Callable] = ()) -> str:
    """Python source for ``node``; ``resolve(name, lead)`` gives each symbol's identifier."""
    if isinstance(node, Const):
        return repr(float(node.value))
    if isinstance(node, Param):
        return resolve(node.name, 0)
    if isinstance(node, Var):
        return resolve(node.name, node.lead)
    if isinstance(node, UnaryOp):
        return f"({node.op}{emit(node.expr, resolve, functions=functions)})"
    if isinstance(node, BinOp):
        if node.op not in _BINOPS:
            raise ModelSpecError(f"unsupported operator {node.op!r}")
        return (f"({emit(node.left, resolve, functions=functions)} {_BINOPS[node.op]} "
                f"{emit(node.right, resolve, functions=functions)})")
    if isinstance(node, Call):
        args = [emit(a, resolve, functions=functions) for a in node.args]
        if node.func in functions:
            arg_str = f"{', '.join(args)}, xp=xp" if args else "xp=xp"
            return f"_fn_{node.func}({arg_str})"
        fn = node.func.lower()
        if fn in ("crra", _CRRA_NET):
            if len(args) != 2:
                raise ModelSpecError("crra(c, gamma) takes two arguments")
            return f"{'_crra' if fn == 'crra' else '_crra_net'}({args[0]}, {args[1]}, xp)"
        if fn == _CRRA_CONSTANT:
            return f"_crra_constant({args[0]})"
        if fn not in _FUNCS:
            supported = sorted(set(_FUNCS) | {"crra"} | set(functions))
            raise ModelSpecError(
                f"function {node.func!r} is not supported in dp models; "
                f"use one of {supported} or register it with m.functions()"
            )
        if fn in ("max", "min"):
            if len(args) != 2:
                raise ModelSpecError(f"{fn}() takes two arguments")
        elif len(args) != 1:
            raise ModelSpecError(f"{fn}() takes one argument")
        return f"{_FUNCS[fn]}({', '.join(args)})"
    raise ModelSpecError(f"unsupported expression node {type(node).__name__}")


def substitute(node: Node, mapping: Mapping[str, Node]) -> Node:
    """Replace untimed names (parsed as ``Param``) by the nodes in ``mapping``."""
    if isinstance(node, Param):
        return mapping.get(node.name, node)
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, substitute(node.expr, mapping))
    if isinstance(node, BinOp):
        return BinOp(node.op, substitute(node.left, mapping), substitute(node.right, mapping))
    if isinstance(node, Call):
        return Call(node.func, tuple(substitute(a, mapping) for a in node.args))
    return node


def calls(node: Node, name: str) -> bool:
    """Whether ``node`` applies the built-in function ``name`` anywhere."""
    if isinstance(node, Call):
        return node.func.lower() == name or any(calls(a, name) for a in node.args)
    if isinstance(node, UnaryOp):
        return calls(node.expr, name)
    if isinstance(node, BinOp):
        return calls(node.left, name) or calls(node.right, name)
    return False


def diff(node: Node, name: str) -> Node:
    """Symbolic derivative of ``node`` with respect to the untimed name ``name``.

    Covers the dp function set except the kinked ``abs``/``max``/``min``; the
    second argument of ``crra`` must not depend on ``name``.
    """
    def dep(n: Node) -> bool:
        return (name, 0) in symbols(n)

    if not dep(node):
        return Const(0.0)
    if isinstance(node, Param):
        return Const(1.0)
    if isinstance(node, UnaryOp):
        d = diff(node.expr, name)
        return UnaryOp("-", d) if node.op == "-" else d
    if isinstance(node, BinOp):
        lft, rgt = node.left, node.right
        if node.op in ("+", "-"):
            return BinOp(node.op, diff(lft, name), diff(rgt, name))
        if node.op == "*":
            return BinOp("+", BinOp("*", diff(lft, name), rgt), BinOp("*", lft, diff(rgt, name)))
        if node.op == "/":
            num = BinOp("-", BinOp("*", diff(lft, name), rgt), BinOp("*", lft, diff(rgt, name)))
            return BinOp("/", num, BinOp("^", rgt, Const(2.0)))
        if node.op == "^":
            if not dep(rgt):
                return BinOp("*", BinOp("*", rgt, BinOp("^", lft, BinOp("-", rgt, Const(1.0)))),
                             diff(lft, name))
            inner = BinOp("+", BinOp("*", diff(rgt, name), Call("log", (lft,))),
                          BinOp("/", BinOp("*", rgt, diff(lft, name)), lft))
            return BinOp("*", node, inner)
    if isinstance(node, Call):
        fn = node.func.lower()
        x = node.args[0] if node.args else Const(0.0)
        if fn == "exp":
            return BinOp("*", node, diff(x, name))
        if fn in ("log", "ln"):
            return BinOp("/", diff(x, name), x)
        if fn == "sqrt":
            return BinOp("/", diff(x, name), BinOp("*", Const(2.0), node))
        if fn == "crra" and len(node.args) == 2 and not dep(node.args[1]):
            return BinOp("*", BinOp("^", x, UnaryOp("-", node.args[1])), diff(x, name))
        if fn not in _FUNCS and fn != "crra":
            raise ModelSpecError(
                f"cannot differentiate custom function {node.func!r} ({node!r}) with respect to {name!r}; "
                "custom functions cannot be symbolically differentiated in method='egm' or method='hjb' "
                "(use method='vfi')"
            )
    raise ModelSpecError(f"cannot differentiate {node!r} with respect to {name!r}")


def _wrap_custom_function(fn: Callable) -> Callable:
    """Wrap a user callable so generated code can always call ``_fn_name(*args, xp=xp)``."""
    takes_xp = False
    try:
        sig = inspect.signature(fn)
        takes_xp = (
            "xp" in sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )
    except (ValueError, TypeError):
        takes_xp = False
    if takes_xp:
        return lambda *args, xp=np: fn(*args, xp=xp)
    return lambda *args, xp=np: fn(*args)


def compile_function(name: str, args: list[str], body: list[str], ret: str,
                     namespace: Mapping | None = None,
                     functions: Mapping[str, Callable] | None = None) -> Callable:
    """Build ``def name(*args, xp=np): body; return ret`` with numpy warnings silenced.

    Infeasible grid points routinely hit ``log`` of a negative number before the
    feasibility mask removes them, so floating-point warnings are suppressed
    inside the generated function only.
    """
    lines = [f"def {name}({', '.join(args + ['xp=np'])}):",
             "    with np.errstate(all='ignore'):"]
    lines += [f"        {b}" for b in body]
    lines.append(f"        return {ret}")
    src = "\n".join(lines)
    glb: dict = {"np": np, "_crra": crra, "_crra_net": _feasible_crra_net, "_crra_constant": crra_constant,
                 "_inf": np.inf}
    if functions:
        for k, f in functions.items():
            glb[f"_fn_{k}"] = _wrap_custom_function(f)
    if namespace:
        glb.update(namespace)
    loc: dict = {}
    exec(compile(src, f"<puremacro.dp:{name}>", "exec"), glb, loc)
    fn = loc[name]
    fn.__source__ = src
    return fn


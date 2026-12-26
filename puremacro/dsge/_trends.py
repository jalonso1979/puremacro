"""Symbolic stationarization of Dynare trend and deflator declarations.

At the equation date treat each multiplicative level as one and each log
level as zero. Relative levels still contain dated growth factors. A separate
symbolic homogeneity check proves that arbitrary reference levels cancel
before this normalization can enter a numerical solve.
"""
from __future__ import annotations

from fractions import Fraction

from ._ast import BinOp, Call, Const, Node, Param, UnaryOp, Var
from ._parser import Parser, _LocalRef, _StrictParseError, _substitute_node

# A polynomial in parameters with the formal trend name as the first entry
# of every monomial. This keeps identities like alpha + (1-alpha) exact
# without specializing the model at a calibration or adding a CAS dependency.
_Weight = dict[tuple[str, ...], Fraction]
_Form = tuple[Node, _Weight, bool]  # normalized value, weight, additive


def _add(a: _Weight, b: _Weight, sign: int = 1) -> _Weight:
    out = a.copy()
    for k, v in b.items():
        out[k] = out.get(k, Fraction(0)) + sign * v
        if not out[k]:
            del out[k]
    if len(out) > 1024:
        raise ValueError("trend weight is too complex")
    return out


def _scale(a: _Weight, coefficient: Node) -> _Weight:
    if not a:
        return {}
    if isinstance(coefficient, Const):
        q = Fraction(str(coefficient.value))
        return {k: q * v for k, v in a.items()} if q else {}
    if isinstance(coefficient, Param):
        return {(k[0], *sorted((*k[1:], coefficient.name))): v for k, v in a.items()}
    if isinstance(coefficient, UnaryOp) and coefficient.op == "-":
        return _scale(_scale(a, coefficient.expr), Const(-1))
    if isinstance(coefficient, BinOp):
        if coefficient.op in ("+", "-"):
            return _add(_scale(a, coefficient.left), _scale(a, coefficient.right),
                        1 if coefficient.op == "+" else -1)
        if coefficient.op == "*":
            return _scale(_scale(a, coefficient.left), coefficient.right)
    raise ValueError("expected a polynomial in parameters as a trend weight")


def _binary(op: str, a: _Form, b: _Form) -> _Form:
    left, x, ax = a
    right, y, ay = b
    node = BinOp(op, left, right)
    if not x and not y:
        return node, {}, False
    if op in ("+", "-"):
        if (ax or not x) and (ay or not y):
            return node, _add(x, y, 1 if op == "+" else -1), True
        if not ax and not ay and (x == y or (left == Const(0) and not x)
                                  or (right == Const(0) and not y)):
            return node, x or y, False
        raise ValueError("terms in a sum or equation have different trend factors")
    if ax or ay:
        if op == "*" and not y:
            return node, _scale(x, right), True
        if op == "*" and not x:
            return node, _scale(y, left), True
        raise ValueError("unsupported product or function of an additive trend")
    if op in ("*", "/"):
        return node, _add(x, y, 1 if op == "*" else -1), False
    if op == "^" and not y:
        return node, _scale(x, right), False
    raise ValueError("cannot cancel trends under this operator")


def option(parser: Parser, key: str) -> tuple[Node, str]:
    """Read a growth rate or a deflator at its declaration, without evaluation."""
    start = parser._curr()
    parser._expect("LPAREN")
    if parser._advance().value != key:
        raise _StrictParseError(f"expected {key}=expression", start.line, start.col)
    parser._expect("ASSIGN")
    begin = parser.pos
    expr = parser.parse_expression()
    text = "".join(str(t.value) for t in parser.tokens[begin:parser.pos])
    parser._expect("RPAREN")
    is_growth = key.endswith("growth_factor")
    allowed = set(parser.variables)
    if not is_growth:
        allowed.update(parser.trend_growth)
        # Older metadata-only declarations can still be inspected as such.
        allowed.update(parser.trend_vars + parser.log_trend_vars)
    unknown = ({k for k, _ in expr.variables()} - allowed) | (expr.parameters() - set(parser.parameters))
    if not is_growth:
        unknown.difference_update(parser.trend_vars + parser.log_trend_vars)
    if unknown:
        raise _StrictParseError(f"{key} refers to undeclared names {sorted(unknown)}",
                                start.line, start.col)
    for name, date in expr.variables():
        if abs(date) > 64 or (name in parser.variables and date != 0):
            raise _StrictParseError("use current stationary variables and trend dates within 64 periods",
                                    start.line, start.col)
    def validate(n: Node) -> Node | None:
        if isinstance(n, Call) and (n.func.lower() not in {"exp", "log", "sqrt"} or len(n.args) != 1):
            raise _StrictParseError(f"unsupported function in {key}", start.line, start.col)
        return None
    _substitute_node(expr, validate)
    return expr, text


def stationarize(p: Parser) -> None:
    """Lower source equations before auxiliary expansion or parameter evaluation."""
    first = next(r for r in p.source_statements if r["name"] in ("trend_var", "log_trend_var", "var"))
    row = first
    try:
        trends = set(p.trend_vars + p.log_trend_vars)
        if trends != p.trend_growth.keys():
            raise ValueError("each trend needs its own growth_factor or log_growth_factor")
        ordinary = set(p.variables + p.parameters + p.shocks + p.det_shocks) | p.local_var_names
        if trends & ordinary:
            raise ValueError(f"conflicting trend names {sorted(trends & ordinary)}")
        if p.is_linear or p.planner_objective is not None:
            raise ValueError("use model without linear or a planner objective when declaring growth")
        for name, expr in {**p.trend_growth, **p.trend_deflators}.items():
            if any(v in p.trend_deflators or v in p.predetermined_variables
                   for v, _ in expr.variables()):
                raise ValueError(f"{name} must refer to stationary growth inputs")
        active: set[str] = set()
        budget = 100_000

        def lower(n: Node, date: int = 0) -> _Form:
            nonlocal budget
            budget -= 1
            if budget < 0:
                raise ValueError("expanded trend expressions exceed 100000 nodes")
            if isinstance(n, _LocalRef):
                if n.name in active or n.name not in p.local_var_defs:
                    raise ValueError(f"cyclic or unknown model local {n.name}")
                active.add(n.name)
                result = lower(p.local_var_defs[n.name], date + n.lead)
                active.remove(n.name)
                return result
            if isinstance(n, Var):
                t = date + n.lead
                if abs(t) > 64:
                    raise ValueError("trending model dates must lie within 64 periods")
                if n.name in trends:
                    g = p.trend_growth[n.name]
                    additive = n.name in p.log_trend_vars
                    value: Node = Const(0 if additive else 1)
                    for j in range(min(0, t) + 1, max(t, 0) + 1):
                        op = ("+" if t > 0 else "-") if additive else ("*" if t > 0 else "/")
                        value = BinOp(op, value, g.shift(j))
                    return value, {(n.name,): Fraction(1)}, additive
                value = Var(n.name, t)
                if n.name not in p.trend_deflators:
                    return value, {}, False
                # The ordinary stock transformation later shifts the variable
                # itself. Its deflator must already refer to that decision date.
                when = t - int(n.name in p.predetermined_variables)
                factor, weight, add = lower(p.trend_deflators[n.name], when)
                if not weight or add != (n.name in p.log_deflators):
                    raise ValueError(f"invalid trend type in deflator of {n.name}")
                return BinOp("+" if add else "*", value, factor), weight, add
            if isinstance(n, (Const, Param)):
                return n, {}, False
            if isinstance(n, UnaryOp):
                x, wx, ax = lower(n.expr, date)
                if n.op == "-" and ax:
                    wx = _scale(wx, Const(-1))
                return UnaryOp(n.op, x), wx, ax
            if isinstance(n, BinOp):
                return _binary(n.op, lower(n.left, date), lower(n.right, date))
            if isinstance(n, Call):
                args = [lower(a, date) for a in n.args]
                fn = n.func.lower()
                call = Call(n.func, tuple(a[0] for a in args))
                if not any(a[1] for a in args):
                    return call, {}, False
                if len(args) == 1:
                    _, w, additive = args[0]
                    if fn in ("log", "ln") and not additive:
                        return call, w, True
                    if fn == "exp" and additive:
                        return call, w, False
                    if fn == "sqrt" and not additive:
                        return call, _scale(w, Const(.5)), False
                raise ValueError(f"cannot cancel trend inside {n.func}")
            raise ValueError(f"unsupported expression {type(n).__name__} in a trending model")

        for name in p.trend_deflators:
            lower(Var(name))
        equations = []
        records = [r for r in p.source_statements if r["category"] == "equation"]
        for row, eq in zip(records, p.equations, strict=True):
            node, weight, additive = lower(eq)
            if additive and weight:
                raise ValueError("additive trends do not cancel in this equation")
            equations.append(node if p.collect_only else node.simplify())
        # Locals must be expanded at the date of use before replacing a trend.
        p.local_var_defs = {k: lower(v)[0] for k, v in p.local_var_defs.items()}
        p.equations = equations
    except ValueError as exc:
        raise _StrictParseError(f"Cannot stationarize model: {exc}", row["line"], row["col"]) from exc


def _expression(n: Node) -> str:
    """Print an explicit, round-trippable expression without display rounding."""
    if isinstance(n, Const):
        return repr(n.value)
    if isinstance(n, Param):
        return n.name
    if isinstance(n, Var):
        return n.name if n.lead == 0 else f"{n.name}({n.lead:+d})"
    if isinstance(n, UnaryOp):
        return f"({n.op}{_expression(n.expr)})"
    if isinstance(n, BinOp):
        return f"({_expression(n.left)} {n.op} {_expression(n.right)})"
    if isinstance(n, Call) and not n.func.startswith("_"):
        return n.func + "(" + ", ".join(_expression(a) for a in n.args) + ")"
    raise ValueError("this helper has no portable Dynare text representation")


def stationary_text(source: str) -> str:
    """Replace only declarations, local definitions and equation expressions."""
    from ._parser import Tokenizer, preprocess_macro

    if "@#" in source or "@{" in source:
        source = preprocess_macro(source)
    tokens = Tokenizer(source, strict=True).tokenize()
    p = Parser(tokens, raw_text=source, collect_only=True)
    p.parse()
    if not p.trend_growth:
        # Bare trend declarations are the legacy metadata-only grammar.
        return source
    starts = [0] + [i + 1 for i, c in enumerate(source) if c == "\n"]
    indices = {(t.line, t.col): i for i, t in enumerate(tokens)}

    def position(i: int) -> int:
        return starts[tokens[i].line - 1] + tokens[i].col - 1

    edits = []
    equations = iter(p.equations)
    for row in p.source_statements:
        i = indices[row["line"], row["col"]]
        begin = position(i)
        end = starts[row["end_line"] - 1] + row["end_col"] - 1
        if row["category"] == "equation":
            if tokens[i].type == "LBRACKET":
                while tokens[i].type != "RBRACKET":
                    i += 1
                begin = position(i + 1)
            edits.append((begin, end, _expression(next(equations)) + ";"))
        elif row["category"] == "model-local":
            node = p.local_var_defs[tokens[i+1].value]
            edits.append((position(i + 3), end, _expression(node) + ";"))
        elif row.get("growth_factor"):
            edits.append((begin, end, ""))
        elif row.get("deflator_end"):
            edits.append((begin, position(i + row["deflator_end"]), "var "))
    chunks: list[str] = []
    offset = 0
    for begin, end, replacement in sorted(edits):
        chunks.extend((source[offset:begin], replacement))
        offset = end
    return "".join(chunks) + source[offset:]

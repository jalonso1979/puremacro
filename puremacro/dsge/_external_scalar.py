"""Translate bounded scalar MATLAB helpers into PureMacro expressions.

The input is source text. No MATLAB process, Python eval, user-defined imports
or filesystem access from expressions are involved. A scalar root call is
permitted only for a steady-state helper, outside the dynamic derivative tree.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
from typing import Any, Mapping

from ._ast import BinOp, Call, Const, Node, Param, UnaryOp

_NAME = r"[a-zA-Z][a-zA-Z0-9_]*"
_HEADER = re.compile(rf"function\s+({_NAME})\s*=\s*({_NAME})\s*\(([^()]*)\)\s*;?")
_MULTI_HEADER = re.compile(
    rf"function\s+\[\s*({_NAME}(?:\s*,\s*{_NAME})+)\s*\]\s*=\s*({_NAME})\s*\(([^()]*)\)\s*;?"
)
_UNARY = {"log", "log10", "exp", "sqrt", "cbrt", "sin", "cos", "tan", "asin", "acos", "atan",
          "sinh", "cosh", "tanh", "erf", "erfc", "normcdf", "normpdf", "abs", "sign"}
_FUNCTIONS = _UNARY | {"min", "max"}
_RESERVED = _FUNCTIONS | {"nan", "inf", "end", "if", "else", "elseif", "for", "while", "return",
                         "function", "global", "persistent", "fsolve", "optimset", "nargin", "nargout"}
_RELATIONS = {"<", "<=", ">", ">=", "==", "!="}
_MAX_BYTES = 32_768
_Template = tuple[tuple[str, ...], Node]


@dataclass(frozen=True, slots=True)
class _ScalarRoot(Node):
    """An unevaluated numerical call in a steady_state_model assignment."""

    name: str
    inputs: tuple[str, ...]
    variable: str
    residual: Node
    initial: Node
    xtol: float
    ftol: float
    args: tuple[Node, ...] = ()

    def variables(self) -> set[tuple[str, int]]:
        return set().union(*(arg.variables() for arg in self.args))

    def parameters(self) -> set[str]:
        return set().union(*(arg.parameters() for arg in self.args))

    def eval(self, var_values: Mapping[tuple[str, int] | str, float],
             param_values: Mapping[str, float]) -> float:
        from scipy.optimize import fsolve

        # Evaluate arguments in caller scope before introducing the local root
        # variable. Even an identically named input in the caller stays private.
        scope = {key: float(arg.eval(var_values, param_values))
                 for key, arg in zip(self.inputs, self.args, strict=True)}
        seed = float(self.initial.eval({}, scope))
        if not all(math.isfinite(v) for v in (*scope.values(), seed)):
            raise ValueError(f"{self.name}: nonfinite fsolve input")

        def fun(x):
            value = self.residual.eval({}, {**scope, self.variable: float(x[0])})
            if isinstance(value, complex) or not math.isfinite(value):
                raise ValueError(f"{self.name}: fsolve requires a finite real residual")
            return [value]

        root, _, status, message = fsolve(fun, [seed], xtol=self.xtol, maxfev=400, full_output=True)
        error = abs(fun(root)[0])
        if status != 1 or not math.isfinite(root[0]) or error > self.ftol:
            raise ValueError(f"{self.name}: fsolve failed (residual {error:g}, "
                             f"tolerance {self.ftol:g}): {message}")
        return float(root[0])


def _bind(node: Node, values: dict[str, Node], budget: list[int]) -> Node:
    """Substitute by symbol, without capturing names from the caller."""
    budget[0] -= 1
    if budget[0] < 0:
        raise ValueError("scalar expression expansion limit exceeded")
    if isinstance(node, Param) and node.name in values:
        return values[node.name]
    if isinstance(node, Const) and math.isfinite(node.value):
        return node
    if isinstance(node, UnaryOp) and node.op in ("+", "-"):
        return UnaryOp(node.op, _bind(node.expr, values, budget))
    if isinstance(node, BinOp) and node.op in {"+", "-", "*", "/", "^", *_RELATIONS}:
        return BinOp(node.op, _bind(node.left, values, budget), _bind(node.right, values, budget))
    if isinstance(node, Call):
        if ((node.func in _UNARY and len(node.args) == 1)
                or (node.func in {"normcdf", "normpdf"} and len(node.args) in {1, 3})
                or (node.func in {"min", "max"} and len(node.args) == 2)
                or (node.func == "_select_max" and len(node.args) == 4)):
            return Call(node.func, tuple(_bind(arg, values, budget) for arg in node.args))
    raise ValueError("expected scalar arithmetic on declared inputs and earlier assignments")


def _check_expansion(node: Node, budget: list[int]) -> None:
    """Count expanded occurrences, including shared subtrees of nested calls."""
    stack = [(node, 0)]
    while stack:
        budget[0] -= 1
        current, depth = stack.pop()
        if budget[0] < 0 or depth > 96:
            raise ValueError("external_function scalar expression expansion limit exceeded")
        if isinstance(current, BinOp):
            stack.extend(((current.left, depth+1), (current.right, depth+1)))
        elif isinstance(current, UnaryOp):
            stack.append((current.expr, depth+1))
        elif isinstance(current, (Call, _ScalarRoot)):
            stack.extend((arg, depth+1) for arg in current.args)


def _expression(rhs: str, values: dict[str, Node], budget: list[int],
                helpers: dict[str, _Template], *, condition: bool = False) -> Node:
    from ._parser import Parser, Tokenizer

    if (not re.fullmatch(r"[a-zA-Z0-9_+\-*/^()., \t<>=~]+", rhs)
            or any(op in rhs for op in ("//", "/*", "...", "**"))):
        raise ValueError("expected a single-line scalar expression")
    rhs = re.sub(r"\.([*/^])", r"\1", rhs).replace("~=", "!=")
    # Dynare operators such as diff(x) can lower to ordinary arithmetic
    # before binding. MATLAB applies different semantics to those names.
    for symbol in re.findall(r"\b([a-zA-Z_]\w*)\s*\(", rhs):
        if symbol not in _FUNCTIONS and symbol not in helpers:
            raise ValueError(f"unsupported scalar function or index {symbol!r}")
    tokens = Tokenizer(rhs, strict=True).tokenize()
    if len(tokens) > 256:
        raise ValueError("split long expressions into separate assignments")
    # MATLAB and Dynare associate chains of powers differently. Accept
    # independent powers, with explicit grouping wherever precedence matters.
    powers = [False]
    previous = ""
    relations = 0
    for token in tokens:
        if token.type == "KEYWORD":
            raise ValueError("avoid Dynare keywords as names in scalar functions")
        if token.type == "LPAREN":
            powers.append(False)
        elif token.type == "RPAREN":
            if len(powers) == 1:
                raise ValueError("unmatched closing parenthesis")
            powers.pop()
        elif token.type == "CARET":
            if powers[-1]:
                raise ValueError("parenthesize chained powers")
            powers[-1] = True
        elif token.value in _RELATIONS:
            relations += 1
            powers[-1] = False
        elif (token.type in {"STAR", "SLASH", "COMMA"} or
              (token.type in {"PLUS", "MINUS"} and previous in {"NUMBER", "IDENT", "RPAREN"})):
            powers[-1] = False
        previous = token.type
    parser = Parser(tokens, raw_text=rhs, collect_only=True)
    parser.external_functions = helpers
    parser.external_budget = budget
    expr = parser.parse_expression()
    if parser._curr().type != "EOF":
        raise ValueError("unexpected text after scalar expression")
    if relations != int(condition) or (condition and not (
            isinstance(expr, BinOp) and expr.op in _RELATIONS)):
        raise ValueError("use a single scalar comparison in each if or elseif condition")
    bound = _bind(expr, values, budget)
    _check_expansion(bound, budget)
    return bound


def _root_function(name: str, inputs: tuple[str, ...], output: str,
                   statements: list[tuple[int, str]], budget: list[int]) -> Node:
    """Recognize a single anonymous scalar equation, with optional optimset."""
    options: dict[str, float] = {}
    option = ""
    if len(statements) == 2:
        setting = re.fullmatch(rf"({_NAME})\s*=\s*optimset\s*\((.*)\)", statements[0][1])
        if not setting or setting[1] in {*inputs, output, *_RESERVED}:
            raise ValueError("expected explicit scalar fsolve options")
        option = setting[1]
        fields = [s.strip() for s in setting[2].split(",")]
        seen = set()
        for key, val in zip(fields[::2], fields[1::2], strict=True):
            if key in seen:
                raise ValueError("duplicate optimset field")
            seen.add(key)
            if key == "'Display'" and val.lower() in ("'off'", "'final'", "'none'"):
                continue
            if key not in ("'TolX'", "'TolFun'") or not re.fullmatch(r"[0-9.eE+-]+", val):
                raise ValueError("unsupported scalar optimset field")
            tolerance = float(val)
            if not 0 < tolerance < 1:
                raise ValueError("fsolve tolerances must lie strictly between 0 and 1")
            options[key] = tolerance
    elif len(statements) != 1:
        raise ValueError("expected a single anonymous scalar fsolve equation")

    call = re.fullmatch(rf"{output}\s*=\s*fsolve\s*\(\s*@\(\s*({_NAME})\s*\)\s*(.*)\)",
                        statements[-1][1])
    if not call or call[1] in {*inputs, option, *_RESERVED}:
        raise ValueError("expected fsolve(@(x) residual, guess [, options])")
    args = re.split(r",", call[2])
    if option and args.pop().strip() != option:
        raise ValueError("fsolve must use the declared optimset options")
    if len(args) != 2:
        raise ValueError("expected a scalar residual and starting value")
    values: dict[str, Node] = {s: Param(s) for s in inputs}
    initial = _expression(args[1], values, budget, {})
    values[call[1]] = Param(call[1])
    residual = _expression(args[0], values, budget, {})
    if call[1] not in residual.parameters():
        raise ValueError("fsolve residual does not depend on the unknown")
    return _ScalarRoot(name, inputs, call[1], residual, initial,
                       options.get("'TolX'", 1e-10), options.get("'TolFun'", 1e-10))


def _assignments(output: str, inputs: tuple[str, ...], statements: list[tuple[int, str]],
                 helpers: dict[str, _Template], budget: list[int]) -> Node:
    """Merge each branch's definite assignments using lazy scalar selection."""
    position = 0

    def block(values: dict[str, Node], depth: int = 0) -> dict[str, Node]:
        nonlocal position
        if depth > 16:
            raise ValueError("too many nested conditions")
        while position < len(statements):
            line, stmt = statements[position]
            if stmt in ("end", "else") or re.match(r"elseif\b", stmt):
                break
            if output in values:
                raise ValueError(f"line {line}: assign the output last")
            if re.match(r"if\b", stmt):
                branches = []
                while position < len(statements):
                    _, head = statements[position]
                    match = re.fullmatch(r"(?:if|elseif)\b(.*)", head)
                    if not match:
                        break
                    cond = _expression(match[1].strip(), values, budget, helpers, condition=True)
                    position += 1
                    branches.append((cond, block(values.copy(), depth+1)))
                fallback = values
                if position < len(statements) and statements[position][1] == "else":
                    position += 1
                    fallback = block(values.copy(), depth+1)
                if position == len(statements) or statements[position][1] != "end":
                    raise ValueError(f"line {line}: missing end for if")
                position += 1
                for cond, branch in reversed(branches):
                    merged = {}
                    for key in branch:
                        if key in fallback:
                            left, right = branch[key], fallback[key]
                            # Relational nodes evaluate to 0 or 1. The selector
                            # also preserves branch derivatives at higher orders.
                            chosen = (left if left == right else
                                      Call("_select_max", (cond, Const(.5), left, right)))
                            if chosen is not left:
                                _check_expansion(chosen, budget)
                            merged[key] = chosen
                    fallback = merged
                values = fallback
                continue
            position += 1
            target, eq, rhs = stmt.partition("=")
            target = target.strip()
            if (not eq or not re.fullmatch(_NAME, target) or target in inputs or
                    target in _RESERVED or target in helpers):
                raise ValueError(f"line {line}: expected assignment to a scalar temporary or output")
            values[target] = _expression(rhs.strip(), values, budget, helpers)
        return values

    scope = block({s: Param(s) for s in inputs})
    if position != len(statements):
        raise ValueError(f"line {statements[position][0]}: misplaced block delimiter")
    if output not in scope:
        raise ValueError("missing output assignment on at least one path")
    return scope[output]


def _strip_deriv_blocks(
    statements: list[tuple[int, str]],
    deriv_outputs: tuple[str, ...],
) -> list[tuple[int, str]]:
    """Strip derivative-only assignments and ``if nargout > 1|2`` blocks when derivatives are symbolic."""
    cleaned: list[tuple[int, str]] = []
    i = 0
    n = len(statements)
    while i < n:
        line_no, stmt = statements[i]
        if re.match(r"if\s+nargout\s*(?:>|>=|==)\s*[123]\b", stmt):
            depth = 1
            i += 1
            while i < n and depth > 0:
                _, cur = statements[i]
                if re.match(r"(?:if|for|while|switch|try)\b", cur):
                    depth += 1
                elif cur == "end":
                    depth -= 1
                i += 1
            if depth != 0:
                raise ValueError(f"line {line_no}: unclosed nargout conditional")
            continue
        lhs, eq, _ = stmt.partition("=")
        if eq:
            lhs_base = lhs.split("(", 1)[0].strip()
            if lhs_base in deriv_outputs:
                i += 1
                continue
        cleaned.append((line_no, stmt))
        i += 1
    return cleaned


def _split_top_level_semicolons(line: str) -> list[str]:
    """Split a MATLAB line on semicolons that are outside brackets/parens/quotes."""
    parts: list[str] = []
    depth = 0
    in_quote = False
    start = 0
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "'":
            in_quote = not in_quote
        elif not in_quote:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == ";" and depth == 0:
                part = line[start:i].strip()
                if part:
                    parts.append(part)
                start = i + 1
        i += 1
    tail = line[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _body(
    source: str,
    name: str,
    nargs: int,
    *,
    steady: bool = False,
    expected_outputs: int = 1,
) -> _Template:
    from ._parser import MATH_FUNCTIONS

    if any(line.lstrip().startswith(("%{", "%}")) for line in source.splitlines()):
        raise ValueError("block comments are not supported in a scalar helper")
    raw_lines: list[tuple[int, str]] = []
    pending_line = 0
    pending_text = ""
    for i, raw in enumerate(source.splitlines(), 1):
        stripped = raw.split("%", 1)[0].strip()
        if not stripped:
            continue
        if stripped.endswith("..."):
            if not pending_text:
                pending_line = i
            pending_text += stripped[:-3] + " "
            continue
        if pending_text:
            raw_lines.append((pending_line, (pending_text + stripped).strip()))
            pending_text = ""
        else:
            raw_lines.append((i, stripped))
    if pending_text:
        raise ValueError("incomplete line continuation in scalar helper")
    lines = raw_lines
    heads = [i for i, (_, line) in enumerate(lines) if re.match(r"function\b", line)]
    if not heads or heads[0] or len(heads) > 16:
        raise ValueError("expected a function header and up to 15 local functions")
    budget = [4096]
    helpers: dict[str, _Template] = {}
    # MATLAB local functions have private scopes. Compile from the bottom
    # up, so every function can refer only to later declarations.
    for start, stop in reversed(list(zip(heads, heads[1:] + [len(lines)]))):
        header_line = lines[start][1]
        deriv_outputs: tuple[str, ...] = ()
        if start == 0 and expected_outputs > 1:
            m_multi = _MULTI_HEADER.fullmatch(header_line)
            if not m_multi or m_multi[2] != name:
                raise ValueError(
                    f"expected multi-output function header returning {expected_outputs} values for {name}"
                )
            out_names = tuple(s.strip() for s in m_multi[1].split(","))
            if len(out_names) < expected_outputs or len(set(out_names)) != len(out_names):
                raise ValueError(
                    f"expected at least {expected_outputs} distinct outputs for {name}"
                )
            output = out_names[0]
            deriv_outputs = out_names[1:]
            func = m_multi[2]
            raw_args = m_multi[3]
        else:
            match = _HEADER.fullmatch(header_line)
            if not match or (start == 0 and match[2] != name):
                raise ValueError("expected a matching single-output function header")
            output, func, raw_args = match.groups()
        inputs = tuple(s.strip() for s in raw_args.split(",")) if raw_args.strip() else ()
        if (not 1 <= len(inputs) <= 64 or len(set(inputs)) != len(inputs)
                or not all(re.fullmatch(_NAME, s) for s in inputs)
                or (start == 0 and len(inputs) != nargs)):
            raise ValueError(f"expected {nargs} distinct formal arguments for {name}")
        all_fn_syms = (*inputs, output, *deriv_outputs, func)
        if (set(all_fn_syms) & (_RESERVED | helpers.keys())
                or func.lower() in MATH_FUNCTIONS
                or len(set(all_fn_syms)) != len(all_fn_syms)):
            raise ValueError("ambiguous input, function or output name")
        statements = [
            (i, part)
            for i, line in lines[start + 1 : stop]
            for part in _split_top_level_semicolons(line)
        ]
        # A standalone MATLAB function may omit its closing end even
        # when its final statement is a conditional block.
        n_if = sum(bool(re.match(r"if\b", s)) for _, s in statements)
        n_end = sum(s == "end" for _, s in statements)
        if statements and statements[-1][1] == "end" and n_end > n_if:
            statements.pop()
        elif len(heads) > 1:
            raise ValueError("each local function needs its own end")
        if deriv_outputs:
            statements = _strip_deriv_blocks(statements, deriv_outputs)
        if steady and not start and len(heads) == 1 and any("fsolve" in s for _, s in statements):
            body = _root_function(name, inputs, output, statements, budget)
        else:
            body = _assignments(output, inputs, statements, helpers, budget)
        helpers[func] = (inputs, body)
    return helpers[name]


def _load(
    parser: Any,
    name: str,
    nargs: int,
    *,
    steady: bool = False,
    expected_outputs: int = 1,
) -> _Template:
    from ._mod_text import decode_mod

    if parser.external_dir is None:
        raise ValueError("supply a .mod path or explicit base_dir to resolve a helper")
    path = Path(parser.external_dir).resolve() / (name + ".m")
    if (path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_BYTES
            or len(parser.external_sources) >= 32):
        raise ValueError(f"expected a regular sibling {name}.m (32 KiB maximum, up to 32 helpers)")
    source = decode_mod(path.read_bytes())
    parser.external_sources[str(path)] = source
    return _body(source, name, nargs, steady=steady, expected_outputs=expected_outputs)


def steady_helper(parser: Any, name: str, args: list[Node], token: Any) -> Node:
    """Read an undeclared helper only in a steady_state_model expression."""
    from ._parser import _StrictParseError, DynareParseError

    try:
        if name not in parser.steady_helpers:
            parser.steady_helpers[name] = _load(parser, name, len(args), steady=True)
        inputs, expr = parser.steady_helpers[name]
        if len(inputs) != len(args):
            raise ValueError(f"expected {len(inputs)} arguments")
        if isinstance(expr, _ScalarRoot):
            out: Node = replace(expr, args=tuple(args))
        else:
            out = _bind(expr, dict(zip(inputs, args)), parser.external_budget)
        _check_expansion(out, parser.external_budget)
        return out
    except (OSError, ValueError, DynareParseError, RecursionError, OverflowError) as exc:
        raise _StrictParseError(f"steady_state_model helper {name}.m: {exc}",
                                token.line, token.col) from exc


def _record_companion_deriv_file(parser: Any, helper_name: str) -> None:
    """Validate and hash a named derivative companion .m file when declared."""
    from ._mod_text import decode_mod

    if parser.external_dir is None:
        raise ValueError("supply a .mod path or explicit base_dir to resolve a derivative helper")
    path = Path(parser.external_dir).resolve() / (helper_name + ".m")
    if (path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_BYTES
            or len(parser.external_sources) >= 32):
        raise ValueError(
            f"expected a regular sibling {helper_name}.m (32 KiB maximum, up to 32 helpers)"
        )
    parser.external_sources[str(path)] = decode_mod(path.read_bytes())


def declare(parser: Any) -> dict[str, Any]:
    from ._parser import MATH_FUNCTIONS, _StrictParseError, DynareParseError

    start = parser._advance()
    opts: dict[str, Any] = {}
    allowed_keys = {"name", "nargs", "first_deriv_provided", "second_deriv_provided"}
    try:
        parser._expect("LPAREN")
        while True:
            key = str(parser._expect("IDENT").value)
            if key in opts or key not in allowed_keys:
                raise ValueError(f"unsupported or repeated option {key!r}")
            if key == "name":
                parser._expect("ASSIGN")
                parts = [str(parser._expect("IDENT").value)]
                while parser._match("DOT"):
                    tok = parser._curr()
                    if tok.type in ("IDENT", "KEYWORD"):
                        parts.append(str(parser._advance().value))
                    else:
                        raise ValueError("expected package/function identifier after '.'")
                opts[key] = ".".join(parts)
            elif key == "nargs":
                parser._expect("ASSIGN")
                opts[key] = parser._expect("NUMBER").value
            else:
                if parser._match("ASSIGN"):
                    deriv_parts = [str(parser._expect("IDENT").value)]
                    while parser._match("DOT"):
                        tok = parser._curr()
                        if tok.type in ("IDENT", "KEYWORD"):
                            deriv_parts.append(str(parser._advance().value))
                        else:
                            raise ValueError("expected identifier after '.'")
                    opts[key] = ".".join(deriv_parts)
                else:
                    opts[key] = True
            if not parser._match("COMMA"):
                break
        parser._expect("RPAREN")
        parser._expect("SEMI")
        name = str(opts.get("name", ""))
        nargs = opts.get("nargs", 1)
        if not name:
            raise ValueError("missing required option 'name'")
        if "." in name:
            raise ValueError(
                f"MATLAB package namespace function {name!r} cannot be resolved as a local scalar .m helper"
            )
        if (not re.fullmatch(_NAME, name) or name.lower() in MATH_FUNCTIONS
                or name in parser.external_functions or name in parser.variables
                or name in parser.parameters or name in parser.shocks or parser.equations):
            raise ValueError("expected a unique function name before the model block")
        if not (1 <= nargs <= 64 and int(nargs) == nargs):
            raise ValueError("nargs must be an integer from 1 to 64")
        first_opt = opts.get("first_deriv_provided")
        second_opt = opts.get("second_deriv_provided")
        if second_opt and not first_opt:
            raise ValueError("second_deriv_provided requires first_deriv_provided")
        expected_outputs = 1
        if first_opt is True:
            expected_outputs = 3 if second_opt is True else 2
        elif isinstance(first_opt, str):
            if "." in first_opt:
                raise ValueError(f"unsupported namespace derivative helper {first_opt!r}")
            _record_companion_deriv_file(parser, first_opt)
        if isinstance(second_opt, str):
            if "." in second_opt:
                raise ValueError(f"unsupported namespace derivative helper {second_opt!r}")
            _record_companion_deriv_file(parser, second_opt)
            if first_opt is True:
                expected_outputs = 2
        parser.external_functions[name] = _load(
            parser, name, int(nargs), expected_outputs=expected_outputs
        )
        out: dict[str, Any] = dict(name=name, nargs=int(nargs))
        if first_opt is not None:
            out["first_deriv_provided"] = first_opt
        if second_opt is not None:
            out["second_deriv_provided"] = second_opt
        return out
    except (OSError, ValueError, DynareParseError, RecursionError, OverflowError) as exc:
        msg = (
            f"external_function {opts.get('name', '')}: {exc}. "
            "Use steady_state_model;, a companion <stem>_steadystate.m file, "
            "or a pure-Python scalar external_function helper."
        )
        if getattr(parser, "collect_only", False):
            # Synchronize to the semicolon if we failed mid-declaration so the
            # rest of the .mod file is still inspected with complete coverage.
            while parser._curr().type not in ("SEMI", "EOF"):
                parser._advance()
            parser._match("SEMI")
            bad_name = str(opts.get("name", ""))
            if bad_name and re.fullmatch(_NAME, bad_name):
                parser.external_functions.setdefault(
                    bad_name,
                    (tuple(f"_arg{i}" for i in range(int(opts.get("nargs", 1)) if isinstance(opts.get("nargs", 1), (int, float)) and 1 <= opts.get("nargs", 1) <= 64 else 1)), Const(0.0)),
                )
            return dict(
                name=bad_name,
                nargs=opts.get("nargs", 1),
                external_error=msg,
            )
        raise _StrictParseError(msg, start.line, start.col) from exc


def expand(parser: Any, name: str, args: list[Node], token: Any) -> Node:
    from ._parser import _StrictParseError

    inputs, expr = parser.external_functions[name]
    if len(args) != len(inputs):
        raise _StrictParseError(f"{name} expects {len(inputs)} arguments", token.line, token.col)
    bound = _bind(expr, dict(zip(inputs, args)), parser.external_budget)
    _check_expansion(bound, parser.external_budget)
    return bound

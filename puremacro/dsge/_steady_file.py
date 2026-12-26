"""Pure-Python AST compiler and bounded interpreter for Dynare *_steadystate.m / *_steadystate2.m files.

No MATLAB/Octave process, Python ``eval``, dynamic imports, or host filesystem writes
ever run. Standard Dynare parameter/variable ``eval([...])`` reflection loops are
recognized statically as typed AST nodes and executed against symbol dictionaries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import scipy.special as sps

from ._ast import Const, Node
from ._mod_text import decode_mod
from ._parser import Parser, Tokenizer
from ._steady_fsolve import solve_nonlinear_system, solve_scalar_fzero

_NAME = r"[a-zA-Z]\w*"
_BIND = (
    "NumberOfParameters=M_.param_nbr;",
    "for ii=1:NumberOfParameters",
    "paramname=M_.param_names{ii};",
    "eval([paramname ' = M_.params(' int2str(ii) ');']);",
    "end",
    "check=0;",
)
_UPDATE = (
    "params=NaN(NumberOfParameters,1);",
    "for iter=1:length(M_.params)",
    "eval(['params(' num2str(iter) ') = ' M_.param_names{iter} ';'])",
    "end",
)
_EXPORT = (
    "NumberOfEndogenousVariables=M_.orig_endo_nbr;",
    "for ii=1:NumberOfEndogenousVariables",
    "varname=M_.endo_names{ii};",
    "eval(['ys(' int2str(ii) ') = ' varname ';']);",
    "end",
)
_ZERO_EXPORT = (*_EXPORT[:3], "eval(['ys(' int2str(ii) ') =  0 ;']);", "end")
_FAIL = ("params=M_.params;", "check=1;", "return;", "end")
_RESERVED = {
    "params", "ys", "check", "options", "options_", "M_", "exo", "ii", "iter",
    "paramname", "varname", "NumberOfParameters", "NumberOfEndogenousVariables",
    "fsolve", "csolve", "optimoptions", "solv_options", "user_has_matlab_license", "rc",
    "exitflag", "fval", "fzero", "optimset", "NaN", "length", "eval", "int2str",
    "num2str", "exp", "sqrt", "log",
}

_MAX_FILE_BYTES = 65_536
_MAX_HELPER_BYTES = 32_768
_MAX_LOOP_STEPS = 10_000

_EXTERNAL_IO_FUNCS = frozenset({
    "xlsread", "readtable", "readmatrix", "readcell", "csvread",
    "dlmread", "importdata", "load", "matfile", " textscan", "fopen",
})
_FORBIDDEN_HOST_FUNCS = frozenset({
    "system", "unix", "dos", "perl", "python", "mex", "webread", "websave",
    "urlread", "disp", "input", "keyboard", "evalin", "assignin", "feval",
    "save", "delete", "rmdir", "mkdir", "cd", "addpath", "rmpath",
})
_BUILTIN_CONSTANTS = frozenset({
    "pi", "eps", "Inf", "inf", "NaN", "nan", "true", "false",
    "isoctave", "nargin", "nargout",
})
_BUILTIN_FUNCS = frozenset({
    # Scalar & elementwise math
    "exp", "log", "log10", "log2", "sqrt", "cbrt", "abs", "sign",
    "real", "imag", "conj",
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
    "sinh", "cosh", "tanh",
    "erf", "erfc", "gamma", "gammaln", "lgamma", "betaln",
    "normcdf", "normpdf", "norminv",
    "floor", "ceil", "round", "fix", "mod", "rem",
    "min", "max", "sum", "prod", "mean", "dot",
    # Matrix constructors & linear algebra
    "zeros", "ones", "eye", "NaN", "nan", "Inf", "inf",
    "diag", "linspace", "transpose", "ctranspose",
    "inv", "det", "trace", "norm", "reshape", "repmat",
    "length", "numel", "size",
    "isnan", "isinf", "isfinite", "isreal", "isempty", "isscalar",
    "any", "all", "find", "ismember",
    "strmatch", "strcmp", "strcmpi", "deblank", "strtrim",
    "int2str", "num2str",
    # Environment, options, & diagnostics
    "isoctave", "matlab_ver_less_than", "user_has_matlab_license",
    "optimset", "optimoptions",
    "fprintf", "sprintf", "warning", "error",
    # Root finders
    "fzero", "fsolve", "csolve",
})
_MATLAB_KEYWORDS = frozenset({
    "function", "if", "elseif", "else", "for", "while", "switch", "case",
    "otherwise", "try", "catch", "end", "return", "break", "continue",
    "global", "persistent",
})


class SteadyFileUnsupportedError(ValueError):
    """Raised when a syntactically valid steady-state .m file uses external host file I/O."""


def candidate(source: str | Path) -> Path | None:
    s = str(source)
    if not isinstance(source, Path) and ("\n" in s or "\r" in s or ";" in s or s.startswith("<")):
        return None
    path = Path(source)
    if path.suffix.lower() != ".mod":
        return None
    for suffix in ("_steadystate2.m", "_steadystate.m"):
        cand = path.with_name(path.stem + suffix)
        if cand.exists() or cand.is_symlink():
            return cand
    return None


def discover(source: str | Path) -> tuple[Path, str] | None:
    path = candidate(source)
    if path is None:
        return None
    if path.is_symlink():
        raise ValueError(f"Refusing symbolic link for steady-state file {path}")
    if not path.is_file() or path.stat().st_size > _MAX_FILE_BYTES:
        raise ValueError(f"Expected regular steady-state file of at most 64 KiB: {path}")
    return path, decode_mod(path.read_bytes())


def _compact(text: str) -> str:
    # Preserve quoted literals and word boundaries, e.g. 'for ii' vs 'forii'.
    return re.sub(
        r"'[^']*'|\s+",
        lambda m: m[0]
        if m[0].startswith("'")
        else (
            " "
            if m.start()
            and m.end() < len(text)
            and text[m.start() - 1].isalnum()
            and text[m.end()].isalnum()
            else ""
        ),
        text,
    )


def _strip_comment_from_line(raw: str) -> str:
    """Strip ``%`` comment outside single/double quotes while respecting postfix transpose."""
    n = len(raw)
    i = 0
    while i < n:
        ch = raw[i]
        if ch == "%":
            return raw[:i]
        if ch == "'":
            prev = i - 1
            if prev >= 0 and raw[prev] == ".":
                prev -= 1
            if prev >= 0 and (raw[prev].isalnum() or raw[prev] in "_)]}"):
                i += 1
                continue
            i += 1
            while i < n:
                if raw[i] == "'":
                    if i + 1 < n and raw[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        if ch == '"':
            i += 1
            while i < n:
                if raw[i] == '"':
                    if i + 1 < n and raw[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        i += 1
    return raw


def _lines(text: str):
    """Yield stripped logical MATLAB lines after removing ``%`` / ``%{...%}`` comments and ``...``."""
    pending = ""
    block_depth = 0
    for raw in text.splitlines():
        stripped_marker = raw.strip()
        if stripped_marker == "%{":
            block_depth += 1
            continue
        if block_depth > 0:
            if stripped_marker == "%}":
                block_depth -= 1
            continue
        if stripped_marker == "%}":
            raise ValueError("unmatched %} block comment terminator")
        line = _strip_comment_from_line(raw).strip()
        if not line:
            continue
        if line.endswith("..."):
            pending += line[:-3] + " "
            continue
        yield pending + line
        pending = ""
    if block_depth != 0:
        raise ValueError("unclosed %{ block comment")
    if pending:
        raise ValueError("incomplete continuation")


def _scalar(expr: str) -> Node:
    """Parse a restricted scalar expression into a PureMacro ``Node`` (used by commitment sidecars)."""
    if (
        not re.fullmatch(r"[a-zA-Z0-9_ \t()+*/.^-]+", expr)
        or any(token in expr for token in ("//", "/*", "**", ".."))
        or any(
            fn not in {"exp", "sqrt", "log", "sin", "cos", "tan", "abs", "normcdf", "normpdf", "erf"}
            for fn in re.findall(r"\b([a-zA-Z]\w*)\s*\(", expr)
        )
    ):
        raise ValueError(f"expected scalar arithmetic, got {expr!r}")
    expr_clean = re.sub(r"\.([*/^])", r"\1", expr)
    tokens = Tokenizer(expr_clean, strict=True).tokenize()
    powers = [False]
    previous = None
    for token in tokens:
        if token.type == "LPAREN":
            powers.append(False)
        elif token.type == "RPAREN":
            if len(powers) == 1:
                raise ValueError("unexpected closing parenthesis")
            powers.pop()
        elif token.type == "CARET":
            if powers[-1]:
                raise ValueError("parenthesize chained powers in external steady states")
            powers[-1] = True
        elif token.type in ("PLUS", "MINUS") and previous == "CARET":
            continue
        elif token.type in ("PLUS", "MINUS", "STAR", "SLASH"):
            powers[-1] = False
        previous = token.type
    parser = Parser(tokens, raw_text=expr_clean, collect_only=True)
    node = parser.parse_expression()
    if parser._curr().type != "EOF":
        raise ValueError(f"incomplete arithmetic expression {expr!r}")
    return node


@dataclass
class _Guard:
    left: Node
    op: str
    right: Node

    def parameters(self):
        return self.left.parameters() | self.right.parameters()

    def eval(self, ss, scope):
        a, b = self.left.eval(ss, scope), self.right.eval(ss, scope)
        if not math.isfinite(a) or not math.isfinite(b) or {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[self.op]:
            raise ValueError("steady-state guard returned check=1")
        return 0.0


@dataclass
class _Root:
    name: str
    expr: Node
    start: Node

    def parameters(self):
        return (self.expr.parameters() - {self.name}) | self.start.parameters()

    def eval(self, ss, scope):
        def residual(x: float) -> float:
            value = float(self.expr.eval(ss, {**scope, self.name: x}))
            if not math.isfinite(value):
                raise ValueError("nonfinite fzero residual")
            return value

        x0 = float(self.start.eval(ss, scope))
        root_val, _, flag, _ = solve_scalar_fzero(residual, x0, tolx=1e-14, tolf=1e-9)
        if flag != 1:
            raise ValueError(f"fzero could not bracket a valid scalar root for {self.name}")
        return root_val


# ===========================================================================
# Pure-Python MATLAB Steady-State Lexer & AST Nodes
# ===========================================================================


@dataclass(frozen=True, slots=True)
class _MTok:
    kind: str
    value: Any
    line: int
    col: int
    end_col: int
    raw: str


def _preprocess_m_source(source: str) -> str:
    """Strip ``%{...%}`` block comments, ``%`` comments, and join ``...`` continuations."""
    out_lines: list[str] = []
    block_depth = 0
    pending = ""
    pending_newlines = 0
    for raw in source.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        marker = raw.strip()
        if marker == "%{":
            block_depth += 1
            out_lines.append("")
            continue
        if block_depth > 0:
            if marker == "%}":
                block_depth -= 1
            out_lines.append("")
            continue
        if marker == "%}":
            raise ValueError("unmatched %} block comment terminator")
        clean = _strip_comment_from_line(raw)
        rstripped = clean.rstrip()
        if rstripped.endswith("..."):
            pending += rstripped[:-3] + " "
            pending_newlines += 1
            continue
        if pending:
            out_lines.append(pending + clean)
            for _ in range(pending_newlines):
                out_lines.append("")
            pending = ""
            pending_newlines = 0
        else:
            out_lines.append(clean)
    if block_depth != 0:
        raise ValueError("unclosed %{ block comment")
    if pending:
        raise ValueError("incomplete '...' line continuation")
    return "\n".join(out_lines)


def _tokenize_matlab(source: str) -> tuple[list[_MTok], str]:
    clean = _preprocess_m_source(source)
    tokens: list[_MTok] = []
    n = len(clean)
    pos = 0
    line = 1
    col = 1

    while pos < n:
        ch = clean[pos]
        if ch in (" ", "\t"):
            pos += 1
            col += 1
            continue
        if ch == "\n":
            tokens.append(_MTok("NL", "\n", line, col, col + 1, "\n"))
            pos += 1
            line += 1
            col = 1
            continue

        start_pos = pos
        start_col = col

        # Number literal
        if ch.isdigit() or (ch == "." and pos + 1 < n and clean[pos + 1].isdigit()):
            has_dot = ch == "."
            has_exp = False
            pos += 1
            col += 1
            while pos < n:
                c = clean[pos]
                if c.isdigit():
                    pos += 1
                    col += 1
                elif c == "." and not has_dot and not has_exp:
                    # Do not consume '.' of '.*' / './' / '.^' / '.\''
                    if pos + 1 < n and clean[pos + 1] in "*/^\\'":
                        break
                    has_dot = True
                    pos += 1
                    col += 1
                elif c in ("e", "E", "d", "D") and not has_exp:
                    has_exp = True
                    pos += 1
                    col += 1
                    if pos < n and clean[pos] in ("+", "-"):
                        pos += 1
                        col += 1
                else:
                    break
            raw_num = clean[start_pos:pos].replace("d", "e").replace("D", "E")
            val = float(raw_num) if (has_dot or has_exp) else int(raw_num)
            tokens.append(_MTok("NUMBER", val, line, start_col, col, clean[start_pos:pos]))
            continue

        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            while pos < n and (clean[pos].isalnum() or clean[pos] == "_"):
                pos += 1
                col += 1
            ident = clean[start_pos:pos]
            kind = "KW" if ident in _MATLAB_KEYWORDS else "IDENT"
            tokens.append(_MTok(kind, ident, line, start_col, col, ident))
            continue

        # Postfix transpose ' vs single-quoted string
        if ch == "'":
            if tokens and tokens[-1].end_col == start_col and tokens[-1].line == line and (
                tokens[-1].kind in ("IDENT", "NUMBER", "RPAREN", "RBRACKET", "RBRACE")
                or (tokens[-1].kind == "KW" and tokens[-1].value == "end")
            ):
                pos += 1
                col += 1
                tokens.append(_MTok("OP", "'", line, start_col, col, "'"))
                continue
            pos += 1
            col += 1
            buf: list[str] = []
            closed = False
            while pos < n and clean[pos] != "\n":
                if clean[pos] == "'":
                    if pos + 1 < n and clean[pos + 1] == "'":
                        buf.append("'")
                        pos += 2
                        col += 2
                        continue
                    pos += 1
                    col += 1
                    closed = True
                    break
                buf.append(clean[pos])
                pos += 1
                col += 1
            if not closed:
                raise ValueError(f"line {line}: unclosed string literal")
            tokens.append(_MTok("STRING", "".join(buf), line, start_col, col, clean[start_pos:pos]))
            continue

        # Double-quoted string
        if ch == '"':
            pos += 1
            col += 1
            buf = []
            closed = False
            while pos < n and clean[pos] != "\n":
                if clean[pos] == '"':
                    if pos + 1 < n and clean[pos + 1] == '"':
                        buf.append('"')
                        pos += 2
                        col += 2
                        continue
                    pos += 1
                    col += 1
                    closed = True
                    break
                buf.append(clean[pos])
                pos += 1
                col += 1
            if not closed:
                raise ValueError(f"line {line}: unclosed double-quoted string")
            tokens.append(_MTok("STRING", "".join(buf), line, start_col, col, clean[start_pos:pos]))
            continue

        # Two-character operators
        two = clean[pos : pos + 2]
        if two in (".*", "./", ".^", ".\\", ".'", "==", "~=", "<=", ">=", "&&", "||"):
            pos += 2
            col += 2
            tokens.append(_MTok("OP", two, line, start_col, col, two))
            continue

        # Single-character punctuation & operators
        single_map = {
            "(": "LPAREN", ")": "RPAREN",
            "[": "LBRACKET", "]": "RBRACKET",
            "{": "LBRACE", "}": "RBRACE",
            ",": "COMMA", ";": "SEMI", ":": "COLON",
            ".": "DOT", "=": "ASSIGN", "@": "AT",
        }
        if ch in single_map:
            pos += 1
            col += 1
            tokens.append(_MTok(single_map[ch], ch, line, start_col, col, ch))
            continue
        if ch in "+-*/\\^<>~&|":
            pos += 1
            col += 1
            tokens.append(_MTok("OP", ch, line, start_col, col, ch))
            continue

        raise ValueError(f"line {line}, col {col}: unexpected character {ch!r} in steady-state file")

    tokens.append(_MTok("EOF", "", line, col, col, ""))
    return tokens, clean


# --- Expression AST ---
@dataclass(frozen=True)
class _ENum:
    value: float | int


@dataclass(frozen=True)
class _EStr:
    value: str


@dataclass(frozen=True)
class _EVar:
    name: str


@dataclass(frozen=True)
class _EEnd:
    """MATLAB ``end`` inside array indexing ``x(1:end)``."""


@dataclass(frozen=True)
class _EColon:
    """Bare ``:`` slice or ``start:[step:]stop`` range."""
    start: Any | None = None
    step: Any | None = None
    stop: Any | None = None


@dataclass(frozen=True)
class _EUnary:
    op: str
    expr: Any


@dataclass(frozen=True)
class _EBin:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class _EField:
    target: Any
    field: str


@dataclass(frozen=True)
class _ECallOrIdx:
    target: Any
    args: tuple[Any, ...]
    cell: bool = False


@dataclass(frozen=True)
class _EMatrix:
    rows: tuple[tuple[Any, ...], ...]
    cell: bool = False


@dataclass(frozen=True)
class _EAnon:
    params: tuple[str, ...]
    body: Any


@dataclass(frozen=True)
class _EFuncRef:
    name: str


# --- Statement AST ---
@dataclass(frozen=True)
class _SAssign:
    lhs: Any
    rhs: Any
    line: int


@dataclass(frozen=True)
class _SMultiAssign:
    targets: tuple[Any, ...]  # _EVar | None (for '~')
    rhs: Any
    line: int


@dataclass(frozen=True)
class _SExpr:
    expr: Any
    line: int


@dataclass(frozen=True)
class _SIf:
    branches: tuple[tuple[Any, tuple[Any, ...]], ...]
    else_body: tuple[Any, ...]
    line: int


@dataclass(frozen=True)
class _SFor:
    var: str
    iterable: Any
    body: tuple[Any, ...]
    line: int


@dataclass(frozen=True)
class _SWhile:
    cond: Any
    body: tuple[Any, ...]
    line: int


@dataclass(frozen=True)
class _SSwitch:
    expr: Any
    cases: tuple[tuple[Any, tuple[Any, ...]], ...]
    otherwise_body: tuple[Any, ...]
    line: int


@dataclass(frozen=True)
class _STry:
    try_body: tuple[Any, ...]
    catch_var: str | None
    catch_body: tuple[Any, ...]
    line: int


@dataclass(frozen=True)
class _SReturn:
    line: int


@dataclass(frozen=True)
class _SBreak:
    line: int


@dataclass(frozen=True)
class _SContinue:
    line: int


@dataclass(frozen=True)
class _SGlobal:
    names: tuple[str, ...]
    line: int


@dataclass(frozen=True)
class _SReflectParamImport:
    name_expr: Any
    idx_expr: Any
    line: int


@dataclass(frozen=True)
class _SReflectParamExport:
    idx_expr: Any
    name_expr: Any
    to_m_struct: bool
    line: int


@dataclass(frozen=True)
class _SReflectEndoExport:
    idx_expr: Any
    name_expr: Any | None  # None when exporting literal 0
    line: int


@dataclass(frozen=True)
class _SReflectInstrumentImport:
    idx_expr: Any
    line: int


@dataclass(frozen=True)
class _MFunction:
    name: str
    outputs: tuple[str, ...]
    inputs: tuple[str, ...]
    body: tuple[Any, ...]
    has_end: bool = True


# Reflection templates matched against compact eval(...) argument source
_RE_PARAM_IMPORT = re.compile(
    r"^\[\s*([A-Za-z]\w*|M_\.param_names\{\s*[A-Za-z]\w*\s*\}|deblank\(M_\.param_names\(\s*[A-Za-z]\w*\s*,\s*:\s*\)\))\s*,?\s*"
    r"'\s*=\s*M_\.params\(\s*'\s*,?\s*(?:int2str|num2str)\(\s*([A-Za-z]\w*)\s*\)\s*,?\s*'\s*\)\s*;?\s*'\]$"
)
_RE_PARAM_EXPORT = re.compile(
    r"^\[\s*'\s*(M_\.)?params\(\s*'\s*,?\s*(?:int2str|num2str)\(\s*([A-Za-z]\w*)\s*\)\s*,?\s*'\s*\)\s*=\s*'\s*,?\s*"
    r"(M_\.param_names\{\s*[A-Za-z]\w*\s*\}|deblank\(M_\.param_names\(\s*[A-Za-z]\w*\s*,\s*:\s*\)\)|[A-Za-z]\w*)\s*,?\s*(?:';\s*'|'\s*;\s*'|'\s*')\]$"
)
_RE_ENDO_EXPORT = re.compile(
    r"^\[\s*'\s*ys\(\s*'\s*,?\s*(?:int2str|num2str)\(\s*([A-Za-z]\w*)\s*\)\s*,?\s*'\s*\)\s*=\s*"
    r"(?:'\s*,?\s*(M_\.endo_names\{\s*[A-Za-z]\w*\s*\}|deblank\(M_\.endo_names\(\s*[A-Za-z]\w*\s*,\s*:\s*\)\)|[A-Za-z]\w*)\s*,?\s*(?:';\s*'|'\s*;\s*'|'\s*')|0\s*;?\s*')\]$"
)
_RE_INSTR_IMPORT = re.compile(
    r"^\[\s*options_\.instruments\{\s*([A-Za-z]\w*)\s*\}\s*,?\s*"
    r"'\s*=\s*ys\(strmatch\(options_\.instruments\{\s*\1\s*\},M_\.endo_names,''exact''\)\)\s*;?\s*'\]$"
)


class _MatlabParser:
    def __init__(self, tokens: list[_MTok], clean_source: str):
        self.tokens = tokens
        self.clean_source = clean_source
        self.pos = 0
        self._index_depth = 0
        self._line_offsets = [0]
        for ln in clean_source.split("\n"):
            self._line_offsets.append(self._line_offsets[-1] + len(ln) + 1)

    def curr(self) -> _MTok:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> _MTok:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else self.tokens[-1]

    def advance(self) -> _MTok:
        t = self.tokens[self.pos]
        if t.kind != "EOF":
            self.pos += 1
        return t

    def skip_seps(self) -> None:
        while self.curr().kind in ("NL", "SEMI", "COMMA"):
            self.advance()

    def skip_nls(self) -> None:
        while self.curr().kind == "NL":
            self.advance()

    def expect(self, kind: str, value: str | None = None) -> _MTok:
        t = self.curr()
        if t.kind != kind or (value is not None and t.value != value):
            want = f"{kind}({value})" if value else kind
            raise ValueError(f"line {t.line}: expected {want}, got {t.kind}({t.value!r})")
        return self.advance()

    def slice_text(self, start_tok: _MTok, end_tok: _MTok) -> str:
        s = self._line_offsets[start_tok.line - 1] + start_tok.col - 1
        e = self._line_offsets[end_tok.line - 1] + end_tok.end_col - 1
        return self.clean_source[s:e]

    def parse_file(self) -> list[_MFunction]:
        self.skip_seps()
        functions: list[_MFunction] = []
        while self.curr().kind != "EOF":
            if self.curr().kind == "KW" and self.curr().value == "function":
                functions.append(self._parse_function())
                self.skip_seps()
            else:
                t = self.curr()
                raise ValueError(f"line {t.line}: expected 'function' header, got {t.value!r}")
        if not functions or len(functions) > 17:
            raise ValueError("expected main steady-state function and at most 16 local subfunctions")
        return functions

    def _parse_function(self) -> _MFunction:
        self.expect("KW", "function")
        outputs: list[str] = []
        if self.curr().kind == "LBRACKET":
            self.advance()
            while self.curr().kind != "RBRACKET":
                if self.curr().kind == "COMMA":
                    self.advance()
                    continue
                outputs.append(str(self.expect("IDENT").value))
            self.expect("RBRACKET")
            self.expect("ASSIGN")
        elif self.curr().kind == "IDENT" and self.peek(1).kind == "ASSIGN":
            outputs.append(str(self.advance().value))
            self.expect("ASSIGN")
        fn_name = str(self.expect("IDENT").value)
        inputs: list[str] = []
        if self.curr().kind == "LPAREN":
            self.advance()
            while self.curr().kind != "RPAREN":
                if self.curr().kind == "COMMA":
                    self.advance()
                    continue
                if self.curr().kind == "OP" and self.curr().value == "~":
                    self.advance()
                    inputs.append(f"__unused_{len(inputs)}")
                else:
                    inputs.append(str(self.expect("IDENT").value))
            self.expect("RPAREN")
        while self.curr().kind in ("SEMI", "COMMA", "NL"):
            self.advance()
        body = self._parse_block(stop_words={"end", "function"})
        has_end = False
        if self.curr().kind == "KW" and self.curr().value == "end":
            has_end = True
            self.advance()
        return _MFunction(fn_name, tuple(outputs), tuple(inputs), body, has_end=has_end)

    def _parse_block(self, stop_words: set[str]) -> tuple[Any, ...]:
        stmts: list[Any] = []
        while self.curr().kind != "EOF":
            self.skip_seps()
            t = self.curr()
            if t.kind == "EOF":
                break
            if t.kind == "KW" and t.value in stop_words:
                break
            stmts.append(self._parse_statement())
        return tuple(stmts)

    def _consume_stmt_end(self) -> None:
        if self.curr().kind in ("SEMI", "COMMA", "NL", "EOF"):
            while self.curr().kind in ("SEMI", "COMMA", "NL"):
                self.advance()
            return
        if self.curr().kind == "KW" and self.curr().value in {
            "end", "else", "elseif", "catch", "case", "otherwise", "function"
        }:
            return
        t = self.curr()
        raise ValueError(f"line {t.line}: unexpected token {t.value!r} after statement")

    def _parse_name_expr_from_reflection(self, raw_piece: str, line: int) -> Any:
        raw_piece = raw_piece.strip()
        m_cell = re.fullmatch(r"M_\.(param_names|endo_names)\{\s*([A-Za-z]\w*)\s*\}", raw_piece)
        if m_cell:
            return _ECallOrIdx(_EField(_EVar("M_"), m_cell.group(1)), (_EVar(m_cell.group(2)),), cell=True)
        m_deblank = re.fullmatch(r"deblank\(M_\.(param_names|endo_names)\(\s*([A-Za-z]\w*)\s*,\s*:\s*\)\)", raw_piece)
        if m_deblank:
            return _ECallOrIdx(_EField(_EVar("M_"), m_deblank.group(1)), (_EVar(m_deblank.group(2)),), cell=True)
        if re.fullmatch(r"[A-Za-z]\w*", raw_piece):
            return _EVar(raw_piece)
        raise ValueError(f"line {line}: unsupported reflection name {raw_piece!r}")

    def _parse_eval_reflection(self, eval_tok: _MTok) -> Any:
        self.expect("LPAREN")
        arg_start = self.curr()
        _ = self.parse_expr()
        arg_end = self.tokens[self.pos - 1]
        self.expect("RPAREN")
        self._consume_stmt_end()
        compact_arg = _compact(self.slice_text(arg_start, arg_end))

        m1 = _RE_PARAM_IMPORT.fullmatch(compact_arg)
        if m1:
            return _SReflectParamImport(
                self._parse_name_expr_from_reflection(m1.group(1), eval_tok.line),
                _EVar(m1.group(2)),
                eval_tok.line,
            )
        m2 = _RE_PARAM_EXPORT.fullmatch(compact_arg)
        if m2:
            return _SReflectParamExport(
                _EVar(m2.group(2)),
                self._parse_name_expr_from_reflection(m2.group(3), eval_tok.line),
                bool(m2.group(1)),
                eval_tok.line,
            )
        m3 = _RE_ENDO_EXPORT.fullmatch(compact_arg)
        if m3:
            name_node = (
                self._parse_name_expr_from_reflection(m3.group(2), eval_tok.line)
                if m3.group(2) is not None
                else None
            )
            return _SReflectEndoExport(_EVar(m3.group(1)), name_node, eval_tok.line)
        m4 = _RE_INSTR_IMPORT.fullmatch(compact_arg)
        if m4:
            return _SReflectInstrumentImport(_EVar(m4.group(1)), eval_tok.line)

        raise ValueError(f"line {eval_tok.line}: arbitrary eval() is unsupported in steady-state files")

    def _parse_statement(self) -> Any:
        t = self.curr()
        if t.kind == "KW":
            if t.value == "if":
                return self._parse_if()
            if t.value == "for":
                return self._parse_for()
            if t.value == "while":
                return self._parse_while()
            if t.value == "switch":
                return self._parse_switch()
            if t.value == "try":
                return self._parse_try()
            if t.value == "return":
                self.advance()
                self._consume_stmt_end()
                return _SReturn(t.line)
            if t.value == "break":
                self.advance()
                self._consume_stmt_end()
                return _SBreak(t.line)
            if t.value == "continue":
                self.advance()
                self._consume_stmt_end()
                return _SContinue(t.line)
            if t.value in ("global", "persistent"):
                self.advance()
                names: list[str] = []
                while self.curr().kind == "IDENT":
                    names.append(str(self.advance().value))
                    if self.curr().kind == "COMMA":
                        self.advance()
                self._consume_stmt_end()
                return _SGlobal(tuple(names), t.line)
            raise ValueError(f"line {t.line}: unexpected keyword {t.value!r}")

        if t.kind == "IDENT" and t.value == "eval" and self.peek(1).kind == "LPAREN":
            self.advance()
            return self._parse_eval_reflection(t)

        # Multi-output assignment: [a, b, ~] = rhs
        if t.kind == "LBRACKET":
            saved = self.pos
            try:
                self.advance()
                targets: list[Any] = []
                while self.curr().kind != "RBRACKET":
                    if self.curr().kind == "COMMA":
                        self.advance()
                        continue
                    if self.curr().kind == "OP" and self.curr().value == "~":
                        self.advance()
                        targets.append(None)
                    else:
                        targets.append(self._parse_postfix())
                self.expect("RBRACKET")
                if self.curr().kind == "ASSIGN":
                    self.advance()
                    rhs = self.parse_expr()
                    self._consume_stmt_end()
                    return _SMultiAssign(tuple(targets), rhs, t.line)
            except ValueError:
                pass
            self.pos = saved

        expr = self.parse_expr()
        if self.curr().kind == "ASSIGN":
            self.advance()
            rhs = self.parse_expr()
            self._consume_stmt_end()
            return _SAssign(expr, rhs, t.line)
        self._consume_stmt_end()
        return _SExpr(expr, t.line)

    def _parse_if(self) -> _SIf:
        start = self.expect("KW", "if")
        cond = self.parse_expr()
        self._consume_stmt_end()
        body = self._parse_block({"elseif", "else", "end"})
        branches = [(cond, body)]
        while self.curr().kind == "KW" and self.curr().value == "elseif":
            self.advance()
            c_i = self.parse_expr()
            self._consume_stmt_end()
            b_i = self._parse_block({"elseif", "else", "end"})
            branches.append((c_i, b_i))
        else_body: tuple[Any, ...] = ()
        if self.curr().kind == "KW" and self.curr().value == "else":
            self.advance()
            while self.curr().kind in ("SEMI", "COMMA", "NL"):
                self.advance()
            else_body = self._parse_block({"end"})
        self.expect("KW", "end")
        self._consume_stmt_end()
        return _SIf(tuple(branches), else_body, start.line)

    def _parse_for(self) -> _SFor:
        start = self.expect("KW", "for")
        has_paren = self.curr().kind == "LPAREN"
        if has_paren:
            self.advance()
        var_name = str(self.expect("IDENT").value)
        self.expect("ASSIGN")
        iterable = self.parse_expr()
        if has_paren:
            self.expect("RPAREN")
        self._consume_stmt_end()
        body = self._parse_block({"end"})
        self.expect("KW", "end")
        self._consume_stmt_end()
        return _SFor(var_name, iterable, body, start.line)

    def _parse_while(self) -> _SWhile:
        start = self.expect("KW", "while")
        cond = self.parse_expr()
        self._consume_stmt_end()
        body = self._parse_block({"end"})
        self.expect("KW", "end")
        self._consume_stmt_end()
        return _SWhile(cond, body, start.line)

    def _parse_switch(self) -> _SSwitch:
        start = self.expect("KW", "switch")
        expr = self.parse_expr()
        self._consume_stmt_end()
        cases: list[tuple[Any, tuple[Any, ...]]] = []
        otherwise_body: tuple[Any, ...] = ()
        while self.curr().kind == "KW" and self.curr().value == "case":
            self.advance()
            c_val = self.parse_expr()
            self._consume_stmt_end()
            c_body = self._parse_block({"case", "otherwise", "end"})
            cases.append((c_val, c_body))
        if self.curr().kind == "KW" and self.curr().value == "otherwise":
            self.advance()
            self._consume_stmt_end()
            otherwise_body = self._parse_block({"end"})
        self.expect("KW", "end")
        self._consume_stmt_end()
        return _SSwitch(expr, tuple(cases), otherwise_body, start.line)

    def _parse_try(self) -> _STry:
        start = self.expect("KW", "try")
        self._consume_stmt_end()
        try_body = self._parse_block({"catch", "end"})
        catch_var: str | None = None
        catch_body: tuple[Any, ...] = ()
        if self.curr().kind == "KW" and self.curr().value == "catch":
            self.advance()
            if self.curr().kind == "IDENT" and self.curr().line == self.tokens[self.pos - 1].line:
                # Only treat as catch exception variable if not followed by '=' on same line
                if self.peek(1).kind != "ASSIGN":
                    catch_var = str(self.advance().value)
            self._consume_stmt_end()
            catch_body = self._parse_block({"end"})
        self.expect("KW", "end")
        self._consume_stmt_end()
        return _STry(try_body, catch_var, catch_body, start.line)

    # --- Expression Grammar ---
    def parse_expr(self) -> Any:
        t = self.curr()
        if t.kind == "AT":
            self.advance()
            if self.curr().kind == "LPAREN":
                self.advance()
                params: list[str] = []
                while self.curr().kind != "RPAREN":
                    if self.curr().kind == "COMMA":
                        self.advance()
                        continue
                    params.append(str(self.expect("IDENT").value))
                self.expect("RPAREN")
                body = self.parse_expr()
                return _EAnon(tuple(params), body)
            fn_name = str(self.expect("IDENT").value)
            return _EFuncRef(fn_name)
        return self._parse_or()

    def _parse_or(self) -> Any:
        left = self._parse_and()
        while self.curr().kind == "OP" and self.curr().value in ("||", "|"):
            op = str(self.advance().value)
            left = _EBin(op, left, self._parse_and())
        return left

    def _parse_and(self) -> Any:
        left = self._parse_rel()
        while self.curr().kind == "OP" and self.curr().value in ("&&", "&"):
            op = str(self.advance().value)
            left = _EBin(op, left, self._parse_rel())
        return left

    def _parse_rel(self) -> Any:
        left = self._parse_colon()
        while self.curr().kind == "OP" and self.curr().value in ("==", "~=", "<", "<=", ">", ">="):
            op = str(self.advance().value)
            left = _EBin(op, left, self._parse_colon())
        return left

    def _parse_colon(self) -> Any:
        first = self._parse_add()
        if self.curr().kind == "COLON":
            self.advance()
            second = self._parse_add()
            if self.curr().kind == "COLON":
                self.advance()
                third = self._parse_add()
                return _EColon(start=first, step=second, stop=third)
            return _EColon(start=first, step=None, stop=second)
        return first

    def _parse_add(self, *, in_matrix: bool = False) -> Any:
        left = self._parse_mul()
        while self.curr().kind == "OP" and self.curr().value in ("+", "-"):
            if in_matrix:
                prev_tok = self.tokens[self.pos - 1]
                op_tok = self.curr()
                next_tok = self.peek(1)
                # Inside [...], 'a -b' (space before '-', attached to 'b') starts next column!
                if (
                    op_tok.col > prev_tok.end_col
                    and next_tok.line == op_tok.line
                    and next_tok.col == op_tok.end_col
                    and next_tok.kind in ("NUMBER", "IDENT", "LPAREN")
                ):
                    break
            op = str(self.advance().value)
            left = _EBin(op, left, self._parse_mul())
        return left

    def _parse_mul(self) -> Any:
        left = self._parse_unary()
        while self.curr().kind == "OP" and self.curr().value in ("*", "/", "\\", ".*", "./", ".\\"):
            op = str(self.advance().value)
            left = _EBin(op, left, self._parse_unary())
        return left

    def _parse_unary(self) -> Any:
        if self.curr().kind == "OP" and self.curr().value in ("+", "-", "~"):
            op = str(self.advance().value)
            return _EUnary(op, self._parse_unary())
        return self._parse_power()

    def _parse_power(self) -> Any:
        base = self._parse_postfix()
        if self.curr().kind == "OP" and self.curr().value in ("^", ".^"):
            op = str(self.advance().value)
            if self.curr().kind == "OP" and self.curr().value in ("+", "-", "~"):
                sign_op = str(self.advance().value)
                exp = _EUnary(sign_op, self._parse_postfix())
            else:
                exp = self._parse_postfix()
            if self.curr().kind == "OP" and self.curr().value in ("^", ".^"):
                raise ValueError(
                    f"line {self.curr().line}: parenthesize chained powers in external steady states"
                )
            return _EBin(op, base, exp)
        return base

    def _parse_postfix(self) -> Any:
        node = self._parse_primary()
        while True:
            t = self.curr()
            if t.kind == "DOT":
                self.advance()
                field_tok = self.curr()
                if field_tok.kind in ("IDENT", "KW"):
                    self.advance()
                    node = _EField(node, str(field_tok.value))
                else:
                    raise ValueError(f"line {field_tok.line}: expected struct field name")
            elif t.kind == "LPAREN":
                self.advance()
                self._index_depth += 1
                args: list[Any] = []
                try:
                    while self.curr().kind != "RPAREN":
                        self.skip_nls()
                        if self.curr().kind == "RPAREN":
                            break
                        if self.curr().kind == "COLON" and self.peek(1).kind in ("COMMA", "RPAREN"):
                            self.advance()
                            args.append(_EColon())
                        else:
                            args.append(self.parse_expr())
                        self.skip_nls()
                        if self.curr().kind == "COMMA":
                            self.advance()
                    self.expect("RPAREN")
                finally:
                    self._index_depth -= 1
                node = _ECallOrIdx(node, tuple(args), cell=False)
            elif t.kind == "LBRACE":
                self.advance()
                self._index_depth += 1
                args = []
                try:
                    while self.curr().kind != "RBRACE":
                        self.skip_nls()
                        if self.curr().kind == "COLON" and self.peek(1).kind in ("COMMA", "RBRACE"):
                            self.advance()
                            args.append(_EColon())
                        else:
                            args.append(self.parse_expr())
                        self.skip_nls()
                        if self.curr().kind == "COMMA":
                            self.advance()
                    self.expect("RBRACE")
                finally:
                    self._index_depth -= 1
                node = _ECallOrIdx(node, tuple(args), cell=True)
            elif t.kind == "OP" and t.value in ("'", ".'"):
                self.advance()
                node = _EUnary(str(t.value), node)
            else:
                break
        return node

    def _parse_matrix_elem(self) -> Any:
        t = self.curr()
        if t.kind == "AT":
            return self.parse_expr()
        left = self._parse_and_matrix()
        while self.curr().kind == "OP" and self.curr().value in ("||", "|"):
            op = str(self.advance().value)
            left = _EBin(op, left, self._parse_and_matrix())
        return left

    def _parse_and_matrix(self) -> Any:
        left = self._parse_rel_matrix()
        while self.curr().kind == "OP" and self.curr().value in ("&&", "&"):
            op = str(self.advance().value)
            left = _EBin(op, left, self._parse_rel_matrix())
        return left

    def _parse_rel_matrix(self) -> Any:
        left = self._parse_colon_matrix()
        while self.curr().kind == "OP" and self.curr().value in ("==", "~=", "<", "<=", ">", ">="):
            op = str(self.advance().value)
            left = _EBin(op, left, self._parse_colon_matrix())
        return left

    def _parse_colon_matrix(self) -> Any:
        first = self._parse_add(in_matrix=True)
        if self.curr().kind == "COLON":
            self.advance()
            second = self._parse_add(in_matrix=True)
            if self.curr().kind == "COLON":
                self.advance()
                third = self._parse_add(in_matrix=True)
                return _EColon(start=first, step=second, stop=third)
            return _EColon(start=first, step=None, stop=second)
        return first

    def _parse_matrix_or_cell(self, *, cell: bool) -> _EMatrix:
        close_kind = "RBRACE" if cell else "RBRACKET"
        self.advance()  # '[' or '{'
        rows: list[tuple[Any, ...]] = []
        curr_row: list[Any] = []
        while self.curr().kind not in (close_kind, "EOF"):
            if self.curr().kind in ("SEMI", "NL"):
                self.advance()
                if curr_row:
                    rows.append(tuple(curr_row))
                    curr_row = []
                continue
            if self.curr().kind == "COMMA":
                self.advance()
                continue
            curr_row.append(self._parse_matrix_elem())
            if self.curr().kind == "COMMA":
                self.advance()
        if curr_row:
            rows.append(tuple(curr_row))
        self.expect(close_kind)
        return _EMatrix(tuple(rows), cell=cell)

    def _parse_primary(self) -> Any:
        t = self.curr()
        if t.kind == "NUMBER":
            self.advance()
            return _ENum(t.value)
        if t.kind == "STRING":
            self.advance()
            return _EStr(t.value)
        if t.kind == "IDENT":
            self.advance()
            return _EVar(str(t.value))
        if t.kind == "KW" and t.value == "end" and self._index_depth > 0:
            self.advance()
            return _EEnd()
        if t.kind == "LPAREN":
            self.advance()
            self.skip_nls()
            expr = self.parse_expr()
            self.skip_nls()
            self.expect("RPAREN")
            return expr
        if t.kind == "LBRACKET":
            return self._parse_matrix_or_cell(cell=False)
        if t.kind == "LBRACE":
            return self._parse_matrix_or_cell(cell=True)
        raise ValueError(f"line {t.line}: unexpected token {t.value!r} in steady-state expression")


# ===========================================================================
# Static Validation & Runtime Execution
# ===========================================================================


def _expr_vars(expr: Any, bound_anon: frozenset[str] = frozenset()) -> set[str]:
    if isinstance(expr, _EVar):
        return set() if (expr.name in bound_anon or expr.name in _BUILTIN_CONSTANTS) else {expr.name}
    if isinstance(expr, (_ENum, _EStr, _EEnd, _EFuncRef)):
        return set()
    if isinstance(expr, _EColon):
        out: set[str] = set()
        for sub in (expr.start, expr.step, expr.stop):
            if sub is not None:
                out |= _expr_vars(sub, bound_anon)
        return out
    if isinstance(expr, _EUnary):
        return _expr_vars(expr.expr, bound_anon)
    if isinstance(expr, _EBin):
        return _expr_vars(expr.left, bound_anon) | _expr_vars(expr.right, bound_anon)
    if isinstance(expr, _EField):
        return _expr_vars(expr.target, bound_anon)
    if isinstance(expr, _ECallOrIdx):
        out = set().union(*(_expr_vars(a, bound_anon) for a in expr.args))
        if isinstance(expr.target, _EVar):
            if expr.target.name not in _BUILTIN_FUNCS and expr.target.name not in bound_anon:
                out.add(expr.target.name)
            return out
        return out | _expr_vars(expr.target, bound_anon)
    if isinstance(expr, _EMatrix):
        return {v for row in expr.rows for cell in row for v in _expr_vars(cell, bound_anon)}
    if isinstance(expr, _EAnon):
        return _expr_vars(expr.body, bound_anon | frozenset(expr.params))
    return set()


def _is_placeholder_init(expr: Any) -> bool:
    if isinstance(expr, _ENum) and expr.value == 0:
        return True
    if isinstance(expr, _EVar) and expr.name in ("NaN", "nan"):
        return True
    return False


class _ReturnSignal(Exception):
    pass


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


@dataclass
class _DynareMWorkspace:
    param_names: tuple[str, ...]
    endo_names: tuple[str, ...]
    exo_names: tuple[str, ...]
    params: np.ndarray
    orig_endo_nbr: int
    endo_nbr: int
    param_nbr: int
    exo_nbr: int


@dataclass
class _DynareOptionsWorkspace:
    instruments: tuple[str, ...] = ()


@dataclass
class _CallableHandle:
    fn: Callable[..., Any]


def _to_scalar_float(val: Any) -> float:
    if isinstance(val, (bool, np.bool_)):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float, np.number)):
        if isinstance(val, (complex, np.complexfloating)):
            if abs(float(val.imag)) > 1e-12:
                raise ValueError(f"complex value {val!r} in steady state")
            return float(val.real)
        return float(val)
    arr = np.asarray(val)
    if arr.size == 1:
        item = arr.reshape(-1)[0]
        if isinstance(item, (complex, np.complexfloating)):
            if abs(float(item.imag)) > 1e-12:
                raise ValueError(f"complex value {item!r} in steady state")
            return float(item.real)
        return float(item)
    raise ValueError(f"expected scalar value, got shape {arr.shape}")


def _truthy(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.number)):
        return bool(val != 0)
    arr = np.asarray(val)
    if arr.size == 0:
        return False
    return bool(np.all(arr != 0))


def _one_based_indices(idx_val: Any, length: int) -> Any:
    if isinstance(idx_val, slice):
        return idx_val
    arr = np.asarray(idx_val)
    if arr.dtype == bool or arr.dtype == np.bool_:
        return arr
    if arr.ndim == 0:
        i = int(round(float(arr)))
        if i < 1 or i > length:
            raise ValueError(f"MATLAB index {i} out of bounds for length {length}")
        return i - 1
    ints = np.asarray(np.round(arr.astype(float)), dtype=int).ravel()
    if np.any(ints < 1) or np.any(ints > length):
        raise ValueError(f"MATLAB index array out of bounds for length {length}")
    return ints - 1


@dataclass(frozen=True, slots=True)
class _ProgramDepNode(Node):
    """Symbolic dependency placeholder for external steady-state outputs."""

    deps: frozenset[str] = frozenset()

    def variables(self) -> set[tuple[str, int]]:
        return set()

    def parameters(self) -> set[str]:
        return set(self.deps)

    def eval(
        self,
        var_values: Mapping[tuple[str, int] | str, float],
        param_values: Mapping[str, float],
    ) -> float:
        return 0.0


@dataclass
class SteadyFileProgram:
    """Compiled, pure-Python executable AST representation of ``*_steadystate[2].m``."""

    path: Path
    kind: str  # 'v5' | 'v4_legacy' | 'steadystate2'
    main: _MFunction
    local_functions: dict[str, _MFunction]
    sibling_functions: dict[str, _MFunction]
    parameters: tuple[str, ...]
    endogenous: tuple[str, ...]
    shocks: tuple[str, ...]
    calibrated_parameters: tuple[str, ...]
    ys_out_name: str
    params_out_name: str | None
    check_out_name: str
    symbol_param_deps: dict[str, frozenset[str]] = field(default_factory=dict)

    def placeholder_defs(self) -> dict[str, Node]:
        """Return symbol placeholders preserving ``dag.steady_state_model`` & ``calibrated_parameters``."""
        out: dict[str, Node] = {}
        for p in self.calibrated_parameters:
            out[p] = _ProgramDepNode(self.symbol_param_deps.get(p, frozenset()))
        for v in self.endogenous:
            out[v] = _ProgramDepNode(self.symbol_param_deps.get(v, frozenset()))
        return out

    def evaluate(
        self,
        param_values: Mapping[str, float],
        exo_values: Mapping[str, float] | None = None,
        *,
        ys_init: Mapping[str, float] | None = None,
        instruments: Sequence[str] = (),
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Execute the compiled steady-state program in pure Python.

        Returns ``(steady_state_map, updated_param_map)``.
        """
        p_vec = np.empty(len(self.parameters), dtype=float)
        for idx_p, p_name in enumerate(self.parameters):
            if p_name in param_values:
                val_p = float(param_values[p_name])
                if not math.isfinite(val_p):
                    raise ValueError(f"nonfinite input parameter {p_name!r} to external steady-state routine")
                p_vec[idx_p] = val_p
            elif p_name in self.calibrated_parameters:
                p_vec[idx_p] = np.nan
            else:
                raise KeyError(p_name)
        ys_vec = np.array(
            [float((ys_init or {}).get(v, 0.0)) for v in self.endogenous], dtype=float
        )
        exo_vec = np.array(
            [float((exo_values or {}).get(s, 0.0)) for s in self.shocks], dtype=float
        )

        m_ws = _DynareMWorkspace(
            param_names=self.parameters,
            endo_names=self.endogenous,
            exo_names=self.shocks,
            params=p_vec.copy(),
            orig_endo_nbr=len(self.endogenous),
            endo_nbr=len(self.endogenous),
            param_nbr=len(self.parameters),
            exo_nbr=len(self.shocks),
        )
        opt_ws = _DynareOptionsWorkspace(instruments=tuple(instruments))

        env: dict[str, Any] = {
            "M_": m_ws,
            "options_": opt_ws,
            self.ys_out_name: ys_vec.copy(),
            self.check_out_name: 0,
        }
        if self.params_out_name is not None:
            env[self.params_out_name] = p_vec.copy()

        in_args = self.main.inputs
        if len(in_args) >= 1:
            env[in_args[0]] = ys_vec.copy()
        if len(in_args) >= 2:
            env[in_args[1]] = exo_vec.copy()
        if self.kind == "steadystate2" and len(in_args) >= 3:
            env[in_args[2]] = p_vec.copy()
        elif self.kind == "v5":
            if len(in_args) >= 3:
                env[in_args[2]] = m_ws
            if len(in_args) >= 4:
                env[in_args[3]] = opt_ws

        state = {"loop_steps": 0, "last_solver_error": "", "last_guard_error": ""}
        try:
            self._exec_block(self.main.body, env, state)
        except _ReturnSignal:
            pass

        check_val = _to_scalar_float(env.get(self.check_out_name, 0))
        if check_val != 0.0 or not math.isfinite(check_val):
            if state.get("last_guard_error"):
                raise ValueError(str(state["last_guard_error"]))
            detail = f": {state['last_solver_error']}" if state["last_solver_error"] else ""
            raise ValueError(f"steady-state guard returned check=1{detail}")

        ys_final = np.asarray(env[self.ys_out_name], dtype=float).ravel()
        if ys_final.size < len(self.endogenous):
            raise ValueError(
                f"steady-state vector ys has length {ys_final.size}, expected {len(self.endogenous)}"
            )
        ys_final = ys_final[: len(self.endogenous)]
        if not np.all(np.isfinite(ys_final)):
            raise ValueError("steady-state routine produced nonfinite endogenous values (check=1)")

        if self.params_out_name is not None and self.params_out_name in env:
            p_out_raw = np.asarray(env[self.params_out_name], dtype=float).ravel()
            # If M_.params was mutated directly while params kept old copy, merge changed entries
            if p_out_raw.size == len(self.parameters):
                same_as_init = (p_out_raw == p_vec) | (np.isnan(p_out_raw) & np.isnan(p_vec))
                m_diff_from_init = ~((m_ws.params == p_vec) | (np.isnan(m_ws.params) & np.isnan(p_vec)))
                p_final = np.where(m_diff_from_init & same_as_init, m_ws.params, p_out_raw)
            else:
                p_final = m_ws.params
        else:
            p_final = m_ws.params

        if p_final.size != len(self.parameters) or not np.all(np.isfinite(p_final)):
            raise ValueError("steady-state routine produced nonfinite parameter updates")

        updated_params = dict(param_values)
        for p_name, p_val in zip(self.parameters, p_final):
            updated_params[p_name] = float(p_val)
        ss_map = {v_name: float(v_val) for v_name, v_val in zip(self.endogenous, ys_final)}
        return ss_map, updated_params

    # --- Interpreter Runtime ---
    def _charge(self, state: dict[str, Any]) -> None:
        state["loop_steps"] += 1
        if state["loop_steps"] > _MAX_LOOP_STEPS:
            raise ValueError(f"steady-state loop iteration limit ({_MAX_LOOP_STEPS}) exceeded")

    def _exec_block(self, stmts: tuple[Any, ...], env: dict[str, Any], state: dict[str, Any]) -> None:
        for st in stmts:
            self._exec_stmt(st, env, state)

    def _exec_stmt(self, st: Any, env: dict[str, Any], state: dict[str, Any]) -> None:
        if isinstance(st, _SGlobal):
            return
        if isinstance(st, _SReturn):
            raise _ReturnSignal()
        if isinstance(st, _SBreak):
            raise _BreakSignal()
        if isinstance(st, _SContinue):
            raise _ContinueSignal()
        if isinstance(st, _SReflectParamImport):
            idx = int(round(_to_scalar_float(self._eval_expr(st.idx_expr, env, state))))
            name = str(self._eval_expr(st.name_expr, env, state)).strip()
            m_ws: _DynareMWorkspace = env["M_"]
            env[name] = float(m_ws.params[idx - 1])
            return
        if isinstance(st, _SReflectParamExport):
            idx = int(round(_to_scalar_float(self._eval_expr(st.idx_expr, env, state))))
            name = str(self._eval_expr(st.name_expr, env, state)).strip()
            val = _to_scalar_float(env[name])
            m_ws = env["M_"]
            m_ws.params[idx - 1] = val
            if not st.to_m_struct and self.params_out_name and self.params_out_name in env:
                arr = np.asarray(env[self.params_out_name], dtype=float).ravel()
                arr[idx - 1] = val
                env[self.params_out_name] = arr
            return
        if isinstance(st, _SReflectEndoExport):
            idx = int(round(_to_scalar_float(self._eval_expr(st.idx_expr, env, state))))
            if st.name_expr is None:
                val = 0.0
            else:
                name = str(self._eval_expr(st.name_expr, env, state)).strip()
                val = _to_scalar_float(env[name])
            ys_arr = np.asarray(env[self.ys_out_name], dtype=float).ravel()
            ys_arr[idx - 1] = val
            env[self.ys_out_name] = ys_arr
            return
        if isinstance(st, _SReflectInstrumentImport):
            idx = int(round(_to_scalar_float(self._eval_expr(st.idx_expr, env, state))))
            opt_ws: _DynareOptionsWorkspace = env["options_"]
            m_ws = env["M_"]
            inst_name = opt_ws.instruments[idx - 1]
            endo_idx = m_ws.endo_names.index(inst_name)
            ys_arr = np.asarray(env[self.ys_out_name], dtype=float).ravel()
            env[inst_name] = float(ys_arr[endo_idx])
            return
        if isinstance(st, _SAssign):
            rhs_val = self._eval_expr(st.rhs, env, state)
            self._assign_lhs(st.lhs, rhs_val, env, state)
            return
        if isinstance(st, _SMultiAssign):
            vals = self._eval_multi(st.rhs, len(st.targets), env, state)
            for tgt, val in zip(st.targets, vals):
                if tgt is not None:
                    self._assign_lhs(tgt, val, env, state)
            return
        if isinstance(st, _SExpr):
            self._eval_expr(st.expr, env, state)
            return
        if isinstance(st, _SIf):
            for cond_expr, body in st.branches:
                if _truthy(self._eval_expr(cond_expr, env, state)):
                    self._record_residual_guard(cond_expr, env, state)
                    self._exec_block(body, env, state)
                    return
            if st.else_body:
                self._exec_block(st.else_body, env, state)
            return
        if isinstance(st, _SFor):
            iter_val = self._eval_expr(st.iterable, env, state)
            items = np.asarray(iter_val).ravel() if not isinstance(iter_val, (list, tuple)) else iter_val
            for item in items:
                self._charge(state)
                env[st.var] = float(item) if isinstance(item, (int, float, np.number)) and float(item) != int(item) else (
                    int(item) if isinstance(item, (int, np.integer)) or (isinstance(item, (float, np.floating)) and float(item).is_integer()) else item
                )
                try:
                    self._exec_block(st.body, env, state)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    break
            return
        if isinstance(st, _SWhile):
            while _truthy(self._eval_expr(st.cond, env, state)):
                self._charge(state)
                try:
                    self._exec_block(st.body, env, state)
                except _ContinueSignal:
                    continue
                except _BreakSignal:
                    break
            return
        if isinstance(st, _SSwitch):
            sw_val = self._eval_expr(st.expr, env, state)
            for case_expr, body in st.cases:
                c_val = self._eval_expr(case_expr, env, state)
                matched = (
                    sw_val in c_val
                    if isinstance(c_val, list)
                    else (sw_val == c_val)
                )
                if matched:
                    self._exec_block(body, env, state)
                    return
            if st.otherwise_body:
                self._exec_block(st.otherwise_body, env, state)
            return
        if isinstance(st, _STry):
            try:
                self._exec_block(st.try_body, env, state)
            except (_ReturnSignal, _BreakSignal, _ContinueSignal):
                raise
            except Exception as exc:
                if st.catch_var:
                    env[st.catch_var] = str(exc)
                self._exec_block(st.catch_body, env, state)
            return
        raise ValueError(f"unsupported statement {st!r}")

    def _record_residual_guard(self, cond_expr: Any, env: dict[str, Any], state: dict[str, Any]) -> None:
        vec_name: str | None = None
        tol_expr: Any = None
        if (
            isinstance(cond_expr, _ECallOrIdx)
            and not cond_expr.cell
            and isinstance(cond_expr.target, _EVar)
            and cond_expr.target.name in ("max", "any")
            and len(cond_expr.args) == 1
            and isinstance(cond_expr.args[0], _EBin)
            and cond_expr.args[0].op in (">", ">=")
        ):
            inner_cmp = cond_expr.args[0]
            if (
                isinstance(inner_cmp.left, _ECallOrIdx)
                and not inner_cmp.left.cell
                and isinstance(inner_cmp.left.target, _EVar)
                and inner_cmp.left.target.name == "abs"
                and len(inner_cmp.left.args) == 1
                and isinstance(inner_cmp.left.args[0], _EVar)
            ):
                vec_name = inner_cmp.left.args[0].name
                tol_expr = inner_cmp.right
        elif isinstance(cond_expr, _EBin) and cond_expr.op in (">", ">="):
            if (
                isinstance(cond_expr.left, _ECallOrIdx)
                and not cond_expr.left.cell
                and isinstance(cond_expr.left.target, _EVar)
                and cond_expr.left.target.name == "max"
                and len(cond_expr.left.args) == 1
                and isinstance(cond_expr.left.args[0], _ECallOrIdx)
                and isinstance(cond_expr.left.args[0].target, _EVar)
                and cond_expr.left.args[0].target.name == "abs"
                and len(cond_expr.left.args[0].args) == 1
                and isinstance(cond_expr.left.args[0].args[0], _EVar)
            ):
                vec_name = cond_expr.left.args[0].args[0].name
                tol_expr = cond_expr.right
        if vec_name and vec_name in env and tol_expr is not None:
            arr_v = np.asarray(env[vec_name], dtype=float).ravel()
            tol_v = _to_scalar_float(self._eval_expr(tol_expr, env, state))
            for idx_1, val_i in enumerate(arr_v, 1):
                if not math.isfinite(float(val_i)) or abs(float(val_i)) > tol_v:
                    state["last_guard_error"] = (
                        f"steady-state residual {idx_1} returned check=1 "
                        f"(value {float(val_i):g}, tolerance {tol_v:g})"
                    )
                    break

    def _assign_lhs(self, lhs: Any, val: Any, env: dict[str, Any], state: dict[str, Any]) -> None:
        if isinstance(lhs, _EVar):
            if isinstance(val, np.ndarray):
                env[lhs.name] = val.copy()
            else:
                env[lhs.name] = val
            return
        if isinstance(lhs, _EField) and isinstance(lhs.target, _EVar) and lhs.target.name == "M_" and lhs.field == "params":
            m_ws: _DynareMWorkspace = env["M_"]
            m_ws.params = np.asarray(val, dtype=float).ravel().copy()
            return
        if isinstance(lhs, _ECallOrIdx) and not lhs.cell:
            if isinstance(lhs.target, _EField) and isinstance(lhs.target.target, _EVar) and lhs.target.target.name == "M_" and lhs.target.field == "params":
                m_ws = env["M_"]
                idx = self._eval_index_arg(lhs.args[0], m_ws.params.size, env, state)
                m_ws.params[idx] = np.asarray(val, dtype=float)
                return
            if isinstance(lhs.target, _EVar):
                arr_name = lhs.target.name
                if arr_name not in env or isinstance(env[arr_name], (int, float, np.number)):
                    # Dynamically grow 1D vector if initialized lazily
                    first_val = float(env[arr_name]) if arr_name in env else 0.0
                    arr = np.array([first_val], dtype=float)
                else:
                    arr = np.asarray(env[arr_name], dtype=float).copy()
                if len(lhs.args) == 1:
                    raw_idx = self._eval_expr_with_end(lhs.args[0], arr.size, env, state)
                    if not isinstance(raw_idx, slice):
                        max_i = int(np.max(np.round(np.asarray(raw_idx, dtype=float))))
                        if arr.ndim <= 1 and max_i > arr.size:
                            padded = np.zeros(max_i, dtype=float)
                            padded[: arr.size] = arr.ravel()
                            arr = padded
                        elif arr.ndim == 2 and 1 in arr.shape and max_i > arr.size:
                            padded = np.zeros(max_i, dtype=float)
                            padded[: arr.size] = arr.ravel()
                            arr = padded
                    idx = _one_based_indices(raw_idx, arr.size)
                    flat = arr.ravel()
                    flat[idx] = np.asarray(val, dtype=float)
                    env[arr_name] = arr.reshape(flat.shape) if arr.ndim == 1 else flat.reshape(arr.shape)
                    return
                if len(lhs.args) == 2:
                    if arr.ndim == 1:
                        arr = arr.reshape(-1, 1)
                    r_raw = self._eval_expr_with_end(lhs.args[0], arr.shape[0], env, state)
                    c_raw = self._eval_expr_with_end(lhs.args[1], arr.shape[1], env, state)
                    r_idx = _one_based_indices(r_raw, arr.shape[0])
                    c_idx = _one_based_indices(c_raw, arr.shape[1])
                    arr[np.ix_(np.atleast_1d(r_idx), np.atleast_1d(c_idx)) if (isinstance(r_idx, np.ndarray) and isinstance(c_idx, np.ndarray)) else (r_idx, c_idx)] = np.asarray(val, dtype=float)
                    env[arr_name] = arr
                    return
        raise ValueError(f"unsupported assignment target {lhs!r}")

    def _eval_index_arg(self, arg: Any, length: int, env: dict[str, Any], state: dict[str, Any]) -> Any:
        raw = self._eval_expr_with_end(arg, length, env, state)
        return _one_based_indices(raw, length)

    def _eval_expr_with_end(self, arg: Any, dim_len: int, env: dict[str, Any], state: dict[str, Any]) -> Any:
        if isinstance(arg, _EColon) and arg.start is None and arg.stop is None:
            return slice(None)
        sub_env = {**env, "__end__": dim_len}
        return self._eval_expr(arg, sub_env, state)

    def _eval_multi(self, expr: Any, nargout: int, env: dict[str, Any], state: dict[str, Any]) -> tuple[Any, ...]:
        if isinstance(expr, _ECallOrIdx) and not expr.cell and isinstance(expr.target, _EVar):
            fn_name = expr.target.name
            args = [self._eval_expr(a, env, state) for a in expr.args]
            return self._call_function(fn_name, args, nargout, env, state)
        val = self._eval_expr(expr, env, state)
        return (val,) + (0.0,) * max(0, nargout - 1)

    def _eval_expr(self, expr: Any, env: dict[str, Any], state: dict[str, Any]) -> Any:
        if isinstance(expr, _ENum):
            return expr.value
        if isinstance(expr, _EStr):
            return expr.value
        if isinstance(expr, _EEnd):
            if "__end__" not in env:
                raise ValueError("'end' used outside array indexing")
            return env["__end__"]
        if isinstance(expr, _EVar):
            name = expr.name
            if name in env:
                return env[name]
            if name == "pi":
                return math.pi
            if name == "eps":
                return float(np.finfo(float).eps)
            if name in ("Inf", "inf"):
                return math.inf
            if name in ("NaN", "nan"):
                return math.nan
            if name == "true":
                return True
            if name == "false":
                return False
            if name == "isoctave":
                return False
            raise ValueError(f"undefined variable {name!r} in steady-state routine")
        if isinstance(expr, _EColon):
            a = _to_scalar_float(self._eval_expr(expr.start, env, state))
            b = _to_scalar_float(self._eval_expr(expr.stop, env, state))
            step = 1.0 if expr.step is None else _to_scalar_float(self._eval_expr(expr.step, env, state))
            if step == 0.0 or not (math.isfinite(a) and math.isfinite(b) and math.isfinite(step)):
                raise ValueError("invalid MATLAB range step or bounds")
            count = int(math.floor((b - a) / step + 1e-12)) + 1
            if count <= 0:
                return np.empty(0, dtype=float)
            if count > _MAX_LOOP_STEPS:
                raise ValueError("range exceeds steady-state size limit")
            return a + step * np.arange(count, dtype=float)
        if isinstance(expr, _EUnary):
            val = self._eval_expr(expr.expr, env, state)
            if expr.op == "+":
                return +np.asarray(val, dtype=float) if isinstance(val, np.ndarray) else +_to_scalar_float(val)
            if expr.op == "-":
                return -np.asarray(val, dtype=float) if isinstance(val, np.ndarray) else -_to_scalar_float(val)
            if expr.op == "~":
                if isinstance(val, np.ndarray):
                    return np.logical_not(val != 0)
                return not _truthy(val)
            if expr.op in ("'", ".'"):
                if isinstance(val, (int, float, np.number)):
                    return float(val)
                arr = np.asarray(val, dtype=float)
                if arr.ndim == 1:
                    return arr.reshape(1, -1)
                return arr.T.copy()
        if isinstance(expr, _EBin):
            op = expr.op
            if op == "&&":
                return _truthy(self._eval_expr(expr.left, env, state)) and _truthy(self._eval_expr(expr.right, env, state))
            if op == "||":
                return _truthy(self._eval_expr(expr.left, env, state)) or _truthy(self._eval_expr(expr.right, env, state))
            lv = self._eval_expr(expr.left, env, state)
            rv = self._eval_expr(expr.right, env, state)
            return self._eval_binop(op, lv, rv)
        if isinstance(expr, _EField):
            tgt = self._eval_expr(expr.target, env, state)
            if isinstance(tgt, dict):
                if expr.field not in tgt:
                    raise ValueError(f"missing struct field {expr.field!r}")
                return tgt[expr.field]
            if hasattr(tgt, expr.field):
                return getattr(tgt, expr.field)
            raise ValueError(f"unsupported struct field access .{expr.field}")
        if isinstance(expr, _EMatrix):
            if expr.cell:
                return [self._eval_expr(cell, env, state) for row in expr.rows for cell in row]
            if not expr.rows:
                return np.empty(0, dtype=float)
            built_rows: list[np.ndarray] = []
            for row in expr.rows:
                row_blocks: list[np.ndarray] = []
                for item in row:
                    v = self._eval_expr(item, env, state)
                    if isinstance(v, str):
                        row_blocks.append(np.array([[v]], dtype=object))
                    else:
                        arr_v = np.asarray(v, dtype=float)
                        if arr_v.ndim == 0:
                            arr_v = arr_v.reshape(1, 1)
                        elif arr_v.ndim == 1:
                            arr_v = arr_v.reshape(1, -1)
                        row_blocks.append(arr_v)
                if any(b.dtype == object for b in row_blocks):
                    return "".join(str(x) for b in row_blocks for x in b.ravel())
                built_rows.append(np.hstack(row_blocks))
            mat = np.vstack(built_rows)
            if mat.shape == (1, 1):
                return float(mat[0, 0])
            return mat
        if isinstance(expr, _EAnon):
            captured = dict(env)

            def anon_callable(*call_args: Any) -> Any:
                if len(call_args) != len(expr.params):
                    raise ValueError(f"anonymous handle expects {len(expr.params)} args, got {len(call_args)}")
                local_scope = {**captured, **dict(zip(expr.params, call_args))}
                return self._eval_expr(expr.body, local_scope, state)

            return _CallableHandle(anon_callable)
        if isinstance(expr, _EFuncRef):
            fn_name = expr.name

            def named_callable(*call_args: Any) -> Any:
                return self._call_function(fn_name, list(call_args), 1, env, state)[0]

            return _CallableHandle(named_callable)
        if isinstance(expr, _ECallOrIdx):
            if expr.cell:
                container = self._eval_expr(expr.target, env, state)
                idx = int(round(_to_scalar_float(self._eval_expr_with_end(expr.args[0], len(container), env, state))))
                if idx < 1 or idx > len(container):
                    raise ValueError(f"cell index {idx} out of bounds")
                return container[idx - 1]
            # Check if target is an array/variable in scope before calling as function
            if isinstance(expr.target, _EVar) and expr.target.name in env and not isinstance(env[expr.target.name], _CallableHandle):
                arr_val = env[expr.target.name]
                return self._index_array(arr_val, expr.args, env, state)
            if isinstance(expr.target, _EVar):
                if expr.target.name in env and isinstance(env[expr.target.name], _CallableHandle):
                    args = [self._eval_expr(a, env, state) for a in expr.args]
                    return env[expr.target.name].fn(*args)
                args = [self._eval_expr(a, env, state) for a in expr.args]
                return self._call_function(expr.target.name, args, 1, env, state)[0]
            target_val = self._eval_expr(expr.target, env, state)
            if isinstance(target_val, _CallableHandle):
                args = [self._eval_expr(a, env, state) for a in expr.args]
                return target_val.fn(*args)
            return self._index_array(target_val, expr.args, env, state)
        raise ValueError(f"unsupported steady-state expression {expr!r}")

    def _index_array(self, target_val: Any, args: tuple[Any, ...], env: dict[str, Any], state: dict[str, Any]) -> Any:
        arr = np.asarray(target_val, dtype=float)
        if len(args) == 1:
            flat = arr.ravel()
            idx = self._eval_index_arg(args[0], flat.size, env, state)
            res = flat[idx]
            return float(res) if np.ndim(res) == 0 else res
        if len(args) == 2:
            mat = arr.reshape(-1, 1) if arr.ndim == 1 else arr
            r_idx = self._eval_index_arg(args[0], mat.shape[0], env, state)
            c_idx = self._eval_index_arg(args[1], mat.shape[1], env, state)
            if isinstance(r_idx, np.ndarray) and isinstance(c_idx, np.ndarray):
                res = mat[np.ix_(r_idx, c_idx)]
            else:
                res = mat[r_idx, c_idx]
            return float(res) if np.ndim(res) == 0 else res
        raise ValueError("array indexing supports 1D and 2D arrays only")

    def _eval_binop(self, op: str, lv: Any, rv: Any) -> Any:
        if isinstance(lv, str) or isinstance(rv, str):
            if op == "==":
                return lv == rv
            if op == "~=":
                return lv != rv
        is_arr = isinstance(lv, np.ndarray) or isinstance(rv, np.ndarray)
        if not is_arr:
            a, b = _to_scalar_float(lv), _to_scalar_float(rv)
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op in ("*", ".*"):
                return a * b
            if op in ("/", "./"):
                return a / b if b != 0.0 else math.copysign(math.inf, a) if a != 0.0 else math.nan
            if op in ("\\", ".\\"):
                return b / a if a != 0.0 else math.nan
            if op in ("^", ".^"):
                if a < 0.0 and not float(b).is_integer():
                    raise ValueError("fractional power of negative base in steady state")
                return float(a ** b)
            if op == "==":
                return a == b
            if op == "~=":
                return a != b
            if op == "<":
                return a < b
            if op == "<=":
                return a <= b
            if op == ">":
                return a > b
            if op == ">=":
                return a >= b
            if op == "&":
                return (a != 0.0) and (b != 0.0)
            if op == "|":
                return (a != 0.0) or (b != 0.0)

        la = np.asarray(lv, dtype=float)
        ra = np.asarray(rv, dtype=float)
        if op == "+":
            return la + ra
        if op == "-":
            return la - ra
        if op == ".*":
            return la * ra
        if op == "./":
            return la / ra
        if op == ".\\":
            return ra / la
        if op == ".^":
            return np.power(la, ra)
        if op == "*":
            if la.ndim == 0 or la.size == 1:
                return float(la.reshape(-1)[0]) * ra
            if ra.ndim == 0 or ra.size == 1:
                return la * float(ra.reshape(-1)[0])
            res = la @ ra
            return float(res) if res.size == 1 else res
        if op == "/":
            if ra.ndim == 0 or ra.size == 1:
                return la / float(ra.reshape(-1)[0])
            # A / B == (B.T \ A.T).T
            return self._eval_binop("\\", ra.T, la.T).T
        if op == "\\":
            if la.ndim == 0 or la.size == 1:
                return ra / float(la.reshape(-1)[0])
            mat_a = la if la.ndim == 2 else la.reshape(-1, 1)
            if mat_a.shape[0] > 64 or mat_a.shape[1] > 64:
                raise ValueError("steady-state linear system exceeds 64x64 limit")
            if not (np.all(np.isfinite(mat_a)) and np.all(np.isfinite(ra))):
                raise ValueError("nonfinite input to matrix left-division '\\'")
            rhs_b = ra.reshape(-1) if (ra.ndim == 2 and ra.shape[1] == 1) else ra
            if mat_a.shape[0] == mat_a.shape[1]:
                cond = float(np.linalg.cond(mat_a))
                if not math.isfinite(cond) or cond * np.finfo(float).eps * mat_a.shape[0] >= 1.0:
                    raise ValueError("singular matrix in steady-state left-division '\\'")
                sol = np.linalg.solve(mat_a, rhs_b)
            else:
                sol = np.linalg.lstsq(mat_a, rhs_b, rcond=None)[0]
            if ra.ndim == 2 and ra.shape[1] == 1 and sol.ndim == 1:
                return sol.reshape(-1, 1)
            return sol
        if op == "^":
            if la.ndim == 0 or la.size == 1:
                return np.power(float(la.reshape(-1)[0]), ra)
            exp_int = int(round(_to_scalar_float(ra)))
            if exp_int != _to_scalar_float(ra):
                raise ValueError("matrix power '^' requires integer exponent")
            return np.linalg.matrix_power(la, exp_int)
        if op == "==":
            return la == ra
        if op == "~=":
            return la != ra
        if op == "<":
            return la < ra
        if op == "<=":
            return la <= ra
        if op == ">":
            return la > ra
        if op == ">=":
            return la >= ra
        if op == "&":
            return (la != 0) & (ra != 0)
        if op == "|":
            return (la != 0) | (ra != 0)
        raise ValueError(f"unsupported operator {op!r}")

    def _call_user_fn(self, fn_def: _MFunction, args: list[Any], nargout: int, state: dict[str, Any]) -> tuple[Any, ...]:
        self._charge(state)
        if len(args) > len(fn_def.inputs):
            raise ValueError(f"{fn_def.name} takes at most {len(fn_def.inputs)} inputs, got {len(args)}")
        sub_env: dict[str, Any] = {
            "nargin": len(args),
            "nargout": max(1, nargout),
        }
        for name, val in zip(fn_def.inputs, args):
            sub_env[name] = val.copy() if isinstance(val, np.ndarray) else val
        for out_name in fn_def.outputs:
            sub_env.setdefault(out_name, 0.0)
        try:
            self._exec_block(fn_def.body, sub_env, state)
        except _ReturnSignal:
            pass
        if not fn_def.outputs:
            return (0.0,)
        return tuple(sub_env[o] for o in fn_def.outputs[: max(1, nargout)])

    def _call_function(
        self,
        name: str,
        args: list[Any],
        nargout: int,
        env: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[Any, ...]:
        if name in self.local_functions:
            return self._call_user_fn(self.local_functions[name], args, nargout, state)
        if name in self.sibling_functions:
            return self._call_user_fn(self.sibling_functions[name], args, nargout, state)

        # Environment & options predicates
        if name == "isoctave":
            return (False,)
        if name == "matlab_ver_less_than":
            return (True,)
        if name == "user_has_matlab_license":
            return (True,)
        if name in ("optimset", "optimoptions"):
            opts: dict[str, Any] = {}
            start_i = 1 if (name == "optimoptions" and args and isinstance(args[0], str)) else 0
            if start_i < len(args) and isinstance(args[start_i], dict):
                opts.update(args[start_i])
                start_i += 1
            for k, v in zip(args[start_i::2], args[start_i + 1 :: 2]):
                opts[str(k).lower()] = v
            return (opts,)

        # Root finders
        if name == "fzero":
            return self._run_fzero(args, nargout, state)
        if name == "fsolve":
            return self._run_fsolve(args, nargout, state, csolve_mode=False)
        if name == "csolve":
            return self._run_fsolve(args, nargout, state, csolve_mode=True)

        # Diagnostics / strings
        if name == "fprintf":
            for arg_v in args[1:]:
                if isinstance(arg_v, (int, float, bool, np.number, np.ndarray)):
                    if not np.all(np.isfinite(np.asarray(arg_v, dtype=float))):
                        raise ValueError("nonfinite steady-state display value")
            return (0.0,)
        if name == "warning":
            return (0.0,)
        if name == "sprintf":
            return (str(args[0]) if args else "",)
        if name == "error":
            msg = str(args[0]) if args else "steady-state error()"
            extra = f"; {state['last_solver_error']}" if state.get("last_solver_error") else ""
            raise ValueError(f"steady-state error() guard returned check=1: {msg}{extra}")
        if name in ("int2str", "num2str"):
            val = _to_scalar_float(args[0])
            return (str(int(round(val))) if float(val).is_integer() else format(val, ".15g"),)
        if name in ("deblank", "strtrim"):
            return (str(args[0]).strip(),)
        if name == "strmatch":
            needle = str(args[0])
            haystack = list(args[1])
            exact = len(args) >= 3 and str(args[2]).lower() == "exact"
            hits = [
                i + 1
                for i, item in enumerate(haystack)
                if (str(item).strip() == needle.strip() if exact else str(item).startswith(needle))
            ]
            if not hits:
                return (np.empty(0, dtype=float),)
            return (hits[0] if len(hits) == 1 else np.array(hits, dtype=float),)
        if name in ("strcmp", "strcmpi"):
            a, b = args[0], args[1]
            ci = name == "strcmpi"

            def eq_s(x: Any, y: Any) -> bool:
                return str(x).lower() == str(y).lower() if ci else str(x) == str(y)

            if isinstance(b, (list, tuple)):
                return (np.array([eq_s(a, item) for item in b], dtype=bool),)
            if isinstance(a, (list, tuple)):
                return (np.array([eq_s(item, b) for item in a], dtype=bool),)
            return (eq_s(a, b),)

        # Matrix constructors & queries
        if name in ("zeros", "ones", "NaN", "nan", "Inf", "inf"):
            fill = (
                0.0
                if name == "zeros"
                else 1.0
                if name == "ones"
                else math.nan
                if name.lower() == "nan"
                else math.inf
            )
            if not args:
                return (fill,)
            if len(args) == 1:
                a0 = np.asarray(args[0], dtype=int).ravel()
                shape = (int(a0[0]), int(a0[0])) if a0.size == 1 else tuple(int(d) for d in a0)
            else:
                shape = tuple(int(round(_to_scalar_float(a))) for a in args)
            if any(d < 0 or d > 512 for d in shape):
                raise ValueError("array dimension exceeds steady-state bounds")
            if shape == (1, 1):
                return (fill,)
            return (np.full(shape, fill, dtype=float),)
        if name == "eye":
            n1 = int(round(_to_scalar_float(args[0]))) if args else 1
            n2 = int(round(_to_scalar_float(args[1]))) if len(args) >= 2 else n1
            if not (0 <= n1 <= 256 and 0 <= n2 <= 256):
                raise ValueError("eye() dimension out of bounds")
            return (1.0 if (n1 == 1 and n2 == 1) else np.eye(n1, n2, dtype=float),)
        if name == "diag":
            arr = np.asarray(args[0], dtype=float)
            k = int(round(_to_scalar_float(args[1]))) if len(args) >= 2 else 0
            return (np.diag(arr.ravel() if arr.ndim == 2 and 1 in arr.shape else arr, k=k),)
        if name == "linspace":
            a, b = _to_scalar_float(args[0]), _to_scalar_float(args[1])
            num = int(round(_to_scalar_float(args[2]))) if len(args) >= 3 else 100
            return (np.linspace(a, b, num),)
        if name in ("transpose", "ctranspose"):
            arr = np.asarray(args[0], dtype=float)
            return (float(arr) if arr.ndim == 0 else (arr.reshape(1, -1) if arr.ndim == 1 else arr.T.copy()),)
        if name == "reshape":
            arr = np.asarray(args[0], dtype=float)
            dims = tuple(int(round(_to_scalar_float(a))) for a in args[1:])
            return (np.reshape(arr, dims, order="F"),)
        if name == "repmat":
            arr = np.atleast_2d(np.asarray(args[0], dtype=float))
            r = int(round(_to_scalar_float(args[1])))
            c = int(round(_to_scalar_float(args[2]))) if len(args) >= 3 else r
            return (np.tile(arr, (r, c)),)
        if name == "inv":
            return (np.linalg.inv(np.atleast_2d(np.asarray(args[0], dtype=float))),)
        if name == "det":
            return (float(np.linalg.det(np.atleast_2d(np.asarray(args[0], dtype=float)))),)
        if name == "trace":
            return (float(np.trace(np.atleast_2d(np.asarray(args[0], dtype=float)))),)
        if name == "norm":
            ord_arg = args[1] if len(args) >= 2 else None
            if isinstance(ord_arg, str) and ord_arg.lower() == "inf":
                ord_arg = np.inf
            return (float(np.linalg.norm(np.asarray(args[0], dtype=float), ord=ord_arg)),)
        if name == "length":
            v = args[0]
            if isinstance(v, (list, tuple)):
                return (len(v),)
            arr = np.asarray(v)
            return (0 if arr.size == 0 else (1 if arr.ndim == 0 else int(max(arr.shape))),)
        if name == "numel":
            v = args[0]
            return (len(v) if isinstance(v, (list, tuple)) else int(np.asarray(v).size),)
        if name == "size":
            v = args[0]
            if isinstance(v, (list, tuple)):
                sh = (len(v), 1)
            else:
                arr = np.asarray(v)
                sh = (1, 1) if arr.ndim == 0 else ((arr.shape[0], 1) if arr.ndim == 1 else arr.shape)
            if len(args) >= 2:
                dim = int(round(_to_scalar_float(args[1])))
                return (int(sh[dim - 1]) if 1 <= dim <= len(sh) else 1,)
            if nargout >= 2:
                return tuple(int(sh[i]) if i < len(sh) else 1 for i in range(nargout))
            return (np.array(sh, dtype=float),)
        if name == "isnan":
            v = np.asarray(args[0], dtype=float)
            res = np.isnan(v)
            return (bool(res) if res.ndim == 0 else res,)
        if name == "isinf":
            v = np.asarray(args[0], dtype=float)
            res = np.isinf(v)
            return (bool(res) if res.ndim == 0 else res,)
        if name == "isfinite":
            v = np.asarray(args[0], dtype=float)
            res = np.isfinite(v)
            return (bool(res) if res.ndim == 0 else res,)
        if name == "isreal":
            v = args[0]
            return (bool(not np.iscomplexobj(v) or np.all(np.imag(v) == 0)),)
        if name == "isempty":
            v = args[0]
            return (len(v) == 0 if isinstance(v, (list, tuple, str)) else np.asarray(v).size == 0,)
        if name == "isscalar":
            return (not isinstance(args[0], (list, tuple)) and np.asarray(args[0]).size == 1,)
        if name == "any":
            return (bool(np.any(np.asarray(args[0]) != 0)),)
        if name == "all":
            return (bool(np.all(np.asarray(args[0]) != 0)),)
        if name == "find":
            idx = np.flatnonzero(np.asarray(args[0]).ravel(order="F") != 0) + 1
            return (float(idx[0]) if idx.size == 1 else idx.astype(float),)
        if name == "ismember":
            a, b = args[0], args[1]
            if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
                b_set = {str(x) for x in (b if isinstance(b, (list, tuple)) else [b])}
                a_seq = a if isinstance(a, (list, tuple)) else [a]
                mask = np.array([str(x) in b_set for x in a_seq], dtype=bool)
                return (bool(mask[0]) if len(a_seq) == 1 and not isinstance(a, (list, tuple)) else mask,)
            return (np.isin(np.asarray(a), np.asarray(b)),)

        # Math functions (scalar & ndarray)
        return (self._eval_math_builtin(name, args),)

    def _eval_math_builtin(self, name: str, args: list[Any]) -> Any:
        def wrap(res: Any) -> Any:
            arr = np.asarray(res)
            if np.iscomplexobj(arr):
                if np.max(np.abs(np.imag(arr))) > 1e-12:
                    raise ValueError(f"{name}() produced complex value in steady state")
                arr = np.real(arr)
            return float(arr) if arr.ndim == 0 or (arr.size == 1 and not isinstance(args[0], np.ndarray)) else arr.astype(float)

        if name in ("min", "max"):
            fn = np.minimum if name == "min" else np.maximum
            red = np.min if name == "min" else np.max
            if len(args) == 1:
                return float(red(np.asarray(args[0], dtype=float)))
            return wrap(fn(np.asarray(args[0], dtype=float), np.asarray(args[1], dtype=float)))
        if name == "sum":
            return float(np.sum(np.asarray(args[0], dtype=float)))
        if name == "prod":
            return float(np.prod(np.asarray(args[0], dtype=float)))
        if name == "mean":
            return float(np.mean(np.asarray(args[0], dtype=float)))
        if name == "dot":
            return float(np.dot(np.asarray(args[0], dtype=float).ravel(), np.asarray(args[1], dtype=float).ravel()))
        if name == "atan2":
            return wrap(np.arctan2(np.asarray(args[0], dtype=float), np.asarray(args[1], dtype=float)))
        if name == "mod":
            return wrap(np.mod(np.asarray(args[0], dtype=float), np.asarray(args[1], dtype=float)))
        if name == "rem":
            return wrap(np.fmod(np.asarray(args[0], dtype=float), np.asarray(args[1], dtype=float)))
        if name == "normcdf":
            x = np.asarray(args[0], dtype=float)
            if len(args) == 3:
                mu, sig = np.asarray(args[1], dtype=float), np.asarray(args[2], dtype=float)
                x = (x - mu) / sig
            return wrap(sps.ndtr(x))
        if name == "normpdf":
            x = np.asarray(args[0], dtype=float)
            if len(args) == 3:
                mu, sig = np.asarray(args[1], dtype=float), np.asarray(args[2], dtype=float)
                z = (x - mu) / sig
                return wrap(np.exp(-0.5 * z * z) / (np.sqrt(2.0 * math.pi) * sig))
            return wrap(np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi))
        if name == "norminv":
            p = np.asarray(args[0], dtype=float)
            z = sps.ndtri(p)
            if len(args) == 3:
                mu, sig = np.asarray(args[1], dtype=float), np.asarray(args[2], dtype=float)
                z = mu + sig * z
            return wrap(z)

        x = np.asarray(args[0], dtype=float)
        if name == "log" and np.any(x <= 0.0):
            if np.any(x < 0.0):
                raise ValueError("log() of negative value in steady state")
            return -math.inf if x.ndim == 0 else np.where(x == 0.0, -np.inf, np.log(np.maximum(x, 1e-300)))
        if name == "log10" and np.any(x < 0.0):
            raise ValueError("log10() of negative value in steady state")
        if name == "log2" and np.any(x < 0.0):
            raise ValueError("log2() of negative value in steady state")
        if name == "sqrt" and np.any(x < 0.0):
            raise ValueError("sqrt() of negative value in steady state")

        unary_dispatch: dict[str, Callable[[Any], Any]] = {
            "exp": np.exp,
            "log": np.log,
            "log10": np.log10,
            "log2": np.log2,
            "sqrt": np.sqrt,
            "cbrt": np.cbrt,
            "abs": np.abs,
            "sign": np.sign,
            "real": np.real,
            "imag": np.imag,
            "conj": np.conj,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "asin": np.arcsin,
            "acos": np.arccos,
            "atan": np.arctan,
            "sinh": np.sinh,
            "cosh": np.cosh,
            "tanh": np.tanh,
            "erf": sps.erf,
            "erfc": sps.erfc,
            "gamma": sps.gamma,
            "gammaln": sps.gammaln,
            "lgamma": sps.gammaln,
            "floor": np.floor,
            "ceil": np.ceil,
            "round": np.round,
            "fix": np.trunc,
        }
        if name == "betaln":
            return wrap(sps.betaln(x, np.asarray(args[1], dtype=float)))
        if name in unary_dispatch:
            return wrap(unary_dispatch[name](x))
        raise ValueError(f"unsupported function {name!r} in steady-state file")

    def _extract_tol_options(self, opt_dict: Any, default_tolf: float = 1e-10, default_tolx: float = 1e-10) -> tuple[float, float, int]:
        if not isinstance(opt_dict, dict):
            return default_tolf, default_tolx, 1000
        raw_tolf: Any = opt_dict.get(
            "tolfun",
            opt_dict.get("functiontolerance", opt_dict.get("optimalitytolerance", default_tolf)),
        )
        raw_tolx: Any = opt_dict.get("tolx", opt_dict.get("steptolerance", default_tolx))
        raw_maxfev: Any = opt_dict.get(
            "maxfunctionevaluations",
            opt_dict.get("maxfunevals", opt_dict.get("maxiterations", opt_dict.get("maxiter", 1000))),
        )
        tolf = float(raw_tolf)
        tolx = float(raw_tolx)
        maxfev = int(raw_maxfev)
        return tolf, tolx, max(200, maxfev)

    def _resolve_handle(self, fun_arg: Any, extra_args: list[Any], env: dict[str, Any], state: dict[str, Any]) -> Callable[[Any], Any]:
        if isinstance(fun_arg, _CallableHandle):
            return lambda x: fun_arg.fn(x, *extra_args)
        if isinstance(fun_arg, str):
            return lambda x: self._call_function(fun_arg, [x, *extra_args], 1, env, state)[0]
        raise ValueError("expected function handle in root solver")

    def _run_fzero(self, args: list[Any], nargout: int, state: dict[str, Any]) -> tuple[Any, ...]:
        if len(args) < 2:
            raise ValueError("fzero requires (fun, x0 [, options])")
        opt_arg = args[2] if len(args) >= 3 and isinstance(args[2], dict) else {}
        extra = args[3:] if (len(args) >= 3 and isinstance(args[2], dict)) else args[2:]
        tolf, tolx, maxfev = self._extract_tol_options(opt_arg, default_tolf=1e-9, default_tolx=1e-14)
        handle = self._resolve_handle(args[0], extra, {}, state)
        root_val, fval, flag, msg = solve_scalar_fzero(
            lambda z: _to_scalar_float(handle(float(z))),
            args[1],
            tolx=tolx,
            tolf=max(tolf, 1e-9),
            maxfev=maxfev,
        )
        if flag != 1:
            state["last_solver_error"] = f"fzero could not bracket a valid scalar root ({msg})"
            if nargout < 3:
                raise ValueError(state["last_solver_error"])
        return (root_val, fval, flag)

    def _run_fsolve(
        self,
        args: list[Any],
        nargout: int,
        state: dict[str, Any],
        *,
        csolve_mode: bool,
    ) -> tuple[Any, ...]:
        if csolve_mode:
            if len(args) < 5:
                raise ValueError("csolve requires (FUN, x0, gradfun, crit, itmax [, varargin])")
            crit = float(_to_scalar_float(args[3]))
            itmax = int(round(_to_scalar_float(args[4])))
            extra = args[5:]
            tolf, tolx, maxfev = crit, crit, max(400, itmax * 10)
        else:
            if len(args) < 2:
                raise ValueError("fsolve requires (FUN, x0 [, options, varargin])")
            has_opts = len(args) >= 3 and (isinstance(args[2], dict) or (isinstance(args[2], np.ndarray) and args[2].size == 0))
            opt_arg = args[2] if (has_opts and isinstance(args[2], dict)) else {}
            extra = args[3:] if has_opts else args[2:]
            tolf, tolx, maxfev = self._extract_tol_options(opt_arg, default_tolf=1e-10, default_tolx=1e-10)

        x0_raw = args[1]
        is_scalar_seed = not isinstance(x0_raw, np.ndarray) or x0_raw.ndim == 0 or x0_raw.size == 1
        x0_shape = None if is_scalar_seed else np.asarray(x0_raw, dtype=float).shape
        x0_vec = np.asarray(x0_raw, dtype=float).ravel()
        handle = self._resolve_handle(args[0], extra, {}, state)

        def vec_res(x_cand: np.ndarray) -> np.ndarray:
            arg_in: Any
            if is_scalar_seed:
                arg_in = float(x_cand[0])
            elif x0_shape is not None and len(x0_shape) == 2:
                arg_in = x_cand.reshape(x0_shape)
            else:
                arg_in = x_cand.copy()
            out = handle(arg_in)
            return np.asarray(out, dtype=float).ravel()

        x_sol, f_sol, flag, msg = solve_nonlinear_system(
            vec_res, x0_vec, tolf=max(tolf, 1e-11), tolx=max(tolx, 1e-12), maxfev=maxfev
        )
        out_x: Any
        if is_scalar_seed:
            out_x = float(x_sol[0])
            out_f: Any = float(f_sol[0])
        elif x0_shape is not None:
            out_x = x_sol.reshape(x0_shape)
            out_f = f_sol.reshape(x0_shape)
        else:
            out_x = x_sol
            out_f = f_sol

        if csolve_mode:
            rc = 0 if flag == 1 else 1
            if rc != 0:
                state["last_solver_error"] = f"csolve failed ({msg})"
                if nargout < 2:
                    raise ValueError(state["last_solver_error"])
            return (out_x, rc)

        if flag != 1:
            max_err = float(np.max(np.abs(f_sol))) if np.all(np.isfinite(f_sol)) else math.nan
            state["last_solver_error"] = f"fsolve failed (max residual {max_err:g}): {msg}"
            if nargout < 3:
                raise ValueError(state["last_solver_error"])
        return (out_x, out_f, flag)


# ===========================================================================
# Static Validation & Sibling Loader
# ===========================================================================


_ALLOWED_OPTIM_KEYS = frozenset({
    "display", "tolfun", "tolx", "functiontolerance", "optimalitytolerance",
    "steptolerance", "maxfunevals", "maxfunctionevaluations", "maxiter",
    "maxiterations", "algorithm", "diagnostics", "jacobian", "gradobj",
    "specifyobjectivegradient", "typicalx", "finitedifferences",
    "finitedifferencetype",
})
_TOL_OPTIM_KEYS = frozenset({
    "tolfun", "tolx", "functiontolerance", "optimalitytolerance", "steptolerance",
})


def _const_float(expr: Any) -> float | None:
    if isinstance(expr, _ENum):
        return float(expr.value)
    if isinstance(expr, _EUnary) and expr.op in ("+", "-") and isinstance(expr.expr, _ENum):
        v = float(expr.expr.value)
        return -v if expr.op == "-" else v
    return None


def _block_returns(stmts: tuple[Any, ...]) -> bool:
    for st in stmts:
        if isinstance(st, _SReturn):
            return True
        if isinstance(st, _SExpr) and isinstance(st.expr, _ECallOrIdx) and not st.expr.cell:
            if isinstance(st.expr.target, _EVar) and st.expr.target.name == "error":
                return True
    return False


def _collect_called_builtins(stmts: tuple[Any, ...]) -> set[str]:
    called: set[str] = set()

    def visit_expr(e: Any) -> None:
        if isinstance(e, _EFuncRef):
            if e.name in _BUILTIN_FUNCS:
                called.add(e.name)
            return
        if isinstance(e, _ECallOrIdx):
            for a in e.args:
                visit_expr(a)
            if not e.cell and isinstance(e.target, _EVar) and e.target.name in _BUILTIN_FUNCS:
                called.add(e.target.name)
            else:
                visit_expr(e.target)
            return
        if isinstance(e, _EUnary):
            visit_expr(e.expr)
        elif isinstance(e, _EBin):
            visit_expr(e.left)
            visit_expr(e.right)
        elif isinstance(e, _EColon):
            for sub in (e.start, e.step, e.stop):
                if sub is not None:
                    visit_expr(sub)
        elif isinstance(e, _EField):
            visit_expr(e.target)
        elif isinstance(e, _EMatrix):
            for r in e.rows:
                for item in r:
                    visit_expr(item)
        elif isinstance(e, _EAnon):
            visit_expr(e.body)

    def visit_stmts(block: tuple[Any, ...]) -> None:
        for s in block:
            if isinstance(s, _SAssign):
                visit_expr(s.rhs)
                if isinstance(s.lhs, _ECallOrIdx):
                    for a in s.lhs.args:
                        visit_expr(a)
            elif isinstance(s, _SMultiAssign):
                visit_expr(s.rhs)
            elif isinstance(s, _SExpr):
                visit_expr(s.expr)
            elif isinstance(s, _SIf):
                for c_e, b_s in s.branches:
                    visit_expr(c_e)
                    visit_stmts(b_s)
                visit_stmts(s.else_body)
            elif isinstance(s, _SFor):
                visit_expr(s.iterable)
                visit_stmts(s.body)
            elif isinstance(s, _SWhile):
                visit_expr(s.cond)
                visit_stmts(s.body)
            elif isinstance(s, _SSwitch):
                visit_expr(s.expr)
                for c_e, b_s in s.cases:
                    visit_expr(c_e)
                    visit_stmts(b_s)
                visit_stmts(s.otherwise_body)
            elif isinstance(s, _STry):
                visit_stmts(s.try_body)
                visit_stmts(s.catch_body)

    visit_stmts(stmts)
    return called


def _validate_fprintf_call(args: tuple[Any, ...]) -> None:
    if not args or not isinstance(args[0], _EStr):
        raise ValueError("fprintf in steady-state file requires a literal format string without file handle")
    fmt_clean = args[0].value.replace("%%", "")
    specs = re.findall(r"%[^a-zA-Z%\s]*[a-zA-Z]?", fmt_clean)
    for sp in specs:
        if not re.fullmatch(r"%[+\-0 #]*[0-9]*(?:\.[0-9]+)?[eEfgGd]", sp):
            raise ValueError(f"unsupported fprintf format conversion {sp!r} in steady-state file")
    if len(specs) != len(args) - 1:
        raise ValueError("fprintf format conversion count disagrees with argument count")


def _validate_optim_call(fn: str, args: tuple[Any, ...]) -> None:
    start_i = 1 if (fn == "optimoptions" and args and isinstance(args[0], _EStr)) else 0
    if start_i < len(args) and isinstance(args[start_i], _EVar):
        start_i += 1
    rem = args[start_i:]
    if len(rem) % 2 != 0:
        raise ValueError(f"{fn} expects key-value option pairs")
    for k_expr, v_expr in zip(rem[::2], rem[1::2]):
        if not isinstance(k_expr, _EStr):
            raise ValueError(f"{fn} option names must be string literals")
        k_low = k_expr.value.lower()
        if k_low not in _ALLOWED_OPTIM_KEYS:
            raise ValueError(f"unsupported {fn} option {k_expr.value!r}")
        if k_low in _TOL_OPTIM_KEYS:
            num_v = _const_float(v_expr)
            if num_v is not None and (not math.isfinite(num_v) or num_v <= 0.0 or num_v > 1e-6):
                raise ValueError(f"{fn} tolerance {k_expr.value!r}={num_v} must be in (0, 1e-6]")


def _validate_fsolve_helper(helper_fn: _MFunction, n_seed: int) -> None:
    if not helper_fn.inputs or not helper_fn.outputs:
        raise ValueError(f"fsolve helper {helper_fn.name!r} must declare inputs and an output vector")
    in_vec = helper_fn.inputs[0]
    out_vec = helper_fn.outputs[0]
    read_indices: set[int] = set()
    has_dynamic_in_read = False
    coord_deps: dict[str, set[int]] = {}
    written_out_indices: set[int] = set()
    has_matrix_out = False
    output_coord_deps: set[int] = set()

    def expr_coords(e: Any) -> set[int]:
        nonlocal has_dynamic_in_read
        if isinstance(e, _ECallOrIdx) and not e.cell and isinstance(e.target, _EVar) and e.target.name == in_vec:
            if len(e.args) == 1:
                k_f = _const_float(e.args[0])
                if k_f is not None and k_f.is_integer():
                    k_i = int(k_f)
                    read_indices.add(k_i)
                    return {k_i}
            has_dynamic_in_read = True
            return set(range(1, n_seed + 1))
        if isinstance(e, _EVar):
            return set(coord_deps.get(e.name, set()))
        if isinstance(e, _EUnary):
            return expr_coords(e.expr)
        if isinstance(e, _EBin):
            return expr_coords(e.left) | expr_coords(e.right)
        if isinstance(e, _ECallOrIdx):
            out_c: set[int] = set()
            for a in e.args:
                out_c |= expr_coords(a)
            if not isinstance(e.target, _EVar):
                out_c |= expr_coords(e.target)
            return out_c
        if isinstance(e, _EMatrix):
            return {c for r in e.rows for cell in r for c in expr_coords(cell)}
        return set()

    def walk_h(stmts: tuple[Any, ...]) -> None:
        nonlocal has_matrix_out, output_coord_deps
        for s in stmts:
            if isinstance(s, _SAssign):
                if isinstance(s.lhs, _EVar):
                    if s.lhs.name == out_vec and isinstance(s.rhs, _EMatrix):
                        has_matrix_out = True
                        if len(s.rhs.rows) != n_seed:
                            raise ValueError(
                                f"fsolve helper {helper_fn.name!r} returns {len(s.rhs.rows)} rows for {n_seed} seeds"
                            )
                        for row_t in s.rhs.rows:
                            rc: set[int] = set()
                            for cell in row_t:
                                rc |= expr_coords(cell)
                            if not rc:
                                raise ValueError(
                                    f"fsolve helper {helper_fn.name!r} has an equation independent of solver variables"
                                )
                            output_coord_deps |= rc
                    else:
                        coord_deps[s.lhs.name] = expr_coords(s.rhs)
                elif (
                    isinstance(s.lhs, _ECallOrIdx)
                    and not s.lhs.cell
                    and isinstance(s.lhs.target, _EVar)
                    and s.lhs.target.name == out_vec
                    and len(s.lhs.args) == 1
                ):
                    k_f = _const_float(s.lhs.args[0])
                    rc = expr_coords(s.rhs)
                    if not rc:
                        raise ValueError(
                            f"fsolve helper {helper_fn.name!r} has an equation independent of solver variables"
                        )
                    output_coord_deps |= rc
                    if k_f is not None and k_f.is_integer():
                        k_i = int(k_f)
                        if k_i in written_out_indices:
                            raise ValueError(f"duplicate assignment to {out_vec}({k_i}) in {helper_fn.name!r}")
                        written_out_indices.add(k_i)
                else:
                    _ = expr_coords(s.rhs)
            elif isinstance(s, _SIf):
                for c_e, b_s in s.branches:
                    _ = expr_coords(c_e)
                    walk_h(b_s)
                walk_h(s.else_body)
            elif isinstance(s, (_SFor, _SWhile)):
                walk_h(s.body)

    walk_h(helper_fn.body)
    expected_set = set(range(1, n_seed + 1))
    if not has_dynamic_in_read and read_indices != expected_set:
        raise ValueError(f"fsolve helper {helper_fn.name!r} reads {sorted(read_indices)}, expected 1..{n_seed}")
    if not has_matrix_out and written_out_indices and written_out_indices != expected_set:
        raise ValueError(
            f"fsolve helper {helper_fn.name!r} writes {sorted(written_out_indices)}, expected 1..{n_seed}"
        )
    if output_coord_deps != expected_set:
        raise ValueError(f"fsolve helper {helper_fn.name!r} must constrain every coordinate 1..{n_seed}")


def _load_sibling_function(
    base_dir: Path,
    name: str,
    sources: dict[str, str],
) -> _MFunction | None:
    sib = base_dir / f"{name}.m"
    cached_key: str | None = None
    for cand_k in (str(sib), str(sib.resolve()) if (not sib.is_symlink() and sib.exists()) else ""):
        if cand_k and cand_k in sources:
            cached_key = cand_k
            break
    if cached_key is None:
        if not (sib.exists() or sib.is_symlink()):
            return None
        if sib.is_symlink() or not sib.is_file() or sib.stat().st_size > _MAX_HELPER_BYTES or len(sources) >= 32:
            raise ValueError(f"expected regular sibling helper {sib.name} (32 KiB maximum)")
        cached_key = str(sib.resolve())
        sources[cached_key] = decode_mod(sib.read_bytes())
    toks, clean = _tokenize_matlab(sources[cached_key])
    fns = _MatlabParser(toks, clean).parse_file()
    if len(fns) != 1 or fns[0].name != name or not fns[0].has_end:
        raise ValueError(f"sibling helper {sib.name} must define single function {name} closed by 'end'")
    return fns[0]


def _validate_and_compile(
    path: Path,
    text: str,
    dag: Any,
    sources: dict[str, str] | None = None,
) -> SteadyFileProgram:
    if dag.steady_state_model and getattr(dag, "steady_program", None) is None:
        raise ValueError("cannot combine external and inline steady states")

    ext_sources = sources if sources is not None else {}
    tokens, clean = _tokenize_matlab(text)
    functions = _MatlabParser(tokens, clean).parse_file()
    main = functions[0]
    if main.name != path.stem:
        raise ValueError(f"expected function name {path.stem!r}, got {main.name!r}")

    # Classify signature: v5, v4_legacy, or steadystate2
    is_ss2 = path.stem.endswith("_steadystate2")
    if len(main.outputs) == 3 and len(main.inputs) == 4 and not is_ss2:
        kind = "v5"
        ys_out, params_out, check_out = main.outputs
    elif len(main.outputs) == 2 and len(main.inputs) in (2, 3, 4) and not is_ss2:
        kind = "v4_legacy"
        ys_out, check_out = main.outputs
        params_out = None
    elif len(main.outputs) == 3 and len(main.inputs) == 3:
        kind = "steadystate2"
        ys_out, params_out, check_out = main.outputs
    else:
        raise ValueError(
            f"unsupported steady-state header: outputs={main.outputs}, inputs={main.inputs} in {path.name}"
        )

    # Disallow declared model symbols colliding with formal metadata output/struct names
    formal_meta = {ys_out, check_out, "M_", "options_"}
    if params_out is not None:
        formal_meta.add(params_out)
    formal_meta.update(inp for inp in main.inputs if not inp.startswith("__unused_"))
    if formal_meta.intersection(tuple(dag.parameters) + tuple(dag.variables)):
        raise ValueError("symbol conflicts with steady-state metadata")

    local_fns = {fn.name: fn for fn in functions[1:]}
    if len(local_fns) != len(functions) - 1:
        raise ValueError("duplicate local subfunction name in steady-state file")
    sibling_fns: dict[str, _MFunction] = {}

    endogenous = tuple(v for v in dag.variables if v not in dag.auxiliary_variables)
    parameters = tuple(dag.parameters)
    shocks = tuple(dag.shocks)

    defined: set[str] = set(_BUILTIN_CONSTANTS) | formal_meta
    top_assigned_nonplaceholder: set[str] = set()
    log_converted_endo: set[str] = set()
    modified_params: list[str] = []
    exported_params_idx: set[int] = set()
    has_reflect_param_export = False
    has_full_params_assign = False
    has_reflect_endo_export = False
    has_dynamic_ys_write = False
    ys_written_indices: set[int] = set()
    orig_endo_aliases: set[str] = set()
    nan_vectors: dict[str, tuple[int, set[int]]] = {}
    params_used_as_scratch = False
    vector_solve_dims: dict[str, int] = {}
    vector_solve_reads: dict[str, set[int]] = {}
    vector_solve_dynamic: set[str] = set()
    var_param_deps: dict[str, set[str]] = {p: {p} for p in parameters}
    endo_param_deps: dict[str, set[str]] = {}

    called_builtins = _collect_called_builtins(main.body)
    for lfn in local_fns.values():
        called_builtins |= _collect_called_builtins(lfn.body)
    shadowed_decl = called_builtins & (set(parameters) | set(endogenous) | set(shocks))
    if shadowed_decl:
        raise ValueError(f"declared model symbol {sorted(shadowed_decl)} shadows called builtin function")

    def _expr_param_deps(expr: Any) -> set[str]:
        deps_out: set[str] = set()
        for v in _expr_vars(expr):
            if v in var_param_deps:
                deps_out |= var_param_deps[v]
            elif v in parameters:
                deps_out.add(v)
        return deps_out

    def _validate_solver_call(fn: str, args: tuple[Any, ...], scope_vars: set[str]) -> int | None:
        if len(args) < 2:
            raise ValueError(f"{fn} requires at least (fun, x0)")
        fun_arg, seed_arg = args[0], args[1]
        n_seed: int | None = None
        if isinstance(seed_arg, _EMatrix):
            cells = [cell for r in seed_arg.rows for cell in r]
            if not cells:
                raise ValueError(f"{fn} starting vector cannot be empty")
            for cell in cells:
                c_num = _const_float(cell)
                if c_num is not None:
                    if not math.isfinite(c_num):
                        raise ValueError(f"nonfinite starting value in {fn} seed vector")
                elif not isinstance(cell, _EVar):
                    raise ValueError(f"unsupported expression in {fn} literal seed vector")
            n_seed = len(cells)
        else:
            s_num = _const_float(seed_arg)
            if s_num is not None and not math.isfinite(s_num):
                raise ValueError(f"nonfinite scalar starting value in {fn}")

        if isinstance(fun_arg, _EAnon):
            if len(fun_arg.params) != 1 or fun_arg.params[0] not in _expr_vars(fun_arg.body, frozenset()):
                raise ValueError(f"{fn} anonymous residual must depend on its solver variable")
            u_param = fun_arg.params[0]
            if (
                isinstance(fun_arg.body, _ECallOrIdx)
                and not fun_arg.body.cell
                and isinstance(fun_arg.body.target, _EVar)
            ):
                h_name = fun_arg.body.target.name
                helper_fn = local_fns.get(h_name) or sibling_fns.get(h_name)
                if helper_fn is None and h_name not in _BUILTIN_FUNCS and h_name not in scope_vars:
                    sib = _load_sibling_function(path.parent, h_name, ext_sources)
                    if sib is not None:
                        sibling_fns[h_name] = sib
                        validate_subfunction(sib)
                        helper_fn = sib
                if helper_fn is not None:
                    c_args = fun_arg.body.args
                    if len(c_args) != len(helper_fn.inputs):
                        raise ValueError(f"helper {h_name!r} expects {len(helper_fn.inputs)} inputs, got {len(c_args)}")
                    if not (isinstance(c_args[0], _EVar) and c_args[0].name == u_param):
                        raise ValueError(f"helper {h_name!r} first argument must be solver variable {u_param!r}")
                    seen_ident_args: set[str] = set()
                    for pos_i, ca in enumerate(c_args[1:], 1):
                        if isinstance(ca, _EVar):
                            if ca.name in seen_ident_args:
                                raise ValueError(f"duplicate input {ca.name!r} passed to helper {h_name!r}")
                            seen_ident_args.add(ca.name)
                            if ca.name in helper_fn.inputs and helper_fn.inputs[pos_i] != ca.name:
                                raise ValueError(
                                    f"helper {h_name!r} parameter order disagrees with caller argument {ca.name!r}"
                                )
                    if n_seed is not None and n_seed >= 2:
                        _validate_fsolve_helper(helper_fn, n_seed)
        return n_seed

    def check_expr(
        expr: Any,
        scope_vars: set[str],
        bound_anon: frozenset[str] = frozenset(),
        *,
        allow_log_converted: bool = False,
        in_main: bool = True,
    ) -> None:
        if isinstance(expr, (_ENum, _EStr, _EEnd)):
            return
        if isinstance(expr, _EFuncRef):
            fn = expr.name
            if fn in _EXTERNAL_IO_FUNCS:
                raise SteadyFileUnsupportedError(f"external I/O function {fn!r} is unsupported")
            if fn in _FORBIDDEN_HOST_FUNCS:
                raise ValueError(f"forbidden host function {fn!r} in steady-state file")
            if fn not in _BUILTIN_FUNCS and fn not in local_fns and fn not in sibling_fns:
                sib = _load_sibling_function(path.parent, fn, ext_sources)
                if sib is None:
                    raise ValueError(f"unknown function handle @{fn}")
                sibling_fns[fn] = sib
                validate_subfunction(sib)
            return
        if isinstance(expr, _EVar):
            if expr.name not in scope_vars and expr.name not in bound_anon and expr.name not in _BUILTIN_CONSTANTS:
                raise ValueError(f"unknown or forward reference {expr.name!r}")
            if in_main and not allow_log_converted and expr.name in log_converted_endo and expr.name not in bound_anon:
                raise ValueError(f"log-converted variable {expr.name!r} cannot be used after terminal log conversion")
            if in_main and expr.name in nan_vectors and expr.name not in bound_anon:
                req_n, filled = nan_vectors[expr.name]
                if filled != set(range(1, req_n + 1)):
                    raise ValueError(f"incomplete steady-state residual vector {expr.name!r}")
            return
        if isinstance(expr, _EColon):
            for sub in (expr.start, expr.step, expr.stop):
                if sub is not None:
                    check_expr(sub, scope_vars, bound_anon, in_main=in_main)
            return
        if isinstance(expr, _EUnary):
            check_expr(expr.expr, scope_vars, bound_anon, in_main=in_main)
            return
        if isinstance(expr, _EBin):
            if expr.op == "-" and expr.left == expr.right:
                raise ValueError("tautological zero subtraction in steady-state expression")
            if expr.op in ("<", "<=", ">", ">="):
                if (
                    expr.op == "<"
                    and isinstance(expr.left, _EVar)
                    and expr.left.name == "exitflag"
                    and _const_float(expr.right) == 0.0
                ):
                    raise ValueError("exitflag<0 guard misses non-converged exitflag=0")
                for side in (expr.left, expr.right):
                    c_side = _const_float(side)
                    if c_side is not None and not math.isfinite(c_side):
                        raise ValueError("nonfinite comparison threshold in steady-state guard")
            check_expr(expr.left, scope_vars, bound_anon, in_main=in_main)
            check_expr(expr.right, scope_vars, bound_anon, in_main=in_main)
            return
        if isinstance(expr, _EField):
            check_expr(expr.target, scope_vars, bound_anon, in_main=in_main)
            return
        if isinstance(expr, _EMatrix):
            for row in expr.rows:
                for item in row:
                    c_item = _const_float(item)
                    if c_item is not None and not math.isfinite(c_item):
                        raise ValueError("nonfinite constant in steady-state array literal")
                    check_expr(item, scope_vars, bound_anon, in_main=in_main)
            return
        if isinstance(expr, _EAnon):
            check_expr(expr.body, scope_vars, bound_anon | frozenset(expr.params), in_main=in_main)
            return
        if isinstance(expr, _ECallOrIdx):
            for a in expr.args:
                check_expr(a, scope_vars, bound_anon, in_main=in_main)
            if not expr.cell and isinstance(expr.target, _EVar):
                fn = expr.target.name
                if in_main and fn in vector_solve_dims and fn in scope_vars and fn not in bound_anon:
                    if len(expr.args) == 1:
                        k_sol = _const_float(expr.args[0])
                        if k_sol is not None and k_sol.is_integer():
                            vector_solve_reads.setdefault(fn, set()).add(int(k_sol))
                        else:
                            vector_solve_dynamic.add(fn)
                    else:
                        vector_solve_dynamic.add(fn)
                if fn in scope_vars or fn in bound_anon:
                    return
                if fn in _EXTERNAL_IO_FUNCS:
                    raise SteadyFileUnsupportedError(f"external I/O function {fn!r} is unsupported")
                if fn in _FORBIDDEN_HOST_FUNCS:
                    raise ValueError(f"forbidden host function {fn!r} in steady-state file")
                if fn == "fprintf":
                    _validate_fprintf_call(expr.args)
                    return
                if fn in ("optimset", "optimoptions"):
                    _validate_optim_call(fn, expr.args)
                    return
                if fn in ("fzero", "fsolve", "csolve"):
                    _validate_solver_call(fn, expr.args, scope_vars)
                    return
                if fn in _BUILTIN_FUNCS or fn in local_fns or fn in sibling_fns:
                    return
                sib = _load_sibling_function(path.parent, fn, ext_sources)
                if sib is not None:
                    sibling_fns[fn] = sib
                    validate_subfunction(sib)
                    return
                raise ValueError(f"unknown function or array {fn!r}")
            check_expr(expr.target, scope_vars, bound_anon, in_main=in_main)

    validated_subs: set[str] = set()

    def validate_subfunction(fn_def: _MFunction) -> None:
        if fn_def.name in validated_subs:
            return
        validated_subs.add(fn_def.name)
        sub_scope = set(_BUILTIN_CONSTANTS) | set(fn_def.inputs) | set(fn_def.outputs)

        def walk_sub(stmts: tuple[Any, ...]) -> None:
            for s in stmts:
                if isinstance(s, _SAssign):
                    check_expr(s.rhs, sub_scope, in_main=False)
                    if isinstance(s.lhs, _EVar):
                        sub_scope.add(s.lhs.name)
                    elif isinstance(s.lhs, _ECallOrIdx) and isinstance(s.lhs.target, _EVar):
                        sub_scope.add(s.lhs.target.name)
                        for a in s.lhs.args:
                            check_expr(a, sub_scope, in_main=False)
                elif isinstance(s, _SMultiAssign):
                    check_expr(s.rhs, sub_scope, in_main=False)
                    for tgt in s.targets:
                        if isinstance(tgt, _EVar):
                            sub_scope.add(tgt.name)
                elif isinstance(s, _SExpr):
                    check_expr(s.expr, sub_scope, in_main=False)
                elif isinstance(s, _SIf):
                    for c_e, b_s in s.branches:
                        check_expr(c_e, sub_scope, in_main=False)
                        walk_sub(b_s)
                    walk_sub(s.else_body)
                elif isinstance(s, _SFor):
                    check_expr(s.iterable, sub_scope, in_main=False)
                    sub_scope.add(s.var)
                    walk_sub(s.body)
                elif isinstance(s, _SWhile):
                    check_expr(s.cond, sub_scope, in_main=False)
                    walk_sub(s.body)
                elif isinstance(s, _SSwitch):
                    check_expr(s.expr, sub_scope, in_main=False)
                    for c_e, b_s in s.cases:
                        check_expr(c_e, sub_scope, in_main=False)
                        walk_sub(b_s)
                    walk_sub(s.otherwise_body)
                elif isinstance(s, _STry):
                    walk_sub(s.try_body)
                    if s.catch_var:
                        sub_scope.add(s.catch_var)
                    walk_sub(s.catch_body)

        walk_sub(fn_def.body)

    for sub_fn in local_fns.values():
        validate_subfunction(sub_fn)

    def _is_direct_param_read(expr: Any) -> int | None:
        """If ``expr`` is ``params(k)`` or ``M_.params(k)`` with literal int ``k``, return ``k``."""
        if not isinstance(expr, _ECallOrIdx) or expr.cell or len(expr.args) != 1:
            return None
        if not isinstance(expr.args[0], _ENum) or not float(expr.args[0].value).is_integer():
            return None
        k = int(expr.args[0].value)
        if params_out and isinstance(expr.target, _EVar) and expr.target.name == params_out:
            return k
        if (
            isinstance(expr.target, _EField)
            and isinstance(expr.target.target, _EVar)
            and expr.target.target.name == "M_"
            and expr.target.field == "params"
        ):
            return k
        return None

    def _is_m_orig_endo_nbr(expr: Any) -> bool:
        return (
            isinstance(expr, _EField)
            and isinstance(expr.target, _EVar)
            and expr.target.name == "M_"
            and expr.field == "orig_endo_nbr"
        )

    def _is_valid_endo_loop_stop(stop_expr: Any) -> bool:
        if _is_m_orig_endo_nbr(stop_expr):
            return True
        if isinstance(stop_expr, _EVar) and stop_expr.name in orig_endo_aliases:
            return True
        if isinstance(stop_expr, _ENum) and int(stop_expr.value) == len(endogenous):
            return True
        return False

    def _is_nan_alloc(expr: Any) -> tuple[int | None, int | None] | None:
        if (
            isinstance(expr, _ECallOrIdx)
            and not expr.cell
            and isinstance(expr.target, _EVar)
            and expr.target.name in ("NaN", "nan")
        ):
            if len(expr.args) == 2:
                r_c = _const_float(expr.args[0])
                c_c = _const_float(expr.args[1])
                r_i = int(r_c) if (r_c is not None and math.isfinite(r_c) and r_c.is_integer()) else None
                c_i = int(c_c) if (c_c is not None and math.isfinite(c_c) and c_c.is_integer()) else None
                return (r_i, c_i)
            if len(expr.args) == 1:
                r_c = _const_float(expr.args[0])
                r_i = int(r_c) if (r_c is not None and math.isfinite(r_c) and r_c.is_integer()) else None
                return (r_i, r_i)
        return None

    def _validate_if_semantics(st_if: _SIf, pre_defined: set[str]) -> None:
        # 1. License-paired csolve / fsolve branch agreement
        cond0 = st_if.branches[0][0]
        if (
            len(st_if.branches) == 1
            and st_if.else_body
            and "user_has_matlab_license" in {
                e.target.name
                for e in [cond0.expr if isinstance(cond0, _EUnary) else cond0]
                if isinstance(e, _ECallOrIdx) and isinstance(e.target, _EVar)
            }
        ):
            def _extract_solver(block: tuple[Any, ...]) -> tuple[str | None, Any, Any] | None:
                for b_st in block:
                    if isinstance(b_st, _SMultiAssign) and isinstance(b_st.rhs, _ECallOrIdx) and isinstance(b_st.rhs.target, _EVar):
                        if b_st.rhs.target.name in ("csolve", "fsolve") and len(b_st.rhs.args) >= 2:
                            t0 = b_st.targets[0].name if (b_st.targets and isinstance(b_st.targets[0], _EVar)) else None
                            return (t0, b_st.rhs.args[0], b_st.rhs.args[1])
                    if isinstance(b_st, _SAssign) and isinstance(b_st.lhs, _EVar) and isinstance(b_st.rhs, _ECallOrIdx) and isinstance(b_st.rhs.target, _EVar):
                        if b_st.rhs.target.name in ("csolve", "fsolve") and len(b_st.rhs.args) >= 2:
                            return (b_st.lhs.name, b_st.rhs.args[0], b_st.rhs.args[1])
                return None

            s_if = _extract_solver(st_if.branches[0][1])
            s_el = _extract_solver(st_if.else_body)
            if s_if is None or s_el is None or s_if != s_el:
                raise ValueError("licensed and unlicensed solver branches must agree on output, equation, and seed")
            # Validate exitflag normalization inside csolve branch if present
            for b_st in st_if.branches[0][1]:
                if isinstance(b_st, _SIf) and b_st.branches and b_st.else_body:
                    c_sub = b_st.branches[0][0]
                    if (
                        isinstance(c_sub, _EBin)
                        and c_sub.op == "=="
                        and isinstance(c_sub.left, _EVar)
                        and c_sub.left.name == "exitflag"
                        and _const_float(c_sub.right) == 0.0
                    ):
                        ok_neg = any(
                            isinstance(es, _SAssign)
                            and isinstance(es.lhs, _EVar)
                            and es.lhs.name == "exitflag"
                            and (_const_float(es.rhs) or 0.0) < 0.0
                            for es in b_st.else_body
                        )
                        if not ok_neg:
                            raise ValueError("csolve status normalization else branch must assign negative exitflag")

        # 2. Failure-return branch checks
        if_assigned_vars = {
            bs.lhs.name
            for _, b_body in st_if.branches
            for bs in b_body
            if isinstance(bs, _SAssign) and isinstance(bs.lhs, _EVar)
        }
        all_branches: list[tuple[Any | None, tuple[Any, ...]]] = list(st_if.branches)
        if st_if.else_body:
            all_branches.append((None, st_if.else_body))
        for br_cond, br_body in all_branches:
            has_nonzero_check = any(
                isinstance(bs, _SAssign)
                and isinstance(bs.lhs, _EVar)
                and bs.lhs.name in {"check", check_out}
                and (_const_float(bs.rhs) or 0.0) != 0.0
                for bs in br_body
            )
            if has_nonzero_check and not _block_returns(br_body):
                raise ValueError("steady-state guard branch sets check=1 without returning")
            if _block_returns(br_body):
                for bs in br_body:
                    if (
                        isinstance(bs, _SAssign)
                        and isinstance(bs.lhs, _EVar)
                        and bs.lhs.name in {"check", check_out}
                        and _const_float(bs.rhs) == 0.0
                    ):
                        raise ValueError("early failure return cannot set check=0")
                    if (
                        br_cond is None
                        and isinstance(bs, _SAssign)
                        and isinstance(bs.lhs, _EVar)
                        and isinstance(bs.rhs, _EVar)
                        and bs.rhs.name in ("NaN", "nan")
                        and bs.lhs.name not in (pre_defined | if_assigned_vars)
                    ):
                        raise ValueError(f"failure branch poisons undeclared variable {bs.lhs.name!r}")
                # Reject inverted residual failure test: if max(abs(err) < tol) check=1; return;
                if br_cond is not None:
                    inv_abs_lt = False
                    if (
                        isinstance(br_cond, _ECallOrIdx)
                        and isinstance(br_cond.target, _EVar)
                        and br_cond.target.name in ("max", "any")
                        and len(br_cond.args) == 1
                        and isinstance(br_cond.args[0], _EBin)
                        and br_cond.args[0].op in ("<", "<=")
                        and isinstance(br_cond.args[0].left, _ECallOrIdx)
                        and isinstance(br_cond.args[0].left.target, _EVar)
                        and br_cond.args[0].left.target.name == "abs"
                    ):
                        inv_abs_lt = True
                    elif (
                        isinstance(br_cond, _EBin)
                        and br_cond.op in ("<", "<=")
                        and isinstance(br_cond.left, _ECallOrIdx)
                        and isinstance(br_cond.left.target, _EVar)
                        and br_cond.left.target.name in ("abs", "max")
                    ):
                        inv_abs_lt = True
                    has_check1 = any(
                        isinstance(bs, _SAssign)
                        and isinstance(bs.lhs, _EVar)
                        and bs.lhs.name in {"check", check_out}
                        and (_const_float(bs.rhs) or 0.0) != 0.0
                        for bs in br_body
                    )
                    if inv_abs_lt and has_check1:
                        raise ValueError("residual guard cannot trigger check=1 on abs(...) < tolerance")

    def walk_main(stmts: tuple[Any, ...], depth: int, loop_stop: Any | None = None) -> None:
        nonlocal has_reflect_param_export, has_full_params_assign
        nonlocal has_reflect_endo_export, has_dynamic_ys_write, params_used_as_scratch

        for st in stmts:
            if isinstance(st, _SGlobal):
                defined.update(st.names)
                continue

            if isinstance(st, _SReflectParamImport):
                check_expr(st.idx_expr, defined)
                defined.update(parameters)
                for p_nm in parameters:
                    var_param_deps.setdefault(p_nm, {p_nm})
                continue

            if isinstance(st, _SReflectParamExport):
                if params_used_as_scratch:
                    raise ValueError("params vector was overwritten as scratch array before parameter export loop")
                check_expr(st.idx_expr, defined)
                has_reflect_param_export = True
                continue

            if isinstance(st, _SReflectEndoExport):
                check_expr(st.idx_expr, defined, allow_log_converted=True)
                if kind == "v5" and loop_stop is not None and not _is_valid_endo_loop_stop(loop_stop):
                    raise ValueError("v5 steady-state export loop must iterate over M_.orig_endo_nbr")
                if st.name_expr is not None:
                    missing_endo = [v for v in endogenous if v not in defined]
                    if missing_endo:
                        raise ValueError(f"unassigned steady states {missing_endo}")
                    for v_nm in endogenous:
                        endo_param_deps[v_nm] = set(var_param_deps.get(v_nm, set()))
                else:
                    assigned_endo = [v for v in endogenous if v in top_assigned_nonplaceholder]
                    if assigned_endo:
                        raise ValueError(
                            f"endogenous variables {assigned_endo} assigned before constant zero ys export"
                        )
                has_reflect_endo_export = True
                continue

            if isinstance(st, _SReflectInstrumentImport):
                check_expr(st.idx_expr, defined)
                defined.update(endogenous)
                continue

            if isinstance(st, _SAssign):
                is_direct_ys_export = (
                    isinstance(st.lhs, _ECallOrIdx)
                    and not st.lhs.cell
                    and isinstance(st.lhs.target, _EVar)
                    and st.lhs.target.name == ys_out
                )
                is_terminal_log = (
                    depth == 0
                    and isinstance(st.lhs, _EVar)
                    and st.lhs.name in endogenous
                    and st.lhs.name in top_assigned_nonplaceholder
                    and st.lhs.name not in log_converted_endo
                    and isinstance(st.rhs, _ECallOrIdx)
                    and not st.rhs.cell
                    and isinstance(st.rhs.target, _EVar)
                    and st.rhs.target.name == "log"
                    and len(st.rhs.args) == 1
                    and isinstance(st.rhs.args[0], _EVar)
                    and st.rhs.args[0].name == st.lhs.name
                )
                check_expr(st.rhs, defined, allow_log_converted=is_direct_ys_export)
                rhs_pdeps = _expr_param_deps(st.rhs)
                if isinstance(st.lhs, _EVar):
                    lhs_name = st.lhs.name
                    if lhs_name in called_builtins:
                        raise ValueError(f"assignment to {lhs_name!r} shadows called builtin function")
                    if depth == 0 and lhs_name in {"check", check_out}:
                        c_chk = _const_float(st.rhs)
                        if c_chk is not None and c_chk != 0.0:
                            raise ValueError("unconditional non-zero check assignment at top level")

                    nan_dims = _is_nan_alloc(st.rhs)
                    if nan_dims is not None:
                        r_n, c_n = nan_dims
                        if lhs_name in parameters or lhs_name in endogenous:
                            raise ValueError(f"cannot allocate NaN vector on model symbol {lhs_name!r}")
                        if lhs_name == params_out:
                            if r_n is not None and (c_n != 1 or r_n != len(parameters)):
                                params_used_as_scratch = True
                        elif lhs_name != ys_out:
                            if r_n is not None or c_n is not None:
                                if c_n != 1 or r_n is None or not (1 <= r_n <= 64):
                                    raise ValueError("local NaN residual vector must have shape (1..64, 1)")
                                nan_vectors[lhs_name] = (r_n, set())

                    if (
                        isinstance(st.rhs, _ECallOrIdx)
                        and not st.rhs.cell
                        and isinstance(st.rhs.target, _EVar)
                        and st.rhs.target.name in ("fsolve", "csolve")
                    ):
                        n_sd = _validate_solver_call(st.rhs.target.name, st.rhs.args, defined)
                        if n_sd is not None and n_sd >= 2:
                            vector_solve_dims[lhs_name] = n_sd

                    if _is_m_orig_endo_nbr(st.rhs):
                        orig_endo_aliases.add(lhs_name)
                    k_read = _is_direct_param_read(st.rhs)
                    if k_read is not None and lhs_name in parameters:
                        if k_read < 1 or k_read > len(parameters) or parameters[k_read - 1] != lhs_name:
                            raise ValueError(
                                f"parameter import {lhs_name}=params({k_read}) disagrees with declared order"
                            )
                        var_param_deps[lhs_name] = {lhs_name}
                    elif lhs_name in parameters and not _is_placeholder_init(st.rhs):
                        modified_params.append(lhs_name)
                        var_param_deps[lhs_name] = rhs_pdeps
                    else:
                        var_param_deps[lhs_name] = rhs_pdeps

                    if lhs_name == ys_out:
                        has_dynamic_ys_write = True
                    elif params_out and lhs_name == params_out:
                        if exported_params_idx:
                            raise ValueError("params vector overwritten after indexed parameter assignments")
                        has_full_params_assign = True

                    if (
                        depth == 0
                        and lhs_name in top_assigned_nonplaceholder
                        and lhs_name not in {"check", check_out, ys_out, params_out or "", "options", "solv_options", "exitflag", "fval", "rc"}
                    ):
                        if is_terminal_log:
                            log_converted_endo.add(lhs_name)
                        else:
                            raise ValueError(f"duplicate unconditional steady-state assignment to {lhs_name!r}")

                    defined.add(lhs_name)
                    if depth == 0 and not _is_placeholder_init(st.rhs):
                        top_assigned_nonplaceholder.add(lhs_name)
                elif isinstance(st.lhs, _ECallOrIdx) and not st.lhs.cell:
                    for a in st.lhs.args:
                        check_expr(a, defined)
                    # Check ys(k) = rhs
                    if isinstance(st.lhs.target, _EVar) and st.lhs.target.name == ys_out:
                        if len(st.lhs.args) == 1 and isinstance(st.lhs.args[0], _ENum) and float(st.lhs.args[0].value).is_integer():
                            k_ys = int(st.lhs.args[0].value)
                            if k_ys < 1 or k_ys > len(endogenous):
                                raise ValueError(f"ys({k_ys}) index out of declared endogenous range 1..{len(endogenous)}")
                            expected_var = endogenous[k_ys - 1]
                            if (
                                isinstance(st.rhs, _EVar)
                                and st.rhs.name != expected_var
                                and expected_var in defined
                                and (st.rhs.name in parameters or st.rhs.name in endogenous)
                            ):
                                raise ValueError(
                                    f"output write ys({k_ys})={st.rhs.name} disagrees with declared variable {expected_var!r}"
                                )
                            ys_written_indices.add(k_ys)
                            endo_param_deps[expected_var] = rhs_pdeps
                        else:
                            has_dynamic_ys_write = True
                            if (
                                len(st.lhs.args) == 1
                                and isinstance(st.lhs.args[0], _ECallOrIdx)
                                and isinstance(st.lhs.args[0].target, _EVar)
                                and st.lhs.args[0].target.name in ("strmatch", "strcmp", "strcmpi")
                                and st.lhs.args[0].args
                                and isinstance(st.lhs.args[0].args[0], _EStr)
                            ):
                                v_str = st.lhs.args[0].args[0].value.strip()
                                if v_str in endogenous:
                                    endo_param_deps[v_str] = rhs_pdeps
                    # Check params(k) = rhs or M_.params(k) = rhs
                    elif (
                        (params_out and isinstance(st.lhs.target, _EVar) and st.lhs.target.name == params_out)
                        or (
                            isinstance(st.lhs.target, _EField)
                            and isinstance(st.lhs.target.target, _EVar)
                            and st.lhs.target.target.name == "M_"
                            and st.lhs.target.field == "params"
                        )
                    ):
                        if len(st.lhs.args) == 1 and isinstance(st.lhs.args[0], _ENum) and float(st.lhs.args[0].value).is_integer():
                            k_p = int(st.lhs.args[0].value)
                            if k_p < 1 or k_p > len(parameters):
                                raise ValueError(f"params({k_p}) index out of declared parameter range")
                            exported_params_idx.add(k_p)
                            p_target = parameters[k_p - 1]
                            if isinstance(st.rhs, _EVar) and st.rhs.name in parameters and st.rhs.name != p_target:
                                raise ValueError(
                                    f"output write params({k_p})={st.rhs.name} disagrees with declared parameter {p_target!r}"
                                )
                            if not (isinstance(st.rhs, _EVar) and st.rhs.name == p_target):
                                modified_params.append(p_target)
                                var_param_deps[p_target] = rhs_pdeps
                        else:
                            has_reflect_param_export = True
                    elif isinstance(st.lhs.target, _EVar):
                        arr_nm = st.lhs.target.name
                        if arr_nm not in defined:
                            raise ValueError(f"indexed assignment to uninitialized array {arr_nm!r}")
                        if arr_nm in parameters or arr_nm in endogenous or arr_nm in called_builtins:
                            raise ValueError(f"cannot index scalar symbol {arr_nm!r} on LHS")
                        if arr_nm in nan_vectors and len(st.lhs.args) == 1:
                            k_nv = _const_float(st.lhs.args[0])
                            if k_nv is not None and k_nv.is_integer():
                                req_n, filled_s = nan_vectors[arr_nm]
                                k_i = int(k_nv)
                                if not (1 <= k_i <= req_n) or k_i in filled_s:
                                    raise ValueError(f"out-of-bounds or duplicate assignment to {arr_nm}({k_i})")
                                filled_s.add(k_i)
                        var_param_deps[arr_nm] = var_param_deps.get(arr_nm, set()) | rhs_pdeps
                continue

            if isinstance(st, _SMultiAssign):
                check_expr(st.rhs, defined)
                rhs_pdeps = _expr_param_deps(st.rhs)
                n_sd_multi: int | None = None
                if (
                    isinstance(st.rhs, _ECallOrIdx)
                    and not st.rhs.cell
                    and isinstance(st.rhs.target, _EVar)
                    and st.rhs.target.name in ("fsolve", "csolve")
                ):
                    n_sd_multi = _validate_solver_call(st.rhs.target.name, st.rhs.args, defined)
                for pos_t, tgt in enumerate(st.targets):
                    if isinstance(tgt, _EVar):
                        if tgt.name in called_builtins:
                            raise ValueError(f"assignment to {tgt.name!r} shadows called builtin function")
                        if pos_t == 0 and n_sd_multi is not None and n_sd_multi >= 2:
                            vector_solve_dims[tgt.name] = n_sd_multi
                        if tgt.name in parameters:
                            modified_params.append(tgt.name)
                        var_param_deps[tgt.name] = set(rhs_pdeps)
                        defined.add(tgt.name)
                        if depth == 0:
                            top_assigned_nonplaceholder.add(tgt.name)
                    elif tgt is not None:
                        check_expr(tgt, defined)
                continue

            if isinstance(st, _SExpr):
                check_expr(st.expr, defined)
                continue

            if isinstance(st, _SIf):
                _validate_if_semantics(st, defined)
                fallthrough_defs: list[set[str]] = []
                fallthrough_ys: list[set[int]] = []
                snap = set(defined)
                snap_ys = set(ys_written_indices)
                for c_e, b_s in st.branches:
                    check_expr(c_e, snap)
                    defined.clear()
                    defined.update(snap)
                    ys_written_indices.clear()
                    ys_written_indices.update(snap_ys)
                    walk_main(b_s, depth + 1, loop_stop)
                    if not _block_returns(b_s):
                        fallthrough_defs.append(set(defined))
                        fallthrough_ys.append(set(ys_written_indices))
                if st.else_body:
                    defined.clear()
                    defined.update(snap)
                    ys_written_indices.clear()
                    ys_written_indices.update(snap_ys)
                    walk_main(st.else_body, depth + 1, loop_stop)
                    if not _block_returns(st.else_body):
                        fallthrough_defs.append(set(defined))
                        fallthrough_ys.append(set(ys_written_indices))
                else:
                    fallthrough_defs.append(set(snap))
                    fallthrough_ys.append(set(snap_ys))
                defined.clear()
                ys_written_indices.clear()
                if fallthrough_defs:
                    inter = set(fallthrough_defs[0])
                    for d_set in fallthrough_defs[1:]:
                        inter &= d_set
                    defined.update(inter)
                    inter_ys = set(fallthrough_ys[0])
                    for y_set in fallthrough_ys[1:]:
                        inter_ys &= y_set
                    ys_written_indices.update(inter_ys)
                else:
                    defined.update(snap)
                    ys_written_indices.update(snap_ys)
                continue

            if isinstance(st, _SFor):
                check_expr(st.iterable, defined)
                defined.add(st.var)
                stop_e = st.iterable.stop if isinstance(st.iterable, _EColon) else None
                walk_main(st.body, depth + 1, stop_e)
                continue

            if isinstance(st, _SWhile):
                check_expr(st.cond, defined)
                walk_main(st.body, depth + 1, loop_stop)
                continue

            if isinstance(st, _SSwitch):
                check_expr(st.expr, defined)
                for c_e, b_s in st.cases:
                    check_expr(c_e, defined)
                    walk_main(b_s, depth + 1, loop_stop)
                walk_main(st.otherwise_body, depth + 1, loop_stop)
                continue

            if isinstance(st, _STry):
                walk_main(st.try_body, depth + 1, loop_stop)
                if st.catch_var:
                    defined.add(st.catch_var)
                walk_main(st.catch_body, depth + 1, loop_stop)
                continue

    walk_main(main.body, depth=0)

    # Verify every coordinate of multi-dimensional fsolve/csolve solutions was unpacked
    for sol_var, n_dim in vector_solve_dims.items():
        if sol_var not in vector_solve_dynamic:
            reads = vector_solve_reads.get(sol_var, set())
            if reads != set(range(1, n_dim + 1)):
                raise ValueError(f"vector solver output {sol_var!r} unpacked {sorted(reads)}, expected 1..{n_dim}")

    # Verify all endogenous variables are written to ys
    if not has_reflect_endo_export and not has_dynamic_ys_write:
        expected_indices = set(range(1, len(endogenous) + 1))
        if ys_written_indices != expected_indices:
            missing_vars = [endogenous[i - 1] for i in sorted(expected_indices - ys_written_indices)]
            raise ValueError(f"unassigned steady states {missing_vars}")

    # Verify any scalar-assigned declared parameters are exported back to params / M_.params
    unique_modified = tuple(dict.fromkeys(modified_params))
    if unique_modified and not has_reflect_param_export:
        for p_mod in unique_modified:
            p_idx = parameters.index(p_mod) + 1
            if p_idx not in exported_params_idx:
                raise ValueError(
                    f"computed parameter {p_mod!r} was not exported to params({p_idx})"
                )

    symbol_deps: dict[str, frozenset[str]] = {}
    for p_cal in unique_modified:
        symbol_deps[p_cal] = frozenset(var_param_deps.get(p_cal, set()))
    for v_end in endogenous:
        symbol_deps[v_end] = frozenset(endo_param_deps.get(v_end, var_param_deps.get(v_end, set())))

    return SteadyFileProgram(
        path=path,
        kind=kind,
        main=main,
        local_functions=local_fns,
        sibling_functions=sibling_fns,
        parameters=parameters,
        endogenous=endogenous,
        shocks=shocks,
        calibrated_parameters=unique_modified,
        ys_out_name=ys_out,
        params_out_name=params_out,
        check_out_name=check_out,
        symbol_param_deps=symbol_deps,
    )


def compile_steady_file(
    path: Path,
    text: str,
    dag: Any,
    sources: dict[str, str] | None = None,
) -> SteadyFileProgram:
    """Compile a companion ``*_steadystate[2].m`` source into a ``SteadyFileProgram``."""
    return _validate_and_compile(path, text, dag, sources)


def attach(dag: Any, sidecar: tuple[Any, ...]) -> SteadyFileProgram:
    path, text, *extra = sidecar
    sources = extra[0] if extra else {}
    try:
        program = compile_steady_file(Path(path), text, dag, sources)
    except SteadyFileUnsupportedError as exc:
        raise SteadyFileUnsupportedError(f"Unsupported external steady state {Path(path).name}: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Unsupported external steady state {Path(path).name}: {exc}") from exc
    dag.steady_program = program
    dag.steady_state_model = program.placeholder_defs()
    return program

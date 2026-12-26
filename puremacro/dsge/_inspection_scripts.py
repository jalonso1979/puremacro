"""Locate opaque host statements in an inspection. No evaluation or substitution."""
from __future__ import annotations

import re
from typing import Any

from ._parser import DynareParseError, ParsedModelDAG, Parser, Token, _DIAGNOSTICS

_OPEN = {"LPAREN": "RPAREN", "LBRACKET": "RBRACKET", "LBRACE": "RBRACE"}
_CLOSE = frozenset(_OPEN.values())
_CONTROLS = {"if", "for", "while", "parfor", "switch", "try", "verbatim"}
_MODEL_BLOCKS = {"model", "initval", "histval", "endval", "shocks", "steady_state_model",
                 "estimated_params", "estimated_params_init", "estimated_params_bounds",
                 "optim_weights", "osr_params_bounds", "shock_groups", "hetagent_block"}
_COMMANDS = _DIAGNOSTICS | {"estimation", "method_of_moments", "set_param_value"}
_HOST = {"LBRACKET", "LBRACE", "TRANSPOSE", "COLON", "STRING", "AT",
         "TILDE", "AMP", "BAR", "BACKSLASH"}
_BINARY_TAIL_OPS = frozenset({
    "PLUS", "MINUS", "STAR", "SLASH", "CARET", "ASSIGN", "COMMA", "DOT",
    "AMP", "BAR", "LESS", "GREATER", "EQUAL", "NOT_EQUAL", "LESS_EQUAL", "GREATER_EQUAL",
})
_COMMAND_FORM_HEADS = frozenset({
    "disp", "title", "xlabel", "ylabel", "zlabel", "sgtitle", "legend",
    "subplot", "xlim", "ylim", "set", "save", "saveas", "load", "print",
    "figure", "hold", "warning", "format", "diary", "close", "clear",
    "clearvars", "clc", "clf", "cd", "addpath", "rmpath", "delete",
    "mkdir", "echo", "type", "shg", "drawnow",
})


def _continuation(tokens: list[Token], i: int) -> bool:
    """Three adjacent dots at the end of a line with a following expression."""
    return (i + 3 < len(tokens)
            and all(t.type == "DOT" and t.line == tokens[i].line and t.col == tokens[i].col + n
                    for n, t in enumerate(tokens[i:i+3]))
            and tokens[i+3].line > tokens[i].line and tokens[i+3].type != "EOF")


def _host_token(tokens: list[Token], i: int) -> bool:
    """Evidence of host syntax at a top-level assignment's first parse error."""
    token = tokens[i]
    if token.type == "DOT":
        return (_continuation(tokens, i) or tokens[i+1].type in {
            "IDENT", "KEYWORD", "LPAREN", "TRANSPOSE", "STAR", "SLASH", "CARET"})
    if token.type == "LPAREN":
        return str(tokens[i-1].value).lower() in {"nan", "inf"}
    if token.type == "IDENT":
        # Date suffix on a literal year in a dseries expression.
        year = tokens[i-1]
        return (year.type == "NUMBER" and isinstance(year.value, int)
                and year.line == token.line and year.col + len(str(year.value)) == token.col
                and re.fullmatch(r"Y|Q[1-4]|M(?:[1-9]|1[0-2])", token.value) is not None)
    return token.type in _HOST


def _line_boundary(tokens: list[Token], start: int, end: int) -> bool:
    """Common host calls and command forms that end at an uncontinued line."""
    head = tokens[start]
    last = tokens[end - 1]
    if last.type in _BINARY_TAIL_OPS:
        return False
    if last.type in {"RPAREN", "RBRACKET", "RBRACE", "TRANSPOSE"}:
        return True
    if head.type != "IDENT":
        return False
    # Strict single-argument MATLAB axis/grid/box toggles
    if head.value == "axis":
        return (
            end == start + 2
            and tokens[start + 1].type == "IDENT"
            and tokens[start + 1].value in {"tight", "equal", "auto", "off", "on", "square", "normal"}
        )
    if head.value in {"box", "grid"}:
        return (
            end == start + 2
            and tokens[start + 1].type == "IDENT"
            and tokens[start + 1].value in {"on", "off", "minor"}
        )
    # Unsemicoloned literal string or numeric scalar assignment to undeclared variable
    if end == start + 3 and tokens[start + 1].type == "ASSIGN" and tokens[start + 2].type in {"STRING", "NUMBER"}:
        return True
    if (
        end == start + 4
        and tokens[start + 1].type == "ASSIGN"
        and tokens[start + 2].type in {"PLUS", "MINUS"}
        and tokens[start + 3].type == "NUMBER"
    ):
        return True
    # Bare workspace variable echo on its own line (e.g. 'R' or 'tic' or 'clc')
    if end == start + 1:
        return True
    # Command-form MATLAB statements without parentheses or trailing semicolon
    if head.value in _COMMAND_FORM_HEADS and not any(t.type == "ASSIGN" for t in tokens[start:end]):
        return all(
            t.type in {"IDENT", "KEYWORD", "STRING", "NUMBER", "DOT", "MINUS", "SLASH", "COLON"}
            for t in tokens[start + 1 : end]
        )
    # Unassigned struct / workspace display line (no '=' on the line)
    if not any(t.type == "ASSIGN" for t in tokens[start:end]) and any(
        t.type == "DOT" for t in tokens[start + 1 : end]
    ):
        return last.type in {"IDENT", "KEYWORD", "NUMBER", "STRING"}
    return False


def _script_end(tokens: list[Token], start: int) -> int:
    """Find the first safe boundary, preserving matrix rows and indexing end."""
    head = tokens[start]
    if head.value == "verbatim" and tokens[start+1].type != "SEMI":
        raise DynareParseError("Missing semicolon after verbatim", head.line, head.col)
    groups: list[str] = []
    controls = 0
    for i in range(start, len(tokens)):
        token = tokens[i]
        kind = token.type
        if (i > start and not groups and not controls
                and (kind == "EOF" or token.line > tokens[i-1].line)):
            # The host language also accepts implicitly terminated lines.
            # Do not absorb a later command into an unterminated statement.
            if kind in {"KEYWORD", "IDENT", "LBRACKET", "EOF"} and _line_boundary(tokens, start, i):
                return i
            if kind != "SEMI" and not (i - start >= 3 and _continuation(tokens, i-3)):
                raise DynareParseError("Expected a semicolon after the host statement",
                                       head.line, head.col)
        if kind == "EOF":
            break
        if kind == "STRING" and "\n" in token.value:
            raise DynareParseError("Ambiguous multiline host string", token.line, token.col)
        if (kind == "DOT" and i + 2 < len(tokens) and tokens[i+1].type == tokens[i+2].type == "DOT"
                and not _continuation(tokens, i)):
            raise DynareParseError("Ambiguous host continuation", token.line, token.col)
        if kind in _OPEN:
            groups.append(_OPEN[kind])
        elif kind in _CLOSE:
            if not groups or groups.pop() != kind:
                raise DynareParseError("Mismatched host delimiter", token.line, token.col)
        elif kind == "SEMI":
            if groups and groups[-1] == "RPAREN":
                raise DynareParseError("Unexpected semicolon in host parentheses", token.line, token.col)
            if not groups and not controls:
                return i + 1
        elif not groups and (i == start or tokens[i-1].type != "DOT"):
            if kind == "IDENT" and token.value in {"function", "classdef"}:
                raise DynareParseError("Cannot delimit a host definition", token.line, token.col)
            if (controls and kind == "KEYWORD" and token.value == "model"
                    and tokens[i+1].type in {"LPAREN", "SEMI"}):
                raise DynareParseError("Ambiguous model block in host code", token.line, token.col)
            if (controls and kind == "KEYWORD" and token.value in (_MODEL_BLOCKS - {"model"})
                    and tokens[i+1].type in {"LPAREN", "SEMI"}):
                controls += 1
                continue
            command = kind == "KEYWORD" or (kind == "IDENT" and token.value in _COMMANDS)
            if (i > start and not controls and command
                    and tokens[i-1].type in {"RPAREN", "RBRACKET", "RBRACE", "TRANSPOSE", "IDENT"}):
                raise DynareParseError("Missing boundary before a model command", token.line, token.col)
            if kind in {"IDENT", "KEYWORD"} and token.value in _CONTROLS and (i == start or controls):
                controls += 1
            elif kind == "KEYWORD" and token.value == "end" and controls:
                controls -= 1
                if not controls:
                    following = tokens[i+1]
                    if head.value == "verbatim" and following.type != "SEMI":
                        raise DynareParseError("Expected end; for verbatim", token.line, token.col)
                    if following.type in {"SEMI", "COMMA"}:
                        return i + 2
                    if following.type == "EOF" or following.line > token.line:
                        return i + 1
                    raise DynareParseError("Ambiguous end of host block", token.line, token.col)
    raise DynareParseError("Unclosed host statement or block", head.line, head.col)


class InspectionParser(Parser):
    """Inventory complete statements after host code, without accepting it."""

    def __init__(self, tokens: list[Token], expanded: str):
        super().__init__(tokens, raw_text=expanded, collect_only=True)
        self.host_tokens = bytearray(len(tokens))

    def _parse_calibration_assignment(self) -> dict[str, Any]:
        start = self.pos
        try:
            return super()._parse_calibration_assignment()
        except DynareParseError as exc:
            # Allow unsemicoloned host echo assignments (e.g. 'rf1 = 100*(r - 1)\n')
            # only for undeclared workspace variables when terminated by a newline/EOF.
            if (
                type(exc) is DynareParseError
                and self.tokens[start].value not in self.parameters
                and self.pos > start + 2
                and (
                    self.tokens[self.pos].type == "EOF"
                    or self.tokens[self.pos].line > self.tokens[self.pos - 1].line
                )
                and "Expected SEMI" in exc.message
            ):
                self.host_tokens[start : self.pos] = bytes([1]) * (self.pos - start)
                self._skipped = True
                return {"host_syntax": True}
            # Catch only the expression grammar at a host-only token.
            # Declared parameter and numerical syntax errors stay fatal.
            if (type(exc) is not DynareParseError or not _host_token(self.tokens, self.pos)
                    or self.tokens[start].value in self.parameters):
                raise
            self.pos = start
            self._skip_unrecognised_statement()
            return {"host_syntax": True}

    def _skip_unrecognised_statement(self) -> None:
        stop = _script_end(self.tokens, self.pos)
        self.host_tokens[self.pos:stop] = bytes([1]) * (stop - self.pos)
        self._skipped = True
        self.pos = stop

    def _record_statement(self, start: int, category: str, **metadata: Any) -> None:
        if category == "external/script statement" and (
                self.tokens[start].value in _CONTROLS
                or any(t.type == "TRANSPOSE" for t in self.tokens[start:self.pos])):
            metadata["host_syntax"] = True
        super()._record_statement(start, category, **metadata)

    def parse(self) -> ParsedModelDAG:
        dag = super().parse()
        for i, token in enumerate(self.tokens):
            if token.type == "TRANSPOSE" and not self.host_tokens[i]:
                raise DynareParseError("Transpose outside a host statement", token.line, token.col)
        return dag

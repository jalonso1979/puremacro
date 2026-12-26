"""Declarative inputs for matched_irfs. No workspace or host interpreter.

A CSV reference captures its source, slice and arithmetic at the point of
declaration. No data file is opened until the caller supplies a data root.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, replace
import hashlib
import io
import math
import re

import numpy as np

from ._ordered_datafile import _resolve_datafile


@dataclass(frozen=True)
class _Column:
    source: str
    first: int
    last: int
    index: int | None
    multiplier: float
    reciprocal: bool


@dataclass(frozen=True)
class _Cell:
    column: _Column
    row: int


def _fail(parser, message):
    from ._parser import _StrictParseError

    token = parser._curr()
    raise _StrictParseError("matched_irfs: " + message, token.line, token.col)


def _number(parser):
    sign = -1 if parser._match("MINUS") else 1
    value = sign * float(parser._expect("NUMBER").value)
    if not math.isfinite(value):
        _fail(parser, "a finite literal is required")
    return value


def _index(parser):
    value = _number(parser)
    if not value.is_integer() or not 1 <= value <= 100_000:
        _fail(parser, "a positive integer CSV index up to 100000 is required")
    return int(value)


def _column(parser):
    arg = None
    if parser._match("AT"):
        parser._expect("LPAREN")
        arg = parser._expect("IDENT").value
        parser._expect("RPAREN")
    factor, reciprocal = 1., False
    if parser._curr().type in {"MINUS", "NUMBER"}:
        factor = _number(parser)
        dot = parser._match("DOT")
        if parser._curr().type == "SLASH":
            # The tokenizer consumes the trailing dot of 1./ as a decimal point.
            # A bare slash on an array would be matrix division in MATLAB.
            token = parser._curr()
            if not dot and (not parser.raw_text or token.col < 2
                            or parser.raw_text.splitlines()[token.line - 1][token.col - 2] != "."):
                _fail(parser, "use ./ for elementwise reciprocals")
            reciprocal = True
            parser._advance()
        else:
            parser._expect("STAR")
    paren = parser._match("LPAREN")
    table = parser._expect("IDENT").value
    source = parser.irf_inputs.get(table)
    if table == arg or not isinstance(source, str):
        _fail(parser, f"expected a previously imported table, got {table!r}")
    parser._expect("DOT")
    parser._expect("IDENT", "data")
    parser._expect("LPAREN")
    first = _index(parser)
    last = _index(parser) if parser._match("COLON") else first
    if first > last or last - first >= 10_000:
        _fail(parser, "use an increasing CSV slice of at most 10000 entries")
    parser._expect("COMMA")
    if arg:
        parser._expect("IDENT", arg)
        index = None
    else:
        index = _index(parser)
    parser._expect("RPAREN")
    if paren:
        parser._expect("RPAREN")
    return _Column(source, first, last, index, factor, reciprocal)


def read_assignment(parser):
    """A row vector, CSV import, or (possibly parameterized) column slice."""
    name = parser._expect("IDENT").value
    parser._expect("ASSIGN")
    if name in {"importdata", "log"} or name in parser.variables + parser.shocks:
        _fail(parser, f"reserved input name {name!r}")
    if parser._match("LBRACKET"):
        values = [_number(parser)]
        while parser._match("COMMA"):
            values.append(_number(parser))
            if len(values) > 10_000:
                _fail(parser, "input vectors are limited to 10000 entries")
        parser._expect("RBRACKET")
        value = tuple(values)
    elif parser._match("IDENT", "importdata"):
        parser._expect("LPAREN")
        value = parser._expect("STRING").value
        if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_. -]*\.[cC][sS][vV]", value):
            _fail(parser, "importdata requires a local CSV filename")
        parser._expect("RPAREN")
    else:
        value = _column(parser)
    parser._expect("SEMI")
    parser.irf_inputs[name] = value
    return value


def read_value(parser):
    """One scalar or vector per period range. Preserve the captured source."""
    parens = parser._match("LPAREN")
    if parens and parser._curr().type == "IDENT":
        name = parser._advance().value
        if name == "log":
            parser._expect("LPAREN")
            value = _number(parser)
            if value <= 0:
                _fail(parser, "log requires a positive literal")
            result = (math.log(value),)
            parser._expect("RPAREN")
        else:
            result = parser.irf_inputs.get(name)
            if isinstance(result, _Column):
                if result.index is None:
                    parser._expect("LPAREN")
                    result = replace(result, index=_index(parser))
                    parser._expect("RPAREN")
            elif not isinstance(result, tuple):
                _fail(parser, f"unknown response vector or slice {name!r}")
    else:
        result = (_number(parser),)
    if parens:
        parser._expect("RPAREN")
    return result


def expand(values, span, parser):
    if isinstance(values, _Column):
        if values.last - values.first + 1 not in (1, span):
            _fail(parser, "CSV slice length does not match its period range")
        values = tuple(_Cell(values, i) for i in range(values.first, values.last + 1))
    if len(values) not in (1, span):
        _fail(parser, "vector length does not match its period range")
    return values if len(values) == span else values * span


def _csv(raw):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    header = next(reader, [])
    if (not header or not all(header) or len(set(header)) != len(header)
            or not all(re.search(r"[a-zA-Z_]", item) for item in header)):
        raise ValueError("expected distinct header names in the IRF CSV file")
    values = []
    for row in reader:
        if len(row) != len(header):
            raise ValueError("incomplete row in the IRF CSV file")
        values.append([float(x) for x in row])
    matrix = np.asarray(values, dtype=float)
    if not values or not np.isfinite(matrix).all():
        raise ValueError("expected finite numeric observations in the IRF CSV file")
    return matrix


def load_tables(files, root, base):
    if not files:
        raise ValueError("omit data= for IRFs declared entirely in the model")
    tables, hashes = {}, {}
    remaining = 4_000_000
    for name in files:
        try:
            path = _resolve_datafile(root, base, name)
            with path.open("rb") as stream:
                raw = stream.read(remaining + 1)
            remaining -= len(raw)
            if remaining < 0:
                raise ValueError("combined IRF data exceed four million bytes")
            tables[name] = _csv(raw)
            hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        except (OSError, RuntimeError, csv.Error, ValueError) as exc:
            raise ValueError(f"cannot load IRF data {name!r}: {exc}") from exc
    return tables, hashes


def resolve(value, tables):
    if not isinstance(value, _Cell):
        return value
    col = value.column
    matrix = tables[col.source]
    if col.index > matrix.shape[1] or value.row > matrix.shape[0]:
        raise ValueError(f"IRF cell ({value.row},{col.index}) outside {col.source}")
    number = float(matrix[value.row - 1, col.index - 1])
    if col.reciprocal and number == 0:
        raise ValueError(f"zero divisor in {col.source} row {value.row}, column {col.index}")
    result = col.multiplier / number if col.reciprocal else col.multiplier * number
    if not math.isfinite(result):
        raise ValueError(f"nonfinite IRF value in {col.source} row {value.row}")
    return result


def read_transform(parser, name):
    """Compile a complete, fixed-signature per-series scaling function."""
    from ._steady_file import _compact, _lines

    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z]\w*", name) or parser.external_dir is None:
        raise ValueError("irf_matching_file must name a sibling function")
    path = parser.external_dir.resolve() / (name + ".m")
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("irf_matching_file requires a regular sibling .m file of at most 64 KiB")
    text = path.read_bytes().decode("utf-8")
    parser.external_sources[str(path)] = text
    lines = [_compact(line) for line in _lines(text)]
    signature = f"function[modelIrf,error_indicator]={name}(modelIrf,M_,options_mom_,ys_)"
    if lines[:2] != [signature, "error_indicator=0;"] or lines[-1] not in ("end", "end;"):
        raise ValueError("unsupported irf_matching_file signature or error indicator")
    indices, factors = {}, {}
    for line in lines[2:-1]:
        index = re.fullmatch(r"([a-zA-Z]\w*)=find\(ismember\(M_\.(endo|exo)_names,'(\w+)'\)\);", line)
        if index:
            symbol, kind, target = index.groups()
            if (symbol in indices or symbol in {"modelIrf", "M_", "error_indicator", "find", "ismember"}
                    or target not in (parser.variables if kind == "endo" else parser.shocks)):
                raise ValueError(f"invalid irf_matching_file index {symbol!r}")
            indices[symbol] = kind, target
            continue
        scaling = re.fullmatch(
            r"(modelIrf\(:,(\w+),(\w+)\))=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\.?\*\1;", line)
        if not scaling:
            raise ValueError("irf_matching_file permits only name lookups and scalar IRF rescaling")
        _, var, shock, factor = scaling.groups()
        if (indices.get(var, (None,))[0] != "endo" or indices.get(shock, (None,))[0] != "exo"
                or not math.isfinite(float(factor))):
            raise ValueError("invalid named IRF rescaling")
        pair = indices[var][1], indices[shock][1]
        if pair in factors:
            raise ValueError(f"repeated IRF rescaling for {pair}")
        factors[pair] = float(factor)
    if not factors:
        raise ValueError("empty irf_matching_file")
    return factors

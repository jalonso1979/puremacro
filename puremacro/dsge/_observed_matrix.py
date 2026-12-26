"""Read a restricted observation table and column transformations, never host code."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_NAME = r"[A-Za-z]\w*"
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
_COLUMN = rf"({_NAME})\s*\(\s*:\s*,\s*([1-9]\d*)\s*\)"


def matrix_frame(raw: bytes, varobs: list[str]) -> pd.DataFrame:
    """One literal matrix followed by named column, ratio, log and diff assignments."""
    if len(raw) > 8_000_000:
        raise ValueError("Observation script exceeds the 8 MB limit")
    text = re.sub(r"%[^\r\n]*", "", raw.decode("utf-8-sig"))
    header = re.match(rf"\s*({_NAME})\s*=\s*\[([^\[\]]+)\]\s*;", text)
    if not header:
        raise ValueError("Observation .m file must start with a literal numeric matrix")
    matrix, body = header.groups()
    if matrix in {"log", "diff"}:
        raise ValueError("Observation name would shadow a function")
    rows: list[list[float]] = []
    for line in re.split(r"[;\r\n]", body):
        if not line.strip():
            continue
        cells = re.split(r"\s*,\s*|\s+", line.strip())
        if (any(not re.fullmatch(_NUMBER, cell) for cell in cells)
                or rows and len(cells) != len(rows[0])):
            raise ValueError("Expected rectangular rows of numeric observations")
        rows.append([float(cell) for cell in cells])
    table = np.asarray(rows, dtype=float)
    if not rows or not np.isfinite(table).all():
        raise ValueError("Expected finite matrix entries")
    columns: dict[str, np.ndarray] = {}

    def value(expr: str, depth: int = 0) -> np.ndarray:
        if depth > 8:
            raise ValueError("Observation transformations nested too deeply")
        expr = expr.strip()
        if expr in columns:
            return columns[expr]
        col = re.fullmatch(_COLUMN, expr)
        if col and col[1] == matrix and int(col[2]) <= table.shape[1]:
            return table[:, int(col[2]) - 1]
        fn = re.fullmatch(r"(diff|log)\s*\((.*)\)", expr)
        if fn:
            x = value(fn[2], depth + 1)
            return np.log(x) if fn[1] == "log" else np.diff(x)
        # Only a literal left scale and one elementwise ratio of named
        # columns are accepted. Parentheses within column selectors are data.
        operand = rf"(?:{_NAME}\s*\(\s*:\s*,\s*[1-9]\d*\s*\)|{_NAME})"
        product = re.fullmatch(rf"(?:({_NUMBER})\s*\*\s*)?({operand})(?:\s*\./\s*({operand}))?", expr)
        if product and (product[1] or product[3]):
            x = value(product[2], depth + 1)
            if product[1]:
                x = float(product[1])*x
            if product[3]:
                y = value(product[3], depth + 1)
                if x.shape != y.shape:
                    raise ValueError("Mismatched observation column lengths")
                x = x / y
            return x
        raise ValueError(f"Unsupported observation expression {expr[:100]!r}")

    tail = text[header.end():].strip()
    if not tail.endswith(";") or tail.count(";") > 256:
        raise ValueError("Expected at most 256 terminated observation assignments")
    with np.errstate(all="ignore"):
        for statement in tail[:-1].split(";"):
            item = re.fullmatch(rf"({_NAME})\s*=\s*(.+)", statement.strip())
            if not item or item[1] in {matrix, "log", "diff"} or len(item[2]) > 2048:
                raise ValueError("Unsupported statement in observation .m file")
            x = value(item[2])
            if not len(x) or not np.isfinite(x).all():
                raise ValueError("Invalid or empty transformed observation column")
            columns[item[1]] = x
    if not varobs or set(varobs) - columns.keys() or len({len(columns[k]) for k in varobs}) != 1:
        raise ValueError("Observation file must define equal-length columns for all varobs")
    size = len(columns[varobs[0]])
    return pd.DataFrame({key: columns[key] for key in varobs},
                        index=pd.RangeIndex(1, size + 1, name="row"))

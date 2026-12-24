"""Read a CSV by the names in its header, also when some lines are longer or shorter."""
from __future__ import annotations

import csv
from io import StringIO
from itertools import islice
from pathlib import Path
from typing import Any, Iterator
import warnings

import pandas as pd


def _lines(path: str | Path, sep: str) -> Iterator[tuple[int, list[str]]]:
    """The number and values of each line, from the header on. A blank line has no values."""
    from pandas.io.common import get_handle

    with get_handle(path, "r", encoding="utf-8-sig", compression="infer") as source:
        reader = csv.reader(source.handle, delimiter=sep)
        started = False
        for line in reader:
            if len(line) == 1 and line[0].isspace():
                line = []
            started = started or bool(line)
            if started:
                yield reader.line_num, line


def read_named_columns(path: str | Path, *, sep: str = ",", nrows: int | None = None,
                       index_col: int | None = None) -> pd.DataFrame:
    """``pandas.read_csv`` for a file whose lines may not have as many values as the header.

    When the lines have more values than the header, pandas takes the first one
    as the label of the row, and every name moves one column to the right. That
    is right for the row names that R writes. It is wrong for lines that end in
    a separator, whose extra values are empty: here they are dropped. Any other
    line with values that have no name raises ``ValueError``.
    """
    size = names = rows = labelled = short = unnamed = longest = 0
    dropped = blank = gap = False
    try:
        for number, line in _lines(path, sep):
            if not size:
                size = len(line)
                names = max((i for i, value in enumerate(line, 1) if value.strip()), default=size)
                continue
            if not line:
                blank = True
                continue
            if rows == nrows:
                break
            rows += 1
            gap |= blank and size == 1
            if len(line) < names:
                short = short or number
            elif len(line) > size:
                dropped = True
                labelled += len(line) == size + 1
                if not unnamed and any(value.strip() for value in line[size:]):
                    unnamed, longest = number, len(line)
    except csv.Error:                                       # pandas reads it or says what is wrong.
        dropped = gap = False
        short = unnamed = 0

    name = Path(path).name
    separator = "tabs" if sep == "\t" else "commas"
    source: Any = path
    if unnamed and labelled == rows:
        warnings.warn(f"Each line of '{name}' has one value more than the header. "
                      "The first one is read as the name of the row.", UserWarning, stacklevel=2)
    elif unnamed:
        raise ValueError(
            f"Line {unnamed} of '{name}' has {longest} values and the header has {size} name{'s' * (size != 1)}. "
            f"Give each column a name, separate the columns with {separator} and write "
            "decimals with a point.")
    elif dropped or gap:
        whole = (line[:size] for _, line in _lines(path, sep) if line or size == 1)
        kept = list(islice(whole, None if nrows is None else nrows + 1))
        while not kept[-1]:
            kept.pop()
        source = StringIO()
        # A blank line in a file with one series is a missing value.
        csv.writer(source, delimiter=sep).writerows(line or [""] for line in kept)
        source.seek(0)
    if short:
        warnings.warn(f"Line {short} of '{name}' has fewer values than the header. "
                      "The last ones are read as missing.", UserWarning, stacklevel=2)
    return pd.read_csv(source, sep=sep, nrows=nrows, index_col=index_col)

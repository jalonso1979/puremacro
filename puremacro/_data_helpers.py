"""Universal data ingestion and coercion helpers for puremacro.

Provides robust array and DataFrame coercion across the numerical core
(NumPy / SciPy / Pandas) preserving variable names, time indices, and
frequency metadata into result objects.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np
import pandas as pd

from puremacro._warnings import _caller_stacklevel


def has_row_labels(index: Any) -> bool:
    """True when an index says something about its rows beyond their position."""
    if isinstance(index, pd.RangeIndex):
        return index.start != 0 or index.step != 1
    return isinstance(index, pd.Index)


def _labels_match(a: pd.Index, b: pd.Index) -> bool:
    kinds = [isinstance(ix, (pd.DatetimeIndex, pd.PeriodIndex)) for ix in (a, b)]
    return kinds[0] == kinds[1] and a.equals(b)


def warn_if_labels_disagree(
    indexes: Sequence[Any], names: Sequence[str], date_index: str, prefix: str = ""
) -> None:
    """Warn that inputs are paired by position although their row labels differ.

    For callers that pair rows by date only when every input has a
    ``date_index`` and by position otherwise. Inputs without labels of their own
    (arrays, default row numbers) give nothing to compare.
    """
    if not all(has_row_labels(ix) for ix in indexes):
        return
    if all(_labels_match(indexes[0], ix) for ix in indexes[1:]):
        return
    convert = "pd.to_datetime"
    if "PeriodIndex" not in date_index and any(isinstance(ix, pd.PeriodIndex) for ix in indexes):
        convert += " (or .to_timestamp() for a PeriodIndex)"
    warnings.warn(
        f"{prefix}{' and '.join(names)} are paired by position although their row labels differ. "
        f"Pairing by date needs a {date_index} on each: convert the labels with {convert}, or "
        "pass arrays if the order is right.",
        UserWarning,
        stacklevel=_caller_stacklevel(),
    )


def _same_periods(a: pd.Index, b: pd.Index) -> bool:
    """Equal labels, or dates that fall in the periods of the other index."""
    # str(dtype) is "period[Q-DEC]"; its inner part is a period name in every pandas version.
    if isinstance(a, pd.DatetimeIndex) and isinstance(b, pd.PeriodIndex):
        a = a.to_period(str(b.dtype)[len("period["):-1])
    elif isinstance(a, pd.PeriodIndex) and isinstance(b, pd.DatetimeIndex):
        b = b.to_period(str(a.dtype)[len("period["):-1])
    return _labels_match(a, b)


def require_same_rows(func: str, **inputs: Any) -> None:
    """Refuse pandas inputs whose row labels differ, for callers that pair rows by position.

    Arrays and default row numbers carry no labels, so they are not compared.
    """
    labelled = [(name, x.index) for name, x in inputs.items()
                if isinstance(x, (pd.Series, pd.DataFrame)) and has_row_labels(x.index)]
    for name, index in labelled[1:]:
        first, reference = labelled[0]
        if not _same_periods(reference, index):
            raise ValueError(
                f"{func}: {first} and {name} have different row labels, so their rows cannot be "
                "paired. If the labels are different names of the same periods, such as the first "
                "and the last day of a quarter, convert both, for example "
                f'{first}.index = pd.PeriodIndex({first}.index, freq="Q"). Then put them in one '
                f"table and drop the incomplete rows, for example pd.concat([{first}, {name}], "
                "axis=1).dropna(). If the order is already right, pass arrays."
            )


def complete_vectors(func: str, **inputs: Any) -> list[np.ndarray]:
    """Numeric vectors of equal length for a paired comparison.

    Applies :func:`require_same_rows` and refuses missing or infinite values,
    naming the input, their number and the first row.
    """
    require_same_rows(func, **inputs)
    vectors = [np.asarray(x, dtype=float).ravel() for x in inputs.values()]
    if len({len(v) for v in vectors}) > 1:
        sizes = ", ".join(f"{name} has {len(v)}" for name, v in zip(inputs, vectors))
        raise ValueError(f"{func}: the inputs must have the same number of rows; {sizes}")
    for (name, x), v in zip(inputs.items(), vectors):
        bad = np.flatnonzero(~np.isfinite(v))
        if bad.size:
            row = x.index[bad[0]] if isinstance(x, (pd.Series, pd.DataFrame)) else bad[0]
            if isinstance(row, pd.Timestamp):
                row = row.date()
            raise ValueError(
                f"{func}: {name} has {bad.size} missing or infinite value(s), the first in "
                f"row {row}. Drop those periods from every input."
            )
    return vectors


@dataclass(frozen=True)
class _CoercedData:
    """Standardized output of :func:`coerce_array_or_frame`.

    Attributes
    ----------
    values : np.ndarray
        Underlying numerical array of required dtype and dimension.
    names : list[str]
        Variable / feature names.
    index : Any | None
        Time or observation index if the input was a pandas object, else None.
    freq : str | None
        Inferred or explicit frequency of the time index, if available.
    """

    values: np.ndarray
    names: list[str]
    index: Any | None = None
    freq: str | None = None

    def __len__(self) -> int:
        return len(self.values)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape


def coerce_array_or_frame(
    data: Any,
    *,
    required_dim: int | None = None,
    name: str = "var",
    dtype: type = float,
) -> _CoercedData:
    """Coerce array-like, Series, or DataFrame into a standardized CoercedData container.

    Parameters
    ----------
    data : array_like, pd.Series, or pd.DataFrame
        Input data.
    required_dim : int, optional
        Required number of dimensions (typically 1 or 2). If 1 and input is a
        single-column DataFrame or 2D array of shape (T, 1), it is flattened to (T,).
        If 2 and input is a 1D Series or 1D array of shape (T,), it is reshaped to (T, 1).
    name : str, default "var"
        Default variable name prefix when input has no column or Series name.
    dtype : type, default float
        Target numeric data type for the values array.

    Returns
    -------
    CoercedData
        Object containing `.values`, `.names`, `.index`, and `.freq`.
    """
    if data is None:
        raise ValueError(f"'{name}' cannot be None.")

    index = None
    freq = None
    names: list[str] = []
    arr: np.ndarray

    if isinstance(data, pd.DataFrame):
        index = data.index
        freq = getattr(index, "freqstr", getattr(index, "inferred_freq", None))
        names = [str(c) for c in data.columns]
        arr = np.asarray(data.values, dtype=dtype)
        if required_dim == 1:
            if arr.shape[1] == 1:
                arr = arr.ravel()
            else:
                raise ValueError(
                    f"'{name}' DataFrame has {arr.shape[1]} columns, but required_dim=1."
                )
    elif isinstance(data, pd.Series):
        index = data.index
        freq = getattr(index, "freqstr", getattr(index, "inferred_freq", None))
        s_name = str(data.name) if data.name is not None else name
        names = [s_name]
        arr = np.asarray(data.values, dtype=dtype)
        if required_dim == 2:
            arr = arr[:, None]
    else:
        arr = np.asarray(data, dtype=dtype)
        if required_dim == 1 and arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr.ravel()
        elif required_dim == 2 and arr.ndim == 1:
            arr = arr[:, None]

        if arr.ndim == 1:
            names = [name]
        elif arr.ndim == 2:
            names = [f"{name}_{i}" for i in range(arr.shape[1])]

    if required_dim is not None and arr.ndim != required_dim:
        raise ValueError(
            f"Expected {required_dim}-dimensional data for '{name}', got shape {arr.shape}."
        )

    return _CoercedData(values=arr, names=names, index=index, freq=freq)

"""Alignment of an external instrument with the rows of a VAR or LP sample.

Two series with calendars are matched by date. Two series without calendars are
matched by position, which is only safe when their lengths leave one reading:
an instrument that runs past the end of the data would otherwise be paired with
the wrong periods without any sign of it except a collapsed first stage.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from .narrative_sign import _index_period_freq

_KIND_NAMES = {"Y": "annual", "Q": "quarterly", "M": "monthly", "W": "weekly"}
_KIND_ORDER = {"Y": 0, "Q": 1, "M": 2, "W": 3}


def _calendar(obj: Any) -> pd.DatetimeIndex | pd.PeriodIndex | None:
    """Date index of a pandas object, or None."""
    index = getattr(obj, "index", None)
    return index if isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex)) else None


def _span(index: pd.DatetimeIndex | pd.PeriodIndex) -> str:
    ordered = index.sort_values()
    return f"{ordered[0]} .. {ordered[-1]}"


def _calendar_kind(index: pd.DatetimeIndex | pd.PeriodIndex) -> str | None:
    """'Y', 'Q', 'M', 'W', or None for anything finer or undetermined.

    Weekly is only reported for a PeriodIndex: a weekly time stamp does not say
    whether its week ends or starts on that day.
    """
    if isinstance(index, pd.PeriodIndex):
        return {"A": "Y", "Y": "Y", "Q": "Q", "M": "M", "W": "W"}.get(index.freqstr[0])
    return _index_period_freq(index.sort_values())


def _stamps(
    index: pd.DatetimeIndex | pd.PeriodIndex, other: pd.DatetimeIndex | pd.PeriodIndex
) -> pd.DatetimeIndex:
    """Naive time stamps to compare with those of ``other``; a period gives its start.

    Two time zones are compared in UTC, where no hour is repeated. If only one
    side has a time zone, its local time is used.
    """
    if isinstance(index, pd.PeriodIndex):
        return index.to_timestamp()
    if index.tz is not None and getattr(other, "tz", None) is not None:
        index = index.tz_convert("UTC")
    return index.tz_localize(None)


def _periods(index: pd.DatetimeIndex | pd.PeriodIndex, freq: str) -> pd.PeriodIndex:
    """Period of ``freq`` that holds each stamp, or the midpoint of each period."""
    if isinstance(index, pd.PeriodIndex):
        start = index.start_time
        return (start + (index.end_time - start) / 2).to_period(freq)
    return index.tz_localize(None).to_period(freq)


def _same_calendar(a: pd.DatetimeIndex, b: pd.DatetimeIndex) -> bool:
    """Over the span they share, one set of stamps contains the other."""
    if a.has_duplicates or b.has_duplicates:
        return False
    lo, hi = max(a.min(), b.min()), min(a.max(), b.max())
    a, b = a[(a >= lo) & (a <= hi)], b[(b >= lo) & (b <= hi)]
    return len(a) > 0 and len(b) > 0 and bool(a.isin(b).all() or b.isin(a).all())


def align_by_date(
    z: pd.Series, index: pd.DatetimeIndex | pd.PeriodIndex, *, caller: str
) -> np.ndarray:
    """Values of ``z`` at the periods of ``index``; NaN where ``z`` has none.

    Identical time stamps are matched as they are. Otherwise annual, quarterly
    and monthly calendars are matched by period, so month-start, month-end and
    ``PeriodIndex`` labels of the same month agree; a ``PeriodIndex``, weekly and
    fiscal ones included, is matched with the stamps inside each period. Finer
    calendars are matched by day, or by time stamp when the data have several
    rows per day.

    Two different sets of time stamps are compared by *calendar* quarter or year:
    a stamp does not say where a fiscal period starts. For fiscal calendars give
    one side a PeriodIndex, such as ``Q-JAN``.
    """
    z_index = _calendar(z)
    assert z_index is not None  # callers check
    if len(z_index) == 0:
        raise ValueError(f"{caller}: the instrument is empty.")
    values = np.asarray(z, dtype=float)
    stamps, z_stamps = _stamps(index, z_index), _stamps(z_index, index)
    if stamps.equals(z_stamps):
        out = values.copy()
    else:
        labels, z_labels, unit = _labels(index, z_index, stamps, z_stamps, caller=caller)
        if labels.has_duplicates:
            raise ValueError(f"{caller}: the data have several rows for the same {unit}.")
        if z_labels.has_duplicates:
            raise ValueError(
                f"{caller}: the instrument has several values for the same {unit}. "
                "Aggregate it to the calendar of the data first, for example with "
                "puremacro.hfi.aggregate_to_period."
            )
        out = pd.Series(values, index=z_labels).reindex(labels).to_numpy(copy=True)
        if unit != "period":
            _warn_unused(values, z_labels, labels, caller=caller)
    if not np.isfinite(out).any():
        raise ValueError(
            f"{caller}: the instrument ({_span(z_index)}) has no value in the periods "
            f"of the data ({_span(index)})."
        )
    return out


def _labels(
    index: pd.DatetimeIndex | pd.PeriodIndex,
    z_index: pd.DatetimeIndex | pd.PeriodIndex,
    stamps: pd.DatetimeIndex,
    z_stamps: pd.DatetimeIndex,
    *,
    caller: str,
) -> tuple[pd.Index, pd.Index, str]:
    """Labels on which the data and the instrument are joined, and their unit."""

    def coarser(z_name: str, data_name: str) -> ValueError:
        return ValueError(
            f"{caller}: the instrument is {z_name} and the data are {data_name}. Put the "
            "instrument on the calendar of the data first; if it lists events only, "
            "fill the other periods with 0."
        )

    kind, z_kind = _calendar_kind(index), _calendar_kind(z_index)
    if kind is not None and z_kind is not None and _KIND_ORDER[z_kind] < _KIND_ORDER[kind]:
        raise coarser(_KIND_NAMES[z_kind], _KIND_NAMES[kind])

    days, z_days = stamps.normalize(), z_stamps.normalize()
    intraday = days.has_duplicates and not stamps.has_duplicates
    if intraday and not z_days.has_duplicates and z_stamps.equals(z_days):
        raise coarser(_KIND_NAMES.get(z_kind or "", "daily"), "intraday")

    if intraday and (getattr(index, "tz", None) is None) != (getattr(z_index, "tz", None) is None):
        raise ValueError(
            f"{caller}: the time stamps of the data or of the instrument have a time zone "
            "and the others do not, so their hours cannot be compared. Give both a time "
            "zone (tz_localize) or neither."
        )

    # A daily row must not take the midnight value of an hourly instrument.
    if kind == z_kind and intraday == z_days.has_duplicates and _same_calendar(stamps, z_stamps):
        return stamps, z_stamps, "period" if kind else "time stamp"

    freq = kind
    if isinstance(index, pd.PeriodIndex):
        freq = index.freqstr if kind else None
    elif isinstance(z_index, pd.PeriodIndex) and z_kind is not None and kind in (None, z_kind):
        freq = z_index.freqstr
        if kind is None and _periods(index, freq).has_duplicates:
            raise coarser(_KIND_NAMES[z_kind], "finer")
    if freq is not None:
        return _periods(index, freq), _periods(z_index, freq), "period"
    if intraday:
        return stamps, z_stamps, "time stamp"
    return _stamps_by_day(index), _stamps_by_day(z_index), "date"


def _stamps_by_day(index: pd.DatetimeIndex | pd.PeriodIndex) -> pd.DatetimeIndex:
    """Local calendar day of each row."""
    stamps = index.to_timestamp() if isinstance(index, pd.PeriodIndex) else index
    return stamps.tz_localize(None).normalize()


def _warn_unused(values: np.ndarray, z_labels: pd.Index, labels: pd.Index, *, caller: str) -> None:
    """Say so when the instrument moves on dates that are not rows of the data."""
    inside = (z_labels >= labels.min()) & (z_labels <= labels.max())
    unused = inside & ~z_labels.isin(labels) & np.isfinite(values) & (values != 0)
    if unused.any():
        warnings.warn(
            f"{caller}: {int(unused.sum())} non-zero values of the instrument fall "
            "between the rows of the data and are not used. If the data are less "
            "frequent than the instrument, aggregate it to their calendar first.",
            UserWarning,
            stacklevel=5,
        )


def align_instrument(z: Any, Y: Any, *, p: int, caller: str) -> np.ndarray:
    """Instrument values for the ``T - p`` residuals of a VAR(p) on ``Y``.

    By date when both ``z`` and ``Y`` carry a DatetimeIndex or PeriodIndex.
    Otherwise by position, and then ``z`` must have ``T`` values (one per row of
    ``Y``) or ``T - p`` (one per residual).
    """
    T = len(Y)
    if isinstance(z, pd.DataFrame) and z.shape[1] == 1:
        z = z.iloc[:, 0]
    y_index, z_index = _calendar(Y), _calendar(z)
    if y_index is not None and z_index is not None and isinstance(z, pd.Series):
        return align_by_date(z, y_index, caller=caller)[p:]

    values = np.asarray(z, dtype=float)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.ndim != 1:
        raise ValueError(f"{caller}: the instrument z must be 1-D (or (T, 1)); got shape {values.shape}")
    if len(values) == T:
        return values[p:]
    if len(values) == T - p:
        return values
    raise ValueError(
        f"{caller}: instrument z length ({len(values)}) must equal T ({T}) or T - p ({T - p}); "
        "with any other length the periods cannot be matched by position. Pass the data "
        "as a DataFrame and the instrument as a Series, both with a DatetimeIndex or "
        "PeriodIndex, to match them by date."
    )


def align_to_frame(z: pd.Series, df: pd.DataFrame, *, caller: str) -> np.ndarray:
    """Instrument values on the rows of ``df``, by date or else by index label."""
    y_index = _calendar(df)
    if y_index is not None and _calendar(z) is not None:
        return align_by_date(z, y_index, caller=caller)
    out = z.reindex(df.index).to_numpy(dtype=float)
    if len(out) and not np.isfinite(out).any():
        raise ValueError(
            f"{caller}: the instrument has no value on any row of the data. Their "
            f"indexes do not match ({type(z.index).__name__} and "
            f"{type(df.index).__name__}); give the data a DatetimeIndex or PeriodIndex."
        )
    return out

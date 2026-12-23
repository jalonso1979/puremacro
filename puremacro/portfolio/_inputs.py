"""Input checks shared by :mod:`puremacro.portfolio`.

Missing returns are refused rather than propagated, separately supplied dated
series are paired by date rather than by row number, portfolio weights are read
by asset name when they carry names, and the number of observations per year is
read off a dated index when the caller does not state it.
"""
from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from puremacro._data_helpers import has_row_labels, warn_if_labels_disagree

#: Observations per year assumed when neither the caller nor a dated index says.
DEFAULT_PERIODS_PER_YEAR = 12

#: Weight sums this close to one are treated as rounding and rescaled to one.
_WEIGHT_SUM_TOL = 1e-3

_CALENDAR_CODES = {12: "M", 4: "Q", 1: "Y"}


def default_names(n: int) -> tuple[str, ...]:
    """Names given to assets that arrive without labels."""
    return tuple(f"asset_{i}" for i in range(n))


def is_labelled(index: Any) -> bool:
    """True when an index holds asset labels rather than default row numbers."""
    return isinstance(index, pd.Index) and not isinstance(index, pd.RangeIndex)


def index_of(data: Any) -> pd.Index | None:
    """Index of a pandas object, ``None`` for anything else."""
    return data.index if isinstance(data, (pd.Series, pd.DataFrame)) else None


def is_dated(index: Any) -> bool:
    """True for the two index types whose entries are read as dates."""
    return isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex))


def shared_index(*data: Any) -> pd.Index | None:
    """Index for the result of combining inputs whose rows are paired already.

    Dates win over other labels, and labels over row numbers; among equals the
    first input decides.
    """
    found = [ix for ix in map(index_of, data) if ix is not None]
    return min(found, key=lambda ix: (not is_dated(ix), not has_row_labels(ix)), default=None)


def check_finite(arr: np.ndarray, names: Sequence[str], func: str, what: str = "returns") -> None:
    """Refuse NaN and infinite values, naming the columns that hold them."""
    a = np.asarray(arr, dtype=float)
    bad = ~np.isfinite(a)
    if not bad.any():
        return
    if a.ndim == 2:
        cols = [names[int(j)] for j in np.flatnonzero(bad.any(axis=0))]
        where = f"column(s) {cols}"
    else:
        where = f"{int(bad.sum())} position(s), the first at {int(np.flatnonzero(bad)[0])}"
    raise ValueError(
        f"{func}: {what} hold NaN or infinite values in {where}. Drop the incomplete "
        "rows or fill them explicitly before calling; no row is dropped silently."
    )


def warn_if_percent(
    arr: np.ndarray, names: Sequence[str], func: str, what: str = "returns", *, stacklevel: int = 3
) -> None:
    """Warn about columns that look quoted in percent instead of decimals.

    A column is flagged when its median ``|r|`` exceeds 0.2 or more than 5% of
    its values exceed one in absolute value, the rule used by
    :mod:`puremacro.asset_pricing`.
    """
    a = np.abs(np.asarray(arr, dtype=float))
    if a.ndim == 1:
        a = a[:, None]
    if a.size == 0:
        return
    flagged = (np.median(a, axis=0) > 0.2) | (np.mean(a > 1.0, axis=0) > 0.05)
    if flagged.any():
        cols = [names[int(j)] for j in np.flatnonzero(flagged)]
        warnings.warn(
            f"{func}: {what} in column(s) {cols} look like percentages. Decimal returns are "
            "expected (0.01 for 1%), so divide by 100 if that is the case.",
            UserWarning,
            stacklevel=stacklevel,
        )


def observations_per_year(index: Any) -> int | None:
    """Observations per year implied by a dated index, or ``None`` if undated.

    The median spacing between dates decides, so single missing dates do not
    change the answer. Daily data count as 252 trading days, or 365 when
    weekends are present. Returns 0 for several observations per day, whose
    number per year cannot be read off the dates.
    """
    if isinstance(index, pd.PeriodIndex):
        index = index.to_timestamp()
    if not isinstance(index, pd.DatetimeIndex) or index.hasnans:
        return None
    stamps = index.tz_localize(None).unique()
    days = stamps.normalize().unique().sort_values()
    if len(days) < 3:
        return None
    if len(stamps) > 1.5 * len(days):
        return 0
    gap = float(np.median(np.diff(days.to_numpy()) / np.timedelta64(1, "D")))
    if gap < 1.5:
        return 365 if float(np.mean(days.day_of_week >= 5)) > 0.05 else 252
    implied = 365.25 / gap
    for usual in (52, 26, 24, 12, 6, 4, 2, 1):
        if abs(np.log(implied / usual)) < 0.05:
            return usual
    return max(1, int(round(implied)))


def resolve_periods_per_year(
    value: int | None, index: Any, func: str, *, stacklevel: int = 3
) -> int:
    """Return the caller's value, or infer it from a dated index.

    Undated data keep the historical default of 12. A dated index that implies
    another number wins over that default, with a warning.
    """
    if value is not None:
        if not np.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{func}: periods_per_year must be positive; got {value!r}")
        return value
    implied = observations_per_year(index)
    if implied is None or implied == DEFAULT_PERIODS_PER_YEAR:
        return DEFAULT_PERIODS_PER_YEAR
    if implied == 0:
        raise ValueError(
            f"{func}: the index has several observations per day, so the number of periods per "
            "year cannot be inferred. Pass periods_per_year explicitly."
        )
    warnings.warn(
        f"{func}: periods_per_year was not given and the dates imply {implied} observations per "
        f"year, so {implied} is used instead of the default {DEFAULT_PERIODS_PER_YEAR}. Pass "
        "periods_per_year explicitly to silence this warning.",
        UserWarning,
        stacklevel=stacklevel,
    )
    return implied


def _frequency_class(per_year: int | None) -> str | None:
    if per_year is None:
        return None
    if per_year == 0 or per_year > 200:
        return "daily or higher"
    names = {52: "weekly", 26: "biweekly", 24: "semimonthly", 12: "monthly",
             6: "bimonthly", 4: "quarterly", 2: "semiannual", 1: "annual"}
    return names.get(per_year, f"{per_year} per year")


def common_rows(
    indexes: Sequence[Any],
    names: Sequence[str],
    func: str,
    *,
    report_dropped: bool = True,
    stacklevel: int = 3,
) -> list[np.ndarray] | None:
    """Row positions that pair several inputs by date.

    Returns ``None`` when the inputs are to be paired by position: at least one
    of them carries no dates, or all of them carry the same dates. Only a
    ``DatetimeIndex`` or ``PeriodIndex`` holds dates; other labels that disagree
    between the inputs are reported with a warning. Otherwise
    the dates are inner-joined. Monthly, quarterly and annual data are matched
    by calendar period, so month-start and month-end stamps of the same month
    pair up; other frequencies are matched by day. Different frequencies,
    repeated dates and disjoint samples raise ``ValueError``; dropped rows are
    reported with a warning unless ``report_dropped`` is false.
    """
    if not all(is_dated(ix) for ix in indexes):
        warn_if_labels_disagree(indexes, names, "DatetimeIndex or PeriodIndex", f"{func}: ")
        return None
    if all(ix.equals(indexes[0]) for ix in indexes[1:]):
        return None

    per_year = [observations_per_year(ix) for ix in indexes]
    classes = [(_frequency_class(p), n) for p, n in zip(per_year, names)]
    known = [(c, n) for c, n in classes if c is not None]
    for cls, name in known[1:]:
        if cls != known[0][0]:
            raise ValueError(
                f"{func}: {known[0][1]} is {known[0][0]} but {name} is {cls}. Bring both to one "
                "frequency before combining them."
            )
    code = next((_CALENDAR_CODES[p] for p in per_year if p in _CALENDAR_CODES), None)

    keys = []
    for ix, name in zip(indexes, names):
        stamps = ix.to_timestamp() if isinstance(ix, pd.PeriodIndex) else ix
        if stamps.tz is not None:
            stamps = stamps.tz_localize(None)
        if code is not None:
            key = pd.Index(stamps.to_period(code).asi8)
        else:
            unit = "datetime64[ns]" if 0 in per_year else "datetime64[D]"
            key = pd.Index(stamps.to_numpy().astype(unit).astype(np.int64))
        if key.has_duplicates:
            raise ValueError(f"{func}: {name} has more than one row for the same date.")
        keys.append(key)

    common = keys[0]
    for key in keys[1:]:
        common = common.intersection(key)
    common = common.sort_values()
    if len(common) == 0:
        spans = "; ".join(f"{n} runs {ix.min()} to {ix.max()}" for ix, n in zip(indexes, names))
        raise ValueError(f"{func}: the inputs have no date in common ({spans}).")
    dropped = [f"{n} {len(ix) - len(common)} of {len(ix)}"
               for ix, n in zip(indexes, names) if len(ix) > len(common)]
    if dropped and report_dropped:
        warnings.warn(
            f"{func}: inputs are paired by date and only the {len(common)} common dates are "
            f"used; rows left out: {', '.join(dropped)}.",
            UserWarning,
            stacklevel=stacklevel,
        )
    return [key.get_indexer(common) for key in keys]


def named_vector(
    values: Any, names: Sequence[str], func: str, what: str, *, missing: float | None = None
) -> np.ndarray:
    """Read one number per asset from a sequence, a mapping or a labelled Series.

    Named inputs are matched to ``names``; an unknown name raises. A name of
    ``names`` that is absent from a named input takes the value ``missing``, or
    raises when ``missing`` is ``None``. Unnamed inputs are read in order, and
    so is a labelled Series when the assets themselves carry no names.
    """
    items: list[tuple[str, Any]] | None = None
    if isinstance(values, pd.Series):
        if is_labelled(values.index) and tuple(names) != default_names(len(names)):
            items = [(str(k), v) for k, v in values.items()]
    elif isinstance(values, Mapping):
        items = [(str(k), v) for k, v in values.items()]
    if items is None:
        out = np.asarray(values, dtype=float).ravel()
        if len(out) != len(names):
            raise ValueError(
                f"{func}: {what} length ({len(out)}) must match number of assets ({len(names)})."
            )
    else:
        given = dict(items)
        unknown = [k for k in given if k not in names]
        if unknown:
            raise ValueError(
                f"{func}: {what} name(s) {unknown} match no asset. Available assets: {list(names)}."
            )
        if len(given) != len(items) or len(set(names)) != len(names):
            raise ValueError(f"{func}: {what} are given by name but asset names repeat.")
        absent = [n for n in names if n not in given]
        if absent and missing is None:
            raise ValueError(f"{func}: {what} are missing for asset(s) {absent}.")
        fill = float("nan") if missing is None else missing
        out = np.array([float(given.get(n, fill)) for n in names], dtype=float)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{func}: {what} must be finite.")
    return out


def target_weights(
    weights: Any, names: Sequence[str], func: str, *, stacklevel: int = 3
) -> tuple[np.ndarray, float]:
    """Asset weights and the cash share they leave.

    A sum below one leaves the rest in cash, with a warning. A sum above one is
    rescaled to one, with a warning, because the simulators do not borrow. Sums
    within 0.001 of one are rounding and are rescaled without comment.
    """
    w = named_vector(weights, names, func, "weights", missing=0.0)
    total = float(np.sum(w))
    if abs(total - 1.0) <= _WEIGHT_SUM_TOL:
        return w / total, 0.0
    if total > 1.0:
        warnings.warn(
            f"{func}: the weights sum to {total:.6g} and are rescaled to one; borrowing is not "
            "simulated.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return w / total, 0.0
    cash = 1.0 - total
    warnings.warn(
        f"{func}: the weights sum to {total:.6g}, so {cash:.6g} of the portfolio is held in cash "
        "earning rf. Divide the weights by their sum to be fully invested.",
        UserWarning,
        stacklevel=stacklevel,
    )
    return w, cash

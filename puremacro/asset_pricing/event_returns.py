"""Return windows whose first exposure starts strictly after a disclosure."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._research import ResearchReport, dated_frame, integer
from ._validate import _validate_returns

__all__ = ["EventReturnResult", "post_release_returns"]


@dataclass(frozen=True)
class EventReturnResult(ResearchReport):
    """Compounded returns and exact exposure boundaries indexed by release.

    Each return is observable at its end, or later if the data provider has
    reporting delays. Use ends as the observation dates in an as-of model.
    """

    returns: pd.DataFrame
    starts: pd.Series
    ends: pd.Series

    def to_dataframe(self) -> pd.DataFrame:
        return pd.concat({"window": pd.concat([self.starts, self.ends], axis=1),
                          "return": self.returns}, axis=1)


def post_release_returns(
    returns: pd.DataFrame, released_at: pd.DatetimeIndex, *,
    interval_starts: pd.Series, as_of: Any, horizon: int = 1,
    max_delay: str | pd.Timedelta = "24h", check_scale: bool = True,
) -> EventReturnResult:
    """Extract the first complete post-publication return for each known event.

    Supply decimal simple returns indexed by interval end, and the corresponding
    starting timestamps in a Series with the same index. All timestamps must
    be timezone-aware. Supply actual session boundaries including holidays and
    early closes. A return straddling a release, or starting exactly at it,
    is excluded. For a pre-open announcement and close-to-close data the
    first eligible exposure starts at the *following close*.

    Compound horizon consecutive, contiguous intervals. max_delay limits the
    elapsed time from disclosure to the start of the first interval. Releases
    after as_of are ignored. Known events with incomplete windows, stale
    starts or overlapping exposures raise instead of shifting to other dates.
    The caller must verify data coverage and provide any publication delays
    of the return data separately for a real-time study.
    """
    length = integer(horizon, "horizon")
    if not isinstance(max_delay, (str, pd.Timedelta)):
        raise ValueError("max_delay must be a duration string or Timedelta")
    delay = pd.Timedelta(max_delay)
    if pd.isna(delay) or delay <= pd.Timedelta(0):
        raise ValueError("max_delay must be positive")
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tz is None:
        raise ValueError("as_of must be a timezone-aware timestamp")
    if not isinstance(returns, pd.DataFrame):
        raise ValueError("returns must be a dated DataFrame")
    for dates in (released_at, returns.index):
        if (not isinstance(dates, pd.DatetimeIndex) or dates.tz is None
                or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing):
            raise ValueError("require increasing unique timezone-aware release and return dates")
    if (not isinstance(interval_starts, pd.Series)
            or not interval_starts.index.equals(returns.index)
            or not isinstance(interval_starts.dtype, pd.DatetimeTZDtype)
            or interval_starts.isna().any()):
        raise ValueError("interval_starts must give one timezone-aware start per return date")
    starts = pd.DatetimeIndex(interval_starts)
    ends = returns.index
    if (starts >= ends).any() or (starts[1:] < ends[:-1]).any():
        raise ValueError("return intervals must have positive duration and must not overlap")
    known = released_at[released_at <= cutoff].rename("released_at")
    if not len(known):
        raise ValueError("no releases by as_of")
    first = starts.searchsorted(known, side="right")
    if (first > len(ends) - length).any():
        raise ValueError("incomplete return window for a known release")
    last = first + length - 1
    if (ends[last] > cutoff).any():
        raise ValueError("incomplete return window by as_of")
    if ((starts[first] - known) > delay).any():
        raise ValueError("first post-release interval starts beyond max_delay")
    if (first[1:] <= last[:-1]).any():
        raise ValueError("overlapping release windows reuse return observations")
    indices = first[:, None] + np.arange(length)
    if length > 1 and (starts[indices[:, 1:].ravel()] != ends[indices[:, :-1].ravel()]).any():
        raise ValueError("multi-period return windows must be contiguous")
    sample = dated_frame(returns.iloc[indices.ravel()], "selected returns")
    _validate_returns(sample, "selected returns", check_scale)
    values = sample.to_numpy()
    if (values < -1).any():
        raise ValueError("simple returns cannot be below -1")
    if length > 1:
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.prod(1 + values.reshape(len(first), length, -1), axis=1) - 1
        if not np.isfinite(values).all():
            raise ValueError("nonfinite compounded return")
    return EventReturnResult(
        pd.DataFrame(values, index=known, columns=sample.columns),
        pd.Series(starts[first], index=known, name="start"),
        pd.Series(ends[last], index=known, name="end"))

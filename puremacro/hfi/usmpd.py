"""Historical event-window surprises and stock-market directions from the SF Fed.

Acosta, Ajello, Bauer, Loria and Miranda-Agrippino (2025), Federal Reserve
Bank of San Francisco Working Paper 2025-30. All factors use the full vintage.
"""
from __future__ import annotations

import hashlib
from importlib.resources import files
import io
import json

import numpy as np
import pandas as pd

from .jk2020 import jk_poor_man


def usmpd_events(window: str = "combined", *, scheduled_only: bool = False) -> pd.DataFrame:
    """Return a single event window and its same-window sign decomposition.

    Windows are statement, conference, combined (the entire monetary event),
    or minutes. The windows overlap. Never add the combined window to its
    constituents. Surprise amounts are in percentage points on the one-year
    yield scale. A zero or absent S&P 500 return leaves the rate unclassified.
    No stock returns are filled from futures. Scheduled-only filtering refers
    to the meeting, and is unavailable for minutes.
    """
    root = files("puremacro.hfi").joinpath("_observed")
    metadata = json.loads(root.joinpath("usmpd_sources.json").read_bytes())
    if window not in metadata["windows"]:
        raise ValueError("window must be statement, conference, combined or minutes")
    if not isinstance(scheduled_only, bool) or (window == "minutes" and scheduled_only):
        raise ValueError("scheduled_only must be boolean and False for minutes")
    raw = root.joinpath("usmpd.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata["csv_sha256"]:
        raise ValueError("USMPD events checksum mismatch")
    data = pd.read_csv(io.BytesIO(raw), parse_dates=["date"], index_col="date")
    events = data.loc[data["window"] == window].drop(columns="window").copy()
    info = metadata["windows"][window]
    if (len(events) != info["count"] or not events.index.is_unique
            or not events.index.is_monotonic_increasing
            or not np.isfinite(events.surprise_pp).all()
            or not events.sp500_sign.dropna().isin([-1, 0, 1]).all()
            or (window != "minutes" and not events.unscheduled.isin([0, 1]).all())):
        raise ValueError("invalid USMPD calendar, units or indicators")
    if scheduled_only:
        events = events.loc[events.unscheduled == 0].copy()
    # Only the sign of the return enters the poor-man's JK classification.
    valid = events.sp500_sign.isin([-1, 1]) & events.surprise_pp.ne(0)
    rate = events.surprise_pp
    classified = jk_poor_man(rate[valid].to_numpy(), events.sp500_sign[valid].to_numpy())
    events["opposite_pp"] = 0.0
    events["same_pp"] = 0.0
    events.loc[valid, "opposite_pp"] = classified.mp_shock
    events.loc[valid, "same_pp"] = classified.info_shock
    events["unclassified_pp"] = rate.where(~valid, 0.0)
    events["unclassified"] = ~valid
    events.attrs.update(source=metadata, window=window, scheduled_only=scheduled_only)
    return events


def quarterly_surprises(window: str = "combined", *, scheduled_only: bool = False) -> pd.DataFrame:
    """Classify events before summation. Return only quarters containing events.

    Check unclassified_count even when unclassified_pp is zero. The last
    quarter of the snapshot includes only events through its final date.
    """
    events = usmpd_events(window, scheduled_only=scheduled_only)
    groups = events.groupby(events.index.to_period("Q"))
    q = groups[["surprise_pp", "opposite_pp", "same_pp", "unclassified_pp"]].sum()
    q["event_count"] = groups.size()
    q["unclassified_count"] = groups["unclassified"].sum()
    q.index.name = "quarter"
    q.attrs.update(events.attrs)
    return q

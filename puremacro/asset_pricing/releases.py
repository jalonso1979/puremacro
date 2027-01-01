"""Chronological matching of dated inflation forecasts to first publications."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

__all__ = ["match_inflation_releases"]


def match_inflation_releases(
    first_releases: pd.DataFrame, forecasts: pd.DataFrame, *,
    as_of: Any, release_unit: str, forecast_unit: str,
) -> pd.DataFrame:
    """Subtract the last strictly prior forecast for each released reference month.

    Both tables require reference_month as a pandas monthly Period column.
    Supply one released_at timestamp and actual value per first publication,
    and one forecast_at timestamp and forecast value per forecast vintage.
    Times must share a zone or all be naive in the same time convention.
    Use conservative availability timestamps for day-only forecasts.

    Units must agree. mom_sa_pct and mom_nsa_pct are nonannualized monthly
    percent changes, seasonally adjusted or unadjusted. yoy_sa_pct and
    yoy_nsa_pct are the corresponding year-on-year percent changes. Both
    sources must measure the same price index and population. The function
    cannot certify those definitions or recover missing first publications.

    The release index identifies when the error became knowable. The
    surprise column is actual minus forecast in percentage points. Missing
    forecasts for known releases and ambiguous vintages raise. A release
    after as_of cannot contribute, even for an earlier reference month.
    """
    if release_unit != forecast_unit or release_unit not in (
            "mom_sa_pct", "mom_nsa_pct", "yoy_sa_pct", "yoy_nsa_pct"):
        raise ValueError("select identical monthly or yearly percent-change units")
    if as_of is None or isinstance(as_of, (bool, int, float, np.number)):
        raise ValueError("as_of must be a timestamp")
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff):
        raise ValueError("as_of must be a timestamp")
    for frame, date, value in ((first_releases, "released_at", "actual"),
                               (forecasts, "forecast_at", "forecast")):
        if (not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates
                or not {"reference_month", date, value}.issubset(frame.columns)):
            raise ValueError(f"require reference_month, {date} and {value} columns")
        periods = frame["reference_month"]
        if periods.dtype != pd.PeriodDtype("M") or periods.isna().any():
            raise ValueError("reference_month must contain monthly periods")
        if (not pd.api.types.is_datetime64_any_dtype(frame[date].dtype)
                or frame[date].isna().any() or str(frame[date].dt.tz) != str(cutoff.tz)):
            raise ValueError(f"{date} must contain dates in the same time zone as as_of")
        if frame[value].dtype.kind not in "iuf":
            raise ValueError(f"{value} must be real numeric values")

    releases = first_releases.loc[first_releases.released_at <= cutoff,
                                  ["reference_month", "released_at", "actual"]].copy()
    if releases.reference_month.duplicated().any():
        raise ValueError("supply just the first publication of each reference month")
    dates = releases.released_at.dt.tz_localize(None).dt.to_period("M")
    if (dates < releases.reference_month).any():
        raise ValueError("released_at cannot precede the reference month")

    candidates = forecasts[["reference_month", "forecast_at", "forecast"]].merge(
        releases[["reference_month", "released_at"]], on="reference_month", validate="m:1")
    prior = candidates.loc[candidates.forecast_at < candidates.released_at]
    if prior.duplicated(["reference_month", "forecast_at"]).any():
        raise ValueError("ambiguous forecasts at the same time for one reference month")
    chosen = prior.sort_values("forecast_at").drop_duplicates("reference_month", keep="last")
    matched = releases.merge(chosen.drop(columns="released_at"), on="reference_month",
                             how="left", validate="1:1").set_index("released_at").sort_index()
    if matched.forecast_at.isna().any():
        raise ValueError("every known release requires a strictly earlier forecast")
    matched["surprise"] = matched.actual.astype(float) - matched.forecast.astype(float)
    if not np.isfinite(matched.surprise.to_numpy()).all():
        raise ValueError("matched actuals, forecasts and surprises must be finite")
    return matched

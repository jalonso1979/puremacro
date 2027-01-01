"""Return intervals from unadjusted closes and explicitly dated corporate actions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._research import dated_frame

__all__ = ["TotalReturnPanel", "total_return_panel"]


@dataclass(frozen=True)
class TotalReturnPanel:
    """Pass these aligned tables to backtest_portfolio or backtest_policy.

    eligibility marks a quote at the previous close. Additional investment
    restrictions can be imposed by intersecting this with another dated mask.
    settlements marks the final return of a security that converts to cash.
    """

    returns: pd.DataFrame
    eligibility: pd.DataFrame
    settlements: pd.DataFrame


def total_return_panel(
    closes: pd.DataFrame, *, distributions: pd.DataFrame | None = None,
    splits: pd.DataFrame | None = None, settlement_cash: pd.DataFrame | None = None,
) -> TotalReturnPanel:
    """Construct simple total returns in one currency, without filling gaps.

    Use unique security IDs, unadjusted positive closes and at least two
    dates. A security may list late. Once quoted, it must have a quote on
    each subsequent row through the end or an explicit cash settlement.
    Rows should be fine enough to value each action on its effective date.

    Optional action frames have exactly the close dates and columns. NaN
    means no event. Supply cash distributions per opening share, reinvested
    at that close, and splits as new shares per opening share. For example,
    a two-for-one split and a distribution of 0.50 per new share require
    splits=2 and distributions=1 per opening share. At settlement supply
    the net redemption amount per opening share, including zero for a total
    loss, in place of the closing quote. A separate final distribution is
    added once. Cash becomes available at that close.

    This convention excludes stock mergers, delayed proceeds, suspensions
    and reinvestments inside an interval. Never mix adjusted price histories
    with the same events a second time. Historical availability and coverage
    of the supplied instruments remain the caller's responsibility.
    """
    def numeric(frame, name):
        if (not isinstance(frame, pd.DataFrame)
                or any(dtype.kind not in "iuf" for dtype in frame.dtypes)):
            raise ValueError(f"{name} must be a numeric DataFrame")
        return dated_frame(frame, name, missing=True)

    quotes = numeric(closes, "closes")
    if len(quotes) < 2 or (quotes <= 0).any().any() or quotes.isna().all().any():
        raise ValueError("need at least two dates and positive quoted prices for each asset")

    def actions(frame, name):
        if frame is None:
            return pd.DataFrame(np.nan, index=quotes.index, columns=quotes.columns)
        table = numeric(frame, name)
        if not table.index.equals(quotes.index) or not table.columns.equals(quotes.columns):
            raise ValueError(f"{name} must match the dates and columns of closes")
        return table

    cash = actions(distributions, "distributions").fillna(0.)
    ratio = actions(splits, "splits").fillna(1.)
    payout = actions(settlement_cash, "settlement_cash")
    if (cash < 0).any().any() or (ratio <= 0).any().any() or (payout < 0).any().any():
        raise ValueError("cash amounts must be nonnegative and split ratios positive")
    prior = quotes.shift()
    listed = prior.notna()
    settled = payout.notna()
    if (settled & (quotes.notna() | ratio.ne(1))).any().any():
        raise ValueError("settlement replaces a quote and cannot also record a split")
    if (settled.cummax() & quotes.notna()).any().any():
        raise ValueError("a security cannot resume trading after settlement")
    if (~listed & (settled | ratio.ne(1) | cash.ne(0))).any().any():
        raise ValueError("an action requires an opening quote")
    if (listed & quotes.isna() & ~settled).any().any():
        raise ValueError("missing close after listing requires explicit settlement cash")
    values = quotes.where(~settled, payout) * ratio + cash
    returns = values / prior - 1
    if not np.isfinite(returns.to_numpy()[listed.to_numpy()]).all():
        raise ValueError("nonfinite total return")
    return TotalReturnPanel(returns.iloc[1:], listed.iloc[1:], settled.iloc[1:])

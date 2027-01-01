"""Dated execution costs relative to the prices used to mark holdings."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ._research import dated_frame

__all__ = ["ExecutionCosts"]


def _panel(frame, name, reference=None):
    if (not isinstance(frame, pd.DataFrame)
            or any(dtype.kind not in "iuf" for dtype in frame.dtypes)):
        raise ValueError(f"{name} must be a real numeric DataFrame")
    out = dated_frame(frame, name, missing=True)
    if reference is not None and (
        not out.index.equals(reference.index) or not out.columns.equals(reference.columns)
        or not out.isna().equals(reference.isna())
    ):
        raise ValueError(f"{name} must match dates, assets and missing quotes exactly")
    return out


@dataclass(frozen=True)
class ExecutionCosts:
    """Additional basis points per dollar of risky notional at each close.

    Supply two aligned panels of nonnegative rates or call from_quotes with
    prices. Both sides may be missing together. A rebalance requires rates
    for every current or desired holding. A withdrawal sale requires them
    for each asset sold. Missing quotes are never carried forward.
    """

    buy_bps: pd.DataFrame
    sell_bps: pd.DataFrame

    def __post_init__(self):
        buy = _panel(self.buy_bps, "buy_bps")
        sell = _panel(self.sell_bps, "sell_bps", buy)
        for name, frame in (("buy_bps", buy), ("sell_bps", sell)):
            a = frame.to_numpy()
            if np.any((a < 0) | (a >= 10_000)):
                raise ValueError(f"{name} must be in [0, 10000)")
            object.__setattr__(self, name, frame)

    @classmethod
    def from_quotes(
        cls, bid: pd.DataFrame, ask: pd.DataFrame, *, mark: pd.DataFrame | None = None,
    ) -> ExecutionCosts:
        """Convert contemporaneous bid, ask and mark prices into side costs.

        The default mark is the midpoint. Supply the same marks that underlie
        the return panel, each inside its spread. All prices must be positive
        on a common share basis. This assumes execution at the quoted prices
        with sufficient depth. It does not model impact or partial fills.
        """
        low = _panel(bid, "bid")
        high = _panel(ask, "ask", low)
        mid = low + (high - low) / 2 if mark is None else _panel(mark, "mark", low)
        if ((low <= 0) | (low > mid) | (mid > high)).to_numpy().any():
            raise ValueError("quotes must satisfy 0 < bid <= mark <= ask")
        return cls((high - mid) / mid * 10_000, (mid - low) / mid * 10_000)

    def _snapshot(self, returns, cost):
        # pandas objects are mutable, even inside a frozen dataclass.
        copy = ExecutionCosts(self.buy_bps, self.sell_bps)
        if (not copy.buy_bps.index.equals(returns.index)
                or not copy.buy_bps.columns.equals(returns.columns)):
            raise ValueError("execution_costs must match the exact return dates and assets")
        for frame in (copy.buy_bps, copy.sell_bps):
            if np.any(cost + frame.to_numpy() / 10_000 >= 1):
                raise ValueError("combined costs must be below 10000 bps")
        return copy

    def _rates(self, t, active):
        buy = self.buy_bps.iloc[t].to_numpy()
        sell = self.sell_bps.iloc[t].to_numpy()
        missing = np.isnan(buy) & active
        if missing.any():
            names = self.buy_bps.columns[missing].tolist()
            raise ValueError(f"missing execution costs for {names} at {self.buy_bps.index[t]}")
        return np.where(active, buy, 0.) / 10_000, np.where(active, sell, 0.) / 10_000


def _fill(target, previous, cost, rates=None):
    """Solve the post-cost budget. Side rates are incremental fractions."""
    def fee(trade):
        base = cost * np.abs(trade).sum()
        if rates is None:
            return base
        buy, sell = rates
        return base + buy @ np.maximum(trade, 0.) + sell @ np.maximum(-trade, 0.)

    q = brentq(lambda z: z + fee(z * target - previous) - 1., 0., 1., xtol=5e-15)
    trades = q * target - previous
    return q, trades, float(fee(trades))

"""Implementation shortfall from time-stamped orders, fills and quotes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ._research import ResearchReport

__all__ = ["ExecutionReport", "implementation_shortfall"]

_ORDER = ("order_id", "asset", "decision_at", "quantity")
_FILL = ("fill_id", "order_id", "filled_at", "quantity", "price", "commission")
_QUOTE = ("asset", "quoted_at", "bid", "ask")
_COSTS = ("timing_cost", "quoted_cost", "price_improvement", "spread_cost", "commission",
          "execution_cost")
_TOTAL = (*_COSTS, "opportunity_cost", "shortfall")


@dataclass(frozen=True)
class ExecutionReport(ResearchReport):
    """Execution analysis by order, by fill, and across the submitted book.

    The two tables retain input row order, indexed by order_id and fill_id.
    Times, including the matched quote timestamps, are in UTC. Positive costs
    reduce performance. Positive price_improvement reduces quoted_cost.
    See implementation_shortfall for the notional and sign conventions.
    """

    orders: pd.DataFrame
    fills: pd.DataFrame
    totals: pd.Series

    def to_dataframe(self) -> pd.DataFrame:
        """One row per order including orders with no executions."""
        return self.orders.reset_index().copy()


def _table(data, name, columns):
    if (not isinstance(data, pd.DataFrame) or data.columns.has_duplicates
            or (name != "fills" and data.empty) or not set(columns).issubset(data.columns)):
        raise ValueError(f"{name} requires a DataFrame with columns {', '.join(columns)}")
    out = data.loc[:, list(columns)].reset_index(drop=True).copy()
    for key in ("asset", "order_id", "fill_id"):
        if key not in out:
            continue
        if any(not isinstance(x, str) or not x or x != x.strip() for x in out[key]):
            raise ValueError(f"{name}.{key} requires nonempty strings without surrounding spaces")
        out[key] = out[key].astype(object)
    for key in ("quantity", "price", "commission", "bid", "ask"):
        if key not in out:
            continue
        if len(out) and out[key].dtype.kind not in "iuf":
            raise ValueError(f"{name}.{key} must be numeric")
        out[key] = out[key].astype(float)
        if not np.isfinite(out[key]).all():
            raise ValueError(f"{name}.{key} must be finite")
    if "quantity" in out and (out.quantity == 0).any():
        raise ValueError(f"{name}.quantity cannot be zero")
    if name == "quotes":
        if ((out.bid <= 0) | (out.ask < out.bid)).any():
            raise ValueError("quotes require 0 < bid <= ask")
        return out
    index = "order_id" if name == "orders" else "fill_id"
    if out[index].duplicated().any():
        raise ValueError(f"duplicate {index}")
    return out.set_index(index)


def _utc(values, name):
    # Parse separately so UTC conversion cannot silently localize naive times.
    try:
        if isinstance(values, pd.Series) and isinstance(values.dtype, pd.DatetimeTZDtype):
            if values.isna().any():
                raise ValueError
            return pd.DatetimeIndex(values.dt.tz_convert("UTC"), dtype="datetime64[ns, UTC]")
        times = [pd.Timestamp(value) for value in values]
        if any(pd.isna(t) or t.tz is None for t in times):
            raise ValueError
        return pd.DatetimeIndex([t.tz_convert("UTC") for t in times], dtype="datetime64[ns, UTC]")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} requires timezone-aware timestamps") from exc


def _match(events, key, quotes, max_age, exact):
    """Backward match within one asset, restoring the caller's row order."""
    if events.empty:
        return quotes.iloc[:0].set_index(events.index)
    left = events[["asset", key]].sort_values(key, kind="stable")
    joined = pd.merge_asof(left, quotes, by="asset", left_on=key, right_on="quoted_at",
                           direction="backward", allow_exact_matches=exact, tolerance=max_age)
    missing = joined.quoted_at.isna()
    if missing.any():
        row = joined.loc[missing].iloc[0]
        raise ValueError(f"missing or stale quote for {row.asset} at {key} {row[key]}")
    joined.index = left.index
    return joined.reindex(events.index)


def _basis_points(table, names):
    amount = table["decision_notional"]
    if (amount <= 0).any() or not np.isfinite(amount).all():
        raise ValueError("decision_notional must be finite and positive")
    for key in names:
        scaled = (table[key] / amount) * 10_000
        if key in ("opportunity_cost", "shortfall"):
            scaled_check = scaled[table[key].notna()]
        else:
            scaled_check = scaled
        if not np.isfinite(scaled_check).all():
            raise ValueError(f"nonfinite {key} or basis points")
        table[f"{key}_bps"] = scaled


def implementation_shortfall(
    orders: pd.DataFrame, fills: pd.DataFrame, quotes: pd.DataFrame, *,
    max_age: str | pd.Timedelta, horizon_at: Any = None, allow_exact_matches: bool = False,
) -> ExecutionReport:
    """Compare actual fills to executing all requested shares at the decision midpoint.

    Supply three tables in one currency on the same share basis.

    * orders: order_id, asset, decision_at, quantity.
    * fills: fill_id, order_id, filled_at, quantity, price, commission.
      Optional asset must agree with the order. Commission is a nonnegative
      amount per fill, including zero. A table with only headers is valid.
    * quotes: asset, quoted_at, bid, ask. Each asset/time pair must be unique.
      Use the time at which each quote was observable.

    IDs and assets are nonempty strings. Order IDs and fill IDs each uniquely
    identify rows. Quantities are signed, positive for buys and negative for
    sells. Fractional shares and multiple fills at one time are permitted.
    All times must be timezone-aware. Match the last same-asset quote strictly
    before each event, at most max_age old. Set allow_exact_matches=True only
    if a simultaneous quote was already available. No forward matching.

    horizon_at is an optional timestamp or a Series indexed by all order IDs.
    It must be at or after the decision and all fills. The horizon midpoint
    values the unfilled quantity only. Without it, incomplete orders and their
    book have unknown opportunity_cost and shortfall, not a zero cost.

    For each fill with signed quantity q, timing_cost is q times the change
    from decision midpoint to fill midpoint. spread_cost is q times the fill
    price less the fill midpoint. Equivalently, it is the cost of crossing to
    the displayed ask (buy) or bid (sell) minus price_improvement. Improvement
    can be negative. This one-way measure is not a regulatory spread statistic.

    execution_cost sums timing_cost, spread_cost and commission. shortfall
    adds remaining signed quantity times the horizon minus decision midpoint
    (Perold, 1988, The Implementation Shortfall: Paper versus Reality).
    Each _bps column divides the corresponding amount by decision_notional
    and multiplies by 10,000. Fill notionals use absolute executed quantity
    times decision midpoint. Order notionals use absolute requested quantity.
    The book uses the sum of order notionals, with no buy/sell netting.

    This is an attribution of observed trades. It does not infer market
    impact, broker settlement, dividends, splits, FX or financing costs.
    """
    if not isinstance(max_age, (str, pd.Timedelta)):
        raise ValueError("max_age must be a duration string or Timedelta")
    age = pd.Timedelta(max_age)
    if pd.isna(age) or age <= pd.Timedelta(0):
        raise ValueError("max_age must be positive")
    if not isinstance(allow_exact_matches, (bool, np.bool_)):
        raise ValueError("allow_exact_matches must be boolean")
    o = _table(orders, "orders", _ORDER)
    f = _table(fills, "fills", _FILL)
    q = _table(quotes, "quotes", _QUOTE)
    o["decision_at"] = _utc(o.decision_at, "decision_at")
    f["filled_at"] = _utc(f.filled_at, "filled_at")
    q["quoted_at"] = _utc(q.quoted_at, "quoted_at")
    if q.duplicated(["asset", "quoted_at"]).any():
        raise ValueError("duplicate quote for asset and quoted_at")
    q = q.sort_values("quoted_at", kind="stable")
    q["mid"] = q.bid + (q.ask - q.bid) / 2
    if not f.order_id.isin(o.index).all():
        raise ValueError("unknown order_id in fills")
    f["asset"] = f.order_id.map(o.asset).astype(object)
    if "asset" in fills and not f.asset.reset_index(drop=True).eq(
            fills["asset"].reset_index(drop=True)).fillna(False).all():
        raise ValueError("fill asset does not match order")
    if (f.price <= 0).any() or (f.commission < 0).any():
        raise ValueError("positive fill price and nonnegative commission required")
    if (np.sign(f.quantity) != np.sign(f.order_id.map(o.quantity))).any():
        raise ValueError("fill quantity has the wrong side")
    if (f.filled_at < f.order_id.map(o.decision_at)).any():
        raise ValueError("fill precedes decision")
    grouped = f.groupby("order_id", sort=False)
    o["n_fills"] = grouped.size().reindex(o.index, fill_value=0)
    o["filled_quantity"] = grouped.quantity.sum().reindex(o.index, fill_value=0.)
    left = o.quantity - o.filled_quantity
    # Allow only rounding noise when adding fractional shares, e.g. .1 + .2.
    o["remaining_quantity"] = left.mask(left.abs() <= 4 * np.finfo(float).eps * o.quantity.abs(), 0.)
    if (o.remaining_quantity * np.sign(o.quantity) < 0).any():
        raise ValueError("fills exceed ordered quantity")

    decision = _match(o, "decision_at", q, age, bool(allow_exact_matches))
    o["decision_quote_at"] = decision.quoted_at
    o["decision_mid"] = decision.mid
    o["decision_notional"] = o.quantity.abs() * o.decision_mid
    hit = _match(f, "filled_at", q, age, bool(allow_exact_matches))
    f["decision_mid"] = f.order_id.map(o.decision_mid)
    f["decision_notional"] = f.quantity.abs() * f.decision_mid
    f["fill_quote_at"] = hit.quoted_at
    f["fill_mid"] = hit.mid
    f["touch"] = hit.ask.where(f.quantity > 0, hit.bid)
    f["timing_cost"] = f.quantity * (f.fill_mid - f.decision_mid)
    f["quoted_cost"] = f.quantity * (f.touch - f.fill_mid)
    f["price_improvement"] = f.quantity * (f.touch - f.price)
    f["spread_cost"] = f.quantity * (f.price - f.fill_mid)
    f["execution_cost"] = f.timing_cost + f.spread_cost + f.commission
    _basis_points(f, _COSTS)
    o[list(_COSTS)] = f.groupby("order_id")[list(_COSTS)].sum().reindex(o.index, fill_value=0.)

    unfilled = o.remaining_quantity != 0
    o["opportunity_cost"] = 0.
    o["horizon_at"] = pd.Series(pd.NaT, index=o.index, dtype="datetime64[ns, UTC]")
    o["horizon_quote_at"] = o.horizon_at
    o["horizon_mid"] = np.nan
    if horizon_at is None:
        o.loc[unfilled, "opportunity_cost"] = np.nan
    else:
        if isinstance(horizon_at, pd.Series):
            if horizon_at.index.has_duplicates or set(horizon_at.index) != set(o.index):
                raise ValueError("horizon_at Series must be indexed by all order IDs")
            values = horizon_at.reindex(o.index)
        else:
            values = [horizon_at] * len(o)
        o["horizon_at"] = _utc(values, "horizon_at")
        if (o.horizon_at < o.decision_at).any() or (f.filled_at > f.order_id.map(o.horizon_at)).any():
            raise ValueError("horizon_at precedes a decision or fill")
        mark = _match(o.loc[unfilled], "horizon_at", q, age, bool(allow_exact_matches))
        o["horizon_quote_at"] = mark.quoted_at
        o["horizon_mid"] = mark.mid
        o.loc[unfilled, "opportunity_cost"] = o.remaining_quantity * (o.horizon_mid - o.decision_mid)
    o["shortfall"] = o.execution_cost + o.opportunity_cost
    _basis_points(o, _TOTAL)
    totals = o[["decision_notional", *_TOTAL]].sum(skipna=False).to_frame().T
    _basis_points(totals, _TOTAL)
    return ExecutionReport(o, f, totals.iloc[0].rename("total"))

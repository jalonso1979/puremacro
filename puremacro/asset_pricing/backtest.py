"""Long-only historical portfolio accounting with explicit execution timing.

Returns at row t cover the interval ending t. Target decisions are dated after
that close. Default lag=2 executes at the next close and earns the subsequent
interval. Lag=1 explicitly assumes execution at the decision close. This is a
period accounting model, not an intraday execution or broker simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Callable

import numpy as np
import pandas as pd

from .execution import ExecutionCosts, _fill
from ._research import ResearchReport, dated_frame, finite, integer
from ._validate import _validate_returns

__all__ = ["BacktestResult", "PortfolioState", "backtest_portfolio", "backtest_policy",
           "walk_forward_weights", "replay_backtest"]


def _encode(frame: pd.DataFrame) -> dict[str, Any]:
    frequency = frame.index.freqstr
    # A custom holiday calendar cannot be reconstructed from the generic 'C'
    # alias. Its exact observed dates survive; omit a misleading frequency hint.
    if frequency is not None and pd.tseries.frequencies.to_offset(frequency) != frame.index.freq:
        frequency = None
    return {"dates": [x.isoformat() for x in frame.index],
            "timezone": str(frame.index.tz) if frame.index.tz is not None else None,
            "frequency": frequency, "columns": list(frame.columns),
            "values": [[None if pd.isna(x) else float(x) for x in row]
                       for row in frame.to_numpy()]}


def _decode(record: dict[str, Any]) -> pd.DataFrame:
    zone = record.get("timezone")
    # Timestamp.isoformat() omits the fractional part for whole seconds.
    # Pandas' default parser infers one format from the first observation,
    # which rejects later rows with a different subsecond precision.
    dates = pd.to_datetime(record["dates"], utc=zone is not None, format="ISO8601")
    if zone is not None:
        dates = dates.tz_convert(zone)
    dates = pd.DatetimeIndex(dates, freq=record.get("frequency"))
    return pd.DataFrame(record["values"], index=dates,
                        columns=record["columns"], dtype=float)


def _json(record: Any) -> str:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class PortfolioState:
    """Information available when placing a new order at a decision close.

    Risky weights and cash reflect returns and external flows through date.
    Pending rows are previous decisions, indexed by order date, whose first
    return interval has not started yet. The earliest may execute at this
    close. No future dates, flows, prices or eligibility flags are supplied.
    If the run includes settlements, settled marks all securities converted
    to cash through this close. When execution_costs are supplied, buy_bps
    and sell_bps give incremental rates at the decision close. Future fill
    costs can differ. All pandas objects are independent snapshots.
    """

    date: pd.Timestamp
    wealth: float
    weights: pd.Series
    cash_weight: float
    cash_flow: float
    pending: pd.DataFrame
    execution_lag: int
    cost_bps: float
    settled: pd.Series | None = None
    buy_bps: pd.Series | None = None
    sell_bps: pd.Series | None = None

    @property
    def cash(self) -> float:
        """Cash balance in the initial wealth currency."""
        return self.wealth * self.cash_weight


@dataclass(frozen=True)
class BacktestResult(ResearchReport):
    """Owned ledger/weights/trades and a JSON replay recipe, without callbacks.

    Frozen attributes do not make pandas objects deeply immutable. ``to_json``
    exports the original input recipe independently of edits to display frames.
    Costs and turnover in the ledger are fractions of wealth before trading;
    weights are fractions after costs, before the period return.
    """

    ledger: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    input_sha256: str
    _recipe_json: str

    @property
    def targets(self) -> pd.DataFrame:
        """Saved decisions before execution lag. All-missing rows mean no order."""
        return _decode(json.loads(self._recipe_json)["targets"])

    def to_dataframe(self) -> pd.DataFrame:
        return self.ledger.rename_axis("date").reset_index().copy()

    def to_json(self) -> str:
        recipe = json.loads(self._recipe_json)
        version = _schema_version(recipe)
        return _json({"schema": f"puremacro.backtest.v{version}",
                      "input_sha256": self.input_sha256, "recipe": recipe})

    def plot(self, ax: Any = None, show: bool = False):
        from ._results import _new_ax, _finish
        fig, ax, given = _new_ax(ax)
        ax.plot(self.ledger.index, self.ledger["wealth"])
        ax.set(xlabel="date", ylabel="wealth after costs", title="Historical portfolio")
        return _finish(fig, ax, given, show)


def _schema_version(recipe):
    if "execution_costs" in recipe:
        return 4
    if "settlements" in recipe:
        return 3
    return 2 if "initial_weights" in recipe or "cash_flows" in recipe else 1


def backtest_portfolio(
    returns: pd.DataFrame, targets: pd.DataFrame, *, execution_lag: int = 2,
    cost_bps: float = 0.0, cash_returns: float | pd.Series = 0.0,
    initial_wealth: float = 1.0, eligibility: pd.DataFrame | None = None,
    initial_weights: pd.Series | None = None, cash_flows: pd.Series | None = None,
    settlements: pd.DataFrame | None = None,
    execution_costs: ExecutionCosts | None = None, check_scale: bool = True,
) -> BacktestResult:
    """Evaluate sparse, dated target weights with self-financing cash accounting.

    All weights are nonnegative and sum to at most one; the residual is cash.
    A wholly NaN target row means no trade. Other target rows must be complete.
    No-trade intervals retain actual holdings, allowing weights to drift.
    Missing returns are permitted only for assets with exactly zero exposure.
    A -100% return is allowed; values below -100% are invalid.

    ``eligibility`` has the same index/columns as returns and contains booleans
    known at the start of each interval. An ineligible held/targeted asset is
    an error. Supply actual terminal returns and mark their dates in the
    optional boolean settlements frame. After that interval's return the
    entire position becomes cash before any external flow or policy decision.
    This is a net cash redemption, with no additional turnover or trading fee.
    All later returns for this security must be absent. Orders for exposure
    after settlement raise, including orders submitted before the event.
    The ledger records settlement_cash in currency units when supplied.

    Proportional costs charge each risky purchase/sale (not the cash leg).
    For pretrade risky weights v and desired post-cost weights w, solve
    q + fees(q*w-v) = 1. Wealth after costs is q times pretrade wealth.
    Optional execution_costs panels add asset-specific buy and sell rates
    to cost_bps. Use the same dates, assets and marks as returns. Orders
    first earning return t pay rates at close t-1. Withdrawal sales after
    that return pay rates at close t. Ledger cost includes both components.
    execution_cost isolates the incremental charges as a fraction of
    opening wealth.
    Targets beyond the last executable interval are retained in the recipe
    but produce no trades. External targets may contain user-created look-ahead;
    a lag alone cannot certify their information set.

    initial_weights are existing risky positions (no entry fee). The remainder
    is cash. Optional cash_flows are dated amounts, positive for deposits and
    negative for withdrawals, applied after returns before each decision.
    Withdrawals use cash first, then sell risky holdings proportionally with
    costs. Exhaustion raises. Net returns exclude external flows and include
    sale costs. For flow runs the ledger adds cash_flow (currency units) and
    withdrawal_turnover (fraction of opening wealth). Trades net any such
    sales against opening trades. Turnover counts both legs in full.
    """
    return _run_backtest(
        returns, targets, execution_lag=execution_lag, cost_bps=cost_bps,
        cash_returns=cash_returns, initial_wealth=initial_wealth, eligibility=eligibility,
        initial_weights=initial_weights, cash_flows=cash_flows, settlements=settlements,
        execution_costs=execution_costs, check_scale=check_scale)


def backtest_policy(
    returns: pd.DataFrame,
    policy: Callable[[pd.DataFrame, PortfolioState], pd.Series | None], *,
    min_history: int = 20, rebalance_every: int = 1, window: int | None = None,
    execution_lag: int = 2, cost_bps: float = 0.0,
    cash_returns: float | pd.Series = 0.0, initial_wealth: float = 1.0,
    initial_weights: pd.Series | None = None, cash_flows: pd.Series | None = None,
    eligibility: pd.DataFrame | None = None, settlements: pd.DataFrame | None = None,
    execution_costs: ExecutionCosts | None = None, check_scale: bool = True,
) -> BacktestResult:
    """Evaluate decisions made from trailing returns and actual portfolio state.

    At the close of row t, policy(history, state) sees observations through
    t and owned copies of drifted weights and pending targets. Return a Series
    of post-cost risky weights in asset order, or None to submit no order.
    Existing orders remain in force. No order is different from rebalancing
    to today's weights after another period of drift.

    The order first earns the return at row t + execution_lag. At the default
    lag of two, the execution price and pretrade holdings can change between
    decision and fill. Any predicted costs and turnover are estimates only.
    The ledger charges actual trades. Decisions beyond the executable horizon
    are retained. As with walk_forward_weights, caller-owned external data
    are outside the history restriction.

    See backtest_portfolio for the identical cash-flow and cost conventions.
    replay_backtest reproduces the realized targets without running the policy.
    """
    if not callable(policy):
        raise TypeError("policy must be callable")
    minimum = integer(min_history, "min_history")
    step = integer(rebalance_every, "rebalance_every")
    if window is not None:
        window = integer(window, "window")
        if window < minimum:
            raise ValueError("window cannot be shorter than min_history")
    return _run_backtest(
        returns, None, policy=policy, minimum=minimum, step=step, window=window,
        execution_lag=execution_lag, cost_bps=cost_bps, cash_returns=cash_returns,
        initial_wealth=initial_wealth, eligibility=eligibility, initial_weights=initial_weights,
        cash_flows=cash_flows, settlements=settlements,
        execution_costs=execution_costs, check_scale=check_scale)


def _policy_weights(value: Any, assets: pd.Index) -> np.ndarray:
    if not isinstance(value, pd.Series) or not value.index.equals(assets):
        raise ValueError("policy must return a Series with the exact observation columns")
    vals = np.ascontiguousarray(value.to_numpy(dtype=float, copy=True))
    if not np.isfinite(vals).all() or np.any(vals < 0) or vals.sum() > 1 + 1e-12:
        raise ValueError("policy weights must be finite, nonnegative and sum to at most one")
    return vals


def _run_backtest(
    returns, targets, *, execution_lag, cost_bps, cash_returns, initial_wealth,
    eligibility, initial_weights, cash_flows, settlements, execution_costs, check_scale, policy=None,
    minimum=1, step=1, window=None,
) -> BacktestResult:
    r = dated_frame(returns, "returns", missing=True)
    w = (dated_frame(targets, "targets", missing=True) if policy is None else
         pd.DataFrame(np.nan, index=r.index, columns=r.columns))
    lag = integer(execution_lag, "execution_lag")
    cost = finite(cost_bps, "cost_bps", 0) / 10_000
    if cost >= 1:
        raise ValueError("cost_bps must be below 10000")
    costs = None
    if execution_costs is not None:
        if not isinstance(execution_costs, ExecutionCosts):
            raise TypeError("execution_costs must be an ExecutionCosts instance")
        costs = execution_costs._snapshot(r, cost)
    wealth = finite(initial_wealth, "initial_wealth", 0)
    if wealth == 0:
        raise ValueError("initial_wealth must be positive")
    if not r.columns.equals(w.columns) or not w.index.isin(r.index).all():
        raise ValueError("targets must use the exact return columns and a subset of return dates")
    a = r.to_numpy()
    if np.any(a < -1):
        raise ValueError("simple returns cannot be below -1")
    if check_scale:
        for col in r:
            observed = r[col].dropna()
            if len(observed):
                _validate_returns(observed, f"returns[{col}]")
    # Match the per-order reduction used by callbacks. For a strided pandas
    # panel a different summation order can change the last bit at the budget
    # boundary and propagate through every later trade. Keep w unmodified for
    # the input recipe, including when no reindexing was needed.
    orders = np.array(w.reindex(r.index), dtype=float, order="C", copy=True)
    present = ~np.isnan(orders)
    complete = present.all(axis=1)
    if (present.any(axis=1) & ~complete).any():
        raise ValueError("a target row must be wholly missing or wholly specified")
    specified = np.ascontiguousarray(orders[complete])
    totals = specified.sum(axis=1)
    if np.any(specified < 0) or np.any(totals > 1 + 1e-12):
        raise ValueError("target weights must be nonnegative and sum to at most one")
    # Roundoff-only normalization, never an economic leverage correction.
    orders[complete] = specified / np.maximum(1., totals)[:, None]
    if isinstance(cash_returns, pd.Series):
        if not cash_returns.index.equals(r.index):
            raise ValueError("cash_returns must have exactly the return dates")
        rf = cash_returns.to_numpy(dtype=float, copy=True)
    else:
        rf = np.full(len(r), finite(cash_returns, "cash_returns"))
    if not np.isfinite(rf).all() or np.any(rf <= -1):
        raise ValueError("cash_returns must be finite and above -1")
    def mask(frame, name):
        if (not isinstance(frame, pd.DataFrame) or not frame.index.equals(r.index)
                or not frame.columns.equals(r.columns)
                or not all(pd.api.types.is_bool_dtype(d) for d in frame.dtypes)
                or frame.isna().any().any()):
            raise ValueError(f"{name} must be an exactly aligned boolean DataFrame")
        return frame.to_numpy(dtype=bool, copy=True)

    allowed = np.ones(r.shape, dtype=bool) if eligibility is None else mask(eligibility, "eligibility")
    events = None if settlements is None else mask(settlements, "settlements")
    if events is not None:
        if (events.sum(axis=0) > 1).any() or not np.isfinite(a[events]).all():
            raise ValueError("each settlement needs a unique finite terminal return")
        if (np.logical_or.accumulate(events, axis=0)[:-1] & np.isfinite(a[1:])).any():
            raise ValueError("returns after settlement are invalid")
    retired = np.zeros(r.shape[1], dtype=bool)
    proceeds = np.zeros(len(r))
    flows = np.zeros(len(r))
    if cash_flows is not None:
        if (not isinstance(cash_flows, pd.Series)
                or not isinstance(cash_flows.index, pd.DatetimeIndex)
                or cash_flows.index.has_duplicates or not cash_flows.index.isin(r.index).all()):
            raise ValueError("cash_flows must be a Series on unique return dates")
        flows = cash_flows.reindex(r.index, fill_value=0.).to_numpy(dtype=float, copy=True)
        if not np.isfinite(flows).all():
            raise ValueError("cash_flows must be finite")
    start = np.zeros(r.shape[1])
    if initial_weights is not None:
        if (not isinstance(initial_weights, pd.Series) or initial_weights.index.has_duplicates
                or set(initial_weights.index) != set(r.columns)):
            raise ValueError("initial_weights must be a Series matching the assets")
        start = np.ascontiguousarray(initial_weights.reindex(r.columns).to_numpy(dtype=float, copy=True))
        if not np.isfinite(start).all() or np.any(start < 0) or start.sum() > 1 + 1e-12:
            raise ValueError("initial_weights must be finite, long-only and unlevered")
    weights = start / max(1., start.sum())
    units = wealth * weights  # asset wealth, not share counts
    cash = wealth * max(0., 1 - weights.sum())
    withdrawal_turnover = np.zeros(len(r))
    side_costs = np.zeros(len(r))
    held = np.zeros(r.shape)
    trades = np.zeros(r.shape)
    rows = []
    for t, date in enumerate(r.index):
        before = wealth
        previous = units / before
        q = 1.0
        fee = 0.
        if t >= lag and not np.isnan(orders[t - lag]).all():
            target = orders[t - lag]
            rates = (None if costs is None else
                     costs._rates(t - 1, (target > 0) | (previous > 0)))
            q, trades[t], fee = _fill(target, previous, cost, rates)
            if rates is not None:
                side_costs[t] = fee - cost * np.abs(trades[t]).sum()
            units = before * q * target
            cash = before * q * max(0., 1 - target.sum())
        exposure = units / (before * q)
        if events is not None and np.any((units > 0) & retired):
            raise ValueError(f"order creates exposure after settlement at {date}")
        if np.any((units > 0) & ~allowed[t]):
            raise ValueError(f"ineligible exposure at {date}; supply a timely liquidation decision")
        if np.any((units > 0) & ~np.isfinite(a[t])):
            raise ValueError(f"missing return for a held asset at {date}")
        held[t] = exposure
        turnover = float(np.abs(trades[t]).sum())
        # Missing unheld values contribute exactly zero, not a fabricated return.
        pnl = float(np.dot(units[units > 0], a[t, units > 0]))
        cash_pnl = cash * rf[t]
        gross = (pnl + cash_pnl) / (before * q)
        units = np.where(units > 0, units * (1 + np.nan_to_num(a[t], nan=0.0)), 0.0)
        cash += cash_pnl
        if events is not None and events[t].any():
            proceeds[t] = units[events[t]].sum()
            cash += proceeds[t]
            units[events[t]] = 0.
            retired |= events[t]
        earned = float(units.sum() + cash)
        if not np.isfinite(earned) or earned <= 0:
            raise ValueError(f"portfolio exhausted or nonfinite at {date}")

        # Pay a close-of-period withdrawal from cash, then sell just enough
        # risky wealth to cover any shortfall *and* fees on that sale.
        flow = float(flows[t])
        cash += flow
        sale_rate = cost
        if cash < 0 and flow < 0:
            risky = units.sum()
            if costs is not None and risky > 0:
                _, sell = costs._rates(t, units > 0)
                sale_rate += float(sell @ (units / risky))
            sale = -cash / (1 - sale_rate)
            if sale >= risky:
                raise ValueError(f"withdrawal exhausts portfolio at {date}")
            sold = units * (sale / risky)
            units -= sold
            cash = 0.
            trades[t] -= sold / before
            withdrawal_turnover[t] = sale / before
            side_costs[t] += (sale_rate - cost) * withdrawal_turnover[t]
        sale_fee = sale_rate * withdrawal_turnover[t]
        wealth = float(units.sum() + cash)
        if not np.isfinite(wealth) or wealth <= 0:
            raise ValueError(f"portfolio exhausted or nonfinite after cash flow at {date}")
        expected = before * (1 - fee) * (1 + gross) - before * sale_fee + flow
        rows.append((gross, earned / before - 1 - sale_fee, wealth,
                     turnover + withdrawal_turnover[t], fee + sale_fee,
                     max(0., 1 - exposure.sum()), abs(wealth - expected)))

        if policy is not None and t + 1 >= minimum and (t + 1 - minimum) % step == 0:
            first = 0 if window is None else max(0, t + 1 - window)
            pending_start = max(0, t + 1 - lag)
            pending = pd.DataFrame(orders[pending_start:t].copy(),
                                   index=r.index[pending_start:t].copy(deep=True),
                                   columns=r.columns.copy(deep=True)).dropna(how="all")
            state = PortfolioState(
                date, wealth, pd.Series(units / wealth, index=r.columns.copy(deep=True),
                                        name="weight"),
                float(cash / wealth), flow, pending, lag, float(cost_bps),
                None if events is None else pd.Series(retired.copy(), index=r.columns.copy(deep=True),
                                                      name="settled"),
                None if costs is None else pd.Series(costs.buy_bps.iloc[t].to_numpy(copy=True),
                                                      index=r.columns.copy(deep=True), name=date),
                None if costs is None else pd.Series(costs.sell_bps.iloc[t].to_numpy(copy=True),
                                                      index=r.columns.copy(deep=True), name=date))
            history = r.iloc[first:t + 1].copy()
            history.index = history.index.copy(deep=True)
            history.columns = history.columns.copy(deep=True)
            decision = policy(history, state)
            if decision is not None:
                vals = _policy_weights(decision, r.columns)
                orders[t] = vals / max(1., vals.sum())
                w.iloc[t] = vals
    ledger = pd.DataFrame(rows, index=r.index, columns=["gross_return", "net_return", "wealth",
                          "turnover", "cost", "cash_weight", "accounting_residual"])
    if cash_flows is not None:
        ledger["cash_flow"] = flows
        ledger["withdrawal_turnover"] = withdrawal_turnover
    recipe = {"returns": _encode(r), "targets": _encode(w), "execution_lag": lag,
              "cost_bps": float(cost_bps), "cash_returns": _encode(pd.DataFrame({"cash": rf}, index=r.index)),
              "initial_wealth": float(initial_wealth), "eligibility": allowed.astype(int).tolist(),
              "check_scale": bool(check_scale)}
    if initial_weights is not None:
        recipe["initial_weights"] = start.tolist()
    if cash_flows is not None:
        recipe["cash_flows"] = flows.tolist()
    if events is not None:
        recipe["settlements"] = events.astype(int).tolist()
        ledger["settlement_cash"] = proceeds
    if costs is not None:
        recipe["execution_costs"] = [_encode(costs.buy_bps), _encode(costs.sell_bps)]
        ledger["execution_cost"] = side_costs
    encoded = _json(recipe)
    return BacktestResult(ledger, pd.DataFrame(held, index=r.index, columns=r.columns),
                          pd.DataFrame(trades, index=r.index, columns=r.columns),
                          hashlib.sha256(encoded.encode()).hexdigest(), encoded)


def replay_backtest(record: str) -> BacktestResult:
    """Verify and rerun a JSON input recipe; never deserialize executable code.

    The hash detects accidental changes, not malicious tampering. Results are
    recomputed by the currently installed engine; this is not a version pin.
    """
    obj = json.loads(record)
    recipe = obj.get("recipe", {})
    if obj.get("schema") != f"puremacro.backtest.v{_schema_version(recipe)}":
        raise ValueError("unsupported backtest schema")
    if hashlib.sha256(_json(recipe).encode()).hexdigest() != obj.get("input_sha256"):
        raise ValueError("backtest input checksum mismatch")
    r = _decode(recipe["returns"])
    return backtest_portfolio(r, _decode(recipe["targets"]), execution_lag=recipe["execution_lag"],
        cost_bps=recipe["cost_bps"], cash_returns=_decode(recipe["cash_returns"]).iloc[:, 0],
        initial_wealth=recipe["initial_wealth"], check_scale=recipe["check_scale"],
        initial_weights=(pd.Series(recipe["initial_weights"], index=r.columns)
                         if "initial_weights" in recipe else None),
        cash_flows=(pd.Series(recipe["cash_flows"], index=r.index)
                    if "cash_flows" in recipe else None),
        settlements=(pd.DataFrame(recipe["settlements"], index=r.index, columns=r.columns).astype(bool)
                     if "settlements" in recipe else None),
        execution_costs=(ExecutionCosts(*map(_decode, recipe["execution_costs"]))
                         if "execution_costs" in recipe else None),
        eligibility=pd.DataFrame(recipe["eligibility"], index=r.index, columns=r.columns).astype(bool))


def walk_forward_weights(
    observations: pd.DataFrame, policy: Callable[[pd.DataFrame], pd.Series], *,
    min_history: int = 20, rebalance_every: int = 1, window: int | None = None,
) -> pd.DataFrame:
    """Call a policy on a copy of the available history at each decision close.

    The callback must return a Series indexed by every asset, including explicit
    zero weights for excluded assets. Missing observations remain visible. This
    restricts supplied history, but cannot sandbox a callback's external state.
    Decisions remain unshifted; ``backtest_portfolio`` applies execution lag.
    """
    frame = dated_frame(observations, "observations", missing=True)
    minimum = integer(min_history, "min_history")
    step = integer(rebalance_every, "rebalance_every")
    if window is not None:
        window = integer(window, "window")
        if window < minimum:
            raise ValueError("window cannot be shorter than min_history")
    out = pd.DataFrame(np.nan, index=frame.index, columns=frame.columns)
    for t in range(minimum - 1, len(frame), step):
        start = 0 if window is None else max(0, t + 1 - window)
        decision = policy(frame.iloc[start:t + 1].copy())
        out.iloc[t] = _policy_weights(decision, frame.columns)
    return out

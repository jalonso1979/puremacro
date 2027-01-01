> 🇬🇧 English · 🇪🇸 [Español](es/investment_research.md)

# Portfolio, technical and fundamental research

These experimental routines extend
`puremacro.asset_pricing`. They work offline with supplied data and the existing
NumPy/SciPy/pandas stack. The older [risk and asset-pricing tests](asset_pricing.md)
remain available. No broker, market-data subscription or new runtime dependency
is required. The examples combine synthetic checks with dated
fund closures and a published inflation observation. The portfolio
comparisons use observed returns.

The [milestone plan](investment_research_milestones.md) records scope and evidence.
The executable sources are `notebooks/investment_research.py` and
`notebooks/investment_research_es.py`, with executed `.ipynb` counterparts.

## Historical evaluation and execution timing

A return dated **t** covers the interval ending at close **t**. A policy sees data
through that close and produces a decision. The default `execution_lag=2` executes
at the next close; the new holdings first earn the return dated **t+2**.
`execution_lag=1` explicitly assumes the decision could be executed at its own
close. Lags count rows, so the supplied index defines the trading calendar.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from puremacro import asset_pricing as ap

rng = np.random.default_rng(20261101)
dates = pd.date_range("2020-01-01", periods=300, freq="B")
returns = pd.DataFrame(
    rng.normal([.0002, .0003, .0001], [.008, .014, .006], (300, 3)),
    index=dates, columns=["equity_a", "equity_b", "bond"])
prices = 100 * (1 + returns).cumprod()

def minimum_variance(history):
    covariance = ap.estimate_covariance(history, method="ledoit_wolf")
    return ap.optimize_portfolio(covariance, max_weight=.7).as_series()

policies = {
    "equal_weight": lambda history: ap.equal_weight(history.columns),
    "minimum_variance": minimum_variance,
}
targets = {name: ap.walk_forward_weights(
    returns, policy, min_history=60, window=120, rebalance_every=20)
    for name, policy in policies.items()}
targets["momentum"] = ap.walk_forward_weights(
    prices, lambda history: ap.momentum_weights(history, lookback=40, top_n=2),
    min_history=60, window=120, rebalance_every=20)
runs = {name: ap.backtest_portfolio(returns, weights, cost_bps=15)
        for name, weights in targets.items()}
wealth = pd.DataFrame({name: run.ledger.wealth for name, run in runs.items()})
ax = wealth.plot(title="Synthetic portfolio paths after costs", ylabel="wealth")
plt.show()
print(runs["minimum_variance"].ledger.tail(2))
```

By default the portfolio starts in cash. Target rows are complete weights or entirely NaN
(no rebalance); weights are nonnegative and sum to at most one. The residual is
cash. Holdings drift between rebalances. Purchases and sales each pay `cost_bps`
on the risky notional; the cash leg pays no fee. For current risky weights **v**,
post-cost targets **w**, and cost rate **c**, the engine solves
`q + c * sum(abs(q*w - v)) = 1`. Wealth after trading is **q** times pretrade
wealth. This avoids funding both the target holdings and fees from the same cash.

`ledger` reports net returns, wealth, turnover, cost, cash weight and accounting
residual. Turnover and cost are fractions of pretrade wealth. `weights` are
post-cost/pre-return weights; `trades` are signed risky notionals divided by
pretrade wealth. `gross_return` describes the return on those same post-cost
holdings, not a separately simulated zero-cost strategy.

Missing returns are allowed only for assets with zero exposure. A missing held
return, an ineligible exposure or exhausted wealth raises. A boolean `eligibility`
frame must be known at the start of each interval. Supply actual terminal
returns and identify cash settlements as described below.
Asset and cash returns must already use a common portfolio currency; no FX
conversion occurs. Include dividends and other distributions in supplied total
returns when those belong in the evaluation.
Both `walk_forward_weights` and `backtest_policy` limit the history sent to
the rule. External data accessed by the rule and targets supplied by the
caller remain the caller's responsibility.

```python
record = runs["minimum_variance"].to_json()
replayed = ap.replay_backtest(record)
pd.testing.assert_frame_equal(replayed.ledger, runs["minimum_variance"].ledger)
print("Input checksum:", replayed.input_sha256)
```

Replay retains dated inputs, calendar/timezone, targets, eligibility and costs.
Custom holiday calendars retain their exact observed dates, not a reusable
pandas frequency rule.
It never stores executable callbacks. The checksum detects accidental input
changes; it is not authentication or a code-version pin. Record the installed
PureMacro version and environment alongside the recipe. Result attributes are
frozen, but pandas display frames remain mutable; their edits do not alter the
saved input recipe.

## What happens when a fund closes?

Start with one share each of two funds on their last trading day.
[iShares](https://www.ishares.com/us/products/closed-funds/updates) reports
both closing prices and final distributions. Use a single interval ending
on the stated distribution date. BELT pays less than its last close and
EAOK pays slightly more.

```python
event_dates = pd.to_datetime(["2026-08-12", "2026-08-17"])
closes = pd.DataFrame({"BELT": [40.04, np.nan], "EAOK": [28.16, np.nan]}, index=event_dates)
redemption = pd.DataFrame({"BELT": [np.nan, 39.926954], "EAOK": [np.nan, 28.166447]},
                          index=event_dates)
panel = ap.total_return_panel(closes, settlement_cash=redemption)
starting = closes.iloc[0]
closed = ap.backtest_portfolio(
    panel.returns, targets=panel.returns * np.nan,
    initial_wealth=starting.sum(), initial_weights=starting / starting.sum(),
    eligibility=panel.eligibility, settlements=panel.settlements,
)
np.testing.assert_allclose(closed.ledger.settlement_cash, [39.926954 + 28.166447])
pd.testing.assert_frame_equal(ap.replay_backtest(closed.to_json()).ledger, closed.ledger)
print(closed.ledger[["net_return", "wealth", "settlement_cash"]])
```

`total_return_panel` takes unadjusted closing prices in one currency.
Supply tables with the same dates and asset identifiers. Leave event cells
empty on ordinary days. A two-for-one split has `splits=2` and the
`distributions` amount is cash per **opening** share, reinvested at the
close. The final `settlement_cash` amount replaces the closing price.
An explicit zero records a write-off. Neither a missing price nor a
missing distribution implies a write-off.

A first quote allows exposure starting with the next interval. After a
settlement the proceeds move to cash before withdrawals and decisions.
`state.settled` shows the policy which securities have exited so far. An
order that would reopen an exited position raises. There is no trading
fee on the redemption itself. Provide proceeds net of any such charge.
This model has no intermediate trading during a suspension, stock exchange
ratio, or broker-specific payment delay. For an already adjusted total
return series, pass the series directly and avoid crediting events twice.

## Allocation and honest comparison

`estimate_covariance` offers sample covariance (T−1 divisor) and Ledoit–Wolf
shrinkage toward `trace(S)/N * I` (T divisor). No observations are dropped.
Sample means are descriptive: the allocator uses them only if the caller
explicitly passes them as `expected_returns`.

`optimize_portfolio` minimizes
`risk_aversion/2 * w' Sigma w - return_reward * mu'w + turnover_penalty * ||w-w_prev||1`
subject to full investment, nonnegative weights, per-asset caps and an optional
return floor. The L1 penalty uses auxiliary linear constraints. An independent
linear-program gradient bound checks the candidate's convex objective gap.
Infeasible or uncertified solves raise. The reported `optimality_gap` is in
objective units; acceptance compares the normalized gap and constraint violation
to `tolerance`. There is no silent equal-weight fallback or covariance ridge.
A negative final portfolio variance raises, even when a small negative
eigenvalue falls within the eigendecomposition's roundoff tolerance.

`previous_weights` should be the actual pretrade weights if the intention is to
penalize turnover from current holdings. An allocation penalty does not replace
execution fees in the historical ledger. Moments, return targets and penalties
must use consistent period units. `efficient_frontier` takes explicit return
floors; floors below the minimum-variance return repeat that portfolio.

```python
covariance = ap.estimate_covariance(returns.iloc[:150])
frontier = ap.efficient_frontier(
    covariance, expected_returns=np.array([.0002, .0003, .0001]),
    targets=[.00012, .00018, .00024], max_weight=.7)
print(frontier.round(6))

# The candidate family and all parameters above are fixed before this sample.
net = pd.DataFrame({name: run.ledger.net_return for name, run in runs.items()})
evaluation = net.iloc[150:]
comparison = ap.compare_strategies(
    evaluation[["minimum_variance", "momentum"]], evaluation.equal_weight,
    block_length=10, n_boot=499, seed=7)
print(comparison.to_dataframe())
print("Global max-test p-value:", comparison.global_pvalue)
print(ap.risk_summary(evaluation, periods_per_year=252).summary())
```

The comparison uses paired circular blocks, preserving cross-strategy dependence.
Its one-sided, nonstudentized, centered max statistic tests whether any supplied
candidate improves arithmetic mean net return over the benchmark. The Monte
Carlo correction is `(exceedances+1)/(B+1)`. The p-values cover the supplied family;
the intervals are **pointwise**, not simultaneous. Stationarity and suitable weak
dependence are assumptions, not tested guarantees. Include every configuration
searched on the evaluation sample. Omitted tuning attempts, regime shifts and
unrecorded costs are not corrected by this procedure. The illustrative split is
synthetic, not an independent empirical confirmation.

## Which holdings account for the worst losses?

A savings portfolio has grown away from its original equal weights. Given
current weights, which trades would reduce the average loss in the worst
tenth of return scenarios? How much can each holding contribute to that loss?

The first calculation uses equal weights as an illustrative starting point.
Replace them with the portfolio you actually hold. With full investment, a
turnover limit of 0.30 permits selling 15% of wealth and buying 15%. The
second calculation tests a separate rule with the same schedule and costs
as the earlier strategies. It omits the turnover limit because
`walk_forward_weights` passes only return history. The next section uses
`backtest_policy` to include the portfolio actually held.

```python
prior = ap.equal_weight(returns.columns)
choice = ap.optimize_expected_shortfall(
    returns.iloc[:120], alpha=.10, max_weight=.60,
    previous_weights=prior, max_turnover=.30, wasserstein_radius=.0005)
print(choice.to_dataframe())
print(choice.expected_shortfall, choice.robust_expected_shortfall)
np.testing.assert_allclose(choice.risk_contributions.sum(), choice.expected_shortfall)
assert choice.turnover <= .30 + 1e-9

def select(history):
    return ap.optimize_expected_shortfall(
        history, alpha=.10, max_weight=.70, wasserstein_radius=.0005).as_series()

orders = ap.walk_forward_weights(
    returns, select, min_history=60, window=120, rebalance_every=20)
trial = ap.backtest_portfolio(returns, orders, execution_lag=2, cost_bps=15)
scored = net.assign(robust=trial.ledger.net_return).iloc[150:]
print(ap.compare_expected_shortfall(
    scored[["robust", "minimum_variance"]], scored.equal_weight,
    alpha=.10, block_length=10, n_boot=499, seed=7))
```

- Use a dated table of one-period **simple total returns in decimals**.
  A column cap can be a Series indexed by asset. A date-indexed
  `probabilities` Series can assign more weight to some scenarios. Supply
  nonnegative masses summing to one. By default every row has equal mass.
- Expected shortfall (ES or CVaR) averages exactly `alpha` mass of the largest
  losses. At a tie the boundary mass is split proportionally. Negative
  contributions hedge losses in these scenarios. For a fixed portfolio use
  `ap.expected_shortfall(r, alpha=.10, method="fractional")`. The default
  historical method still includes all rows at its interpolated cutoff.
  See [Rockafellar and Uryasev](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf).
- `wasserstein_radius=0` trusts the supplied distribution. A positive radius
  allows the distribution to change. With Wasserstein distance of order one
  and L1 transport costs, worst-case ES adds `radius * max(weight) / alpha`.
  Moving the worst 10% of mass down by 0.005 in the largest holding costs
  0.0005 in this metric. This formula assumes unrestricted return support,
  which permits losses beyond 100% under stress. Choose a radius for a
  sensitivity exercise before evaluation. It carries no reliability guarantee.
  See [Kuhn, Shafiee and Wiesemann, §8](https://optimization-online.org/wp-content/uploads/2024/11/DRO-1.pdf#page=168).
- `target_return` constrains the ordinary scenario mean. The objective adds
  `turnover_penalty * turnover` to worst-case ES. The ledger separately charges
  realized trades. The solver checks feasibility and recomputes a lower bound
  using LP multipliers. Infeasibility or failed checks raise an error.
- A negative `difference` means smaller realized ES than the benchmark.
  Resample the same blocks of dates for every strategy, then find each
  strategy's own worst returns. The pointwise percentiles describe variation
  in the observed net series under weak dependence and stationarity. Short
  tails, structural shifts and tuning on the evaluation sample limit their use.

### A comparison with observed monthly returns

On the [25 US size and book-to-market portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/Data_Library/tw_5_ports.html),
monthly losses in the worst 10% averaged **8.83%** for equal weights,
**7.70%** for Ledoit–Wolf minimum variance, **7.70%** for scenario ES and
**7.72%** for robust ES. Robust ES traded 53.35% of wealth per year versus
46.62% for minimum variance. Their loss difference was 0.017 percentage
points with a paired 95% bootstrap range of −0.156 to 0.156 points. This
sample gives little reason to prefer the more complex rule.

Reproduce with `python -m tools.reference_validation.portfolio_selection`
from the source checkout. The script reads two cached French archives or
explicit ZIP paths. It scores January 1990 through December 2025 after a
rolling 120 months, with quarterly decisions, a two-row lag, a 20% cap,
10 basis points per purchase or sale, a fixed radius of 0.001 and 4,999
paired draws of 12-month blocks. These are revised academic returns. Costs
apply to switches between portfolios and omit trades within each portfolio.
The data cannot establish what an investor could have traded in real time.

## When is it worth paying to rebalance?

Selling one holding and buying another incurs two fees. If the reduction in
tail risk is small, keeping the current portfolio can be optimal. Following the
single-period approach in [Boyd et al.](https://web.stanford.edu/~boyd/papers/cvx_portfolio.html),
`rebalance_expected_shortfall` considers these costs when choosing the trades.
The sparse linear program optimizes the next return interval. Running it
every 20 days still uses a one-day objective when its inputs are daily.

For each dollar before trading, let `v` be current risky positions, `x` the
new risky positions and `b` the cash left after trading. At a proportional
rate `c = cost_bps / 10000`, a self-financing trade satisfies

```text
turnover = sum(abs(x - v))
fee = c * turnover
sum(x) + b = 1 - fee
loss = fee - returns @ x - cash_return * b
```

Minimize ES of these losses, plus `wasserstein_radius * max(x) / alpha` for
the optional stress above. Use a cash rate known when deciding. The default
permits holding everything in cash. Here cash must be 5–20% of **post-fee**
wealth and each risky weight can reach 60%. The turnover budget covers
purchases plus sales up to 50% of **pretrade** wealth. An optional
`target_return` constrains the mean net return under the supplied probabilities.

```python
def decide(history, holdings, cost_bps):
    return ap.rebalance_expected_shortfall(
        history, previous_weights=holdings, cost_bps=cost_bps,
        alpha=.10, min_cash=.05, max_cash=.20, max_weight=.60,
        max_turnover=.50, cash_return=.0001)

quote = decide(returns.iloc[:120], prior, 15)
print(quote.to_dataframe())
print(quote.cash_weight, quote.fee, quote.expected_shortfall)
print(quote.max_cash_shadow_price)
np.testing.assert_allclose((1 - quote.fee) * quote.weights - prior.to_numpy(),
                           quote.trades, atol=1e-12)
assert quote.optimality_gap < 1e-7
```

The example retains 20% in cash and pays about 4.79 basis points. The shadow
price of the cash ceiling is about 0.008. Increasing the ceiling by 0.01 could
reduce ES by roughly 0.00008 locally. The asset caps, cash bounds and optional
turnover limit each have a shadow price. At a kink, several values can be
valid. Solve again for a material change. The solver reconstructs fees from
actual trades and checks the result against a lower bound from the linear
program. Extreme stresses that make fictitious trading costs attractive can
prevent certification and raise an error.

### Decide from the account at each close

`backtest_policy` passes trailing returns and a `PortfolioState` to the rule.
The state includes holdings after returns and external cash flows, wealth,
cash and any pending targets. Here the rule waits for pending orders and
skips a trade when the existing portfolio ties for best. Returning `None`
leaves previous orders intact. Sending today's weights again can cause trades
after a further change in prices.

```python
def policy(history, state):
    if not state.pending.empty:
        return None
    order = decide(history, state.weights, state.cost_bps)
    return order.as_series() if order.trade_required else None

flows = pd.Series([500., -2500.], index=returns.index[[79, 159]])
account = ap.backtest_policy(
    returns, policy, initial_wealth=10_000, initial_weights=.9 * prior,
    cash_flows=flows, cash_returns=.0001, min_history=60, window=120,
    rebalance_every=20, execution_lag=2, cost_bps=15)
ledger = account.ledger
print(ledger.loc[flows.index, ["wealth", "cash_flow", "withdrawal_turnover"]])
opening = ledger.wealth.shift(1, fill_value=10_000.)
np.testing.assert_allclose(ledger.wealth,
                           opening * (1 + ledger.net_return) + ledger.cash_flow)
pd.testing.assert_frame_equal(ap.replay_backtest(account.to_json()).ledger, ledger)
```

- `initial_weights` describes positions already owned, with no entry charge.
  Deposits and withdrawals are currency amounts. Withdrawals use cash first,
  then sell risky positions proportionally to fund the balance and fees.
  `withdrawal_turnover` records these sales relative to opening wealth. Net
  returns exclude external flows and include the fees. The ledger counts
  purchases and withdrawal sales in full even when signed trades offset.
- With the two-row lag, prices and holdings can change before execution.
  The turnover budget and estimated fee describe the decision close. Realized
  turnover can exceed that budget. The ledger charges the actual fee once.
- `account.targets` records decisions by date. Replay uses those targets
  without rerunning the policy. Supplying initial weights or flows selects
  `puremacro.backtest.v2`. The original `v1` recipes still replay.

### Did trading less reduce tail losses?

Run `python -m tools.reference_validation.dynamic_portfolio` with the same
French archives as above. Both rules target full investment, use zero
ambiguity radius and pay 10 basis points per purchase or sale. Only the
second rule includes fees when choosing its targets.

| Quarterly rule, 1990–2025 | Annual turnover | Annual fees (bp) | Monthly ES, worst 10% |
|---|---:|---:|---:|
| Minimize ES before fees | 51.63% | 5.16 | 7.705% |
| Minimize ES after fees | 39.73% | 3.97 | 7.748% |

Both rules placed 144 quarterly orders. The second estimated annual fees
of 3.75 basis points at the decision closes. Execution at the following closes
cost 3.97. Its monthly net ES was **0.044 percentage points higher** than
the first rule's, with a paired 95% interval from −0.004 to 0.095 points.
The 4,999 draws of 12-month blocks resample the realized returns without
refitting. The sample
shows lower turnover and leaves the sign of the tail-risk difference open.
The same data revisions and omitted internal trading costs apply here.

## When should the portfolio move closer to equal weights?

Suppose an estimated minimum-variance portfolio works well in calm markets.
When volatility rises, should we rely more on equal weights? Test this with
decisions whose holding periods have already ended. Keep a record of the
candidate weights as they were known at each decision close.

```python
candidates = ap.walk_forward_weights(
    returns, minimum_variance, min_history=40, window=40, rebalance_every=5)

def blend(history, state):
    past_targets = candidates.loc[:state.date]
    fit = ap.conditional_shrinkage(
        history, past_targets, execution_lag=state.execution_lag,
        horizon=5, state_window=20, validation_window=20,
        min_observations=12, bandwidth=1.)
    assert fit.last_outcome <= state.date
    assert (fit.validation.index < state.date).all()
    return fit.as_series()

mixed = ap.backtest_policy(
    returns, blend, min_history=120, rebalance_every=5,
    execution_lag=2, cost_bps=15)
print(mixed.targets.dropna().tail(2))
```

The candidate uses 40 daily returns through its decision date. At each
later decision, `conditional_shrinkage` compares the candidate with 1/N
over up to 20 completed holdings. A decision on row `i` earns rows `i+2`
through `i+6`. Each asset compounds separately for five days, so the
weights can drift. The latest candidate supplies today's weights and has
no realized outcome yet. Restricting dates cannot correct a candidate
constructed with future data.

The state is the trailing 20-day sample standard deviation of the daily
cross-sectional mean return. A Gaussian kernel favors past decisions with
similar states. `bandwidth=1` measures distance in historical standard
deviations of the state. Use `bandwidth=None` to give each completed
decision equal influence, or supply an `indicator` Series observed by
each decision close.

Let `C` be the historical candidate returns and `D` the returns of 1/N
minus `C`. The fraction invested in 1/N is the minimizer of the weighted
variance of `C + s*D`. It equals `-Cov(C,D)/Var(D)` clipped to [0, 1].
With numerically zero spread variance all mixes tie. The result then
selects 1/N and sets `degenerate=True`. Inspect `fit.validation` for dates,
returns and kernel weights. `fit.effective_n` measures weight concentration.
Overlapping holdings can share observations. Costs enter the backtest,
whereas the fit uses returns before fees.

[Lassance and Martin-Utrera](https://doi.org/10.1093/rof/rfag052) use sentiment
to guide covariance shrinkage through a target correlation with 1/N.
This example estimates the combination of portfolio weights directly.
Compare the conditional and unconditional rules on the same held-out dates
before attributing a gain to the state variable.

### Did volatility help on the observed portfolios?

Each quarter the study compared the last 40 completed quarters using a
12-month volatility measure and the same 120-month minimum-variance rule.
In all 144 decisions the variance minimum assigned zero weight to the
equal-weight rule. The unconditional fit agreed. In the 2016–2025
retrospective holdout, both were therefore identical to the Ledoit–Wolf
minimum-variance portfolio. The sample provides no evidence of extra value
from this volatility indicator. Reproduce with
`python -m tools.reference_validation.conditional_portfolio`.

### Does the result carry over to country funds?

The [1996 country list](https://www.govinfo.gov/content/pkg/FR-1996-05-29/html/96-13388.htm)
fixes a second universe of 17 funds. Using the same rules, both estimated
blends chose minimum variance on all 18 quarterly decisions. From July
2021 to December 2025 its annualized volatility was 13.59% versus 16.04%
for equal weights. Net compound annual returns were 6.69% versus 8.99%.
The 95% paired interval for the difference spans −6.82 to +2.07 percentage
points. The [issuer series](https://www.ishares.com/us/products/239607/ishares-msci-australia-etf)
uses rounded net asset values with reinvested distributions. Every fund
survived. The closing-price example above is a separate accounting check.

## Would the same trades make sense at the bid and ask?

A dollar of an asset is valued at its mark. To buy it, pay `ask/mark`.
Selling it yields `bid/mark`. Here the first simulated asset costs 20 basis
points to buy and 10 to sell, plus a common 1 bp commission. The optimizer
uses the costs known at the decision close. The ledger uses the costs when
the order executes. Both use the same [self-financing budget](https://docs.mosek.com/portfolio-cookbook/transaction.html).

```python
quotes = ap.ExecutionCosts.from_quotes(
    bid=prices * [.999, .998, .9995],
    ask=prices * [1.002, 1.001, 1.0005],
    mark=prices,
)
def after_cost(history, state):
    order = ap.rebalance_expected_shortfall(
        history, previous_weights=state.weights, cost_bps=state.cost_bps,
        buy_bps=state.buy_bps, sell_bps=state.sell_bps,
        max_cash=.10, max_weight=.60, alpha=.10,
    )
    return order.as_series()

priced = ap.backtest_policy(
    returns, after_cost, min_history=60, window=60, rebalance_every=20,
    cost_bps=1., execution_costs=quotes,
)
ledger = priced.ledger
np.testing.assert_allclose(ledger.cost, ledger.execution_cost + ledger.turnover/10000)
pd.testing.assert_frame_equal(ap.replay_backtest(priced.to_json()).ledger, ledger)
print(ledger.loc[ledger.turnover > 0, ["cost", "execution_cost", "wealth"]].head())
```

Supply the same price basis used for returns. The default mark is the
midpoint. Pass `ExecutionCosts(buy_bps, sell_bps)` directly for two
panels of incremental rates. A withdrawal that requires a sale pays that
day's selling costs. A rebalance requires both rates for all held and
targeted assets. Align dates and column order exactly. A posted quote
does not guarantee enough depth to fill a large order.

### What changes with observed closing prices?

Keep the 18 decisions fixed. Use [monthly exchange closes](https://www.digrin.com/stocks/detail/EWA/price)
and pool cash entitlements until month end. With 10 bp on purchases and
sales, equal weighting earned 8.98% compounded annually, versus 6.67%
for minimum variance. Losses in the worst tenth of months averaged
6.99% and 6.22%. The 95% paired interval for the difference in losses
includes zero. Four distributions crossed a month end. Delaying their
use until payment changed annualized returns by at most 0.16 bp.

For a sensitivity check, `ap.edge_spread(open_prices, high, low, close,
window=60, signed=True)` implements [Ardia, Guidotti and Kroencke](https://doi.org/10.1016/j.jfineco.2024.103916).
It returns a trailing **full spread** in decimals. Use daily bars on a
common basis. Lag by one session, then multiply the absolute value by
5,000 for a symmetric one-way cost in bp. The first three trades lack
enough daily history and keep 10 bp. Using [daily prices](https://stockanalysis.com/etf/ewa/history/)
for the other 15 decisions gives annual returns of 8.97% and 6.65%.
Of 255 estimates, 111 have a negative squared estimate. Setting those
to zero instead gives 8.98% and 6.66%. This variation illustrates
estimation noise. Historical quotes, fills and broker credit times
remain unobserved.

## What did the order actually cost?

Compare buying the entire order at the decision midpoint with the fills
and any shares still missing at a stated horizon. This is an accounting
exercise in [implementation shortfall](https://www.cfainstitute.org/sites/default/files/-/media/documents/book/rf-publication/2015/rf-v2015-n4-1-pdf.pdf#page=43).
In this constructed example the investor requests 100 shares at a midpoint
of 10 and receives only 60. Use signed shares (positive for buys), a common
currency and a cash commission per fill. Supply timezone-aware timestamps.

```python
clock = pd.date_range("2025-01-02 15:00", periods=6, freq="s", tz="UTC")
orders = pd.DataFrame([["buy", "X", clock[1], 100]],
                      columns=["order_id", "asset", "decision_at", "quantity"])
fills = pd.DataFrame([["f1", "buy", clock[3], 60, 10.025, .30]],
                     columns=["fill_id", "order_id", "filled_at", "quantity", "price", "commission"])
quotes = pd.DataFrame({"asset": "X", "quoted_at": clock[[0, 2, 4]],
                       "bid": [9.99, 10.01, 10.04], "ask": [10.01, 10.03, 10.06]})
pending = ap.implementation_shortfall(orders, fills, quotes, max_age="2s")
assert pd.isna(pending.totals.shortfall)
execution = ap.implementation_shortfall(orders, fills, quotes, max_age="2s", horizon_at=clock[5])
print(execution.fills[["fill_quote_at", "touch", "price_improvement"]])
costs = ["timing_cost", "spread_cost", "commission", "opportunity_cost", "shortfall", "shortfall_bps"]
print(execution.totals[costs])
np.testing.assert_allclose(execution.totals[costs], [1.20, .30, .30, 2., 3.80, 38.])
```

The midpoint rises by two cents before execution. The 60 shares cost
1.20 more from that move. Paying 10.025 instead of the ask of 10.03 saves
0.30, leaving 0.30 above the fill midpoint. Add 0.30 commission. The
40 missing shares cost another 2.00 at a horizon midpoint of 10.05.
Total cost is 3.80, or 38 basis points of the requested 1,000. Without
a horizon the total for this partial order remains unknown.

Each event uses the last strictly earlier quote for that asset. Stale or
missing quotes raise an error. Use `allow_exact_matches=True` only when
the simultaneous quote was already observable. For a portfolio, divide
total costs by the sum of absolute order values at decision midpoints.
A negative cost means the execution beat the benchmark. This calculation
alone cannot distinguish market impact from other price movements.

For a check with observed data, 507 fills on 461 completed resting SPY
orders in a minute of the [LOBSTER Nasdaq sample](https://php.lobsterdata.com/info/DataSamples.php)
give −0.594 basis points before fees. Submission substitutes for the
customer’s decision, and quotes cover one venue. Excluding cancellations
and incomplete orders selects successful passive trades. This figure
cannot price the country-fund backtest.

## How would a joint macroeconomic stress affect the holdings?

For each asset, regress its decimal return on an intercept and observed
factor surprises. `available_at` is the latest publication date of **all**
values in that row, including the specific revisions used. Supply only one
vintage per period. `as_of` excludes later releases. The example below
adds known factor exposures to the synthetic return panel to check the units
and the effect of delaying a release by one day.

```python
units = {"rate": "pp", "inflation": "pp"}
factors = pd.DataFrame(np.random.default_rng(23).normal(0, [.03, .10], (len(returns), 2)),
                       columns=list(units), index=returns.index)
panel = returns + factors.to_numpy() @ np.array([[-.06, -.03, -.08], [-.02, .01, -.05]])
releases = pd.Series(panel.index + pd.Timedelta(days=1), index=panel.index)
exposure = ap.fit_macro_exposures(
    panel, factors, available_at=releases, as_of=panel.index[-1], units=units, hac_lags=3)
assert exposure.available_at.max() <= panel.index[-1]
print(exposure.to_dataframe())
observed = exposure.scenarios()
pd.testing.assert_frame_equal(observed.returns, exposure.returns)
stress = pd.Series({"rate": .05, "inflation": .15})
joint = exposure.scenarios(stress, units=units)
adjustment = exposure.return_changes(stress - exposure.shocks, units=units)
np.testing.assert_allclose(observed.returns + adjustment, joint.returns)
stressed = joint.rebalance(previous_weights=prior, max_cash=0, cost_bps=10,
                           alpha=.10, max_weight=.60)
print(stressed.to_dataframe())
```

A shock of 0.05 percentage points is five basis points. The fitted slopes
are decimal returns per percentage point. Standard errors use a Bartlett
kernel with three lags of the included rows. `return_changes` maps changes
in factors into changes in fitted returns. A [model response](dp_economy.md)
can enter here only if the economic variable, unit and interval agree with
the estimate. For example, an annual real rate and an announcement-window
nominal surprise are different variables.

`scenarios` holds the residuals of **all assets together** on each date and
replaces the regressors. It assumes the same residual distribution can be
used under stress. Supply a vector for one common stress or a frame for a
different stress on each residual date. Equal probabilities are the default.
Pass a dated `probabilities` Series summing to one for a different scenario
distribution. Each row is an alternative for a single interval. An impulse
response traces a path through time and provides no probabilities.

### A check on 370 observed months

The [SF Fed's monetary surprises](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/)
are summed over combined events in each month. The inflation proxy uses
the previous month's growth in [seasonally adjusted CPI](https://fred.stlouisfed.org/series/CPIAUCSL)
minus its preceding 12-month average. It measures a deviation from a
mechanical forecast. October 2025 CPI is missing in this snapshot. That
excludes November and December returns, leaving January 1995 to October
2025. All rows use the study freeze date. Real-time vintages are unavailable.

Set both factors at their marginal 90th percentiles. The pair is a chosen
stress. The median regression R² across the 25 portfolios is just 0.18%.
At a 20% cap, changing from the historical to the stressed optimum requires
10.75% purchases and 10.75% sales. Before fees the mean loss in the worst
tenth of stressed months falls by 1.53 basis points, while the corresponding
historical loss rises by 4.57 basis points. These comparisons use the same
sample for fitting and scoring. Run
`python -m tools.reference_validation.macro_portfolio` to inspect the
loadings, standard errors and both allocations.

## What inflation news was available at the decision?

The November 2014 US CPI figure became public in December. Match the first
publication with the last strictly earlier forecast for that reference
month. Both numbers come from the [Cleveland Fed chart](https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting).
Use the end of the forecast day because the source reports only a date.

```python
reference = pd.Period("2014-11", freq="M")
zone = "America/New_York"
actual = pd.DataFrame({
    "reference_month": [reference], "actual": [-.256689],
    "released_at": [pd.Timestamp("2014-12-17 08:30", tz=zone)],
})
forecasts = pd.DataFrame({
    "reference_month": [reference], "forecast": [-.143693],
    "forecast_at": [pd.Timestamp("2014-12-16 23:59:59", tz=zone)],
})
matched = ap.match_inflation_releases(
    actual, forecasts, as_of=pd.Timestamp("2014-12-17 09:00", tz=zone),
    release_unit="mom_sa_pct", forecast_unit="mom_sa_pct",
)
np.testing.assert_allclose(matched.surprise, [-.112996])
print(matched)
```

The error is in percentage points of seasonally adjusted, nonannualized
monthly inflation. Use a common time zone and verify the index and
population. A release exactly at the cutoff is included. A forecast
stamped at the release time is excluded. For monthly returns, align
surprises with the **publication month** and use the later availability
of each return and disclosure when fitting exposures.

With 131 disclosures through October 2025, we fit 60 completed months at
each decision. The stress fixes the surprise at its trailing 90th percentile.
Over January 2020 to December 2025 the worst tenth of net monthly returns
averaged a loss of 8.44% under stress-based selection and 8.79% using
historical scenarios. Gross annual trading rose from 106% to 132% of wealth.
The paired 95% interval for the loss difference includes zero. Monthly
returns include days before the release, and the French portfolios are
revised. The exercise measures a retrospective association.

### Which return starts after publication?

For an 08:30 disclosure, the change from yesterday's close to today's
close includes hours before release. With these illustrative returns,
the first complete interval runs from today's close to tomorrow's.

```python
closes = pd.date_range("2014-12-16 16:00", periods=3, tz=zone)
session_returns = pd.DataFrame({"example": [-.03, .004]}, index=closes[1:])
after_news = ap.post_release_returns(
    session_returns, pd.DatetimeIndex(actual.released_at),
    interval_starts=pd.Series(closes[:-1], index=closes[1:]), as_of=closes[-1],
)
np.testing.assert_allclose(after_news.returns.example, [.004])
print(after_news.to_dataframe())
```

Use actual session boundaries with time zones, holidays and early closes.
An interval starting exactly at publication is excluded. `max_delay`
limits the wait until exposure starts. The default is 24 hours. Multiple
intervals must be contiguous. Use `after_news.ends` for the earliest
possible availability of the outcomes when fitting a model.

For the [25 French portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/tw_5_ports.html),
the correlation of the CPI error with their equal-weight return across
70 releases in January 2020 through October 2025 was −0.069 for the
publication month and −0.017 for the first complete close-to-close
interval. The paired 95% interval for the change was −0.266 to +0.306.
This timing excludes the immediate market reaction.

## Technical indicators

```python
indicators = ap.technical_indicators(prices)
print(indicators["equity_a"][["rsi", "macd", "momentum"]].tail(3))
```

Outputs use `(asset, indicator)` columns and retain warm-up NaNs. SMA and EMA use
data through the current close. EMA starts with a simple mean and then uses
`alpha=2/(span+1)`. MACD subtracts independently initialized fast and slow EMAs;
its signal begins with the first complete mean of valid MACD values. Vendor
initialization conventions can differ. RSI uses Wilder's `alpha=1/period` and
defines a flat series as 50. Bollinger bands use population standard deviation
(`ddof=0`). Breakout highs/lows exclude the current close. `momentum_weights`
requires a complete positive trailing price window, resolves ties by asset name,
and returns cash if no asset has positive momentum. Signals are observations,
not evidence of predictability; the backtester supplies their execution lag.

## Fundamentals available at the valuation date

```python
facts = pd.DataFrame({
    "asset": ["example", "example"], "metric": ["free_cash_flow"] * 2,
    "unit": ["USD_millions"] * 2, "period_type": ["annual"] * 2,
    "period_start": ["2019-01-01"] * 2, "period_end": ["2019-12-31"] * 2,
    "available_at": ["2020-03-01", "2021-03-01"], "value": [100., 80.],
    "source": ["original_filing", "restatement"],
})
historical = ap.fundamentals_asof(facts, "2020-04-01")
print(historical[["asset", "value", "available_at", "source"]])

# Forecast growth is an explicit analyst assumption, not inferred from two filings.
cash_flows = historical.value.iloc[0] * 1.04 ** np.arange(1, 6)
valuation = ap.discounted_cash_flow(
    cash_flows, .10, terminal_growth=.02, kind="firm",
    net_debt=200, shares_outstanding=10)
print(valuation.summary())
sensitivity = ap.valuation_sensitivity(
    cash_flows, [.08, .10, .12], [.01, .02, .03],
    net_debt=200, shares_outstanding=10)
print(sensitivity)
print("Dividend value per share:", ap.dividend_discount(2., .10, .03).value_per_share)
```

Each fact identifies asset, metric, unit, period type, period end, availability
time and value; duration facts also need `period_start`. Types are `instant`,
`quarterly`, `annual` and `ttm`. Selection first finds the latest available
revision for each exact interval, then the latest period within each
asset/metric/unit/type. A later restatement of an older year never displaces the
latest year's observation. Naive times mean UTC; a date-only cutoff means
midnight. Units and period types remain separate. Ambiguous durations raise.
The function preserves supplied provenance but does not validate a source,
normalize SEC taxonomies, convert YTD into quarters or construct TTM.

DCF discounts end-of-period cash flows. `kind="firm"` means FCFF discounted at
WACC, followed by subtraction of supplied net debt. `"equity"` means FCFE at the
cost of equity, and `"dividend"` means total dividends at the cost of equity;
neither subtracts debt again. Rate vectors compound period by period. Terminal
growth uses the final discount rate permanently and must satisfy `-1 < g < r`.
Flows, rates and shares must use consistent currency, inflation, scale and period
units. The example uses monetary amounts and shares in millions.

`terminal_fraction` shows dependence on terminal value; scenario grids are not
probability intervals. Invalid rate-growth pairs remain visible with a status.
Negative equity values remain visible. `fundamental_ratios` computes common
multiples, margins and FCF yield from explicit comparable inputs; nonpositive
valuation denominators produce NaN and a status, not spurious cheapness. Capex
is a positive outflow. EV is market cap + debt − cash, with no inferred minority
or preferred-equity adjustments; ROE uses supplied book equity, not its average.

## Chartists and fundamentalists in an economic model

```python
beliefs = ap.simulate_brock_hommes(
    300, slopes=[0., .9, .9, 1.01], biases=[0., .2, -.2, 0.],
    names=["fundamentalist", "optimist", "pessimist", "trend"],
    intensity=90.5, gross_rate=1.01, risk_scale=1., seed=7)
fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
axes[0].plot(beliefs.deviations)
axes[0].set_ylabel("deviation from fundamental")
axes[1].plot(beliefs.fractions, label=beliefs.names)
axes[1].set(xlabel="period", ylabel="agent fraction")
axes[1].legend(ncol=2)
fig.tight_layout()
plt.show()
print(beliefs.to_dataframe().tail(2))
```

This is the zero-outside-supply Brock–Hommes affine-rule model, with a constant
fundamental value, expected dividend and gross risk-free return **R > 1**:

```text
f[h,t] = g[h] * x[t-1] + b[h]
n[h,t] = softmax(intensity * U[h,t-1])
R*x[t] = sum_h n[h,t]*f[h,t] + shock[t]
profit[h,t] = (x[t]-R*x[t-1]) * (g[h]*x[t-2]+b[h]-R*x[t-1]) / risk_scale - cost[h]
U[h,t] = profit[h,t] + memory*U[h,t-1]
```

Fractions clear the current price; fitness updates afterwards. Initial deviations
are `x[-3], x[-2], x[-1]`; default initial fitness is their realized profit with
prior accumulated fitness zero. `initial_fitness` can override it. `risk_scale`
is the common perceived risk times risk aversion, **not** the simulated shock
variance. Explicit shocks enter the RHS of the clearing equation. `noise_std`
and `seed` provide an alternative reproducible shock sequence.

The parameters illustrate the four-type family described by Hommes; no claim is
made that this initialization reproduces a digitized chaotic path from a figure.
Costs and memory are explicit extensions. A zero-slope, zero-bias rule is a
fundamentalist, not perfect foresight. Divergence raises with the failing period;
prices are never clipped. Negative implied prices are flagged in the table and
must not be silently passed into a positive-price trading workflow. Bounded
simulation output establishes neither global stability nor empirical fit.

## Validation and sources

Tests compare accounting with hand calculations and an independent dollar ledger,
allocation with analytical and dense-grid solutions, covariance with an explicit
outer-product reference, indicators with scalar formulas, DCF with independent
present values, and beliefs with a literal scalar recurrence. Future-data,
filing-revision and future-shock perturbations test information timing. The
[validation record](investment_research_validation.md) distinguishes these checks
from empirical replication, browser execution and release acceptance.

- Ledoit and Wolf (2004), [identity-target covariance shrinkage](https://www.ledoit.net/ole1_abstract.htm).
- TA-Lib's [RSI implementation](https://github.com/TA-Lib/ta-lib/blob/main/src/ta_func/ta_RSI.c)
  is a primary reference for Wilder smoothing; flat-series and EMA conventions
  above are explicit PureMacro choices.
- Damodaran's [valuation teaching materials](https://pages.stern.nyu.edu/~adamodar/New_Home_Page/lectures/val.html)
  distinguish firm, equity and dividend valuation.
- The SEC's [EDGAR API documentation](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)
  describes a possible source adapter; no live SEC connector is implemented here.
- Brock and Hommes (1998), [Heterogeneous beliefs and routes to chaos](https://dare.uva.nl/id/6dd1e171-9295-4300-a4d3-a4cf0144d2ac).
  The implemented timing follows equations 104–111, pp. 48–50 of
  [Hommes's author manuscript](https://cendef.uva.nl/binaries/content/assets/subsites/amsterdam-school-of-economics/amsterdam-school-of-economics-research-institute/cendef/working-papers-2005/chhomwechap2006.pdf).

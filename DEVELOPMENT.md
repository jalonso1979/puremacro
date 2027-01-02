# PureMacro after 7.4

Development notes, 1 January 2027. Results refer to the local development branch.
Keep the 7.x entry points usable while validating each addition independently.
[Resumen en español](#prioridades-de-desarrollo).

## Portfolio choice and general equilibrium

The experiments below test the additions on the development branch.
[Latest results](#does-the-repayment-ranking-survive-recalibration) cover
moment calibration, the distribution of gains from repayment and execution costs. [Remaining limits](#proposed-technical-priorities) guide
future work.

### Portfolio choice under estimation risk

Start from a dated return panel and a set of eligible assets. Use
[`optimize_expected_shortfall`](docs/investment_research.md#which-holdings-account-for-the-worst-losses)
to ask how much tail loss can be reduced for a given trading budget, which
holdings contribute to that loss and how the allocation changes under a
distributional stress. Use `compare_expected_shortfall` on the resulting
net returns. Existing [Black–Litterman, HRP and risk parity](docs/portfolio_and_macro_allocation.md)
methods supply additional candidates for future comparisons.

The [reproducible comparison](tools/reference_validation/portfolio_selection.py)
uses the [25 French size and book-to-market portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/Ken.French/Data_Library/tw_5_ports.html)
and the risk-free series from the three-factor file. It evaluates 144 quarterly
decisions over 432 months from January 1990 through December 2025. Each
decision uses the last 120 monthly observations. A decision after the November
close trades at the December close and first earns the January return. The
maximum position is 20% and purchases and sales each cost 10 basis points.
The first purchase is charged. The robust radius is an illustrative 0.001
per month. No radius search was performed.

| Allocation | Net compound annual return | Worst 10% mean monthly loss | Maximum drawdown | Annual purchases + sales |
|---|---:|---:|---:|---:|
| Equal weights | 11.30% | 8.83% | 53.78% | 16.09% |
| Ledoit–Wolf minimum variance | 11.53% | 7.70% | 53.94% | 46.62% |
| Minimum ES | 11.65% | 7.70% | 50.75% | 51.63% |
| Wasserstein minimum ES | 11.65% | 7.72% | 51.73% | 53.35% |

Minimum variance remains a demanding benchmark. Relative to it, the
pointwise 95% ranges for the difference in mean tail loss in percentage
points were [−0.181, 0.156] for minimum ES and [−0.156, 0.156] for robust
ES. Both include zero. These 4,999 paired resamples of 12-month blocks
hold each net return series fixed. The comparison uses retrospective,
revised academic portfolios and omits trading within them. A real-time
strategy would need dated eligibility, distributions and delistings.
The [run record](tools/reference_validation/portfolio_selection.json)
includes both archive hashes. Only summary statistics are stored.

### General equilibrium from equations

With an ordinary square [Dynare specification](docs/equilibrium_linearization.md),
`pm.load(path).steady_state()` verifies a static root. The same model can
differentiate that root with respect to calibration inputs. The tagged
growth example checks the response of capital to patience against a
closed form and independent re-solves. This route is useful for comparative
statics without simulating data or executing an estimation command.

In a [one-asset household economy](docs/dp_economy.md#what-if-the-tax-adjusts-gradually),
enter the policy equation itself, including `tau(-1)`. Compare the resulting
tax, capital, consumption and welfare with an independently constructed
exogenous tax path. The [timing tests](tests/test_dp/test_economy_timing.py)
also verify the derivative in both time directions. The household blocks
are specific to PureMacro. Native [Dynare heterogeneity programs](docs/dynare_heterogeneity.md)
have their own semantics and validation.

### What does debt displace?

The [fixed-debt economy](puremacro/dp/_examples/implicit_tax.mod) declares
`assets = K + B` and `rebate + r*B = revenue`. Tag each equation by name and
inspect `pm.load(path).structure()` before solving. Structural matching,
the stationary numerical rank check and accounting checks diagnose different
problems. [Equivalence tests](tests/test_dp/test_implicit_markets.py) compare
the zero-debt limit with a separately specified model, including the
derivatives. [Scaling tests](tests/test_dp/test_market_conditioning.py)
cover ratios, very small coefficients and intermediate definitions.

For `B=.15` the [refinement study](tools/reference_validation/implicit_markets.json)
checks goods, assets, taxes and debt service at each date. The initial
stationary response of capital to one additional unit of debt is −0.0716 on
240 nodes and −0.0711 on 480. Independent re-solves agree with the local
derivatives to within 7e−8 in the scaled metric. Extending the reform from
160 to 240 periods on the finer grid reduces the terminal asset gap from
2.89e−5 to 5.50e−6. The government refinances the same principal every date.
These derivatives compare stationary debt levels. They cannot tell us how a
particular deficit would affect the transition.

### Does paying attention to fees change the trades?

[Rebalance from actual holdings](docs/investment_research.md#when-is-it-worth-paying-to-rebalance)
with `rebalance_expected_shortfall` and `backtest_policy`. Each policy sees
the return history, drifted weights, cash, external flows and pending targets.
It may skip an order. The optimizer solves a single-period problem with
proportional costs on both legs. See the broader framework of
[Boyd and coauthors](https://web.stanford.edu/~boyd/papers/cvx_portfolio.html).
The [accounting tests](tests/test_asset_pricing/test_policy_ledger.py)
cover pending orders, forced sales, changed future returns and exact replay.
The [optimization tests](tests/test_asset_pricing/test_rebalance.py) check
no-trade decisions, shadow prices and independent optima.

The [second comparison](tools/reference_validation/dynamic_portfolio.json)
reuses the same archive vintages and timing. Equal weights, minimum variance
and ordinary minimum ES reproduce their scheduled returns exactly. Both
ES policies trade at all 144 dates. Including fees in the objective lowers
annual purchases plus sales from 51.63% to 39.73% and actual annual fees from
5.16 to 3.97 basis points. The estimate at the decision closes was 3.75
basis points. Drift matters between the decision and the fill.

Net compound annual return rises from 11.65% to 11.74%, maximum drawdown
increases from 50.75% to 52.14% and mean monthly loss in the worst tenth
increases by 0.044 percentage points. The paired 95% pointwise interval for
that loss difference runs from −0.004 to +0.095 points. Lower turnover is
clear in this sample. The direction of the change in tail risk is uncertain.

### When should an investor move closer to equal weights?

[Conditional shrinkage](docs/investment_research.md#when-should-the-portfolio-move-closer-to-equal-weights)
learns a fraction to put in 1/N from **completed investments**. It minimizes
the weighted variance of the blend. The indicator here is trailing 12-month
volatility. [Lassance and Martin-Utrera](https://doi.org/10.1093/rof/rfag052)
study sentiment and covariance shrinkage. Our estimator works directly on
the two portfolios and allows a user-supplied dated indicator.

The [experiment](tools/reference_validation/conditional_portfolio.py) fixes
the candidate rules, 40 completed quarterly holdings, Gaussian bandwidth
and 2016–2025 evaluation period. A 1969 start allows a 120-month rolling
covariance estimate for each earlier training decision. Each scored
quarter uses only outcomes available at the decision. Both training and
the trading account continue across the split. Previous work included
these years, making the final period a **retrospective** holdout.

| 2016–2025, 10 bp per purchase or sale | Net annual compound return | Annualized volatility | Mean loss in worst 10% of months | Annual purchases + sales |
|---|---:|---:|---:|---:|
| Equal weights | 11.93% | 19.55% | 9.42% | 14.39% |
| Fixed half in each | 12.30% | 17.38% | 8.73% | 21.99% |
| Ledoit–Wolf minimum variance | 12.51% | 15.72% | 8.14% | 27.86% |
| Unconditional fitted blend | 12.51% | 15.72% | 8.14% | 27.86% |
| Conditional fitted blend | 12.51% | 15.72% | 8.14% | 27.86% |

Both fitted rules put zero in 1/N on all 144 dates, including the final
40. An independent covariance calculation confirms that the variance
increases as the equal-weight share rises from zero. The effective number
of quarters falls as low as 2.95 under conditioning. The same minimum
variance rule without conditioning is the simpler choice for this sample.
At 0, 10 and 50 basis points the conditional net compound annual returns
are 12.54%, 12.51% and 12.39%. Relative to equal weights the 95% paired
interval for the compound return difference is −4.99 to +4.82 percentage
points. The [record](tools/reference_validation/conditional_portfolio.json)
retains candidate failures, boundary counts and uncertainty. Keep the
original test period and full candidate list visible in later studies.

### Who pays for new government debt?

The [dynamic debt example](puremacro/dp/_examples/dynamic_debt.mod)
declares a closing stock `B`, inherited `B(-1)` and a target input. Fiscal
feedback reduces transfers when inherited debt exceeds target. This is one
explicit policy choice. A transfer of 0.025 announced at date zero raises
debt from 0.20 to 0.225 at date one. At date two it falls to 0.21637.
[Checks](tests/test_dp/test_dynamic_debt.py) compare directly integrated
wealth, taxes, issuance, consumption and investment. An insufficient
horizon raises a terminal stock error.

The [sequence-space implementation](puremacro/dp/_economy_sequence.py)
uses the household recursion of [Auclert and coauthors](https://web.stanford.edu/~aauclert/sequence_space_jacobian_november2020.pdf)
around the **initial steady state**. On this machine, three uncached runs
for 40 stimulus dates had median time 0.39 seconds versus 3.02 seconds for
individual dated derivatives. All entries of the output Jacobian agreed
within 1.8e−9. A 0.0001 transfer gave a maximum error of 1.1e−9 against the
nonlinear change. Extending the announced reform from 120 to 180 dates
changed the five reported series by less than 4e−10 in the first 40 periods.
See [timings and errors](tools/reference_validation/sequence_debt.json).
Use `jacobian(dates=...)` for derivatives around a nonstationary path and
additional joint slope checks. The faster method uses a dense final solve.

### Would a macroeconomic stress justify changing holdings?

[Factor exposures](docs/investment_research.md#how-would-a-joint-macroeconomic-stress-affect-the-holdings)
map changes in named factors to fitted return changes. Separate
`return_changes` from `scenarios`. The former accepts a path such as the
output of `linear.response` when the estimated exposures have matching
units and economic meaning. The latter replaces regressors while retaining
joint residuals and passes a probability distribution to the risk engine.
A change in the household model's annual real return cannot directly
stand in for a surprise measured around a Fed announcement.

The [observed comparison](tools/reference_validation/macro_portfolio.json)
uses 370 months from January 1995 through October 2025. It combines
[SF Fed events](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/)
with a lagged [CPI](https://fred.stlouisfed.org/series/CPIAUCSL) deviation
from a trailing forecast. A missing October level excludes the last two
months. All observations share the study freeze date. The inflation series
is a revised proxy, and the median regression R² is 0.18%.

| Monthly loss in the worst tenth, before costs | Historical sample | Joint stress |
|---|---:|---:|
| Equal weights | 9.144% | 9.399% |
| Historical optimum | 7.637% | 7.725% |
| Stress optimum | 7.682% | 7.710% |

Both factors are fixed at their own 90th percentiles under stress.
Reallocating requires 21.51% in purchases plus sales for a 1.53 bp reduction
in stressed loss and a 4.57 bp increase on the historical sample. Exposure
and tail-loss estimates use the same observations. This is a sensitivity
calculation. The study provides little evidence for trading on these factors.

### Do the portfolio rules travel to another market?

Keep all 17 original country funds listed in the
[May 1996 Federal Register](https://www.govinfo.gov/content/pkg/FR-1996-05-29/html/96-13388.htm).
The [study](tools/reference_validation/investable_portfolio.py) checks each
fund’s identity and inception, reinvested payouts, annual NAV performance
and the months affected by [reverse splits](https://www.sec.gov/Archives/edgar/data/930667/000119312516737784/d231942d497.htm).
The complete common return history starts in March 2001. A 120-month window
and 40 completed quarterly holdings delay evaluation until July 2021.

| July 2021 through December 2025 | Net annual compound return | Annual volatility | Average loss in worst 10% of months | Annual purchases + sales |
|---|---:|---:|---:|---:|
| Equal weights | 8.99% | 16.04% | 6.94% | 36.67% |
| Half in each | 7.87% | 14.65% | 6.46% | 44.58% |
| Minimum variance and both fitted blends | 6.69% | 13.59% | 6.22% | 53.25% |

The [record](tools/reference_validation/investable_portfolio.json) contains
all five rules at 0, 10 and 50 bp per purchase or sale. The table uses 10 bp
and includes entry. Both fitted rules placed zero in equal weights at all
18 decisions. No candidate failed. Conditional weights had at least 14.6
effective observations. Relative to equal weighting, the 95% paired ranges
were −6.82 to +2.07 percentage points for compound annual return and −1.55 to
+0.16 points for monthly tail loss. Just 5.4 months of probability mass make
up this tail. These retrospective NAV returns omit bid-ask spreads, trading
premiums and discounts, and investor taxes.

All 17 funds survived. To test liquidation separately, start from one share
at each last closing price in the [issuer's closure table](https://www.ishares.com/us/products/closed-funds/updates).
[Cash accounting](tools/reference_validation/fund_settlements.json) reproduced
the final payments in all 182 cases with distinct dates, including term
maturities. Sixty payments were below the last close. Two same-day cases have
no measurable interval. Two gaps exceeded 14 days. These dates describe
issuer payments and leave the timing of brokerage credits unresolved.

### Who gains if payroll taxes repay the debt?

[One specification](puremacro/dp/_examples/fiscal_closures.mod) holds the
initial distribution, one-time payment of 0.025 and adjustment coefficient
of 0.40 constant. The fiscal correction is proportional to inherited debt
above 0.20. Under transfer cuts everyone pays the same amount. Under the
payroll rule they pay in proportion to earnings. At date two the payroll
rate rises to 5.86% in the second case and remains at 5% in the first.

| Household type | Repayment | Consumption change at payment | Ex ante welfare in permanent consumption units |
|---|---|---:|---:|
| Less patient (35%) | Transfer cuts | +0.185% | +0.0084% |
| Less patient | Payroll tax | +0.206% | +0.0279% |
| More patient (65%) | Transfer cuts | +0.026% | +0.0014% |
| More patient | Payroll tax | +0.030% | +0.0108% |

Around three quarters of the initial mass of each type prefer repayment
through taxes in this calibration with fixed labor. The ranking of ex ante
welfare survives a grid increase from 160 to 320 nodes and horizon extension
from 120 to 180 periods. Conditional losses remain important. With transfer
cuts, about 66% of the less patient group lose relative to no intervention
on the original grid and about 63% on the finer grid.

The [checks](tools/reference_validation/fiscal_closures.json) independently
integrate spending and discounted utility by type. On a 40-date reform,
`transition_jacobian` evaluated all 40 intervention dates in median times
of 5.73 and 5.80 seconds versus 10.30 and 9.34 seconds for serial evaluation.
The largest difference in output derivatives was below 1e−9. Independent
nonlinear re-solves for dates 1 and 4 differed by up to 2.37e−5 at step
0.0001 and 3.38e−9 at 0.00002. Speed depends on the machine and horizon.
Welfare comes from the full nonlinear solve.

### Does first-release CPI news improve allocation?

Match 131 [first publications and Cleveland Fed nowcasts](https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting)
using [BLS release calendars](https://www.bls.gov/schedule/2025/home.htm).
The last forecast day precedes the scheduled 8:30 a.m. Eastern release.
The forecast is a model estimate. Both series are nonannualized monthly
changes in seasonally adjusted US headline CPI. The [driver](tools/reference_validation/release_portfolio.py)
uses the calendar month of publication and 60 completed return months per
fit. Each decision uses the trailing 90th percentile of the forecast error
as its stress. Trades retain the two-row lag, 20% cap and 10 bp fee.

The [72 monthly returns](tools/reference_validation/release_portfolio.json)
during 2020–2025 gave a loss in the worst tenth averaging 8.44% after
stress-based selection, 8.79% with historical scenarios and 9.90% for
equal weights. The stress rule traded 132% of wealth annually versus 106%
for historical scenarios. The difference in tail loss was −0.357 percentage
points with a paired 95% interval of −0.981 to +0.014. The estimate draws
on only 7.2 months of tail mass. The median across windows of the median
R² was 0.33%. French portfolio returns are revised and include days before
each announcement. These data provide limited evidence for changing trades.

### What does it cost to implement these trades?

Keep the 18 quarterly decisions fixed. Compare [closing prices](tools/reference_validation/execution_portfolio.json)
with the earlier NAV experiment. The 935 month-end observations cover all
17 funds from entry through December 2025. Another daily source confirms 833
of the closes within $0.001. The first two execution dates lack this check.
Pool distributions to month end. Charge 10 basis points per purchase or sale
including entry. A separate calculation in fund shares checks every trade.

| July 2021 to December 2025 | NAV compound annual return | Close compound annual return | Average loss in worst tenth of months at closes |
|---|---:|---:|---:|
| Equal weights | 8.99% | 8.98% | 6.99% |
| Half in each | 7.87% | 7.85% | 6.49% |
| Minimum variance and both fitted blends | 6.69% | 6.67% | 6.22% |

At closing prices the difference in tail loss between minimum variance and
equal weights was −0.771 percentage points, with a paired 95% interval from
−1.652 to +0.163. Only 5.4 months of mass determine the tail. The return
differences from NAV also include rounding and reinvestment timing. The
largest absolute discrepancy from an issuer calendar-year market return was
31.83 bp under monthly pooling. Daily ex-date reinvestment reduced this to
6.64 bp in the four years with daily coverage.

Four December 2021 entitlements became payable on January 5, after the
indicative January 4 settlement. Restricting those receivables until
payment changed annualized returns by at most 0.152 bp. The schedule uses
[standard settlement lags](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins/new-t1-settlement-cycle-what-investors-need-know-investor-bulletin).
Actual broker credits remain unknown.

[ExecutionCosts](docs/investment_research.md) also accepts dated bid and ask
quotes or separate rates per asset. The optimizer can use the rates known
when placing an order. The ledger applies the rates at execution. We lack
historical quotes at the actual closes, so a [separate sensitivity check](tools/reference_validation/spread_portfolio.json)
uses the [EDGE estimator](https://doi.org/10.1016/j.jfineco.2024.103916)
on the prior 60 daily bars. All 255 estimates agreed with the
[authors’ implementation](https://github.com/eguidotti/bidask) within 1e−12.
The first three quarters retain the 10 bp assumption. Charging half the
absolute estimate gives 8.97% versus 6.65% compounded annually. Setting the
111 negative signed estimates to zero gives 8.98% versus 6.66%.
Such frequent negative squared estimates make individual costs uncertain.

### Does endogenous labor change the comparison?

[Allow households to choose hours](puremacro/dp/_examples/fiscal_hours.mod)
with disutility `8*h^3/3` and a unit time endowment. The payroll tax affects
both labor supply and the tax base. `H=by_type(hours)` generates both
conditional means and the population mean for markets, checks and derivatives.

| At 160 asset nodes, 120 periods | Transfer cuts | Payroll tax |
|---|---:|---:|
| Tax rate at date 2 | 5.000% | 6.678% |
| Mean hours relative to initial at date 2 | +0.052% | −0.630% |
| Effective labor relative to initial at date 2 | +0.030% | −0.634% |
| Less patient, ex ante consumption equivalent | +0.01417% | +0.01833% |
| More patient, ex ante consumption equivalent | +0.00314% | +0.01549% |

Both types still prefer the tax before observing the initial state.
Given their states, 59.6% of the less patient prefer cuts, rising to
60.2% on the finer grid. In the fixed-hours case most of this group
preferred the tax. Separately, the fraction losing from cuts relative to
no reform ranges from 49.2% to 55.7% across the two grids.

[Check the eight solves](tools/reference_validation/fiscal_hours.json)
with 160 and 320 nodes and 120 and 180 periods. The maximum Euler error
fell from 2.78e−4 to 8.96e−5 as the grid doubled. Increasing the horizon
changed the first 40 reported levels by less than 4e−10. For a 40-period
reform the largest slope error for the date-one payment across 21 outputs
was below 2.3e−9 against nonlinear central differences. The labor elasticity
is an illustrative calibration.

### Is the CPI association still there after the announcement?

[Match 131 announcements](tools/reference_validation/announcement_returns.json)
to the same 25 French portfolios. The first eligible return runs from
the first scheduled New York close strictly after publication through
the next close. The calendar includes 23 early closes and two Good Friday
announcements. This window excludes the immediate response.

For the 70 releases in the January 2020 to October 2025 evaluation period,
the equal-weight correlation with the CPI error was −0.069 for the
publication month versus −0.017 for the subsequent interval. The paired
95% range for the difference was −0.266 to +0.306. Compounding daily
returns for the month gave −0.070. The horizons differ and the returns
are revised. These results provide little support for trading on this
association.

### Does the repayment ranking survive recalibration?

Start with the [two-target model](puremacro/dp/_examples/calibration_targets.mod).
Fit the disutility of work and the discount factor jointly with capital,
effective labor and the rebate. At 160 nodes, initial mean hours of 0.4
and a capital-output ratio of 3 imply `chi=4.86525` and `beta=0.960112`.
The local moment Jacobian has rank two after allowing prices to adjust.
Raising the payroll tax from 5% to 10% reduces stationary hours to 0.3892.
[The guide](docs/dp_economy.md) shows how to fix parameters and report
any discrepancies with new targets.

For the [two-type fiscal model](puremacro/dp/_examples/fiscal_targets.mod),
choose `chi` at each Frisch elasticity to match the same population mean
of 0.508841 hours at 160 asset nodes. Announce a transfer of 0.025 at date
zero and pay it at date one. Vary the repayment instrument with preferences
fixed. Report tax minus transfer-cut welfare in percentage points of
consumption equivalent. Positive differences favor payroll taxes.

| Frisch elasticity | Fitted `chi` | Less patient, ex ante | More patient, ex ante | Less patient preferring cuts given their state |
|---:|---:|---:|---:|---:|
| 0.25 | 31.2941 | +0.01538 | +0.01384 | 25.00% |
| 0.50 | 8.0000 | +0.00402 | +0.01261 | 60.22% |
| 1.00 | 3.9832 | −0.00638 | +0.01241 | 63.47% |

The table uses 320 nodes and 120 periods. Keeping fitted values fixed
during refinement moves initial hours by less than 0.0003. The signs
also hold at 160 nodes with 120 and 180 periods. This exercise changes
the initial distribution. The transfer ranges from 2.64% to 2.69% of
initial output across the original calibrations.

Why can a majority prefer cuts while the ex ante comparison favors taxes?
At elasticity 0.5, 12.88% of the less patient start with zero assets.
They contribute +0.00611 percentage points to the ex ante gap. The rest
contribute −0.00208. Splitting the same gap by productivity instead,
the low-productivity contribution falls from +0.02188 to +0.00900 as
elasticity rises from 0.25 to 1. The middle contribution changes from
+0.00238 to −0.00677. The high contribution stays near −0.009.
These are alternative decompositions of one welfare difference.

The [replication record](tools/reference_validation/fiscal_targets.json)
retains all 26 attempted paths. At elasticity 0.5 with `chi=8`, a time
limit of 0.8 leaves the solution unchanged within numerical precision.
At 0.6 the transfer-cut path fails the 0.01 Euler tolerance at 160 nodes
(0.0105 for the patient type at date one). Withhold that comparison.
The maximum error falls to 0.00569 at 320 and 0.00237 at 640. At 640,
11.30% work at the limit initially and taxes lead by 0.00786 and 0.01374
points for the two types. The parameters are illustrative. The exercise
does not identify a labor elasticity from data.

### Can a daily spread estimate stand in for an observed fill?

For [17 country funds](tools/reference_validation/quoted_spreads.json),
compare the 30-day median quoted spread reported by each issuer with
the EDGE estimate from 21 trading days, December 2–31, 2026. The
[issuer disclosure](https://www.ishares.com/us/products/239607/ishares-msci-australia-etf)
uses the [national best bid and offer](https://www.sec.gov/investment/exchange-traded-funds-small-entity-compliance-guide).
The median across funds was 4 bp. The median magnitude of daily-bar
estimates was 48.28 bp with 14 negative estimates of the squared spread.
Adjusting bars for distributions after inspecting the raw results gives
44.56 bp and 13 negative estimates. These figures describe different
quantities. None of the December data enter the 2021–25 allocation test.

A separate [order-level check](tools/reference_validation/visible_orders.json)
uses the [LOBSTER Nasdaq sample](https://php.lobsterdata.com/info/DataSamples.php)
for SPY on June 21, 2012. The first minute supplies quotes. Of 11,694
visible submissions from 09:31 to 09:32 New York time, 10,928 were
reduced or deleted, 289 more were incomplete and 16 had ambiguous quotes
at a shared timestamp. The remaining 461 resting orders contain 507
fills. An independent scan matched every strictly earlier quote and an
integer calculation reproduced aggregate costs to within a cent.

From displayed submission to execution, signed midpoint movement was
−0.216 bp. Execution relative to the venue midpoint was −0.378 bp.
Combined gross cost was −0.594 bp on $29.91 million of requested value
for the selected orders. Customer decision times, fees, rebates and
consolidated quotes are unavailable. The selection excludes unfilled
opportunity costs. [The guide](docs/investment_research.md) illustrates
a partial fill with a stated horizon and commission separately.

## Proposed technical priorities

| Open issue | Evidence needed |
|---|---|
| Portfolio execution | Link actual decisions to broker fills, cancellations, commissions and credits on the same securities. Compare predicted and realized costs out of sample. |
| Policy incidence | Compare transfers of the same fraction of output. Use measured hours and a second distributional moment to discipline the labor parameters. |
| Announcement response | Use independently time-stamped intraday quotes around publication. Keep the same calendar and distinguish immediate moves from later returns. |

## What can we answer now?

- **How much can a fixed budget pay each eligible family?** The
  [SCF exercise](docs/micro_data.md) estimates the fraction of families with
  nonpositive net worth. It combines replicate sampling uncertainty with
  variation across imputations, then propagates that uncertainty through a
  budget equation. The [offline check](tools/reference_validation/survey_shares.py)
  reconstructs eligibility from assets and debt and checks every share and
  standard error against raw survey weights. It also checks that the K−1
  contrasts used for structural fitting retain the full covariance.
- **Does more saving raise steady-state consumption?** The
  [Solow exercise](docs/equilibrium_linearization.md) compares an automatic
  derivative with a closed-form solution on both sides of the golden rule.
  Users can request the response to a single policy change or the sensitivity
  of a single outcome to all parameters. The default numerical method remains
  available. A local derivative describes the selected equilibrium branch.
- **Which data were known a year after the first release?** The
  [Mexican GDP test](tests/test_nowcast/test_backtest_editions.py) checks that
  a file of revisions and a file of complete monthly editions imply the same
  annual growth rate at a common cutoff. It also checks the predictive Student
  t score against numerical integration. Rerun old comparisons that used
  fixed-age transformations or Bayesian local projection CRPS.

## A first test of the liquidity question

Using the [Federal Reserve SCF summary extracts](https://www.federalreserve.gov/econres/scfindex.htm),
compare net worth with [transaction balances (LIQ)](https://www.federalreserve.gov/econres/files/networth%20flowchart.pdf).
How many families have **positive net worth** but transaction balances below
a given number of months of reported income?

| Cutoff | 2022 share (SE) | 2025 share (SE) |
|---|---:|---:|
| Half a month | 27.01% (0.72) | 26.87% (0.69) |
| One month | 40.30% (0.75) | 41.13% (0.78) |
| Two months | 54.05% (0.69) | 55.83% (0.79) |

These are weighted percentages of **all families**. The numerator requires
positive annual income and LIQ strictly below the cutoff times income divided
by 12. Families with nonpositive income are a separate category. Parentheses
give within-wave standard errors in percentage points. The validation script
checks all five cells at each cutoff directly against the raw weights.

The choice of threshold matters greatly. These illustrative screens measure
overlap between balance-sheet criteria. They cannot establish who faces a
borrowing constraint or whose spending would respond most to a transfer.

## Proposed order of empirical work

| Priority | Economic question and first experiment | Evidence required before drawing conclusions |
|---|---|---|
| 1. Household liquidity (E9, S10) | How often does a low-net-worth rule miss a family with few liquid assets? Extend the comparison above to alternative definitions of liquid balances. Compare payments implied by the two rules under a common budget. | Hold eligibility thresholds fixed within each comparison. Report sample coverage and replicate standard errors of the disagreement shares. Map the groups into a two-asset model only after aligning the asset definitions. Reconcile group mass, liquid assets, illiquid assets and consumption to their aggregates. |
| 2. Policy robustness (S9, S10) | Which cohorts gain from a pension change? Compare local derivatives and complete re-solves for small changes, then compare the entire announced reform across grids and horizons. | Keep failed solves in the table. Report equilibrium residuals, terminal distribution gaps and changes in claiming decisions. Withhold a sign whenever it flips across accepted refinements. Do not differentiate across a regime switch. |
| 3. Forecast revisions (E6, E10) | Does a model win by predicting the first release or the revisions? Compare the same forecasts against first, twelve-month and latest OECD GDP editions in Mexico, Canada and the United States. | Use matched dates, paired loss differences and time blocks shared by all countries. Report censored observations and ranking intervals. Check a time-varying projection against its constant-coefficient limit before adding it to the comparison. |
| 4. Repeated Dynare solves (S9) | Can a policy-rule sweep on an unchanged `.mod` file avoid constructing higher-order derivatives? Start with the [existing policy examples](docs/dynare_policy.md). | Measure cold compilation, recalibration and solution separately. Preserve command order and compare steady states and impulse responses to existing references. Test that changing an equation or an include invalidates cached work. |

## Boundaries for the next release

1. Survey covariance here is **within wave**. Repeated surveys can overlap.
   Require an explicit assumption or a measured covariance across waves.
   Before combining design variance with serial correlation, check for double
   counting and recover the existing macro-only result as survey error vanishes.
2. The automatic derivatives cover smooth, dual-compatible residuals in the
   dense equilibrium interface. General reverse-mode differentiation, lazy
   symbolic compilation and a global two-asset risk solution remain open.
3. The package now uses `puremacro.stat_tests` internally. Keep compatibility
   imports through the deprecation period. Before removing `requests` from
   the base install, exercise each provider offline and verify the browser
   import path. Keep ordinary Python import checks and actual WebAssembly
   execution separate.

## Prioridades de desarrollo

**Herramientas de la biblioteca.** La [selección de carteras](docs/es/investment_research.md)
ya permite ponderar escenarios, limitar la rotación y atribuir las pérdidas
de cola a cada posición. En las 25 carteras de French durante 1990–2025, la
pérdida mensual media en el peor décimo fue 8.83% con pesos iguales, 7.70%
con mínima varianza, 7.70% con ES ordinaria y 7.72% con ES robusta. Las
dos últimas operaron más que la de mínima varianza y sus diferencias de
pérdida frente a ella son compatibles con cero en el remuestreo. Las series
revisadas y los costos parciales limitan la interpretación.

En Dynare se puede [diferenciar el equilibrio estacionario](docs/es/equilibrium_linearization.md).
En la extensión de hogares de PureMacro se puede escribir una
[regla con rezagos](docs/es/dp_economy.md) y verificar la transición.

Ahora se pueden escribir [ecuaciones sin despejar cada incógnita](docs/es/dp_economy.md)
y consultar su asignación antes de resolver. Con deuda fija de 0.15, una
unidad adicional de deuda desplaza localmente 0.0716 unidades de capital en
la malla de 240 nodos y 0.0711 en la de 480. El ejercicio compara estados
estacionarios con refinanciamiento del principal.

La regla de inversión observa la cartera, el efectivo y las órdenes
pendientes. Incorporar comisiones al decidir reduce la rotación anual de
51.63% a 39.73% en la muestra. La pérdida media del peor décimo aumenta
0.044 puntos porcentuales, con intervalo de −0.004 a 0.095 puntos.

En las 144 decisiones trimestrales, la combinación condicional asignó cero
a la regla equiponderada. Reprodujo la cartera de mínima varianza sin
añadir valor en esta muestra. En el escenario de tasas e inflación, cambiar
de cartera exige compras y ventas por 21.51% del patrimonio y reduce la
pérdida de cola en apenas 1.53 puntos básicos antes de costos. La mediana
del R² es 0.18%. El indicador de inflación usa datos revisados.

Con emisión endógena, la deuda sube de 0.20 a 0.225 al pagar la transferencia
y después baja a 0.21637. Las derivadas alrededor del equilibrio estacionario
se calculan en 0.39 segundos frente a 3.02 en la comparación local de 40
fechas. Para una senda no estacionaria se conserva el método por fechas.

En el segundo universo, los 17 fondos por país de la lista de 1996
sobrevivieron. En 18 decisiones, la combinación estimada eligió siempre
mínima varianza. De julio de 2021 a diciembre de 2025 bajó la volatilidad
frente a la cartera equiponderada de 16.04% a 13.59% y el rendimiento
compuesto neto de 8.99% a 6.69%. Los datos son valores netos por participación.
En una comprobación separada se conciliaron los pagos finales de 182 fondos
con fechas distintas de cierre y distribución. Dos casos del mismo día
quedaron fuera.

Con horas fijas, cerca de tres cuartas partes de cada tipo prefieren pagar
la deuda con impuestos a la nómina. Se conserva el orden del bienestar medio
al refinar la malla y extender el horizonte. En la transición anunciada,
`transition_jacobian` tarda entre 5.73 y 5.80 segundos en la prueba de 40
fechas. Las derivadas difieren en menos de 1e−9 respecto del método secuencial.

Se vincularon 131 primeras publicaciones del IPC con los pronósticos previos
de la Reserva Federal de Cleveland. La selección bajo tensión redujo la
pérdida media de cola de 8.79% a 8.44%, con más operaciones. El intervalo
de 95% incluye el cero.

Con las mismas 18 decisiones y precios de cierre, el rendimiento compuesto
anual fue 8.98% con pesos iguales y 6.67% con mínima varianza. Retener los
cuatro pagos pendientes hasta su fecha de pago cambió el rendimiento anual
a lo sumo 0.152 puntos básicos. El estimador EDGE produjo 111 cuadrados
negativos en 255 casos. Las sensibilidades con costos estimados dejan el
orden de los rendimientos sin cambios. Siguen faltando las cotizaciones
históricas de compra y venta y los comprobantes de liquidación.

Con horas endógenas, `H=by_type(hours)` calcula medias por tipo y para
toda la población. En la fecha 2 las horas bajan 0.630% con el impuesto
y suben 0.052% con recortes. Ambos tipos prefieren el impuesto antes de
conocer su estado inicial. Al conocerlo, entre 59.6% y 60.2% del grupo
menos paciente prefiere los recortes según la malla. La elasticidad de
Frisch se fijó en 0.5 para el ejercicio.

En 70 anuncios de 2020 a octubre de 2025, la correlación del error del
IPC con el rendimiento de las 25 carteras con pesos iguales pasó de
−0.069 en el mes de publicación a −0.017 en el primer intervalo completo
entre cierres posterior al anuncio. El intervalo de la diferencia incluye
el cero. La medición deja fuera la reacción inmediata.

En el [modelo con metas](docs/es/dp_economy.md) se calibran los
parámetros junto con los precios. En el ejercicio fiscal fijamos las
horas medias iniciales en 0.508841 con 160 nodos. Al refinar a 320,
la ventaja del impuesto sobre los recortes para el grupo menos paciente
pasa de +0.01538 a +0.00402 y −0.00638 puntos porcentuales de consumo
equivalente al variar la elasticidad de Frisch de 0.25 a 0.5 y 1.
Para el grupo más paciente siempre es positiva. Con elasticidad de 0.5,
el 60.22% de los menos pacientes prefiere recortes una vez que conoce
su situación. Quienes parten sin activos contribuyen +0.00611 puntos
a la diferencia ex ante y los demás −0.00208. Con un límite de tiempo
de 0.6, [la trayectoria de recortes](tools/reference_validation/fiscal_targets.json)
no cumple la tolerancia de Euler con 160 nodos. Ambas reglas la cumplen
con 320 y 640. Las elasticidades son ilustrativas.

El [ejercicio de ejecución](docs/es/investment_research.md) separa la
variación del precio medio, el costo respecto de ese precio, la comisión
y el costo de las acciones pendientes. En 17 fondos, la mediana de los
diferenciales publicados fue de 4 puntos base. Con 21 días de precios,
14 estimaciones de EDGE tuvieron signo negativo. En otro ejercicio,
507 operaciones de 461 órdenes pasivas de SPY completadas en un minuto
costaron −0.594 puntos base antes de comisiones. Sólo observamos la
hora de envío a Nasdaq. Faltan la decisión del cliente y las comisiones.
El resultado excluye órdenes incompletas y no permite inferir el costo
de operar los fondos.

**Preguntas empíricas.**

1. **Liquidez.** ¿A cuántas familias con poca liquidez dejaría fuera una regla
   basada en el patrimonio neto? Con el umbral de un mes, el 41.13% de todas las familias de la SCF de
   2025 tenía patrimonio positivo y saldos transaccionales por debajo de un
   mes de ingreso. El porcentaje cambia de 26.87% a 55.83% al variar el
   umbral de medio mes a dos meses. Esto no identifica una restricción de crédito. El [ejercicio presupuestario](docs/es/micro_data.md) permite medir
   la incertidumbre de cada proporción. Para incorporar dos activos al modelo,
   verificar que las cantidades por grupo reproduzcan los agregados.
2. **Pensiones.** ¿Para qué generaciones se mantiene la ganancia al refinar
   la malla y prolongar la transición? Comparar las
   [derivadas locales](docs/es/equilibrium_linearization.md) con soluciones
   completas, conservar los casos fallidos e identificar cambios de régimen.
3. **Pronóstico.** ¿Qué parte de la ventaja de un modelo se debe a las
   revisiones del PIB? [Evaluar](docs/es/nowcast.md) los mismos pronósticos
   en las tres ediciones sobre fechas comunes, con intervalos para los rangos.
4. **Dynare.** Medir por separado el costo de compilar, recalibrar y resolver.
   Comprobar las respuestas a impulsos del archivo original antes de atribuir
   una mejora al cálculo diferido de las derivadas de orden superior.

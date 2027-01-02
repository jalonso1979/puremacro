# Independent structural references

These tools compare actual external inputs with puremacro. Ordinary tests use
small frozen fixtures and do not require MATLAB or network access.

## Reproducing the 7.5 development studies

These snapshots record the code at the time of each experiment. Later
changes to shared modules can change source hashes. To reproduce a study
at its original revision, check out the corresponding commit in a separate
worktree and use the recorded input hashes. Leave the original records
intact. Regenerated timings depend on the machine. The committed hash
tables use repository-relative paths with forward slashes on all readers.

| Source commit | Reports in this directory |
|---|---|
| `de947930` | `portfolio_selection` |
| `57a53e40` | `dynamic_portfolio`, `implicit_markets` |
| `5f94efb5` | `conditional_portfolio`, `macro_portfolio`, `sequence_debt` |
| `1b60b126` | `release_portfolio` |
| `7d18b1d0` | `fund_settlements`, `investable_portfolio` |
| `d7e58cfa` | `fiscal_closures` |
| `8b171824` | `announcement_returns`, `execution_portfolio`, `fiscal_hours`, `spread_portfolio` |
| `6d9f34f5` | `fiscal_targets`, `quoted_spreads`, `visible_orders` |

## Portfolio choice

Run `python -m tools.reference_validation.portfolio_selection` from the
development checkout. It reads a closed PureMacro cache or the two ZIPs
named in the [reference run](portfolio_selection.json) via
`--portfolios-zip` and `--factors-zip`. See the [experiment design](../../DEVELOPMENT.md#portfolio-choice-under-estimation-risk).
The recorded package version is the development base. Match the archive,
source and driver hashes before comparing results. Floating point differences
can change the chosen optimum when multiple portfolios tie. The script
checks the decision dates, budget, position caps, accounting and an
independent sorted-tail calculation. It keeps only aggregate statistics,
software versions and checksums.

Run `python -m tools.reference_validation.dynamic_portfolio --output /tmp/dynamic.json`
with the same two archives. The driver checks the archive hashes, reconstructs
holdings and costs, verifies exact replay and compares scheduled strategies
with the previous run. The [record](dynamic_portfolio.json) includes
decision and fill costs and paired bootstrap intervals. The two dates can
have different holdings. Only the cost at execution affects realized returns.

## Conditional weights and macro exposures

Reuse the two French archives above. Each driver validates their exact
vintage before running. Pass both ZIP paths explicitly or use the local
cache. The outputs contain aggregate results and source hashes.

```sh
python -m tools.reference_validation.conditional_portfolio --output /tmp/conditional.json
python -m tools.reference_validation.macro_portfolio --output /tmp/exposures.json
```

The [weight comparison](conditional_portfolio.json) includes 40 completed
investments per decision, covariance checks, candidate failures, paired
intervals and three cost assumptions. The [stress comparison](macro_portfolio.json)
checks raw-unit regressions and Bartlett standard errors, reconstructs
residual vectors and compares optimized tail loss with an independent dual.
Its cutoff marks archived inputs. It cannot recover real-time releases.

## Dated funds, cash exits and first inflation publications

Use a separate directory for the [17 issuer snapshots](investable_portfolio.json).
The first command downloads missing pages. Omit `--fetch` for an offline
run on the same inputs. Store the [closure table](https://www.ishares.com/us/products/closed-funds/updates)
as `closed.html` in that directory. Compare snapshot hashes before drawing
conclusions. The [settlement audit](fund_settlements.json) is separate from
the allocation experiment.

```sh
python -m tools.reference_validation.investable_portfolio --data-dir /tmp/funds --fetch --output /tmp/funds.json
python -m tools.reference_validation.fund_settlements --html /tmp/funds/closed.html --output /tmp/cash.json
python -m tools.reference_validation.release_portfolio --output /tmp/releases.json
```

The [inflation study](release_portfolio.json) uses the original French ZIPs
and a frozen extract of first publications and the last preceding forecasts.
Pass `--nowcasts /path/to/nowcast_month.json` for a direct check against
the [Cleveland Fed chart archive](https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json?sc_lang=en).
The raw archive changes. The driver checks the selected observation pairs.
Return windows cover the entire month containing a disclosure.

## Execution prices and post-announcement returns

The [exchange-close replay](execution_portfolio.json) uses the same
`/tmp/funds` issuer files as the country NAV study. Download missing
[Digrin](https://www.digrin.com/stocks/detail/EWA/price) and
[Stock Analysis](https://stockanalysis.com/etf/ewa/history/) snapshots
into a separate directory with `--fetch`. Omit that flag for offline
replication. Daily history rolls forward, so check the reported source
hashes and calendar. A fresh download can fall short of the start date.

```sh
python -m tools.reference_validation.execution_portfolio --nav-dir /tmp/funds --price-dir /tmp/prices --fetch --output /tmp/close.json
python -m tools.reference_validation.spread_portfolio --nav-dir /tmp/funds --price-dir /tmp/prices --output /tmp/spread.json
python -m tools.reference_validation.announcement_returns --daily-zip /tmp/25_Portfolios_5x5_Daily_CSV.zip --monthly-zip /tmp/25_Portfolios_5x5_CSV.zip --output /tmp/after.json
```

The [spread check](spread_portfolio.json) requires `bidask==2.1.5` only
in the validation environment. Compare each 60-session window against
[the authors’ code](https://github.com/eguidotti/bidask). The last bar
precedes the fill day. For the first three rebalances keep the original
10 bp assumption. Actual quotes, fills and brokerage cash credits are
unavailable. [Independent checks](../../tests/test_asset_pricing/test_execution_oracles.py)
use separate purchase and sale variables in a dense LP and solve the
piecewise-linear trade equation by enumerating its breakpoints. Run them
with `python -m pytest -m reference tests/test_asset_pricing/test_execution_oracles.py`.

For the [17-fund quote comparison](quoted_spreads.json) reuse the pinned
files above and `bidask==2.1.5`. Compare December 2026 issuer disclosures
with 21 daily bars, separately for raw and distribution-adjusted prices.
For the [resting order audit](visible_orders.json) obtain the
[SPY 30-level ZIP](https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_SPY_2012-06-21_30.zip)
from [LOBSTER](https://php.lobsterdata.com/info/DataSamples.php). Leave
the archive intact. The driver checks the source hash and compares each
matched quote to a sequential scan of the [message and book records](https://php.lobsterdata.com/info/DataStructure.php).
It uses integer arithmetic for an independent cost calculation. No trade
records are redistributed. Neither study estimates fills for past fund orders.

```sh
python -m tools.reference_validation.quoted_spreads --nav-dir /tmp/funds --price-dir /tmp/prices --output /tmp/quotes.json
python -m tools.reference_validation.visible_orders --archive /tmp/LOBSTER_SampleFile_SPY_2012-06-21_30.zip --output /tmp/visible.json
```

The [announcement check](announcement_returns.json) takes the paired
inflation observations from `release_portfolio.json` and the dated
[French portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/tw_5_ports.html)
from the October 2026 archives. Use `--audit-calendar` with
`exchange-calendars==4.13.5` to regenerate and check the XNYS schedule.
The first full interval starts at a scheduled close after disclosure.
A daily dataset cannot recover intraday price reactions.

## Public borrowing and sequence derivatives

Use `python -m tools.reference_validation.fiscal_closures --output /tmp/fiscal.json`
to reproduce the [tax and transfer comparison](fiscal_closures.json).
It compares batched and serial derivatives at all 40 dates on a changing
path. It also checks nonlinear responses, budgets and discounted utility by
type and repeats the longer welfare calculation on a finer grid.

Run `python -m tools.reference_validation.fiscal_hours --output /tmp/hours.json`
for [the same financing rules with a labor choice](fiscal_hours.json).
At both grid sizes and horizons the driver reconstructs type means from
the distributions, household budgets, labor and saving optimality,
government accounts and state-specific consumption equivalents. A shorter
40-period exercise checks the response of 21 outputs to the date-one
payment against two nonlinear re-solves.

Run `python -m tools.reference_validation.fiscal_targets --output /tmp/targets.json`
for [elasticities, time constraints and incidence](fiscal_targets.json).
Calibrate hours at 160 nodes. Freeze preferences across rules, grids and
horizons. The driver checks labor choice against bisection and verifies
that contributions by initial productivity and assets add up to the
difference in each type’s ex ante welfare. Compare only complete pairs.
The binding time limit requires a finer grid for the transfer-cut path.
Execution times depend on load.

Run `python -m tools.reference_validation.sequence_debt --output /tmp/sequence.json`
for [stationary Jacobian, timing and nonlinear comparisons](sequence_debt.json).
Compare numerical errors and the fiscal rule before interpreting speed.
Wall times vary with hardware and load. The [tests](../../tests/test_dp/test_economy_sequence.py)
also exercise leads, lags, household types, hours and cache isolation.

## Fixed public debt and a gradual tax reform

Run `python -m tools.reference_validation.implicit_markets --output /tmp/debt.json`.
The [reference](implicit_markets.json) uses two grids and two horizons.
The checks integrate wealth from the distribution and compare the tax
path with its closed form. The stationary derivatives include comparisons
with full re-solves and the differentiated capital and treasury identities.
This is an internal numerical consistency check for the packaged example.

## Consumption and identification

The [HANK experiment](hank_identification/README.md) includes an offline
replay of the nonlinear moment tables, paired Gaussian draws, and an
interactive comparison of discrete candidates. Run
`python -m tools.reference_validation.validate_hank_adjoint` for a separate
linear sensitivity check against the frozen shock projection and nonlinear
finite differences.

## One-asset households and deterministic sovereign default

Run the frozen independent checks without additional dependencies:

```sh
python -m pytest tests/test_research_reliability_references.py -q
```

Regenerate and compare references in a separate validation environment:

```sh
python -m pip install 'sequence-jacobian @ git+https://github.com/shade-econ/sequence-jacobian.git@eb4ac4c3157357a4cacbea4b5a7a281f5b48cab9'
python tools/reference_validation/validate_hank_reference.py --output /tmp/hank-reference
python tools/reference_validation/validate_arellano_reference.py --output /tmp/arellano-reference
```

Both commands return nonzero when their comparison tolerances fail. The SSJ
reference checks household policies, distribution, consumption and Jacobians
with matched grids, tax assumptions and timing. The sovereign reference uses
separately implemented Bellman equations, with assets negative for debt and no
production solver helpers. Manifests record scope and hashes. See
`tests/fixtures/research_reliability/README.md` for tolerances and limitations.
Neither comparison claims to reproduce the full moments of a published paper.

## Published one-asset HANK equilibrium

The full endogenous-labor equilibrium now has a separate author-code benchmark:

```sh
python -m pytest tests/test_models/test_one_asset_hank.py -q
python -m tools.reference_validation.check_hank_equilibrium --output /tmp/hank-equilibrium --convergence
```

It checks the published calibration, all equilibrium markets, linear and
nonlinear paths for both signs, and asset/income/bound/horizon refinements.
See [`hank_equilibrium/README.md`](../../tests/fixtures/hank_equilibrium/README.md)
for exact provenance and the retained failed intermediate refinements.

## Arellano original code, published targets and grid convergence

```sh
python -m pytest tests/test_arellano_2008_study.py -q
MPLBACKEND=Agg python -m tools.reference_validation.run_arellano_study --output /tmp/arellano-study
```

This offline study uses an actual original-Fortran export and an Octave check
of the author's MATLAB moment definitions. It tests nested debt grids, income
grids, exclusion timing and simulation uncertainty. Published-moment gaps and
material grid sensitivity remain visible. See
[`tests/fixtures/arellano_2008/README.md`](../../tests/fixtures/arellano_2008/README.md)
for provenance and external-reference regeneration, and the
[comparison guide](../../docs/arellano_replication.md) for results.

For the public solver's own canonical timing and normalized-income calibration:

```sh
MPLBACKEND=Agg python -m tools.reference_validation.check_arellano_grids --output /tmp/arellano-grids
```

This holds calibration/support fixed and compares paired-seed moments across
asset and income refinements. It returns nonzero if either final refinement
exceeds the documented numerical tolerances after accounting for simulation
uncertainty. Hash-verified solution caches permit longer simulations without
resolving the model. Published moments are not convergence targets.

The public cases use `solve(..., policy_search="monotone")`: for u(c) = -1/c the
optimal debt choice is monotone in assets once actions are sorted by cash
proceeds, so a divide-and-conquer search replaces the n_assets^2 scan and
1,601- or 3,201-node grids (`--refinements 2 3`) become affordable. Every
accelerated solve is then re-checked by an independent exhaustive Bellman
evaluation; a disagreement above 1e-11 fails the solve.

The converged public ladder is `--refinements 1 2 3 4 --income-states 321 641`,
then the same command with `--periods 500000 --windows 1000`, which reuses the
hash-verified solutions. The solves take about two hours on the tested
workstation. The passing record is frozen in
`tests/fixtures/arellano_2008/public_grid_convergence.json`; see the
[comparison guide](../../docs/arellano_replication.md) for the result.

`--calibration archive` runs the same check on the archived calibration with
the author's timing, literals and midpoint-refined 200-node grid
(`199*2**r+1` debt nodes). The converged archived ladder is
`--calibration archive --refinements 2 3 4 5 --income-states 321 641`, then the
same command with `--periods 500000 --windows 1000`; its passing record is
`tests/fixtures/arellano_2008/archive_grid_convergence.json`.

## Fiscal sovereign default: grid convergence

```sh
MPLBACKEND=Agg python -m tools.reference_validation.check_fiscal_grids --output /tmp/fiscal-grids
```

The illustrative fiscal calibration (`tau=0.2, psi=1, gamma_c=gamma_g=2`,
public sovereign parameters otherwise; not fitted to any target) is solved
with `solve_fiscal_sovereign_default(..., policy_search="monotone")` at
`n_b` = 1,601, 3,201, 6,401 and `n_y` = 321, 641. There is no independent
fiscal reference: each solve is certified by its own exhaustive search, and
`tau=1` without private consumption is bit-identical to the Arellano-validated
`solve_sovereign_default`. Sixteen paired seeds (1979-1994) of 500,000
periods after a 1,000-period burn-in measure debt/output, mean spread,
annual default frequency, spread volatility, spending share and the
primary-balance/income correlation. Tolerances (0.10 for percent moments,
0.02 for correlations) and the design are written to `grid_protocol.json`
before solving and are not changed afterwards. A failing ladder is frozen as
`convergence_not_established`. The record is
`tests/fixtures/sovereign_fiscal/fiscal_grid_convergence.json`; see the
[fiscal rules guide](../../docs/sovereign_fiscal_rules.md).

## Fiscal rules: registered predictions

```sh
MPLBACKEND=Agg python -m tools.reference_validation.check_fiscal_rule_predictions --output /tmp/rule_predictions_record.json
```

Predictions about the four illustrative fiscal rules (a 0.02 debt ceiling,
the same with an escape clause below `y = 0.92`, a soft ceiling with
`penalty=0.05`, and a 0.005 deficit limit) were committed in
`tests/fixtures/sovereign_fiscal/rule_predictions_protocol.json` before any
rule was solved. The tool reads that protocol, never changes it, solves each
rule on the coarse 401 x 21 grid, simulates 16 paired seeds of 100,000
quarters and writes the outcomes with a verdict per prediction; a failed
prediction stays failed. The frozen record is
`tests/fixtures/sovereign_fiscal/rule_predictions_record.json`; see the
[fiscal rules guide](../../docs/sovereign_fiscal_rules.md). Rules are compared
only within that one coarse grid.

## Dynare 7.0 / MATLAB

Five source models in `tests/fixtures/dynare_live/` cover quadratic forward
feedback, a cubic model with correlated innovations, nonlinear state dynamics,
nonlinear dynamics with multiple correlated shocks, and a positive-steady-state
RBC model with a static output variable. Both orders two and three are run.

From MATLAB, using **absolute paths** appropriate to your installation:

```matlab
addpath('/path/to/puremacro/tools/reference_validation');
export_dynare('/path/to/Dynare/7.0', ...
              '/path/to/puremacro/tests/fixtures/dynare_live', ...
              '/tmp/puremacro-dynare-live');
```

The exporter copies each model into its own working directory, appends
`stoch_simul(order=2/3,pruning,irf=0,nograph,noprint,nomoments,nocorr)`, and
runs Dynare. It saves the actual decision rules, covariance, labels, versions,
innovations and `simult_` paths. Original model files are not modified.

The checked-in innovations use NumPy `default_rng(20260920)`, 2,500 standard
normal draws transformed by each model's Cholesky covariance. MATLAB reads the
same decimal CSV values; it does not draw another random sample. The first
500 observations are omitted only from the moment comparisons.

From the repository root:

```sh
PYTHONPATH=. MPLBACKEND=Agg python tools/reference_validation/validate_dynare.py \
  --freeze /tmp/puremacro-dynare-live --output /tmp/dynare-comparison.json
```

**`--freeze` replaces reference fixtures.** Use it only on exports from an actual
Dynare run. Omit it to verify existing references. The exporter records a common run ID, source text and a completion marker.
The freezer rejects stale exports and sources/innovations that differ from the
executed inputs. The manifest records hashes of model sources, innovation CSVs,
raw MATLAB exports and normalized NPZ files.
Normalization only unpermutes DR rows to declaration order; state and shock
columns are aligned by labels. The `gh*` arrays contain unfolded derivatives,
so no Taylor-factor or folded-column conversion is applied. `ys` is already in
declaration order. Simulations are compared in levels after dropping Dynare's
initial-condition column and adding puremacro's deterministic steady state.

Every requested tensor, including `ghxxu`, `ghxuu`, `ghxss` and `ghuss`, is tested.
The benchmark also compares innovation covariance, every simulated observation,
and sample means, covariance and lag-one covariance. It does **not** compare
analytical higher-order moments, prove approximation accuracy far from steady
state, or extend the public parity dashboard beyond its supported orders.

Runtime caveat for the recorded run: MATLAB R2026a Update 5 executed all ten
cases and saved complete finite exports, then suffered a segmentation fault
during process shutdown on this machine. The benchmark success refers to the
exported numerical comparisons, not a clean MATLAB exit. Regeneration requires
checking that every model/order export exists and its recorded runtime version
is appropriate. The processing log and the caveat are retained in the review.

## OECD 2023 regular ICIO, year 2019

The provider's [2016–2020 regular archive](https://webfs-sti.oecd.org/files/STI-PIE/ICIO/2023/2016-2020_SML.zip)
and [schema workbook](https://webfs-sti.oecd.org/files/STI-PIE/ICIO/2023/ReadMe_ICIO_small.xlsx)
are linked from the [official OECD dataset page](https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html).
`--download` fetches the archive (about 85 MB) from the OECD site once and keeps
it in `$PUREMACRO_OECD_ICIO_DIR` (default `~/.cache/puremacro/oecd_icio`); a copy
already on disk is passed with `--source` instead. Either way the `2019_SML.csv`
member is checked against the registered MD5 before it is read. The manifest
identifies the **CSV member bytes** by SHA256; an original ZIP hash is also
recorded when the reader is given a ZIP. The workbook specifies current million
USD and basic-price flows, with taxes less subsidies supplied separately. No
foreign-exchange conversion is needed.

```sh
PYTHONPATH=. MPLBACKEND=Agg python tools/reference_validation/validate_oecd.py \
  --download --readme /path/to/ReadMe_ICIO_small.xlsx \
  --output /tmp/oecd-comparison.json
```

`--download` and `--source` validate and calibrate **all** 77 economies × 45
activities through `load_oecd_icio_granular`, then refresh the small empirical
fixture. Omit both to rerun the aggregate model checks on the frozen fixture
without the archive. Such a run explicitly reports that it did not reload the
full native archive.

The reader rejects missing, extra, duplicate or nonfinite labels/data and
inconsistent OUT margins. It measures transaction discrepancies before repairs.
Regularization uses actual row sales, records changes to reported output and
TLS, floors inactive output/low value added, and verifies productivity. It does
not present the adjusted table as the untouched provider table. `regularize=False`
does not promise calibration success for an unbalanced release.

Native final uses map to C = HFCE + NPISH + GGFC, I = GFCF + INVNT, Cx = DPABR.
Signed inventory changes are retained. The investment category must be at
index 1 because the model's foreign-balance closure uses that position.
This native adapter returns three model final uses; synthetic teaching data
retain their existing six-category behavior.

The small fixture aggregates **original** flows before regularization into
USA, CHN and REST (all remaining economies, including provider ROW), and
resources (ISIC A/B), manufacturing (C), services (all remaining activities,
including utilities/construction). The manifest lists every mapping. Global
intermediate/final flows, VA, TLS, output and final-demand taxes are conserved.
Floors applied before aggregation would constitute a different calibration.

Checks include baseline recovery, independent Leontief inversion, a 10% import
tariff by the first region, Newton/continuation agreement, goods clearing,
schedule receipts and million-to-billion USD scaling, all under the library's
producer/purchaser accounting. They also check household/government budgets,
fixed foreign balances and income/expenditure GDP. These are numerical and
accounting checks on this model, **not** an independent published estimate of
tariff effects or a validation of Hicksian welfare. Full-size GE and other
providers/editions remain outside this benchmark.

## Independent two-country price and fiscal accounting

```sh
PYTHONPATH=. MPLBACKEND=Agg python tools/reference_validation/validate_trade_accounting.py \
  --output /tmp/two-country-accounting.json
```

The reference derives a scalar relative-price equation directly from a balanced
table with nonzero foreign saving, local taxes and heterogeneous intermediate
and final-use tariffs. It solves household incomes algebraically and clears one
goods market with Brent's method; it does not use puremacro's calibration,
residual evaluator or GE solver inside the oracle. Prices, factor payments,
deliveries, income, duties and rebates are then compared with the full model.
The other goods market is checked separately.

See [the accounting equations](../../docs/trade_accounting.md). This reference
covers the lump-sum, fixed-foreign-saving closure.

## Hicksian consumption welfare

```sh
PYTHONPATH=. MPLBACKEND=Agg python tools/reference_validation/validate_trade_welfare.py \
  --output /tmp/trade-welfare-comparison.json
```

The two-country benchmark separates two consumption baskets from investment.
Its scalar GE reference is followed by a numerical primal expenditure
minimization over origin goods and Leontief quantities at all four combinations
of baseline/counterfactual prices and utility. The three-block Shapley attribution
is independently enumerated over six orderings. The script also checks the
single-basket consumption calculation on the frozen OECD aggregation; it does
not reload the full source archive.

See [the welfare derivation](../../docs/trade_welfare.md).

## Hicksian tariff games and solver recovery

```sh
PYTHONPATH=. MPLBACKEND=Agg python tools/reference_validation/validate_hicksian_policy.py \
  --output /tmp/hicksian-policy-comparison.json
```

The CES extension of the scalar two-country reference independently evaluates
all 1,681 profiles on a 41-by-41 tariff grid. Its baseline expenditure cost is
obtained from primal minimization. The comparison covers unilateral optima,
final Nash deviations, fixed-action payoff matrices and an actual Newton failure
recovered by the hybrid solver. The optima reach the imposed 40% ceiling.
This is a constrained synthetic benchmark, not an empirical policy estimate or
a proof that a grid search finds every possible equilibrium.

See [policy API and failure semantics](../../docs/trade_policy.md).

# PureMacro after 7.4

Development notes, 1 January 2027. The priorities below are proposals.
Keep the 7.x entry points usable while validating each addition independently.
[Resumen en español](#prioridades-de-desarrollo).

## Portfolio choice and general equilibrium

The following features are implemented on the development branch. The
experiments below test how useful they are. The proposed work in the next
table remains open.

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

## Proposed technical priorities

The two priorities above are implemented locally. The remaining proposals
are ordered by the next question each would answer.

| Priority | Addition | First acceptance test |
|---|---|---|
| 1. Model selection | Test whether information known at the decision date can identify when to stay close to equal weights. Compare [conditional shrinkage](https://doi.org/10.1093/rof/rfag052) with fixed shrinkage and [1/N](https://doi.org/10.1093/rfs/hhm08). | Fit all signals and hyperparameters inside each training window. Keep a final untouched period and a record of every candidate, including failures. Measure paired tail losses, turnover, net returns and sensitivity to costs. |
| 2. Solution methods | Reuse timed equations for nonlinear paths and [sequence-space derivatives](https://web.stanford.edu/~aauclert/sequence_space_jacobian_november2020.pdf). Cache the derivatives by model and calibration. Introduce predetermined debt with explicit initial stock and terminal fiscal closure. | Compare small shocks against full nonlinear solves, reconcile assets with capital plus public debt at every date and test a longer terminal horizon. A debt equation alone cannot select a fiscal closure. |
| 3. Connecting finance and macroeconomics | Convert macro scenarios into dated asset returns via an explicitly estimated exposure model. Pass the joint return scenarios and their probabilities to the same risk engine. | Compare an unconditional allocation with one exposed to rate and inflation surprises. Preserve units and publication dates. Keep pricing errors visible and label judgmental scenario probabilities. A model impulse response is not a forecast probability. |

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

Las siguientes mejoras propuestas son, en orden, contracción condicional evaluada
fuera de muestra, derivadas de transiciones con deuda pública y escenarios
macroeconómicos con exposiciones estimadas. Antes de utilizar estos últimos
hay que distinguir las magnitudes de los choques de sus probabilidades.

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

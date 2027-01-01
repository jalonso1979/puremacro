# PureMacro after 7.4

Development notes, 1 January 2027. The priorities below are proposals.
Keep the 7.x entry points usable while validating each addition independently.
[Resumen en español](#prioridades-de-desarrollo).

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

## Proposed order of work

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

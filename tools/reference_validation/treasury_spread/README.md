# US Treasury spread forecast backtest

Reproduce the results from the repository root with the development version of PureMacro installed.

```sh
python -m tools.reference_validation.treasury_spread.backtest
```

Add `--details` to inspect the origin, training sample size, realization date, observed spread, forecasts, bounds and fit status for each comparison.

The bundled monthly extract covers eight par yields from January 2015 through December 2024. The data record includes the source archive, retrieval date, month-end selection, hashes, reuse terms and the verification command. [Data provenance](SOURCES.md)

## Forecast design

At the December 31, 2019 origin, the initial fit uses 60 monthly observations. Subsequent fits extend the training sample by one month. At each origin the example estimates three Nelson–Siegel factors by cross-sectional least squares with fixed monthly decay 0.0609 and fits a VAR(1) to those factors. The target at each horizon is the observed ten-year par yield minus the observed three-month par yield. Both the fitted contrast and the realized target are in percentage points.

The central 90% DNS interval propagates factor innovations and yield measurement error, conditional on the estimated parameters and the terminal factor estimate. The point benchmark holds the current spread fixed. Its symmetric interval has half-width equal to the training sample's 90th percentile of absolute historical spread changes over the same horizon. Both bands are computed at the origin. The finite-horizon DNS forecasts include the March 2022 fit with nonstationary estimated factor dynamics. The other 59 origins have status `ok`.

| Horizon, months | Last training date | Forecasts | DNS RMSE, bp | Last-spread RMSE, bp | DNS coverage, % | Last-spread coverage, % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2024-11-29 | 60 | 32.45 | 32.31 | 71.67 | 73.33 |
| 3 | 2024-09-30 | 58 | 53.54 | 60.63 | 68.97 | 68.97 |
| 6 | 2024-06-28 | 55 | 65.68 | 86.59 | 70.91 | 67.27 |

The script also reports mean absolute error and mean interval width. Coverage falls below 90% at all three horizons. Each horizon uses every realization available through December 2024. The three- and six-month forecast errors overlap across origins, so the percentages describe this historical sample without an independent-trials interpretation.

## Forecasts issued after 2024

Run the same expanding-window design with the additional 23 complete months from January 2025 through November 2026. The first new origin is January 31, 2025. Each row uses an observed target through November 30, 2026. The shorter six-month sample therefore ends at the May 29, 2026 origin. These are retrospective forecasts from the December 3 data vintage. [Treasury source and verification](SOURCES.md#20252026-extension)

```sh
python -m tools.reference_validation.treasury_spread.holdout
```

| Horizon, months | Method | RMSE, bp | Covered by 90% interval | Mean width, bp | Mean interval score, bp |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | DNS | 26.14 | 18/22 | 82.09 | 113.42 |
| 1 | Last spread | 20.74 | 22/22 | 83.18 | 83.18 |
| 3 | DNS | 41.28 | 18/20 | 119.19 | 164.37 |
| 3 | Last spread | 25.63 | 20/20 | 146.98 | 146.98 |
| 6 | DNS | 52.07 | 15/17 | 145.89 | 177.89 |
| 6 | Last spread | 40.28 | 17/17 | 235.75 | 235.75 |

The last observed spread produced smaller point errors at all three horizons in this sample. At six months the DNS interval was narrower and received the lower interval score. The central 90% interval score adds the width and 20 times the distance of an outcome outside its nearer bound. Lower scores favor narrower intervals and penalize misses. The three- and six-month outcomes overlap. With 17 realized six-month forecasts, the coverage fraction is sensitive to a single observation. Add `--details` to inspect the dated results.

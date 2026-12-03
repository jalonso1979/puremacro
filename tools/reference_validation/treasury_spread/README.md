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

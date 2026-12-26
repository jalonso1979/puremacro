> 🇬🇧 English · 🇪🇸 [Español](es/forecast_rankings.md)

# How certain is the forecast ranking?

A forecasting model can have the lowest average loss while a close rival remains a plausible winner. `puremacro.forecast.forecast_rankings` compares every pair in one family and reports the ranks consistent with those comparisons.

## A quarterly comparison

The example simulates absolute errors for three forecasts in two countries. For each country and date, the models share a common shock. The rows represent **64 quarters of evidence**, with both countries observed in each quarter.

```python
import numpy as np
import pandas as pd
from puremacro.forecast import forecast_rankings

rng = np.random.default_rng(830)
idx = pd.MultiIndex.from_product(
    [pd.period_range("2010Q1", periods=64, freq="Q"), ["CA", "US"]],
    names=["target", "country"],
)
error = rng.normal(size=len(idx))
losses = pd.DataFrame({
    "mean": np.abs(error),
    "AR": np.abs(error + rng.normal(scale=.1, size=len(idx))),
    "drift": np.abs(error + .9),
}, index=idx)
result = forecast_rankings(losses, block_length=4, seed=17)
print(result.summary())
print(result.pairwise)
assert result.ranks["rank_high"].tolist() == [2, 2, 3]
fig = result.plot()
```

The sample mean loss is 0.716 for `mean` and 0.727 for `AR`. The 95% simultaneous interval for their difference runs from −0.025 to 0.003. **Either could rank first.** Both have lower expected loss than `drift` according to these intervals. The example uses simulated errors and fits no models.

## Choose the comparison

- Use a separate column per model, with distinct string names. Supply finite losses for the same targets, horizon, evaluation edition and loss function. Lower is better. Signed scores are allowed.
- Use one time index or a balanced two-level index in `(time, country)` order. Dates are sorted. Every period must contain the same countries exactly once. Use consecutive integers, a regular DatetimeIndex or a PeriodIndex. Prefer a quarterly PeriodIndex when missing quarters matter. A regular sequence of timestamps alone cannot reveal a systematically omitted period.
- The estimand is expected loss averaged equally across the specified countries. Each time period has equal weight. Inference holds the countries fixed. To study revisions, supply each model's latest loss minus its first loss, paired by target and country. A negative pairwise contrast means that the revision improved A's loss relative to B's. This measures a change in relative performance.
- `result.ranks` reports mean losses, sample ranks and simultaneous bounds. Tied models share the best position in their tie. The calculation uses paired differences before rounding, so displayed means may look identical. `to_frame()`, `to_markdown()`, `to_latex()` and `to_typst()` export this table.

## How the intervals work

For each pair A, B the reported difference is A's loss minus B's, averaged over countries and dates. A negative value favors A. Each bootstrap draw resamples consecutive blocks of whole dates with independent uniform starts, wraps at the end, and trims the last block to the original length. All models and countries follow the same draw. This preserves their contemporaneous dependence.

The standard error is the **exact conditional standard deviation of the circular bootstrap mean**. Write the number of dates as $T=qL+r$, where $L$ is the block length. For each possible start, let $S_k$ sum the next $k$ country-averaged differences, including the start. Independence of the block starts gives

$$
s^2 = \frac{q\,\mathrm{Var}(S_L)+\mathrm{Var}(S_r)}{T^2}.
$$

Both variances give equal weight to all $T$ starts and $S_0=0$. This calculation removes simulation noise from the standard error. The critical value still uses simulation.

Each draw produces the maximum absolute deviation of the resampled mean from the original mean across all estimable pairs, standardized by each pair's fixed $s$. With $B$ draws, use the maximum statistic at one-based order $\lceil (B+1)(1-\alpha)\rceil$. The simultaneous intervals equal each gap plus or minus this critical value times its standard error. The adjusted p-value counts maxima at least as large as the observed absolute standardized gap, adds one and divides by $B+1$. Numerical ties count in the upper tail.

When an interval lies strictly below zero, A outranks B. For each model, the lower rank bound is one plus the count of established better competitors. The upper bound is the number of models minus the count of established worse competitors. On joint coverage of all intervals, these bounds include all true ranks. A constant gap or a periodic gap with zero block variance can make inference impossible. Pairs with zero or numerically unresolved scale have `estimable=False`, unbounded intervals and missing adjusted p-values. They impose no order.

## Recompute uncertainty inside each draw

The default `studentization="fixed"` uses the same standard error in every bootstrap draw. With `studentization="resample"` the denominator of each standardized difference is computed again on that draw’s concatenated series, using the same circular block formula and block length. The observed statistic and interval endpoints still use the original standard error. This changes the critical value and adjusted p-values.

```python
alternative = forecast_rankings(losses, block_length=4, seed=17, studentization="resample")
np.testing.assert_allclose(alternative.pairwise.std_error, result.pairwise.std_error)
print(alternative.critical_value, alternative.n_degenerate_draws)
```

A resample with a numerically zero scale on any originally estimable pair contributes an infinite maximum. `n_degenerate_draws` counts these draws. If the critical value is infinite, every interval is unbounded. This option costs more and can produce very wide intervals when a few extreme observations dominate. Specify the method before inspecting model rankings.

## Limits

The default `alpha=0.05` targets approximate familywise error control for the comparisons in **one call**. Separate horizons, editions and block choices form separate families. The bootstrap assumes stationary, weakly dependent differences and enough time periods. **Short series and persistent errors can give coverage below the nominal level.** See the [GDP revision example and coverage experiment](forecast_evaluation.md).

Choose `block_length` in periods from 1 to $T-1$. One period treats dates as independent. Consider forecast overlap and persistence, ensure many blocks fit, and report sensitivity to plausible lengths. The default 1,999 draws use seed 0. Increasing draws refines the Monte Carlo quantile but adds no observations. To estimate a set of retained models by sequential elimination, see `puremacro.forecast.model_confidence_set`.

The method combines [circular resampling by Politis and Romano](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data) with the [projection of simultaneous differences into rank bounds by Mogstad and coauthors](https://home.uchicago.edu/~amshaikh/webfiles/rankingsconf.pdf).

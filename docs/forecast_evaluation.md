> 🇬🇧 English · 🇪🇸 [Español](es/forecast_evaluation.md)

# How revisions change forecast rankings

Which GDP forecast was more accurate? The answer can depend on which edition of GDP you use to judge it. With `puremacro.forecast.backtest_vintages`, each model forecasts once at each origin. The evaluator scores that same forecast against the first and last values in your archive.

These additions are available in the development source tree. The examples run offline.

## Replay a forecast

In this small example, March's first estimate is 3.0. A later edition revises it to 2.0. The last observation matches the first estimate exactly. The historical mean matches the revision.

```python
import pandas as pd
from puremacro.forecast import backtest_vintages

panel = pd.DataFrame([
    ("2024-01-01", "2024-02-10", 1.0),
    ("2024-02-01", "2024-03-10", 3.0),
    ("2024-03-01", "2024-04-10", 3.0),
    ("2024-03-01", "2024-05-10", 2.0),
], columns=["date", "vintage", "value"])

models = {
    "last": lambda s, target: s.iloc[-1],
    "mean": lambda s, target: s.mean(),
}
run = backtest_vintages(panel, [("2024-03-31", "2024-03-01")], models)
print(run.summary())
print(run.details[["last_date", "first_vintage", "latest_vintage", "revision"]])
assert run.summary().loc[("last", "first"), "mae"] == 0
assert run.summary().loc[("mean", "latest"), "mae"] == 0
```

The schedule lists **(information cutoff, target reference date)** pairs. A quarter may already have ended by the cutoff. Its value must still be unpublished. Use timezone-naive dates or ISO strings such as `2024-03-31`. A date without a time means midnight. A release at the exact cutoff is available.

- Supply one series with distinct `(date, vintage)` rows. Filter a `VintagePanel.df` to one country, variable, provider, series and unit. For growth rates, transform levels **within each edition** first. See [real-time data](real_time_data.md).
- With `history="asof"` each reference date keeps its latest available observation. With `history="edition"` only the most recent edition contributes. Use the latter for complete snapshots that may rebase or truncate history.
- Each function receives a fresh Series of earlier observations and the target date. The Series name is the origin. Any extra predictors, tuning data or fitted parameters supplied by your function must respect that cutoff too.
- The first and last observations are relative to your archive. A truncated history can miss the initial release. To fix the evaluation cutoff, filter the panel before replay. If a target has just one edition, both evaluations use it.
- Missing targets, empty histories, duplicate pairs, known targets and failed forecasts stop the run. Repeated forecasts for the same target at distinct origins each receive one vote. Split your schedule by horizon if you need separate comparisons.

`run.details` retains the forecast, training dates and observations for each model and pair. Errors equal the observation minus the forecast, so `error_latest - error_first` equals the revision. `summary()` reports the number of forecasts, mean error, mean absolute error and root mean squared error. Use `run.plot(metric="rmse")` for a comparison or `run.to_latex()` for a table.

## Give each target the same revision window

Older observations have had more chances to change. Set `revision_months` to measure outcomes at a common age. March first appears on April 10, so a one-month window closes on May 10. The archive ends that day. The two-month outcome is still unknown.

```python
aged = backtest_vintages(
    panel, [("2024-03-31", "2024-03-01")], models, revision_months=1
)
print(aged.details[["fixed_cutoff", "fixed_vintage", "fixed", "fixed_censored"]])
assert aged.summary().loc[("mean", "fixed"), "mae"] == 0

pending = backtest_vintages(
    panel, [("2024-03-31", "2024-03-01")], models, revision_months=2
)
assert pending.details["fixed_censored"].all()
assert pending.summary()["n_obs"].eq(0).all()
```

Count calendar months from the target's **first observed edition**. A month-end stays at month-end. Other dates keep the day when possible and otherwise use the last day, at the same time. `fixed_cutoff` gives the anniversary. `fixed_vintage` gives the last observation available on or before it. Zero months recovers the first edition.

This assumes a reported value remains in force until updated. Check archive completeness first. For a changes-only series with independently verified coverage beyond the last update, `archive_end` declares that coverage. By default it is the last edition in the panel. Later anniversaries are right-censored. All forecasts remain in `details`. The three summary scores use the same eligible cases and report `n_obs`, `n_total` and `n_censored`. With no eligible cases the scores are missing.

## Score a forecast distribution

A very wide interval can cover every observation. The interval score also charges for its width. For a central 80% interval, each unit outside the closer endpoint adds 10 units to the score. In Q3 below, a width of 2 and a miss of 1 give a score of 12.

```python
from puremacro.forecast import interval_score, pinball_loss, score_quantiles

y = pd.Series([1., 3., 5.], index=["Q1", "Q2", "Q3"])
q = pd.DataFrame({.1: [0., 1., 2.], .5: [1., 2., 3.], .9: [2., 3., 4.]}, index=y.index)
scores = score_quantiles(y, q)
print(scores.summary())
print(scores.wis)
print(pinball_loss(y, q[.1], tau=.1))
print(interval_score(y, q[.1], q[.9], alpha=.2))
assert scores.calibration.loc[.8, "coverage"] == 2 / 3
fig = scores.plot()
```

Use the **predictive quantiles**. For example, `puremacro.gar.qar` returns them in `q_pred`. Its `lo` and `hi` estimate uncertainty about a fitted quantile. They serve a different purpose.

`score_quantiles` requires a common, unique row index, the median and symmetric pairs of numeric probabilities. It rejects crossed forecasts. `pinball_loss` also works for a single tail. `calibration` reports the share inside each interval, the share missing on either side, mean width and mean interval score. Both endpoints count as covered.

The weighted interval score (WIS) weights absolute median error by ½ and each interval score by α/2, where α is one minus nominal coverage. Divide by the number of intervals plus ½. Lower scores are better. Compare the same probability grid and observation dates. The tests independently reproduce the [corrected example in Bracher et al.](https://doi.org/10.1371/journal.pcbi.1010592) and the [equivalent quantile loss formula](https://doi.org/10.1371/journal.pcbi.1008618).

To score distributions in a replay, have **all** models return a Series on the same quantile grid. The point metrics then use the median. For a multi-model run, select the same model in both tables before assessing its calibration.

```python
def empirical(s, target):
    return s.quantile([.1, .5, .9])

dist = backtest_vintages(panel, [("2024-03-31", "2024-03-01")], {"history": empirical})
print(dist.summary())
print(score_quantiles(dist.details["latest"], dist.quantiles).calibration)
```

For simulated draws, `puremacro.forecast.crps_ensemble` uses the fair pair denominator *M(M−1)* and `puremacro.nowcast.crps_ensemble` scores the empirical distribution with *M²*. Both use absolute error for one draw. Sorting each row keeps working memory linear in the number of draws. Supply one outcome per row and a nonempty draw matrix.

## North American real GDP, 2010Q1–2025Q4

The **changes** benchmark had a lower mean WIS in all three countries against the first available OECD edition. Judged against August 2026, **historical growth** won in Mexico and the United States. The pooled difference was small, just 0.012 percentage points. **Excluding 2020–2021 targets removes the pooled reversal.** The forecasts and their training histories stay fixed in this sensitivity check.

![Differences in mean WIS move across zero in Mexico, the United States and the pooled sample.](assets/gdp_vintages.en.svg)

A point to the left of zero favors changes. Each row below gives mean WIS in percentage points, with equal weight per country-quarter.

| Targets | Evaluation edition | Cases per model | Historical growth | Changes |
|---|---|---:|---:|---:|
| All | First available | 192 | 1.2460 | 1.1765 |
| All | August 2026 | 192 | 1.2941 | 1.3064 |
| Excluding 2020–2021 | First available | 168 | 0.5927 | 0.4497 |
| Excluding 2020–2021 | August 2026 | 168 | 0.6730 | 0.5475 |

At each quarter end we take the latest monthly OECD STES edition and compute year-over-year real GDP growth as `100 * (GDP_t / GDP_{t-4} - 1)`. The **historical growth** forecast uses the last 40 growth rates. **Changes** adds the last 40 historical changes over *h* quarters to the last known growth rate. Here *h* is the gap to the target, two quarters in four cases and one quarter in the other 188. Both use linearly interpolated 5th, 25th, 50th, 75th and 95th percentiles.

The OECD edition month is a snapshot label. The exercise cannot identify the day of a national release. The latest estimates can still change. Growth rates overlap across quarters and countries share shocks, so the ranking is descriptive.

From the repository root, reproduce the study, export the 384 forecasts, regenerate both figures and check every row against an independent computation from levels.

```sh
python -m tools.reference_validation.gdp_vintages
python -m tools.reference_validation.gdp_vintages --details > forecasts.csv
python -m tools.reference_validation.gdp_vintages --figures docs/assets
python -m pytest -q tests/test_forecast/test_gdp_vintages.py
```

The frozen source is `curso/data_curso/oecd_stes_vintages_gdp.csv.gz` (OECD STES revisions, real GDP). The script checks SHA-256 `a95f91ada347f7e71e051a1fd047ecd43576b342007dfa0630e37841ba2bb707` before reading it.

## Does the GDP reversal survive a paired comparison?

After 12 months, **185 of 192** country-quarters can be scored. Mexico has three pending targets and the United States and Canada have two each. On those 185 matched cases, mean WIS for changes versus historical growth is 1.2001 versus 1.2720 at first observation, 1.2425 versus 1.2707 at 12 months and 1.3351 versus 1.3219 in August 2026.

For [paired inference](forecast_rankings.md), keep the 61 consecutive quarters through 2025Q1 with all three countries present. This excludes two otherwise eligible observations in 2025Q2. Resample blocks of whole quarters jointly across countries and models. The last row pairs the change in each model’s score across editions before taking the difference between models.

| Changes minus historical growth, WIS points | Mean on 183 cases | 4-quarter blocks | 8-quarter blocks |
|---|---:|---:|---:|
| First observed | −0.0716 | [−0.3963, 0.2532] | [−0.3539, 0.2108] |
| 12 months | −0.0274 | [−0.3801, 0.3253] | [−0.3347, 0.2798] |
| August 2026 | 0.0145 | [−0.3019, 0.3309] | [−0.2757, 0.3047] |
| August 2026 minus first | 0.0861 | [−0.0632, 0.2353] | [−0.0501, 0.2222] |

**The data leave the direction of the change uncertain.** Each row is a separate nominal 95% comparison with 9,999 draws and seed 20261213. Four quarters is the primary block length and eight a sensitivity check. The intervals assume stable loss differences, a strong assumption across the pandemic. They have no joint guarantee across rows. We keep the pandemic exclusion descriptive to avoid joining dates separated by two years.

The table uses the original standard errors in all draws. As an exploratory check, re-estimating the standard errors in each draw widens the four-quarter interval for the change to [−0.1903, 0.3624]. The inference remains inconclusive.

## How well do the intervals cover in short panels?

In 500 independent panels per series length, each of three models has a four-quarter moving sum of Gaussian errors divided by two. Each innovation combines an independent shock common to the three countries (loading 0.8) and a country shock (0.6), independently across models. Multiplying the third model’s errors by 1.15 gives expected squared losses 1, 1 and 1.3225. The true ranks are 1, 1 and 3. We use 999 resamples per panel and block length, reusing each panel across block lengths.

The table uses the default fixed standard errors.

| Quarters | Block | All differences covered (MC standard error in pp) | All ranks covered | Mean ranks allowed per model |
|---:|---:|---:|---:|---:|
| 64 | 1 | 63.0% (2.2) | 84.4% | 2.44 |
| 64 | 4 | 87.4% (1.5) | 96.0% | 2.73 |
| 64 | 8 | 83.8% (1.6) | 95.0% | 2.71 |
| 256 | 1 | 65.6% (2.1) | 82.6% | 2.02 |
| 256 | 4 | 88.0% (1.5) | 95.0% | 2.46 |
| 256 | 8 | 90.0% (1.3) | 96.0% | 2.53 |

**Joint coverage of the differences falls short of 95% in every design.** Even when rank coverage is close to nominal, the bounds often admit almost all three positions. More draws reduce simulation noise in the bootstrap quantile. They cannot restore missing time information. Treat the table as evidence for this design only.

In an **exploratory comparison on the same panels**, `studentization="resample"` gives 69.0%, 97.8% and 97.0% joint coverage at 64 quarters for blocks of 1, 4 and 8, respectively. At 256 quarters the figures are 66.6%, 94.4% and 95.6%. With 64 quarters and four-quarter blocks, mean interval width grows from 1.305 to 1.780 squared-error units. The rank bounds admit 2.93 of the three positions on average. These results show a cost in precision and do not establish a preferred method outside this design.

```sh
python -m tools.reference_validation.gdp_vintages --revision-months 12
python -m tools.reference_validation.gdp_vintages --revision-months 12 --details > aged.csv
python -m tools.reference_validation.gdp_vintages --revision-months 12 --rankings
python -m tools.reference_validation.gdp_vintages --revision-months 12 --rankings --studentization resample
python -m tools.reference_validation.validate_forecast_rankings
python -m tools.reference_validation.validate_forecast_rankings --studentization resample
```

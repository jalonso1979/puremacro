> 🇬🇧 English · 🇪🇸 [Español](es/incidence_comparison.md)

# Does consumption fall after a monetary surprise? Whose consumption?

[Download the notebook](tutorials/incidence_comparison.ipynb) · [Dynamic model guide](dynamic_models.md)

The first question can be studied with U.S. quarterly data. For the second, we can measure how spending is distributed, but the surveys here cannot identify a quarterly response by family. Work through the two sources separately before opening the HANK model.

Install from this development checkout with `python -m pip install -e . matplotlib` in the notebook environment. The examples use packaged aggregates and run offline.

## 1. Define the surprise before estimating a response

Use the [San Francisco Fed's monetary policy surprises](https://www.frbsf.org/research-and-insights/data-and-indicators/monetary-policy-surprises/). The workbook reports a futures-based index on the scale of the fourth Eurodollar contract. A positive 10 bp surprise here means a 0.10 percentage point increase in that index. The actual policy target may move by a different amount.

We sum three complete months from the published `Monthly (update 2023)` sheet. We keep the published monthly zero for September 2001 and omit the incomplete first quarter of 1988. We never fill missing months or reconstruct monthly residuals from meeting residuals. Match the resulting 127 quarters through 2019Q4 to real personal consumption expenditures (PCE) in the [Philadelphia Fed's vintage data](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/rcon). Each column uses one fixed vintage, so this is a retrospective analysis.

```python
from puremacro.models.observed_consumption import (
    consumption_history, consumption_projection, scf_profile, hank_profile,
)

data = consumption_history()
print(data.iloc[[0, -1]])
print(data.attrs["sources"])
adjusted = consumption_projection()
print(adjusted.summary())
adjusted.plot()
```

At each horizon \(h\), regress \(100\log(C_{t+h}/C_{t-1})\) on a constant, the current quarterly surprise and four lags each of the surprise and real consumption growth. Multiply the surprise coefficient by 0.10. The horizon counts quarters after impact, so \(h=4\) includes five growth observations. A 1988Q1 level supplies the first growth rate. Four lags leave 1989Q2 as the first origin. The last origin at \(h=4\) is 2018Q4.

## 2. Change one assumption at a time

```python
for label, options in [
    ("MPS_ORTH", {}), ("MPS", {"measure": "raw"}),
    ("RCON20Q1", {"vintage": "2020Q1"}),
    ("1994Q1", {"start": "1994Q1"}), ("p=2", {"lags": 2}),
]:
    fit = consumption_projection(horizons=[4], **options)
    print(label, fit.estimates.loc[4, ["response", "lower", "upper", "n"]].to_dict())

print(adjusted.omit_year.loc[4].dropna().agg(["min", "max"]))
assert adjusted.estimates.loc[4, "n"] == 119
```

| Surprise | PCE vintage | Response at h = 4 | 95% pointwise interval |
|---|---|---:|---:|
| Orthogonalized | 2024Q1 | −0.460 | [−0.784, −0.135] |
| Raw | 2024Q1 | −0.042 | [−0.298, 0.214] |

The coefficients are cumulative changes in 100 times log real PCE. The pointwise normal intervals use a Bartlett HAC covariance with \(h+1\) lags and no degrees-of-freedom adjustment. They do not account for choosing among specifications or for estimation of the surprise series. The published orthogonalization filters information predictable from pre-announcement variables. The raw estimate is near zero. Neither regression establishes causality, and comparing the two intervals does not test the difference between coefficients.

Dropping one year of projection origins at a time gives about −0.526 to −0.369 for the adjusted estimate. Outcomes and lags can still include the omitted year. The range measures sensitivity to influential dates. Try dropping the early years or switching vintages. Which change matters most?

## 3. Who holds checking balances and buys food?

The [Survey of Consumer Finances](https://www.federalreserve.gov/econres/scfindex.htm) provides seven triennial cross-sections from 2004 through 2022. Within each wave, rank families by gross checking balances. A quintile contains 20% of retained survey weight. Split ties proportionally across boundaries. Compare each quintile's share of all checking dollars with its share of annualized food spending at home.

```python
profiles = scf_profile()
print(profiles.groupby(level="year").first()[
    ["households", "retained", "retained_weight", "zero_checking_share"]
])
survey = scf_profile(2022)
print(100 * survey[["mass", "checking_share", "food_share"]])
print(survey[["mean_food", "mean_checking", "effective_n"]])
```

Read the first two columns of the wave table as counts. Of 38,053 family observations, 21,516 qualify. In 2022 the retained 2,518 families represent 58.39% of full survey weight. They are a selected group. Within that group the highest quintile held 85.07% of checking balances and accounted for 25.76% of food at home. The lowest quintile accounted for 0.11% and 17.02%, respectively.

- Follow the [SCF codebook](https://www.federalreserve.gov/econres/files/codebk2022.txt). Count each family once. Require directly reported items (`J=0`), with consistent responses across all five public copies. Allow documented structural skips and verified nonholders. Exclude imputed amounts and incomplete account grids. Disclosure rounding still applies.
- Average the five `X42001` weights. Annualize `X3024` using `X3025`. Sum reported checking accounts, including the remaining balance beyond the first six. Means are nominal dollars in the survey year. The Kish effective count describes weight concentration. It cannot substitute for survey-design standard errors.
- A checking balance is a stock and omits savings and debts. Food at home is one spending flow. The rank in the survey can itself respond to economic conditions.

## 4. What can HANK tell us?

Integrate consumption policies over the invariant distribution of the one-asset HANK model. The model targets aggregate bonds and effective labor. Its parameters were not fitted to these survey shares. Refine the asset grid to assess numerical error.

```python
coarse = hank_profile(n_a=160)
fine = hank_profile(n_a=320)
print(100 * fine)
print(100 * (fine - coarse).abs().max())
print(fine.attrs["diagnostics"])
assert (fine.sum() - 1).abs().max() < 1e-9
```

In the finer solution, the highest model wealth quintile holds about 67.3% of the saving asset and consumes 28.5% of the composite good. The survey ranks families by checking and measures food at home. Subtracting these shares would confound model fit with differences in measurement.

**Research exercise.** Recalculate the two survey shares for 2007 and 2019. Examine the change in retained weight and zero balances. A quarterly distributional response would require spending at the right frequency, a liquidity measure dated before each surprise and a defensible link between the market surprise and the model's policy innovation. Repeating a survey wave across quarters cannot supply those observations.

## Reproduce the inputs

`data.attrs["sources"]` and `profiles.attrs["sources"]` contain source links and hashes. Keep the matching workbooks, full Stata archives and codebooks in `RAW`. With `openpyxl` installed, run `python tools/reference_validation/observed_macro.py RAW OUT` and compare both files to `puremacro/models/_observed`. Run `python tools/reference_validation/observed_scf.py --raw RAW --check-incidence` to verify the survey table and its weights. Later downloads may have different hashes. Record those as new vintages.

> 🇬🇧 English · 🇪🇸 [Español](es/dynare_comparison.md)

# What surprised the Smets–Wouters model in 1980?

[Download the notebook](tutorials/dynare_comparison.ipynb) · [Dynamic model guide](dynamic_models.md)

Which quarter was hardest to predict jointly for seven U.S. series? How much of
the federal funds rate in that quarter does the model attribute to monetary
policy shocks? Answer both questions with two historical datasets and check
the results against Dynare, quarter by quarter.

Install the development checkout with `python -m pip install -e . matplotlib`
at its root. Run the cells in order. The inputs and reference exports ship
with PureMacro. These cells need neither internet access nor a Dynare installation.

## 1. Find the lowest joint predictive density

Use the 40-equation linear model of [Smets and Wouters (2007)](https://www.aeaweb.org/articles?id=10.1257/aer.97.3.586).
Hold all 36 estimated parameters, including shock standard deviations, at the
authors' archived posterior mode. Change only the historical panel. Each
contains 156 observations from 1966Q1 through 2004Q4.

```python
from puremacro.dsge import benchmark_sw07

authors = benchmark_sw07()
fred = benchmark_sw07("fred")
for run in (authors, fred):
    print(run.summary())
    assert run.passed
print(authors.log_scores.nsmallest(4))
```

At each target date \(t\), the Kalman filter predicts the seven observables
using rows through \(t-1\). The first forecast is the steady state under a
stationary prior. The score is \(\log p(y_t \mid y_{1:t-1},\theta)\), including
the Gaussian constant. It accounts for the covariance of the forecast errors.
A large error in a volatile series need not be the biggest surprise.

| Panel | Sum of log scores | Lowest score occurs in |
| --- | ---: | --- |
| Authors' replication data | −822.747809 | 1980Q4 |
| FRED reconstruction | −807.476646 | 1980Q4 |

These are **in-sample diagnostics**. The fixed parameters use the full sample,
and the data may incorporate revisions. Neither sum is the marginal likelihood
in Table 2. The two sums score different observations, so their difference
does not rank the models or isolate the effect of data revisions.

## 2. Read the one-quarter forecast error

```python
import pandas as pd
import matplotlib.pyplot as plt

quarter = authors.log_scores.idxmin()
assert quarter == fred.log_scores.idxmin() == "1980Q4"
rates = pd.DataFrame({
    "ffr": authors.observations["ffr"],
    "forecast": authors.forecasts["ffr"],
})
window = rates.loc["1978Q1":"1983Q4"]
fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
ax.plot(window.index, window["ffr"], "o-", label="ffr", color="#164f66")
ax.plot(window.index, window["forecast"], "--", label="forecast", color="#b05519")
ax.axvline(quarter, color="0.4", linewidth=1)
ax.set_xticks(window.index[::4])
ax.set_ylabel("% / Q")
ax.legend()
plt.show()
print(rates.loc[quarter])
print(authors.forecast_errors.loc[quarter])
F = authors.forecast_covariance.loc[quarter]
print(F.at["ffr", "ffr"] ** 0.5)
print(authors.standardized_errors.loc[quarter])
```

The authors' federal funds rate was 3.9633 in **quarterly percent**. The model
predicted 2.5162, giving an error of +1.4472 percentage points. The date was
selected using all seven series. A surprise in the rate alone cannot establish
that monetary policy was its source.

The predictive standard deviation of the rate that quarter was 0.2366
points. The miss was **6.12 standard deviations**. The first matrix, for
1966Q1, gives an unconditional standard deviation of 0.6213. Later matrices
condition on earlier observations. With fixed parameters and complete data
in this linear Gaussian model, both panels share the same covariances.
The errors depend on the data. The joint density uses cross-covariances
that the marginal standardized errors alone leave out.

## 3. Attribute the level of the rate

The smoother uses all 156 quarters to infer the shocks. An entry in
`smoothed_shocks` is the estimated innovation that quarter. An entry in
`components["ffr"]` measures how that shock's entire history through the
quarter affects the level of the rate, including its effects through other
equations. The shocks are model estimates. Only the macroeconomic series
are observed.

```python
import numpy as np

parts = pd.DataFrame({
    run.dataset: run.components["ffr"].loc[quarter]
    for run in (authors, fred)
})
print(parts.round(4))
for run in (authors, fred):
    table = run.components["ffr"]
    total = table.drop(columns=["actual", "residual"]).sum(axis=1)
    np.testing.assert_allclose(total, run.observations["ffr"], rtol=0, atol=1e-8)
    print(run.dataset, "em", run.smoothed_shocks.at[quarter, "em"],
          "ffr / em", table.at[quarter, "em"])
```

The model assigns +0.5847 points to monetary policy (`em`) in the authors'
panel, close to +0.5839 using FRED. Wage markup (`ew`) contributes +0.8774
and +0.7826 respectively. Other columns quantify productivity (`ea`), risk
premia (`eb`), spending (`eg`), investment-specific technology (`eqs`) and
price markups (`epinf`). Add the inherited state and steady state to recover
the observed rate. This accounting depends on the model's identifying
assumptions. It does not establish a causal explanation by itself.

**Try another observable.** Replace `"ffr"` with `"infl"` in the last cell.
Does the monetary policy contribution have the same sign? How does the
answer change in 1974Q4?

## Data and independent verification

- `authors` uses `usmodel_data.mat` and `usmodel_mode.mat` from the AER
  replication files distributed with Johannes Pfeifer's [DSGE_mod](https://github.com/JohannesPfeifer/DSGE_mod/tree/master/Smets_Wouters_2007).
  Growth rates and inflation are 100 times quarterly log differences.
  Hours retain the authors' level. The federal funds rate is in quarterly percent.
- `fred` uses the bundled [FRED](https://fred.stlouisfed.org/) reconstruction
  built on 30 September 2026 following the [data appendix](https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp722.pdf).
  Divide real GDP (`GDPC1`) and deflated consumption and fixed investment
  (`PCEC`, `FPI`) by `CNP16OV`. Deflate those expenditures and nominal wages
  (`COMPNFB`) with `GDPDEF`, also used for inflation. Demean 100 times log
  hours (`PRS85006023` times `CE16OV` divided by `CNP16OV`) over this sample.
  Average monthly series within each quarter and divide `FEDFUNDS` by four.

PureMacro uses its native state space for forecasts and its general `.mod`
solver for historical decomposition. The independent benchmark used Dynare
7.2 with Octave 11.3.0, first order, `lik_init=1`, no presample and zero
measurement variance. The decomposition uses a numerical ridge of \(10^{-15}\).
Dynare's `calib_smoother` supplies forecasts, covariances and smoothed shocks.
The exporter aligns forecasts by target date and computes log scores in
Octave. `shock_decomposition` supplies eight contributions per observable
and date, including the inherited state. Per panel, `checks` compares 18,720
entries with absolute tolerance \(10^{-8}\) and checks 1,092 reconstructed
observations separately. Inspect `run.metadata` for the input and program hashes.

To rebuild both references, point the command below at the directory containing
`dynare.m` and choose a fresh output folder. It requires `octave-cli` and
preserves the generated model, data, native exports and logs for each run.

```bash
python tools/reference_validation/export_sw07_observed.py sw07-review --dynare /path/to/dynare/matlab
```

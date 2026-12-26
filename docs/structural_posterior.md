> 🇬🇧 English · 🇪🇸 [Español](es/structural_posterior.md)

# Can a structural model improve on last quarter’s reading?

[Download the notebook](tutorials/structural_posterior.ipynb) · [Dynamic model guide](dynamic_models.md)

A monetary policy rule can track the interest rate closely while a simple forecast performs just as well. Estimate a small New Keynesian model and give it a harder test. Reserve ten years of actual observations, then compare each forecast with the previous quarter's reading.

This lesson extends [posterior modes and model evidence](dynare_posterior.md). Install the development checkout with `python -m pip install -e . matplotlib`. The calculations run offline. Only the optional reference export requires Dynare.

## 1. Define what the model observes

Use three U.S. series from the [Smets and Wouters replication data](https://www.aeaweb.org/articles?id=10.1257/aer.97.3.586). GDP growth and GDP deflator inflation are 100 times quarterly log differences. The federal funds rate is a quarterly percentage. Keep all three in those units.

The latent state consists of an output gap \(x_t\), an inflation deviation \(\pi_t\) and an interest rate deviation \(i_t\). The observation equations are

\[
g_t=0.45+x_t-x_{t-1},\qquad
p_t=0.8+\pi_t,\qquad
r_t=1.5+i_t .
\]

The constants are teaching assumptions. Growth measures a change in the gap around a fixed trend. The gap itself remains unobserved. Positive demand shifts the gap, a positive cost shock (named `supply`) raises inflation at a given gap, and the policy innovation moves the interest rate directly. The gap and inflation also depend on expectations. In the model block, `(+1)` denotes the model's conditional expectation of a future variable. The household demand equation responds to the expected real rate.

```python
import numpy as np
import pandas as pd
from puremacro.dsge import inspect_mod, load_mod, load_sw07_data

series = ["gdp_growth", "infl", "ffr"]
data = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")[series]
train = data.loc[:"1994Q4"]
future = data.loc["1995Q1":]
assert (len(train), len(future)) == (116, 40)
program = """var gap infl_dev rate gdp_growth infl ffr;
varexo demand supply policy;
parameters habit beta lag_weight sigma slope persistence response activity;
habit=.6; beta=.9; lag_weight=.7; sigma=.1; slope=.05;
persistence=.8; response=1.5; activity=.2;
model(linear);
    gap = habit*gap(-1) + .25*gap(+1) - sigma*(rate-infl_dev(+1)) + demand;
    infl_dev = lag_weight*infl_dev(-1) + (1-lag_weight)*beta*infl_dev(+1) + slope*gap + supply;
    rate = persistence*rate(-1) + (1-persistence)*(response*infl_dev + activity*gap) + policy;
    gdp_growth = .45 + gap - gap(-1);
    infl = .8 + infl_dev;
    ffr = 1.5 + rate;
end;
shocks;
    var demand; stderr .5;
    var supply; stderr .25;
    var policy; stderr .25;
end;
varobs gdp_growth infl ffr;
estimated_params;
    persistence,.8,beta_pdf,.75,.08;
    stderr demand,.5,inv_gamma_pdf,.6,.25;
    stderr supply,.25,inv_gamma_pdf,.25,.1;
    stderr policy,.25,inv_gamma_pdf,.25,.1;
end;
estimation(order=1,mode_compute=8,mh_replic=0,cova_compute=1,first_obs=1,nobs=116,presample=4,lik_init=1,nograph);
"""
report = inspect_mod(program, ordered=True, data=train)
assert report.exit_code == 0, report.summary()
```

## 2. Estimate the rule on the first 116 quarters

The policy rule puts weight \(\rho\) (`persistence`) on the previous rate and \(1-\rho\) on the response to current inflation and the gap. The response coefficients stay fixed. The beta prior on \(\rho\) has mean 0.75 and standard deviation 0.08. Each innovation scale has its own inverse gamma prior. These four priors are independent. The three structural innovations are independent as well.

The stationary filter uses the first four observations to condition on history. The likelihood scores 112 quarters from 1967Q1 through 1994Q4. Re-solving the model at each trial allows a change in policy inertia to affect **all three** forecasts.

```python
model = load_mod(program, command_mode="ordered")
fit = model.execute_mod_commands(ordered=True, data=train).estimation
print(fit.summary())
print(fit.metadata["score_rank"], fit.metadata["support_distance_sd"])
assert len(fit.log_scores) == 112
np.testing.assert_allclose(fit.curvature @ fit.local_covariance, np.eye(4), atol=1e-10)
```

| Estimate | PureMacro | Dynare 7.2 under Octave 11.3 |
| --- | ---: | ---: |
| Policy persistence | 0.910915 | 0.910916 |
| Log likelihood at each mode | −296.509944 | −296.509639 |
| Log joint density | −297.695976 | −297.695976 |
| Laplace log marginal likelihood | −308.493321 | −308.493219 |

The optimizers stop at slightly different modes. At the same native parameter vector the log likelihoods agree within 1e−8. The test also solves the expectation equations independently, builds the joint covariance of the complete historical series and verifies the scores by a single Gaussian factorization. A full numerical rank of four for the date-specific likelihood derivatives is a local diagnostic. Other modes and weak identification remain possible.

The Laplace calculation describes the neighborhood of the mode. The beta prior also allows values near one that fail the equilibrium conditions. For example, changing the model calibration to `persistence=.999;` leaves just one stable root for three lagged states. PureMacro rejects this calibration. The reported calculation retains the original prior density at the mode and applies no adjustment for prior mass outside the stable region. Use the comparison to check implementation accuracy, with caution about global model probabilities.

## 3. Give the fitted model 40 unseen quarters

`score_holdout` takes only the new rows. For 1995Q1 it starts from the distribution of the state predicted at the end of 1994Q4. After observing 1995Q1, the filter updates the state before forecasting 1995Q2. Parameters stay fixed at the mode. Calls always restart from the training endpoint. Supply contiguous rows, in chronological order, with all observables.

Compute the root mean squared error (RMSE) and compare it with a forecast that repeats the last reading. The first benchmark forecast must use 1994Q4.

```python
hold = fit.score_holdout(future)
last = data.shift(1).loc[future.index]
rmse = pd.DataFrame({
    "model": hold.forecast_errors.pow(2).mean().pow(.5),
    "lag": (future - last).pow(2).mean().pow(.5),
})
print(rmse.round(4))
print(hold.forecast_covariance.loc["1995Q1"].round(4))
one = fit.score_holdout(future.iloc[:1])
np.testing.assert_allclose(one.forecasts, hold.forecasts.iloc[:1])
```

Growth RMSE falls from 0.8206 to 0.6702. Inflation RMSE rises from 0.2280 to 0.2333, and the rate RMSE from 0.1091 to 0.1140. The high estimate of policy persistence does not guarantee better interest rate forecasts. These 40 comparisons use a single historical data vintage. The forecasts condition on point estimates. The archived data may contain revisions unavailable to forecasters at the time. They cannot establish whether the differences are statistically significant.

## 4. Diagnose a joint miss

The distribution of forecast errors can have nonzero off-diagonal covariances even with independent shocks. Let \(F_t\) be this predictive covariance, \(e_t\) the vector of observations minus forecasts, and \(F_t=L_tL_t^\top\). The joint log score is

\[
\ell_t=-\tfrac12\left(3\log(2\pi)+2\sum_j\log L_{t,jj}
+\lVert L_t^{-1}e_t\rVert^2\right).
\]

A lower score means the observed combination was less plausible under the model. `standardized_errors` divides each error by its own marginal standard deviation. `conditional_log_scores` instead conditions each variable on the preceding variables within that quarter. Try reversing their order.

```python
first = hold.conditional_log_scores()
reverse = hold.conditional_log_scores(order=series[::-1])
worst = hold.log_scores.idxmin()
print(worst, hold.log_scores.loc[worst], hold.log_scores.sum())
print(pd.DataFrame({"z": hold.standardized_errors.loc[worst],
                    "first": first.loc[worst], "reverse": reverse.loc[worst]}))
for terms in (first, reverse):
    np.testing.assert_allclose(terms.sum(axis=1), hold.log_scores, atol=1e-10)

import matplotlib.pyplot as plt
ax = hold.standardized_errors.plot(figsize=(9, 3))
ax.axhline(0, color="black", lw=.6)
ax.axvline(hold.log_scores.index.get_loc(worst), color="gray", ls="--")
ax.set_ylabel("z")
plt.tight_layout()
plt.show()
```

The lowest joint score occurs in 2000Q2. The model underpredicts growth by about 1.19 points and overpredicts inflation by 0.57. With growth first its log density contributes −1.6103. With growth last its conditional contribution is −1.9485. Both orders give a joint score of −2.6741. The individual contributions depend on conditioning order and units. They cannot identify the structural shock responsible for the miss.

**Exercise.** Keep the same training dates and priors. Increase the policy response to inflation from 1.5 to 1.8, fit again and compare both the in-sample Laplace approximation and the sum of the 40 holdout scores. Which criterion favors the stronger response? Once you use the holdout to select a specification, it is no longer an untouched final evaluation sample.

To reproduce the native comparison from the development checkout, choose a fresh output directory and point `--dynare` to the folder containing `dynare.m`. The exporter reads only the training observations for estimation.

```bash
python tools/reference_validation/export_dynare_structural.py native-policy --dynare /path/to/dynare/matlab
```

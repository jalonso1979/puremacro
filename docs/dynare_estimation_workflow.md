> 🇬🇧 English · 🇪🇸 [Español](es/dynare_estimation_workflow.md)

# Estimate inflation persistence from an ordered Dynare file

[Download the notebook](tutorials/dynare_estimation_workflow.ipynb) · [Dynamic model guide](dynamic_models.md)

How persistent was U.S. inflation in the last 28 years of the Smets–Wouters
sample? Fit an autoregression, check the answer by least squares, then evaluate
a 40-equation model on all seven observables. The same command handles both
questions. The distinction is whether you optimize or evaluate a given vector.

Install the development checkout with `python -m pip install -e .` at its root.
Run the cells in order. The observations and reference values ship with PureMacro.
The Python workflow runs offline without Dynare.

## 1. Choose the dates and the likelihood

Use quarterly GDP deflator inflation, measured as 100 times the log difference,
from the [Smets and Wouters replication files](https://www.aeaweb.org/articles?id=10.1257/aer.97.3.586).
The AR(1) below is a separate teaching specification. In
\(\pi_t=(1-\rho)\mu+\rho\pi_{t-1}+\epsilon_t\), \(\mu\) is the long-run
mean and \(\epsilon_t\) has Gaussian standard deviation \(\sigma\).
Each row of `estimated_params` gives a name, starting value and two bounds.

```python
import numpy as np
from puremacro.dsge import inspect_mod, load_mod, load_sw07_data

data = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
print(data["infl"].head())
program = """var infl;
varexo e;
parameters rho mu;
rho=.55; mu=.7;
model(linear);
    infl=(1-rho)*mu + rho*infl(-1) + e;
end;
shocks;
    var e; stderr .4;
end;
varobs infl;
estimated_params;
    rho,.55,-.96,.96;
    mu,.7,-1,3;
    stderr e,.4,.05,2;
end;
estimation(order=1,mode_compute=8,mh_replic=0,cova_compute=0,first_obs=41,nobs=116,presample=4,lik_init=1,nograph);
"""
report = inspect_mod(program, ordered=True, data=data)
assert report.exit_code == 0, report.summary()
print(report.statements[-1].effective_options)
```

The data loader selects **inclusive quarter labels**. Inside `estimation`,
`first_obs=41` counts from one within the supplied frame. The 116 selected
observations begin at 1976Q1. The filter starts at the stationary distribution
and uses the first four quarters to update the state. With `presample=4`
the log likelihood sums only 1977Q1 through 2004Q4. The first scored forecast
already conditions on the observed 1976Q4 inflation rate.

## 2. Evaluate the starting vector and fit the model

```python
fixed = program.replace("mode_compute=8", "mode_compute=0")
baseline = load_mod(fixed, command_mode="ordered")
start = baseline.execute_mod_commands(ordered=True, data=data).estimation
model = load_mod(program, command_mode="ordered")
results = model.execute_mod_commands(ordered=True, data=data)
fit = results.estimation
print(start.summary())
print(fit.summary())
print(fit.log_scores.nsmallest(3))
print(results.invocations[-1].input_fingerprint)
assert fit.initial_log_likelihood == start.log_likelihood
assert len(fit.observations) == 116 and len(fit.log_scores) == 112
assert fit.log_likelihood > start.log_likelihood
```

`mode_compute=0` evaluates the explicit initial values. `mode_compute=8`
maximizes the conditional likelihood using SciPy's bounded Nelder–Mead
implementation. The log likelihood rises from −40.684191 to −12.336832.
The estimated persistence is about 0.878. A one-point deviation from the mean
predicts roughly 0.878 points of deviation next quarter.

`fit.forecasts` holds predictions by target date, including the conditioning
quarters. The smallest entries in `fit.log_scores` identify the observations
given the lowest predictive densities. The parameters use the whole estimation
window, so these are in-sample diagnostics. `fit.metadata` records the options,
window, software versions, source hashes and the invocation fingerprint. That
fingerprint includes the selected data and their index. The original calibrated
model keeps its parameter values.

## 3. Check the optimum independently

With at least one conditioning row and exactly observed inflation, the
conditional Gaussian likelihood reduces to regression on a constant and last
quarter's inflation. The intercept is \((1-\rho)\mu\). The variance estimator
divides the sum of squared residuals by 112. Check that none of the bounds
bind before using the unrestricted regression as a reference.

```python
assert not fit.parameters.at_bound.any()
y = data.loc["1976Q1":"2004Q4", "infl"].to_numpy()
target, lag = y[4:], y[3:-1]
X = np.column_stack((np.ones(len(lag)), lag))
intercept, rho = np.linalg.lstsq(X, target, rcond=None)[0]
residual = target - intercept - rho * lag
sigma = np.sqrt(np.mean(residual**2))
exact = [rho, intercept / (1 - rho), sigma]
log_likelihood = -len(lag) * (1 + np.log(2 * np.pi * sigma**2)) / 2
np.testing.assert_allclose(fit.estimates, exact, rtol=0, atol=5e-7)
np.testing.assert_allclose(fit.log_likelihood, log_likelihood, rtol=0, atol=1e-8)
print(fit.parameters.round(6))
print(round(log_likelihood, 8))
```

| Quantity | PureMacro | Dynare 7.2 in Octave 11.3 |
| --- | ---: | ---: |
| Persistence | 0.877752 | 0.877748 |
| Mean, quarterly points | 0.791659 | 0.791674 |
| Innovation standard deviation | 0.270147 | 0.270145 |
| Log likelihood | −12.33683187 | −12.33683188 |

The two implementations use different simplex initializations and stopping
rules. A successful search supports a local optimum. **Identification remains
untested.** For example, if two coefficients appear only as a sum, many pairs
give the same likelihood. After fitting, `fit.metadata["score_rank"]` reports
the numerical rank of the matrix of per-date log-score derivatives. Each
nonzero column has unit norm. The solver warns when fewer singular values
than fitted parameters exceed a millionth of the largest singular value.
Full rank cannot prove uniqueness. Examine binding bounds and try other
starting values before interpreting a more complex model.

## 4. Evaluate an archived structural model

`sw07_likelihood_program()` constructs a separate, inspectable evaluation from
the bundled [Pfeifer implementation](https://github.com/JohannesPfeifer/DSGE_mod/tree/master/Smets_Wouters_2007).
It preserves the linear equations and steady-state block, removes presentation
annotations and an unused initial assignment to `cbeta`, and declares the 36
archived posterior-mode values as fixed starting values. The model-local
discount factor equation remains intact. The command evaluates a **likelihood**
at that point. It performs no Bayesian update.

```python
from puremacro.dsge import benchmark_sw07, sw07_likelihood_program

sw = sw07_likelihood_program().replace(
    "estimation(", "estimation(smoother,filtered_vars,forecast=12,"
)
print(sw[sw.rindex("varobs "):])
panel = data.rename(columns={
    "gdp_growth": "dy", "cons_growth": "dc", "inv_growth": "dinve",
    "wage_growth": "dw", "log_hours": "labobs", "infl": "pinfobs", "ffr": "robs",
})
solved = load_mod(sw, command_mode="ordered")
evaluation = solved.execute_mod_commands(ordered=True, data=panel).estimation
check = benchmark_sw07("authors")
assert check.passed and not evaluation.optimized
np.testing.assert_allclose(evaluation.log_scores, check.log_scores, atol=1e-8, rtol=0)
np.testing.assert_allclose(
    evaluation.smoothed_shocks[check.smoothed_shocks.columns],
    check.smoothed_shocks, atol=1e-8, rtol=0,
)
print(len(evaluation.parameters), evaluation.log_likelihood)
print(evaluation.forecast_mean[panel.columns].head(4))
```

The exercise checks seven inferred innovations over all 156 quarters.
The table shows the first four of twelve projected quarters, conditional
on the archived parameters and data through 2004Q4. All 156 historical
quarters are scored here. The resulting log likelihood is about
−822.747809. See the [two-solver benchmark](dynare_comparison.md) for the
independent Dynare exports. Comparing the two likelihood totals in this
lesson would mix different samples and different sets of observables.

## 5. What did we know at each date?

Return to observed inflation. The model in `price_signal.mod` separates a
persistent component from transient measurement error. Hold persistence at
0.8, the mean at 0.7, and the shock and measurement standard deviations at
0.3 and 0.2. The command options `filtered_vars,smoother,forecast=8` let us
isolate the effect of information and project inflation eight quarters ahead.

```python
from importlib.resources import files
import puremacro as pm

source = files("puremacro.dsge").joinpath("_references/price_signal.mod")
print(source.read_text().split("estimation(")[-1])
run = pm.load(source).run(data=data)
signal = run.estimation
chosen = run.invocations[-1].selected_result
print(chosen.smoothed_variables.head(3))
print(chosen.forecast_mean)
np.testing.assert_allclose(
    signal.observations.infl,
    signal.smoothed_variables.infl + signal.smoothed_measurement_errors.infl,
    atol=1e-12,
)
np.testing.assert_allclose(
    signal.filtered_variables.infl.iloc[:-1], signal.forecasts.infl.iloc[1:],
    atol=1e-12,
)
np.testing.assert_allclose(signal.forecast_mean.loc[1, "infl"], .581607, atol=1e-6)
np.testing.assert_allclose(signal.forecast_std.loc[1, "infl"], .3)
np.testing.assert_allclose(signal.forecast_std_me.loc[1, "infl"], np.hypot(.3, .2))
```

At 1976Q1, `updated_variables` estimates 1.044 using data available through
that quarter. The full sample revises the estimate to 1.082 in
`smoothed_variables`. The difference between the observation and that
revision appears in `smoothed_measurement_errors`. The inferred structural
innovation is in `smoothed_shocks`.

Following [Dynare](https://www.dynare.org/manual/the-model-file.html),
`filtered_variables` indexes predictions by **forecast origin**. Its first
row predicts 1976Q2 using information through 1976Q1. The existing
`forecasts` table indexes each observable prediction by **target date**.
The trailing `gap infl` list selects endogenous variables for presentation
and CSV export. The full result retains `trend_infl` as well.

`forecast_mean` starts one quarter beyond the sample, at 2005Q1. Its first
prediction is 0.582. Holding the fitted terminal state fixed gives a
standard deviation of 0.3. Allowing for measurement error in `forecast_std_me`
raises it to 0.361. When scoring subsequent data with `score_holdout`, the
filter also integrates over remaining state uncertainty and updates its
predictions after each new observation.

On the same file Dynare 7.2 in Octave 11.3 and PureMacro differed by less
than \(10^{-12}\) across 1,340 values, including 90% forecast bands.
The repository script `tools/reference_validation/export_dynare_price_signal.py`
regenerates the comparison.

## 6. Who takes the logarithm?

Use the same observed inflation data to fit a nonlinear law of motion for
the gross quarterly price change \(G_t=P_t/P_{t-1}\). With
\(G_t=\mu^{1-\rho}G_{t-1}^{\rho}\exp(\epsilon_t)\), the natural logarithm
gives a useful check on the first-order approximation. The source reports
100 times the log change. Dividing by 100 gives the log, and exponentiating
recovers the gross change.

With `loglinear`, pass positive levels. With `loglinear,logdata`, pass
natural logs. Apply the same convention to `score_holdout`. All endogenous
variables must have finite positive steady states at each accepted parameter
vector. The data and the reported endogenous forecasts use natural logs.
Measurement-error standard deviations are in those same units.

```python
program = """
var gross;
varexo innovation;
parameters rho mu;
rho=.6;
mu=1.01;
model;
    gross = mu^(1-rho)*gross(-1)^rho*exp(innovation);
end;
steady_state_model;
    gross = mu;
end;
shocks;
    var innovation; stderr .004;
end;
varobs gross;
estimated_params;
    rho,.5,-.95,.95;
    mu,1.006,1.002,1.015;
    stderr innovation,.003,.0001,.01;
end;
estimation(order=1,loglinear,mode_compute=8,mode_check,
           first_obs=41,nobs=100,presample=2,forecast=3,nograph);
"""
logs = (data[["infl"]] / 100).rename(columns={"infl": "gross"})
levels = np.exp(logs)
study = load_mod(program, command_mode="ordered")
gross_fit = study.execute_mod_commands(ordered=True, data=levels).estimation
print(gross_fit.parameters)
section = gross_fit.mode_check.loc["rho"]
print(section[["log_likelihood", "at_estimate"]].iloc[8:13])

logged_program = program.replace("loglinear", "loglinear,logdata")
logged = load_mod(logged_program, command_mode="ordered")
logged_fit = logged.execute_mod_commands(ordered=True, data=logs).estimation
np.testing.assert_allclose(gross_fit.log_scores, logged_fit.log_scores, atol=1e-5)
future = gross_fit.score_holdout(levels.iloc[140:])
np.testing.assert_allclose(future.observations, logs.iloc[140:], atol=1e-12)
print(future.forecasts.head())
```

The first 100 selected observations end in 2000Q4. The next 16 quarters
evaluate one-step predictions with no parameter refitting. To express a
log forecast in quarterly percentage points, multiply by 100. Exponentiating
a conditional mean in logs gives a geometric mean. It need not equal the
conditional arithmetic mean of the level.

`mode_check` holds the other estimates fixed and reports up to 21 points
per parameter on a native Python grid. Plot a section with
`section.log_likelihood.plot()`. For Bayesian fits compare `log_likelihood`
and `log_joint`. A missing density has a solver or support status. The
location of a peak on one section cannot establish joint identification.
Grid endpoints can differ from Dynare.

**An unchanged research model.** The original Dynare 7.2
`schorfheide_2000.mod` uses `loglinear,logdata` on 192 quarterly observations
of inflation and real per-capita output growth from 1950Q1 through 1997Q4.
The [authors' replication data](https://doi.org/10.15456/jae.2022314.0708799949)
are in an accompanying MATLAB script. The comparison tool reads a
hash-verified numeric table and passes a DataFrame to `pm.dynare`. The
library never executes the script.

The largest absolute difference among nine local posterior mode estimates
was below \(1.6\times10^{-5}\) against Dynare 7.2. Both 20,000-proposal Python
chains ran, while the Octave reference stopped after mode estimation.
The comparison covers the local modes only. The prior for money growth
persistence has a pole at zero. Inspect chain behavior and sensitivity to
the prior before interpreting the result. PureMacro withholds Laplace
evidence in this case.

To reproduce from a checkout, review both files in Dynare's original example
folder first. The optional reference step invokes Octave and Dynare.

```bash
python tools/reference_validation/compare_dynare_schorfheide.py /path/to/dynare-7.2/examples/estimation --dynare /path/to/dynare/matlab --trusted --outdir schorfheide-review
```

## 7. What changes if the data stay in levels?

Keep the same gross price changes, sample and equations from section 6.
Remove `loglinear` and estimate the first-order approximation in levels.
At every candidate \((\mu,\rho)\), PureMacro solves for the steady state and
recomputes the decision rule. Here the steady state is \(\mu\), so

\[
G_t-\mu \simeq \rho(G_{t-1}-\mu)+\mu\epsilon_t.
\]

The scale of the observed innovation now depends on the estimated mean.
After conditioning on the first two observations, ordinary least squares
provides an independent check. Divide the fitted residual standard deviation
by the steady state to recover the structural shock standard deviation.

```python
level_program = program.replace(
    "loglinear,mode_compute=8,mode_check",
    "mode_compute=5,silent_optimizer,cova_compute=0,mh_replic=0",
)
study = load_mod(level_program, command_mode="ordered")
level_fit = study.execute_mod_commands(ordered=True, data=levels).estimation
print(level_fit.estimates, level_fit.metadata["linearization_point"])

g = levels.gross.iloc[40:140].to_numpy()
X = np.column_stack([np.ones(98), g[1:-1]])
intercept, persistence = np.linalg.lstsq(X, g[2:], rcond=None)[0]
long_run = intercept / (1 - persistence)
residuals = g[2:] - (intercept + persistence * g[1:-1])
shock_sd = np.sqrt(np.mean(residuals**2)) / long_run
np.testing.assert_allclose(
    level_fit.estimates, [persistence, long_run, shock_sd], rtol=0, atol=4e-7
)
assert abs(level_fit.log_likelihood - 436.12067484) < 1e-6
print(level_fit.forecast_mean)
```

The 98 scored quarters run from 1976Q3 to 2000Q4. Persistence is about
0.8915, the steady gross price change is 1.00896, and the innovation
standard deviation is 0.00280. The log likelihood is 436.12067484.
Dynare 7.2 returned 436.12067390 for the same level specification and data.
Compare likelihoods only in common units. A log density for \(\log G_t\)
requires a Jacobian adjustment of \(-\log G_t\) to express it as a density
for \(G_t\). Even then, linearizing the equation in levels and working in
logs give different approximations.

`mode_compute=5` uses a native version of Ratto's search. The outer product
of date-specific score vectors guides a joint step. One-dimensional
`csminwel` searches refine each parameter. Inspect `optimizer_sweeps`,
`projected_gradient` and `optimizer_rejections` in `level_fit.metadata`.
Step sizes and stopping rules can differ from Dynare. The optimizer does
not certify identification. For posterior inference PureMacro separately
checks curvature by numerical differentiation.

The bare flag `silent_optimizer` suppresses progress messages to the
`puremacro.dsge._ordered_estimation` logger. They are visible at INFO
level when enabled by the caller. Warnings and the final result remain
available. Neither setting writes intermediate files.

To repeat the independent comparison from the checkout, use a fresh directory.

```bash
python tools/reference_validation/export_dynare_levels.py levels-review --dynare /path/to/dynare/matlab
```

## Scope and reproducibility

- For an affine model use `model(linear)`, one `varobs` declaration and one prior-free
  `estimated_params` block. Specify a finite starting value for each
  structural parameter or standard deviation. Equations must be affine in
  endogenous variables and shocks, including those in model-local expressions.
  Functions of parameters alone can be nonlinear. Keep parameter names distinct
  from local definitions and assign them outside initialization and steady-state
  blocks. Fixed shock standard deviations must be strictly positive.
  `stderr e` denotes a shock
  scale, reported as `SE_e`. `stderr infl` would denote independent
  measurement error, reported as `ME_infl`. For optimization give finite
  ordered bounds and strictly positive lower bounds for all scales.
- Supply a chronological numeric DataFrame with one row per model period.
  The calendar is checked from the first row through the end of the sample.
  A gap before `first_obs` would shift the window. Use consecutive integer
  labels, quarters such as `1976Q1` or `1976-Q1`, a pandas `PeriodIndex`
  or a regular `DatetimeIndex`. Other formats are rejected. Passing a
  DataFrame overrides the file named in `estimation(datafile='file.csv')`.
  To use that file, pass `data=Path("curso")` for the [course example](dynare_posterior.md),
  or choose the directory containing your own data. Paths in the model
  are resolved from its directory. The CSV must stay inside the directory
  you authorize, including after symlink resolution. Use a UTF-8 header
  with distinct column names and an optional leading `date` column.
  Without it the estimator counts consecutive rows. Without either form of
  `data=`, inspection reports `DATA_REQUIRED` and no CSV is opened.
  The CSV digest is recorded in `fit.metadata["source_hashes"]` when read.
  A bare `datafile=historical` also works with a single `historical.csv`
  or `historical.mat` next to the model. Specify the extension if several
  versions exist. Numeric MAT v4 and v5-family observation files must
  provide equal-length real row or column vectors named for each observable.
  Rows start at one for MAT. Structures, cell arrays, results workspaces,
  scripts and MAT v7.3 are excluded. Keep the file inside the authorized tree.
- Only one terminal `estimation` is supported. Earlier `calib_smoother` or
  `shock_decomposition` commands use the original calibration. Check the
  effective `first_obs` and `nobs` because these can carry over. Use
  `order=1`, `lik_init=1`, `prefilter=0`, `mh_replic=0` and `cova_compute=0`.
  Select `mode_compute=0`, `5` or `8`. An omitted optimizer selects mode 5
  only with an explicit `mh_replic=0`. Specify `cova_compute=0` for mode 5
  without priors. This likelihood route rejects
  priors, correlations and separate initialization or bounds
  blocks. For posterior modes and draws with independent priors, switch to
  [the posterior workflow](dynare_posterior.md) with `cova_compute=1`.
- Every trial needs a stationary solution and positive definite forecast
  error covariances on every date, including the conditioning period. The
  estimator reconstructs them from the model and rejects any numerical
  regularization by the general filter. If a
  numerical step fails, inspect `ModExecutionError.results.invocations`
  for the failed command and preceding results. No diffuse fallback,
  posterior draws or Hessian-based standard errors enter this calculation.

To repeat the [Dynare estimation](https://www.dynare.org/manual/the-model-file.html)
in a fresh folder, use `octave-cli` and the folder containing `dynare.m`.
The exporter adds `datafile=historical` to the checked-in example and saves
the exact input, logs, native results and a JSON summary.

```bash
python tools/reference_validation/export_dynare_inflation.py inflation-review --dynare /path/to/dynare/matlab
```

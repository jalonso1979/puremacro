> 🇬🇧 English · 🇪🇸 [Español](es/dynare_posterior.md)

# How much do priors change estimated inflation persistence?

[Download the notebook](tutorials/dynare_posterior.ipynb) · [Dynamic model guide](dynamic_models.md)

The [likelihood exercise](dynare_estimation_workflow.md) estimates a quarterly
persistence of 0.878. Bring in a prior centered at 0.60. How far does the
estimate move? Can two programs agree on a marginal likelihood and still
share an approximation error?

Install this development checkout with `python -m pip install -e .` from the
project root. The cells run offline. Only the optional native comparison
requires Octave and Dynare.

## 1. Put priors on the three economic quantities

Use observed U.S. GDP deflator inflation, in quarterly log points times 100,
from the [Smets and Wouters replication](https://www.aeaweb.org/articles?id=10.1257/aer.97.3.586).
We fit a separate autoregression to that series. The equation is
\(y_t=(1-\rho)\mu+\rho y_{t-1}+e_t\), with Gaussian innovations of
standard deviation \(\sigma\). The data stop at 2004Q4. The prior
moments below are teaching assumptions.

```python
import numpy as np
from puremacro.dsge import inspect_mod, load_mod, load_sw07_data

data = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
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
    rho,.55,beta_pdf,.60,.15;
    mu,.7,normal_pdf,.70,.30;
    stderr e,.4,inv_gamma_pdf,.30,.15;
end;
estimation(order=1,mode_compute=8,mh_replic=0,cova_compute=1,first_obs=41,nobs=116,presample=4,lik_init=1,nograph);
"""
report = inspect_mod(program, ordered=True, data=data)
assert report.exit_code == 0, report.summary()
print(report.statements[-1].effective_options)
```

Read the `rho` line from left to right. The optimizer starts at 0.55.
The beta prior has mean 0.60 and standard deviation 0.15. Omit the starting
value to start at the prior mean. The last two numbers in every row are
moments of the named quantity. Here `stderr e` refers to \(\sigma\).
The type-1 inverse gamma prior makes \(\sigma^2\) inverse gamma. Its
density in \(\sigma\) includes the Jacobian \(2\sigma\).

Row 41 of the supplied frame is 1976Q1. Of the 116 rows selected, four
update the stationary filter before scoring starts in 1977Q1. This exercise
treats those four observations as fixed history. It applies the declared
prior to the remaining 112 conditional densities.

## 2. Separate the fit to observations from the prior

```python
def estimate(source):
    model = load_mod(source, command_mode="ordered")
    return model.execute_mod_commands(ordered=True, data=data).estimation

fit = estimate(program)
print(fit.summary())
print(fit.curvature)
print(fit.metadata["score_rank"], fit.metadata["support_distance_sd"])
assert len(fit.log_scores) == 112
assert fit.log_joint > fit.initial_log_likelihood + fit.initial_log_prior
np.testing.assert_allclose(fit.log_joint, fit.log_scores.sum() + fit.log_prior)
np.testing.assert_allclose(fit.curvature @ fit.local_covariance, np.eye(3), atol=1e-9)
```

The persistence mode moves to 0.853. The prior pulls it toward 0.60.
The log likelihood at this mode is about −12.5163. Adding the log prior
density of 1.3435 gives a log joint density of −11.1728. Each normalized
prior enters once. The joint density still lacks the normalization needed
to turn it into a posterior density.

The Hessian \(H\) of the negative log joint at the mode measures local
curvature. `local_sd` is the square root of the corresponding diagonal
of \(H^{-1}\). It describes the local Gaussian approximation. The Laplace
estimate of the log marginal likelihood is

\[
\log p(y\mid\hat\theta)+\log p(\hat\theta)
+\frac{d}{2}\log(2\pi)-\frac{1}{2}\log\det H .
\]

| Quantity | PureMacro | Dynare 7.2 with Octave 11.3 |
| --- | ---: | ---: |
| Persistence | 0.853196 | 0.853200 |
| Quarterly mean | 0.780208 | 0.780219 |
| Innovation standard deviation | 0.268440 | 0.268443 |
| Log joint density | −11.172765 | −11.172765 |
| Laplace log marginal likelihood | −17.615136 | −17.615086 |

The difference between programs is roughly 0.00005 log points for
the last row. Different optimization tolerances and numerical Hessians
can affect the last digits. Both use the same local approximation.

## 3. Measure the approximation error

We can integrate this particular likelihood another way. For each
\((\rho,\mu)\), let \(Q\) be the residual sum of squares over the \(n\)
scored quarters. If the prior for \(\sigma^2\) has shape \(\nu/2\)
and scale \(s/2\), integrating it out gives

\[
p(y\mid\rho,\mu)=
\frac{\Gamma((\nu+n)/2)}{\Gamma(\nu/2)}
\frac{s^{\nu/2}}{\pi^{n/2}(s+Q)^{(\nu+n)/2}}.
\]

Use the two prior moments to recover \(s,\nu\). The last step averages
this expression over the beta and normal priors by deterministic numerical
integration. The nodes represent parameter values. The observations stay fixed.

```python
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp, roots_hermitenorm, roots_jacobi

y = fit.observations.infl.to_numpy()
n = len(y) - 4
second = .30**2 + .15**2

def gap(v):
    return (.5*np.log((v-2)*second/2) + gammaln((v-1)/2)
            - gammaln(v/2) - np.log(.30))

nu = brentq(gap, 2.001, 20)
s = (nu-2)*second
k = .60*.40/.15**2 - 1
a, b = .60*k, .40*k

def integrated(order):
    r, wr = roots_jacobi(order, b-1, a-1)
    m, wm = roots_hermitenorm(order)
    rho, mu = (r[:, None]+1)/2, .70+.30*m
    residual = y[4:, None, None] - rho*y[3:-1, None, None] - (1-rho)*mu
    q = (residual**2).sum(axis=0)
    density = (gammaln((nu+n)/2) - gammaln(nu/2) - n*np.log(np.pi)/2
               + nu*np.log(s)/2 - (nu+n)*np.log(s+q)/2)
    weights = (wr/wr.sum())[:, None] * (wm/wm.sum())
    return logsumexp(density, b=weights)

reference = integrated(128)
np.testing.assert_allclose(integrated(96), reference, rtol=0, atol=1e-8)
print(reference, reference - fit.laplace_log_marginal_likelihood)
```

The integral gives −17.584369. The Laplace estimate is lower by about
0.031 log points, a much larger gap than the software difference. This
check relies on the special form of the autoregression. A larger DSGE
model may require another integration method.

## 4. Change a prior and interpret the comparison

```python
alternative = estimate(program.replace("rho,.55,beta_pdf,.60,.15;", "rho,beta_pdf,.80,.10;"))
print(alternative.estimates)
delta = alternative.laplace_log_marginal_likelihood - fit.laplace_log_marginal_likelihood
print(delta)
```

Persistence moves to about 0.873. The log evidence rises by about 1.93
under the Laplace approximation. Both priors use the same observations,
units and history. Trying a prior after looking at the data makes this a
sensitivity exercise. The quadrature code above uses the original moments.
Recompute its beta shapes before checking the alternative.

## 5. Read a posterior chain

Keep the inflation equation and its observed history. Each of the two
chains below attempts 120 random-walk proposals. Dropping the first half
leaves 60 draws per chain. This short run teaches indexing and diagnostics.
It is too short for conclusions about inflation persistence.

```python
study = program.replace("estimation(", "set_dynare_seed(417);\nestimation(")
study = study.replace("mh_replic=0", "mh_replic=120,mh_nblocks=2,mh_drop=.5,mh_jscale=.85,forecast=4")
sample = estimate(study)
print(sample.chain_diagnostics)
print(sample.posterior_summary)
assert len(sample.posterior_draws) == 120
assert list(sample.posterior_draws.loc[1].index) == list(range(61, 121))
```

`sample.estimates` still reports the **mode**. The summary pools retained
draws across chains, including repetitions when proposals are rejected.
Compare the posterior `sd` with `mcse_mean`, the Monte Carlo standard error
of the estimated mean. `q025` and `q975` form an equal-tailed 95% interval.
Review the acceptance rates, rank-normalized split `rhat`, bulk and tail
effective sample sizes and individual traces before using an estimate.
A single chain cannot establish agreement. Missing diagnostics can indicate
very short or constant chains. No single statistic proves convergence.

### How does parameter uncertainty affect a forecast?

The option `forecast=4` was applied to each retained draw. Check the
first horizon directly with the inflation equation.

```python
last = sample.observations.infl.iloc[-1]
draws = sample.posterior_draws
next_inflation = draws.mu + draws.rho * (last - draws.mu)
variance = (draws.SE_e ** 2).mean() + next_inflation.var(ddof=0)
np.testing.assert_allclose(sample.forecast_mean.loc[1, "infl"], next_inflation.mean())
np.testing.assert_allclose(sample.forecast_std.loc[1, "infl"] ** 2, variance)
print(sample.forecast_mean.join(sample.forecast_std.add_suffix("_sd")))
```

Within each draw, forecasts condition on the fitted terminal state and
integrate future Gaussian innovations analytically. Total variance adds
the average conditional variance and the variance of conditional means.
These tables report two moments. Posterior mixture quantiles would
require a separate calculation.

When requested, `smoother` and `filtered_vars` also average conditional
expectations over all retained draws. With `mh_replic=0` these paths use
the posterior mode. Check `metadata["path_parameters"]` to distinguish
the cases. Likelihood contributions, `forecasts` and `score_holdout`
remain evaluated at the mode. See the [measurement error example](dynare_estimation_workflow.md)
for date conventions and bands.

## 6. Does observing productivity directly change its persistence?

Run the following optional example from a checkout containing `curso/`.
It uses the original Dynare file, including the seed and the relative CSV
path. Only the macro definition changes. The first branch observes output
and investment efficiency. The second replaces output with a direct proxy
for total factor productivity. The [data access rules](dynare_estimation_workflow.md)
apply to inspection and execution.

```text
from pathlib import Path
import puremacro as pm
from puremacro.dsge import inspect_mod

root = Path("curso")
source = root / "modelos/a4_estimacion_tecnologias.mod"
for settings in ({}, {"PTF_OBSERVADA": 1}):
    report = inspect_mod(source, ordered=True, data=root, defines=settings)
    assert report.exit_code == 0, report.summary()
    fit = pm.load(source, defines=settings).run(data=root).estimation
    print(fit.observations.columns, fit.metadata["source_hashes"])
    print(fit.chain_diagnostics)
    print(fit.posterior_summary.loc[["rho_a", "rho_q"]])
    print(fit.estimates["rho_q"], fit.laplace_log_marginal_likelihood)
```

The 288 U.S. quarters run from 1948Q1 through 2019Q4. The course script
`curso/scripts/evidencia_rbc_a4.py` takes HP cycles of log real GDP per
person (`GDPC1/CNP16OV`), minus the log relative investment price (`PERIC`)
and cumulative utilization-adjusted Fernald productivity growth
(`dtfp_util / 400`). The observations stay fixed. The sampled quantities
are model parameters and shock scales.

With the file's 18,000 proposals and 50% discard in each of two chains,
one PureMacro run gave posterior means of 0.842 and 0.967 for `rho_a`
and `rho_q` with output, versus 0.690 and 0.874 with measured productivity.
The observation choice changes the persistence attributed to both shocks.
These are estimates conditional on the measurements, priors and model.
In the output branch the mode of `rho_q` is about 0.978, close enough to
one to make a symmetric Gaussian approximation unreliable. The sampler
respects prior support and the Laplace estimate is withheld.

An independent Dynare 7.2 run in Octave 11.3 on the same files gave mode
log joint densities within 0.000011 of PureMacro in both branches. The
largest difference between posterior means was about 0.067 of the
corresponding Dynare posterior standard deviation. Random streams and
optimizer steps differ. For the reference values see
`tests/fixtures/dynare_technology_posterior.json`. To regenerate them
with the original model, use a new output directory.

```bash
python tools/reference_validation/export_dynare_technology.py technology-review --dynare /path/to/dynare/matlab
```

## Limits and diagnostics

- Use a stationary first-order model declared as `model(linear)` or
  `model`. For nonlinear equations choose between
  [levels and logs](dynare_estimation_workflow.md). Use one `varobs` and a complete
  `estimated_params` block with independent proper priors. The terminal
  `estimation` accepts `mode_compute=8` with `cova_compute=1` for
  Nelder–Mead in levels or `mode_compute=4` for PureMacro's `csminwel`
  search in prior-standardized units. Mode 5 alternates joint steps based
  on dated scores with one-dimensional searches, then evaluates posterior
  curvature independently. Modes 4 and 5 default to `cova_compute=1`.
  These are PureMacro implementations. The default `mh_replic=0` returns
  the mode and local covariance without draws.
- Positive `mh_replic` counts proposals per chain. PureMacro defaults to
  `mh_nblocks=2`, discards the first `floor(mh_drop * mh_replic)` per chain
  with `mh_drop=0.5` and scales the local covariance by `mh_jscale` squared.
  The default scale is `2.38 / sqrt(number of targets)`. A single integer
  `set_dynare_seed` before estimation selects independent NumPy streams
  (default seed zero). Chains run sequentially, starting at feasible
  perturbations of the mode with twice the proposal standard deviation.
  There is no adaptive tuning. Invalid proposals are rejected. The work
  limit is 32 million parameter values across all proposals and chains.
  `nograph` and `nodisplay` match the headless adapter. `nodiagnostic`
  hides diagnostic tables in the summary. The tables remain available.
- Supported families are `normal_pdf`, `beta_pdf`, `gamma_pdf`,
  `inv_gamma_pdf` and `inv_gamma1_pdf`. With explicit `Inf` for the
  inverse gamma standard deviation, the internal degrees of freedom are
  two. The search uses the finite prior mean as its numerical scale, then
  checks curvature using local scales from a pilot Hessian. The gamma
  shape and both beta shapes must exceed one for an interior mode study.
  With sampling, a beta prior with a boundary pole is allowed, with a
  warning and no Laplace evidence. Shock and measurement standard deviations require
  positive support. The calculation uses the full natural support of each
  prior. Explicit bounds, shifts, extra proposal fields, correlations and
  mixed prior-free rows are rejected. Each evaluated model must be stationary
  and have nonsingular forecast covariances. The method provides no correction
  for prior mass on models without a stationary solution.
- The adapter checks that the posterior curvature is positive definite
  and well conditioned after diagonal scaling. It refuses changes above
  0.001 in relative curvature when halving the derivative step, a
  curvature-scaled gradient norm above 0.0001, and, for a mode-only study,
  a prior boundary closer than three local standard deviations. With sampling,
  that last case uses curvature only to propose moves and returns `None`
  for `laplace_log_marginal_likelihood`. Failures are recorded in
  `ModExecutionError.results.invocations`. These checks cannot rule out
  multiple modes. A prior can give positive curvature even when the
  observations cannot identify every parameter. Check the rank of
  date-specific likelihood derivatives and vary the starting values.

To repeat the native comparison from a checkout, use a new output directory
and the location of `dynare.m`. The exporter saves the historical data,
model, native outputs, execution log and numerical summary.

```bash
python tools/reference_validation/export_dynare_posterior.py posterior-review --dynare /path/to/dynare/matlab
```

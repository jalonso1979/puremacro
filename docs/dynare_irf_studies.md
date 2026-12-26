> 🇬🇧 English · 🇪🇸 [Español](es/dynare_irf_studies.md)

# Match fiscal impulse responses in three studies

[Download the notebook](tutorials/dynare_irf_studies.ipynb)

How persistent is government spending after an unexpected increase? Dynare's RBC example fits two autoregressive roots three times. The first study uses selected targets. The second adds the full empirical responses and beta priors. The third changes the units of measurement.

Use the three sibling files under `examples/estimation` in the [Dynare 7.2 source archive](https://www.dynare.org/release/source/dynare-7.2.tar.xz). The model `rbc_irf_matching.mod` credits Johannes Pfeifer and the Dynare Team. Its companion `rbc_irf_matching_data.csv` contains estimated quarterly spending and output responses and their bootstrap variances, obtained with the Blanchard–Perotti approach. These responses are the observations in the fit. This exercise takes the original VAR estimates as given.

## Run the unchanged model

From the directory containing the extracted `dynare-7.2` folder, run the following code. The explicit `data=` directory authorizes access to the CSV. The inspector checks every slice and weight before any fit.

```python
from pathlib import Path
import numpy as np
import puremacro as pm

root = Path("dynare-7.2/examples/estimation")
source = root / "rbc_irf_matching.mod"
report = pm.dynare.inspect(source, data=root)
assert report.exit_code == 0, report.suggestions()
print(report.source_hashes)

run = pm.dynare(source, data=root)
fits = [i.result for i in run.invocations if i.command == "method_of_moments"]
assert [len(f.targets) for f in fits] == [8, 159, 158]
for f in fits:
    print(f.summary(), f.parameters.to_dict())
    np.testing.assert_allclose(f.targets.weighted_squared_error.sum(), f.objective)
```

`run.method_of_moments` selects the last result. Within the program, `estimated_params(overwrite)` replaces parameter declarations and `matched_irfs(overwrite)` replaces response targets. A study retains the last declared bounds, starts and priors until the next replacement. Each fit keeps its own observations, scaling, parameters and source hashes. The example assigns zero variance to the unscaled TFP shock by default. The government spending innovation has unit variance.

| Study | Estimate reported | What changes |
| --- | --- | --- |
| 1 | Minimum distance | Eight targets using numbers, vectors and the natural log of 1.05 |
| 2 | Mean of the retained draws | Spending in quarters 2–80 and log output in quarters 1–80, inverse variance weights and independent beta priors |
| 3 | Posterior mode | Both series start in quarter 2. The data and model responses are multiplied by 100 |

Period 1 denotes impact. The initial spending response is fixed by the normalization of the empirical shock. Including it with an inverse variance weight would give an enormous weight to a value fixed by construction.

## Interpret the estimates

The weighted error sum is \(Q=\sum_i w_i(m_i-d_i)^2\). With priors, the log posterior up to an additive evidence constant is \(-Q/2 + \frac12\sum_i\log(w_i/(2\pi))+\log p(\theta)\). `objective` always reports \(Q\). `log_posterior` includes the Gaussian normalization and the prior density. The identification check uses the weighted response Jacobian alone.

```python
small, sample, mode = fits
print(sample.chain_diagnostics)
print(sample.posterior_summary)
print(mode.targets[["variable", "period", "empirical", "model_scale", "model"]].head())
np.testing.assert_allclose(mode.targets.model_scale, 100.)
assert len(sample.posterior_draws) == 50

roots = sample.posterior_draws
ar1 = roots.root_g_1 + roots.root_g_2
ar2 = -roots.root_g_1 * roots.root_g_2
print(ar1.mean(), ar2.mean())
```

The two roots enter only through their sum and negative product. Swapping them leaves the equations unchanged. Both have the same prior, so separate chains can attach different labels to the persistent root. Study the implied AR coefficients draw by draw. Full local Jacobian rank cannot resolve this symmetry. The example keeps just 25 draws per chain after the default 50% burn-in. Treat the sample as a demonstration. It cannot establish posterior convergence.

The final study scales both model and data using the same factor while leaving the weights unchanged. This multiplies each retained squared error by 10,000 and changes the importance of the prior. The third weighted sum, about 1,100,361, is therefore on a different scale. The first estimate gives roots near 0.98913 and 0.07366, and the final mode gives 0.96414 and 0.12518.

## Which estimates survive a change of root labels?

If one chain puts the larger root first and another puts it second, pooling the first column mixes two different quantities. Look at the larger root in **each draw** to estimate persistence. `invariant_draws` also keeps the smaller root, the sum and the negative product. These give the two AR coefficients without assigning an identity to either root.

```python
print(sample.convergence)
print(sample.invariant_convergence)
print(sample.invariant_summary)
print(sample.chain_diagnostics[["first_larger_share", "label_changes"]])
print(sample.objective, sample.identification["ordered_mean_sse"])
np.testing.assert_allclose(sample.invariant_draws["sum"], ar1)
np.testing.assert_allclose(sample.invariant_draws["negative_product"], ar2)
assert sample.identification["global_identification"] == "label_ambiguity"
assert sample.invariant_convergence["status"] == "withheld"
```

The reader checks the equations for pairs that enter only through symmetric sums and products, checks equal bounds and compares the fitted responses after exchange. It reports the symmetry even when different priors distinguish the labels. With identical priors the two assignments are equally likely conditional on the ordered roots. Their average gives `symmetry_averaged_mean_per_label`, which estimates either label’s marginal mean. It does not measure persistence. The original draws, labels, `parameters` and `objective` remain available. `targets.model_at_ordered_means` evaluates responses at the means of the ordered roots.

The mixing screen requires at least two chains, movement within each chain, rank-normalized split R-hat below 1.01 and bulk and tail effective sample sizes (ESS) of at least 400 for every quantity. `screen_passed` reports these checks. `status` also accounts for identification and prior warnings. A pass cannot establish convergence. The weighted Jacobian check excludes priors and flags near collinearity when the smallest singular value divided by the largest falls below 0.0001 after normalizing the columns. This local check cannot prove global identification.

| Fiscal study 2, seed 0 | Retained draws | Maximum R-hat | Minimum bulk ESS | Minimum tail ESS |
| --- | ---: | ---: | ---: | ---: |
| Original, invariant quantities | 50 | 1.108 | 15.7 | 12.9 |
| Extended, original labels | 2,000 | 1.529 | 7.3 | 37.2 |
| Extended, invariant quantities | 2,000 | 1.002 | 747.0 | 1,176.5 |

In the separate four-chain run, three chains assigned the smaller root to the first column and one assigned the larger root. The weighted error sum at the column means rose to 598.07. At the ordered means of 0.14571 and 0.96338 it was 113.00. A separate quadrature of the same posterior over the ordered triangle gave 0.14442 and 0.96344. The four invariant means were within 1.05 estimated Monte Carlo standard errors of the numerical integral. Convergence claims for the original labels remain withheld.

### Reproduce the longer runs

From the PureMacro source checkout, run the following commands with the original archive unpacked. Each command runs the unchanged program first. `--extended` explicitly requests a second run in a temporary copy. Only the fiscal chain count and length (four chains of 1,000) and the Schorfheide chain count (four chains of 20,000) change. The observed inputs, priors and 50% burn-in are unchanged. `--quadrature` adds a deterministic check on two grids for the fiscal model. Omit these flags to run only the original program.

```bash
python tools/reference_validation/check_dynare_convergence.py dynare-7.2/examples --study rbc_irf_matching --extended --quadrature --out fiscal.json
python tools/reference_validation/check_dynare_convergence.py dynare-7.2/examples --study schorfheide_2000 --extended --out schorfheide.json
```

For Schorfheide the original 20,000 retained draws give a maximum R-hat of 1.005. Depreciation has just 349 bulk and 269 tail effective draws. With 40,000 retained draws, the minima rise to 532 and 438. The beta prior on `rho` diverges at zero. The chain diagnostics describe the region visited and leave exploration near that boundary unresolved. Check `fit.metadata["boundary_poles"]` and `fit.convergence` on the estimation result. PureMacro reports a local mode and withholds Laplace evidence even when the mixing screen passes.

## Supported inputs and checks

* Use first-order responses, declared `varobs` and `varexo`, finite bounds, interior starts and positive diagonal weights. A date range accepts one scalar or a vector of the same length. Omitted weights equal one. Keep the model and shock covariance fixed across fits.
* After `estimated_params`, a local `importdata('file.csv')` can supply a finite numeric table with distinct headers. Use one-based `table.data(first:last,column)`, a literal multiplier or elementwise reciprocal, and optionally `@(j)` to select the column. The combined CSV limit is four million bytes. Missing files, invalid slices and nonpositive weights block execution.
* `irf_matching_file` accepts a sibling UTF-8 function up to 64 KiB with the example's signature. PureMacro recognizes the zero error flag, named endogenous and shock indices, and constant multiplication of a series by its own scale. It checks the entire body and never executes MATLAB code. Arbitrary functions and off-diagonal weights are unsupported.
* `mode_compute=5` selects a native trust-region Gauss–Newton fit. `additional_optimizer_steps=[4]` adds bounded L-BFGS refinement. The actual methods are recorded in `optimizers`. Independent `beta_pdf` priors require bounds 0 and 1 and both shapes above one. For sampling use `posterior_sampling_method='slice'` with positive `mh_replic`. The coordinate sampler starts at the declared values with independent random streams. Set `set_dynare_seed(123)` before the first study to change the default seed of zero. `plot_priors=1` prepares density curves. Call `sample.plot_priors()` for a figure.

For a separate reference check with a trusted installation, see `tools/reference_validation/compare_dynare_irf_studies.py`. Dynare overwrites earlier outputs, so the check runs a prefix ending at each command and disables graphics and graphical MCMC diagnostics for Octave. The Python run uses all three original files unchanged. On Dynare 7.2 with Octave 11.3 the largest absolute difference across 325 model responses at the same parameter values was below \(10^{-12}\). The first and third parameter estimates differed by less than \(1.3\times10^{-5}\). The short sampling runs use different random streams.

See also [the smaller bundled fiscal exercise](dynare_migration.md).

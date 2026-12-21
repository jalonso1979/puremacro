# Research reliability and the next PureMacro milestones

The agreed order is **research reliability and replications**, then **economic
models and policy applications**, then **teaching and usability**.

## Recheck two DSGE results before using 7.1.0 estimates

These numerical errors were reproduced in 7.1.0. They may also affect older
versions. The fixes are in the 7.1.1 source candidate. Record your package
version and rerun affected models from their original files.

- **Correlated innovations.** If the shock covariance has off-diagonal
  entries, recompute `stoch_simul` impulse responses and model variance
  shares. Previously the calculations could use marginal standard
  deviations alone. Orders 1–3 now apply each lower Cholesky column jointly
  in `varexo` order. With two standard deviations of 0.007 and correlation
  0.66, the first impulse moves the second innovation by 0.00462. The
  reported shares use the first-order solution. Use `irf(shock, size=...)`
  to move just one innovation. The standalone `compute_fevd` continues to
  require diagonal shock covariance.
- **Nonlinear expectations beyond one period.** Recompute second- and
  third-order stochastic solutions containing expressions such as
  `x(+2)^2` or `x(+2)*y(+2)`. Forecasting each factor separately could
  discard conditional variance or covariance. For a stationary AR(1)
  with persistence 0.5, mean zero and innovation standard deviation 0.1,
  the unconditional mean of the forecast of `x(+2)^2` must equal
  `0.1^2/(1-0.5^2)`, about 0.013333. Version 7.1.0 returned 0.003333.
  Compare economic variables by name because auxiliary names can change.
  Joint expressions support leads up to 64 periods. Linear leads and
  explicit perfect-foresight commands retain their previous timing.

## Published corrections and current release

[Version 7.1.0 on PyPI](https://pypi.org/project/puremacro/7.1.0/) was published on 2026-12-19 (UTC). The [validation guide](model_validation.md) compares on-grid optimality with the change in policy under grid refinement. Review [Dynare timing changes](1.0_path.md) before repeating an estimation.

Version **7.0.0** (published to [PyPI](https://pypi.org/project/puremacro/7.0.0/) on 2026-12-06) succeeds published versions 6.7.0 (2026-12-01), 6.6.0 (2026-11-15), 6.5.0 (2026-11-14), 6.4.0 (2026-11-12), 6.3.0 (2026-11-10), 6.2.0
and 6.1.0 (published to PyPI on 2026-11-03 after 6.0.1 on 2026-10-29),
incorporating the corrections below and those recorded in the
[changelog](https://github.com/jalonso1979/puremacro/blob/main/CHANGELOG.md). The 5.8.0, 5.9.0 and 6.0.0 source tags
were not published. See the [current roadmap and API policy](1.0_path.md).

Native model adapters now preserve the supplied equations and loadings.
First-order DSGE scores use Kalman sensitivities; DAG scores centrally difference
the native Whittle likelihood while holding the supplied steady state fixed.
Unsupported native operations raise errors. Explicit `model=None` demonstrations
warn about their scope. See [adapter details](autodiff_and_protocol.md).

The default nonlinear HANK DAG uses prescribed household responses. Its
aggregate-risk example uses prescribed moments and matrices. They are explicitly
demonstrations; a supplied model cannot be silently ignored. The legacy
`asymmetry_ratio` reports nonlinear/linear peak amplification, not two solved
opposite-shock paths. See [HANK scope](hank_ssj_and_aggregate_risk.md).

Sovereign corrections include deterministic default, stationary-mean default
costs, zero-debt reentry and unadjusted simulation statistics. A constant spread
has an undefined correlation, reported as `NaN` with a status field.

## Tests to run first

From the repository root, in a Python 3.11+ environment with `.[dev,notebooks]`:

```sh
python -m pytest tests/test_protocol_model_fidelity.py tests/test_research_reliability_references.py tests/test_sovereign/test_reference_reliability.py -q
python tools/release_check.py --no-tests
```

For an interactive tour, run notebook **72** in English or Spanish. Notebook
**73** explores sovereign debt; **74** covers synthetic distributional LPs,
Gaussian inference and reduced transitions. Their numerical scorecards have
the specific scope described in each notebook, not blanket economic validation.

## Independent evidence so far

| Comparison | Result on the tested grids | What remains open |
|---|---|---|
| Arellano short-term deterministic equations | Matched-grid equations pass; archived Fortran and MATLAB moments reproduce; public simulation timing and zero-debt reentry are corrected; public-calibration grids converge at 6,401 × 641, and the public solver reaches that grid with a certified monotone search | Published-moment discrepancies and extension-specific economic convergence |
| One-asset household block and published HANK equilibrium | Household policies and consumption match the SSJ authors' code within 5e-11; return Jacobians within 4e-4. The complete published equilibrium, both nonlinear shock signs and an extended asset/income/horizon ladder are independently checked; see the [HANK evidence](hank_equilibrium.md) | Household incidence with observed data and general higher-order aggregate risk |

The original equation/block references are frozen with hashes and provenance in
`tests/fixtures/research_reliability/`; the linked study guides locate the
additional equilibrium and grid records. Regeneration tools live in
`tools/reference_validation/`; the external SSJ package is not a runtime
dependency. Matched-grid agreement does not prove discretization accuracy.

## Sovereign study: baseline completed, public grids converged

The [original-code and published-moment comparison](arellano_replication.md)
now includes 16 independent simulations per case, nested debt grids and 21 to
321 income states. At the archived calibration, refinement moves the moments
far more than simulation uncertainty, and spread volatility halves. For the
public calibration, a pre-registered paired-seed criterion establishes grid
convergence at 6,401 debt nodes and 641 income states; the same criterion
establishes the archived calibration's convergence at 6,369 × 641, where spread
volatility is about 2.9 percentage points against the published 6.36. A small Bellman residual
alone would not have justified that conclusion.

1. Public reentry timing, zero-debt initialization and measurement are now
   documented and tested. Keep the archive and public-calibration results
   distinct; they use different economic conventions.
2. Done for the public calibration: grids converge at 6,401 × 641 under the
   registered criterion, with sampling uncertainty kept separate from
   discretization error and every raw moment retained.
   `solve_sovereign_default(policy_search="monotone")` solves that grid,
   certified by an exhaustive check, and matches the reference arrays.
3. Study how income volatility, persistence and market-reentry probability
   change sustainable debt and default exposure in the validated short-term
   model. Report welfare and numerical uncertainty before adding maturity or
   restructuring mechanisms that require additional validation.

This creates a research result that can be reviewed from equations through
policy tables. It also supplies the model and output contracts for future work.

The [sovereign extension references](sovereign_extensions_validation.md) now
check the stated long-term smoothed operator, haircut/maturity states and
collateral-planner policies independently. Long-term simulation draws from the
same debt-choice distribution used in pricing. Collateral diagnostics are
measured from simulated paths, with explicit undefined amplification and no
prescribed fallback. The survival-spread residual is a compounding adjustment.
These are small-grid equation checks, not published extension-moment replications.

## Then: household incidence and teaching

The [published one-asset HANK equilibrium](hank_equilibrium.md) now has matched
fiscal rules, return timing and market clearing, independent nonlinear paths
for both shock signs, and a passing extended grid/horizon study. Next, link
household incidence to distributional LPs on observed data. A general
higher-order aggregate-risk solver remains a separate later task.

Use the validated study to build a short bilingual path: install a verified
wheel, reproduce one baseline, change one policy assumption, and inspect a
diagnostic table. Keep demonstrations visibly separate from empirical results.

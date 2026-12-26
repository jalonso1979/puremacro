# Can monetary consumption responses identify household risk?

Four aggregate responses leave eight candidate economies. A cross-sectional
moment reduces this to two. The grid also matters for inference. Increasing
the number of skill states from 11 to 21 raises the probability of retaining
the generating parameters from 64% to 95% in the aggregate test against the
same target. This is a synthetic exercise with known measurement errors.

The [original design](design.md) preceded the risk sweep. The
[follow-up](follow-up.md) was motivated by the observed sensitivity to
income discretization. See the runnable [English](../../../docs/hank_identification.md)
and [Spanish](../../../docs/es/hank_identification.md) guides.

## Reproduction

Run from the checkout root. The first command needs only the core dependencies.
It verifies the stored moment tables and builds an offline HTML explorer and CSV
results, including the paired Monte Carlo experiment.

```sh
python -m tools.reference_validation.hank_identification.analyze /tmp/hank-replay
python -m pytest tests/test_hank_identification.py tests/test_hank_adjoint.py \
  tests/test_hank_consumption_moments.py tests/test_moment_candidates.py -q
python -m tools.reference_validation.validate_hank_adjoint
```

For fresh nonlinear solves, use new output directories. Each worker holds
one calibration and may use several BLAS threads. Adjust concurrency to fit
the host. The full run requires substantially more time and memory than a replay.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
study=tools.reference_validation.hank_identification
python -m "$study.solve" /tmp/hank-original --workers 4
python -m "$study.solve" /tmp/hank-extension --extension --workers 4
python -m "$study.solve" /tmp/hank-caps --wider-caps --workers 2
python -m "$study.analyze" /tmp/hank-results --solutions /tmp/hank-original \
  --extension /tmp/hank-extension --wider-caps /tmp/hank-caps
```

For the original design alone omit both supplementary solve commands and
the corresponding analysis options. The per-run ledger binds every key to a
compressed, pickle-free file of paths, policies, probabilities and solver
diagnostics. Its order depends on worker completion. Replay uses the audited
moments in `evidence/`, with separate checksums and versions for each design.
`projections.csv` records the original linear checks. Fresh solves recompute
them. Byte hashes identify one run. Compare scientific values with tolerances
across platforms.

## Experiment and inference

The [source model](../../../docs/hank_equilibrium.md) follows the
[one-asset HANK notebook of Auclert et al.](https://github.com/shade-econ/sequence-jacobian/blob/eb4ac4c3157357a4cacbea4b5a7a281f5b48cab9/notebooks/hank.ipynb).
The parameter sweep, moments, measurement model and tests are specific to
this study. The policy experiment is a deterministic equilibrium transition.
It starts from the stationary household distribution. Inflation at impact
revalues nominal debt. The terminal marginal value and leads are stationary.
The shock is a quarterly Taylor-rule intercept change of −0.0025 times
0.61 raised to the quarter. Each candidate recalibrates the discount factor
and labor disutility to the same bonds and effective labor targets. Risk
effects therefore include changes in preferences needed to hit those targets.

Each prediction combines level changes in consumption at quarters 0, 1, 4
and 8, optionally adding the stationary population SD of log consumption.
The assumed measurement SDs are 0.00004, 0.000035, 0.00002, 0.00001 and
0.015. Aggregate error correlations decay by 0.65 per quarter of separation.
The household error is independent. The target has dispersion 0.50 and
persistence 0.966. Its finer grid remains fixed across numerical comparisons.

Let $m_j$ be the prediction, $y$ the measured vector and $LL^\top$ the
known measurement covariance. Retain candidate $j$ when
$S_j=\|L^{-1}(y-m_j)\|^2$ is at most the 95th percentile of the chi-square
law with $q$ degrees of freedom. Every row specifies all parameters.
Pointwise inversion does not control simultaneous false rejection of all
candidates. No interpolation, global identification, empirical estimation
or uniqueness of calibration is assumed.

For a generating vector $g$, subtracting $m_j$ and whitening gives independent
unit-variance normals shifted by $L^{-1}(g-m_j)$. Their squared norm follows
a [noncentral chi-square law](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/Chisquare.html)
with noncentrality $\|L^{-1}(g-m_j)\|^2$. Evaluating its
[CDF](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ncx2.html)
gives marginal retention probabilities. Their sum gives the expected number
of retained candidates without assuming independent decisions. Common draws
are essential for joint events such as an empty set or a unique match.
`simulation.csv` and `probabilities.csv` report these checks. The vectorized
calculation is also checked against the public API at three draws per design.

## Findings

In the following table, candidate grids have 240 asset nodes and 120 quarters.
Both finer targets use 500 nodes and 240 quarters. Counts use noiseless targets.
Probabilities and expected sizes integrate over the assumed Gaussian errors.
Each pair of entries gives the aggregate test followed by the test with the
household moment. Probabilities refer to retaining the generating pair.

| Candidate states | Target states, cap | Count | Retention | Expected size |
|---:|---:|---:|---:|---:|
| 11 | 21, 600 | 8 / 2 | 64.12% / 67.22% | 6.11 / 1.47 |
| 21 | 21, 600 | 10 / 3 | 95.00% / 95.00% | 8.01 / 2.29 |
| 11 | 31, 900 | 10 / 2 | 75.49% / 77.66% | 6.29 / 1.63 |
| 21 | 31, 900 | 9 / 3 | 94.06% / 94.18% | 7.50 / 2.15 |

Only the first row belongs to the original cross-candidate design. With
11 candidate states, the fifth moment raises the cutoff and adds almost
no discrepancy at the center. In 5,000 draws the empty-set frequency rises
from 5.02% to 17.64%. At 21 candidate states and a 31-state target it rises
from 2.46% to 3.74%. Only 11.16% of draws in the latter five-moment case
retain the generating pair alone. The household moment improves discrimination
but rarely singles out the correct pair under these assumptions. The second
target changes both skill resolution and the cap.

`refinements.csv` pairs one change at a time. The short 12-quarter terminal
condition matters for a response observed at quarter 8. Extending 12 to 40
quarters changes 40 of 84 aggregate decisions, all towards retention.
Extending 40 to 120 changes none. Increasing asset nodes from 120 to 240
changes none of 126. Increasing skill states from 7 to 11 changes 16 of 126,
all towards rejection. These are matched comparisons across configurations.

`decisions.csv` includes the measurement-scale exercise and conditional error
balls. At the generating pair in the four-moment case, the largest paired
coarsening distance is 0.479. The actual difference to the finer target is
2.123. A radius inferred from those coarsenings is a sensitivity assumption.
It gives no certified numerical coverage.

## Numerical evidence

All 258 original paths passed the household replay and accounting checks.
Of 89 initial calibration attempts, 16 stepped outside the stationary domain
and two encountered invalid trial distributions. Retrying these from
`(beta, vphi) = (0.9875, 0.8)` succeeded with the same tolerances. The
`retries` field repeats the failure for each horizon sharing a calibration.
The 20 extra candidate paths also passed. The existing center supplied the
21st candidate.

The first 31-state target at cap 600 passed aggregate clearing yet its
highest stationary saving choice was 601.227. The affected cell carried
only about $2\times10^{-30}$ probability. Its implied asset lottery used a
negative weight. That run stays in `evidence/extension/moments.csv` with
the failed screen and missing moments. At caps 900 and 1200 the largest
transition choices were 898.174 and 1195.590. Both supported all choices.
The five-moment distance between these targets is 0.00383. The first valid
wider cap supplies the 31-state comparison.

Across the 280 supported paths the largest market residual was below
$10^{-9}$, the household budget error below $10^{-12}$, mass drift below
$3.1\times10^{-14}$ and the maximum **stationary** relative Euler KKT
residual below 0.00185. These checks assess equations on the chosen grids.

For the 120-quarter main calibration, the adjoint predicts an impact response
of 0.00192274. The direct linear solve agrees to within $10^{-16}$.
The nonlinear response is 0.00190967. All candidate tests use nonlinear
paths. The [gradient](../../../docs/hank_adjoint.md) is a local diagnostic
for the monetary shock, holding the calibration fixed.

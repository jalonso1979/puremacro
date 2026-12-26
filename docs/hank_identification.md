> 🇬🇧 English · 🇪🇸 [Español](es/hank_identification.md)

# Can aggregate consumption identify household risk?

In a synthetic monetary experiment, four aggregate responses retain **8 of
21** candidate economies. Adding the stationary standard deviation of log
household consumption leaves **2**. Both have skill persistence 0.966.
One has log-skill dispersion 0.50, the other 0.55. The former generated
the target. These results depend on measurement precision and grid choice.

## Try two economies

The [one-asset model](hank_equilibrium.md) fits the discount factor and labor
disutility to keep assets at 5.6 and effective labor at 1. A 25 basis point
cut in the Taylor intercept decays by a factor of 0.61 each quarter. The
first four outputs are **level deviations** at dates 0, 1, 4 and 8.
The fifth is the population standard deviation of natural log consumption,
weighted by stationary household probabilities before the cut.

```python
import numpy as np
import pandas as pd
from puremacro.models import (
    calibrate_one_asset_hank, solve_one_asset_hank, hank_consumption_moments,
)
from puremacro.structural import MomentTargets, test_moment_candidates

def predict(sigma):
    ss = calibrate_one_asset_hank(n_a=100, n_e=3, sigma_e=sigma)
    path = solve_one_asset_hank(ss, horizon=40, nonlinear=True)
    return hank_consumption_moments(path)

predictions = pd.DataFrame({s: predict(s) for s in (.50, .55)}).T
predictions.index.name = "sigma_e"
print(predictions)
```

This small example treats the first prediction as an exact target on the
same grid. Specify the **covariance of the measured moments**. Here errors
are Gaussian, their covariance is known by construction, and the household
measurement error is independent of the aggregate errors.

```python
sd = np.array([4e-5, 3.5e-5, 2e-5, 1e-5, .015])
corr = np.eye(5)
dates = np.array([0, 1, 4, 8])
corr[:4, :4] = .65 ** np.abs(dates[:, None] - dates)
cov = np.outer(sd, sd) * corr
for q in (4, 5):
    models = predictions.iloc[:, :q]
    target = MomentTargets(models.loc[.50], cov[:q, :q], tuple(models.columns))
    test = test_moment_candidates(
        target, models, source="fixed predictions", calibration="gaussian_known"
    )
    assert .50 in test.inner
    print(test.to_frame()[["statistic", "critical_value", "pvalue", "accepted"]])
```

The test compares the squared distance in units of joint measurement error
to the 95th percentile of a chi-square distribution with $q$ degrees of
freedom. Each row specifies a complete hypothesis. The test uses all $q$
restrictions. Adding a moment also raises the cutoff, so the sets need
not be nested. A row of missing values stays unresolved. A MultiIndex
can hold several parameter coordinates.

For a declared numerical radius, `inner` contains candidates retained
throughout the ball. `outer` adds all unresolved candidates. See
[numerical error in moment tests](bounded_moments.md). In this application
the household constraints and lottery brackets can change across candidates.
No inference is made between grid points. The [monetary gradient](hank_adjoint.md)
holds preferences and the initial distribution fixed.

## What changes on finer grids?

The study recalibrates 7 dispersion values from 0.35 to 0.65 against
3 persistence values (0.94, 0.966, 0.98). The noiseless target uses
500 assets, 21 skill states and 240 quarters. Candidates use 240 assets,
11 states and 120 quarters in the main comparison. The asset cap is 600.

| Test at 5% | Aggregate | Plus household dispersion |
|---|---:|---:|
| Retained, half the measurement SDs | 2 | 0 |
| Retained, baseline SDs | 8 | 2 |
| Retained, double the SDs | 16 | 9 |
| Retained throughout the sensitivity ball at baseline | 4 | 1 |
| Unresolved in that sensitivity exercise | 8 | 4 |

The radius is the largest distance to three paired solutions with one
dimension reduced to 120 asset nodes, 7 states or 40 quarters. At the
generating pair this gives 0.48 for the aggregate test, while the distance
to the finer target is 2.12. **Coarsening understates the discrepancy here.**
Across matched comparisons, extending 12 to 40 quarters changes 40 of
84 aggregate decisions. Extending 40 to 120 changes none of 84.
Raising the number of skill states from 7 to 11 changes 16 of 126.
Doubling asset nodes from 120 to 240 changes none of 126.

With the Gaussian noise above, the theoretical probability of retaining
the generating pair is 95% when the target and prediction grids coincide.
Against the finer target it falls to 64.1% with four moments and 67.2% with
five. In an exploratory rerun with 21 candidate skill states, both return to
about 95%. The target then shares the skill discretization. A further
31-state target required a wider asset grid because the initial cap allowed
a negative interpolation weight. Even a tiny mass at the last asset node
can hide this problem.

## Reproduce the study

Run from a source checkout with the core dependencies installed.

```sh
python -m tools.reference_validation.hank_identification.analyze /tmp/hank-study
```

Open `identification.html` there. The command replays the stored moments,
including 5,000 paired draws. The source directory
`tools/reference_validation/hank_identification/` contains the design,
failed attempts, checksums and instructions for fresh solves.
`initial_preferences=(beta, vphi)` changes the calibration starting point.
Nonlinear moment extraction replays all household decisions to check
accounting and the asset grid. These checks establish neither uniqueness
of the equilibrium nor convergence to continuous income risk.

> 🇬🇧 English · 🇪🇸 [Español](es/bounded_moments.md)

# Which moment-test decisions survive numerical error?

Two models can fit the same variances and disagree about the dominant shock.
A truncated solution can even reverse a test decision. Use the functions below
to study both problems. They extend the [point-null moment test](identification_robust_inference.md)
with an explicit bound on numerical error and a finite search domain.

## Can we stop refining the model?

Consider an AR(1) with innovation variance one. Its variance and lag-one
covariance are $(1, \rho)/(1-\rho^2)$. Summing the first $H$ impulse-response
products omits exactly $\rho^{2H}$ times this vector. We construct two target
vectors with exact test statistics 4 and 9. The 5% cutoff is 5.991 for two
moments. The covariance is stipulated for this example.

```python
import numpy as np
from puremacro.structural import (
    MomentTargets, bound_moment_test, invert_bounded_moments, moment_restriction_test,
)

rho = .98
cov = np.array([[.25, .12], [.12, .36]])
direction = np.array([1., rho])
scale = np.linalg.norm(np.linalg.solve(np.linalg.cholesky(cov), direction))
full = direction / (1 - rho**2)

def at_horizon(h, distance):
    target = MomentTargets(full + distance * direction / scale, cov, ("variance", "lag1"))
    psi = rho**np.arange(h + 1)
    approx = [psi[:-1] @ psi[:-1], psi[:-1] @ psi[1:]]
    test = moment_restriction_test(target, approx, calibration="gaussian_known")
    tail = scale * rho**(2*h) / (1 - rho**2)
    return bound_moment_test(test, tail, source="AR(1) geometric tail", kind="bound")

for distance in (2., -3.):
    for h in (96, 160):
        print(at_horizon(h, distance).to_frame())
assert at_horizon(96, 2.).accepted is None
assert at_horizon(160, 2.).accepted is True
assert at_horizon(160, -3.).accepted is False
```

| Exact statistic | Terms | Computed statistic | Range over the error ball | Decision |
|---:|---:|---:|---:|---|
| 4 | 96 | 9.903 | [4.000, 18.437] | Unresolved |
| 4 | 160 | 4.353 | [4.000, 4.721] | Do not reject |
| 9 | 96 | 3.434 | [0.499, 9.000] | Unresolved |
| 9 | 160 | 8.489 | [7.993, 9.000] | Reject |

Let $V$ be the **fixed total covariance of the estimated moment error** and
$W$ a whitening matrix with $W^T W=V^{-1}$. The caller supplies an upper
bound $r$ on the norm of the whitened deterministic error. If the computed
statistic is $S$, the triangle inequality gives the sharp range for that ball

$$
[\max(0,\sqrt S-r)^2,\ (\sqrt S+r)^2].
$$

The result keeps `test`, the original statistic and p-value, the range of
statistics and the corresponding p-value bounds. `accepted` is True when
the entire range is at or below the cutoff, False when all of it exceeds the
cutoff and None otherwise. Check `status` for a failed underlying test.
A zero radius reproduces the original decision.

Use `kind="bound"` for an independently justified radius. The default
`kind="sensitivity"` studies a hypothetical radius. Describe the assumptions
in `source`. Differences between two grids alone cannot establish an upper
bound. For simulation, quantify [sampling and Monte Carlo uncertainty](simulation_aware_smm.md)
in the covariance first. The numerical ball holds that covariance fixed.
Neither the ball nor the search corrects errors in the covariance estimate.

## What lies between the grid points?

The three values −2, 0 and 2 all fail this test, yet there are two accepted
regions. Here the model moment is $x^2$ with standard error 0.1. Its derivative
in whitened units has magnitude $20|x|$. This gives a local Lipschitz bound,
a maximum rate of change throughout each interval.

```python
targets = MomentTargets([1.], [[.01]], ("square",))
result = invert_bounded_moments(
    targets, lambda x: [x**2], (-2., 2.),
    lipschitz=lambda a, b: 20 * max(abs(a), abs(b)),
    radius=0., source="|2x| / 0.1", kind="bound", xtol=1e-6,
)
print(result.inner, result.outer, result.unresolved)
assert len(result.outer) == 2
assert result.contains(-1.) is True and result.contains(1.) is True
assert result.contains(0.) is False
assert not result.budget_exhausted
print(result.to_frame().groupby("reason").size())
```

On $[a,b]$ the algorithm evaluates the model at the midpoint $m$. It uses
the pointwise formula with radius $r(m)+L(a,b)\max(m-a,b-m)$, then bisects
uncertain intervals breadth first. `lipschitz` may be a constant or a function
of the two endpoints. It bounds the variation of the **true model moments
in whitened units**. `radius` is a constant or a function of the evaluation
point. It bounds the discrepancy between computed and true moments there.
The same `kind` and `source` describe both assumptions. Use a fixed positive
definite covariance in `targets` and return the model moments in target order.

- `inner` contains only points that pass throughout their error balls.
  `outer` includes every point that may pass, including all unfinished cells.
  Use the **outer** set when excluding candidate values. Its components can
  conceal multiple regions. Neither set says anything outside `domain`.
- `contains(x)` is True in the inner set, False outside the outer set and
  None elsewhere in the domain. Closed neighboring cells share endpoints.
  `unresolved` combines adjacent ambiguous cells. A boundary contact or an
  isolated tangency may remain undecided even at high resolution.
- `xtol` limits an individual ambiguous cell's width. Many adjacent cells can
  remain undecided if the numerical radius is large. `max_evaluations` counts
  model calls. Splitting a cell costs two calls. Inspect `budget_exhausted`,
  `summary()` and the terminal intervals with their stopping reasons in `to_frame()`.
- Nonfinite moments and numerical failures leave the affected cell in the
  outer set. Callback exceptions propagate. Floating-point rounding is
  directed outward in the radius calculation. Model values, whitening,
  and the variation assumptions remain the caller's responsibility. The
  test rejects use of a correlation matrix with estimated infinity-norm
  condition number at least $1/\sqrt{\epsilon}$, about 67 million for float64,
  and reports unresolved covariance. No ridge is added.
- Without a defensible variation bound, use `evaluate_moment_grid` to report
  sampled points. For a known scalar quadratic index, `invert_quadratic_moments`
  can recover exact components including singletons.

## Can two variances identify the source of a cycle?

In the [quarterly DSGE example](dsge_band_variance.md) supply follows an
AR(1) and demand is white noise. Keep the supply innovation standard deviation
at half the demand standard deviation and normalize total output variance to
one. Two persistences on [0, 0.97] give business-cycle variance 0.30.

| Persistence | Supply share at 6–32 quarters | Lag-one covariance |
|---:|---:|---:|
| 0.29839 | 29.16% | 0.06425 |
| 0.86163 | 54.19% | 0.42437 |

With constructed standard errors 0.01 and 0.001 and correlation 0.25, the
two-moment outer set projects to separate supply-share ranges of approximately
**28.39–29.94%** and **53.26–55.11%**. Adding the lag covariance of either
calibration rules out the other branch in this example. The three-moment test
has a higher cutoff, so its remaining interval need not be narrower.

Run these commands in the source checkout. The example derives the slope
bounds from the spectrum and checks both solutions with the DSGE solver.
The second command draws Gaussian moment estimates with known covariance,
500 times per calibration. It checks interval decisions against direct tests
at both candidates. This is a controlled experiment with artificial precision.

```sh
python -m tools.reference_validation.frequency_identification
python -m tools.reference_validation.validate_bounded_inversion
python -m tools.reference_validation.validate_bounded_inversion --details > trials.csv
```

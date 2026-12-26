> 🇬🇧 English · 🇪🇸 [Español](es/hank_adjoint.md)

# How does a change in the policy rate affect average consumption?

Choose dates and weights for aggregate consumption in the
[one-asset HANK equilibrium](hank_equilibrium.md). A single adjoint solve
gives the sensitivity of that scalar to the Taylor-rule intercept at **each
shock date**. Use a dot product to evaluate a different path of policy changes
under the same linearization.

## Average consumption over the first four periods

```python
import numpy as np
from puremacro.models import calibrate_one_asset_hank, hank_consumption_gradient

steady = calibrate_one_asset_hank(n_a=100, n_e=3)
weights = np.r_[np.full(4, 0.25), np.zeros(36)]
result = hank_consumption_gradient(steady, weights)
shock = -0.0025 * 0.61 ** np.arange(result.horizon)
response = result.gradient @ shock
assert response > 0 and result.gradient[-1] == 0
np.testing.assert_allclose(result.gradient, result.direct + result.equilibrium)
print(response, result.summary())
print(result.to_frame().head())
```

The example cuts the intercept by 25 basis points initially, then multiplies
the cut by 0.61 each period. The first four periods' mean consumption response
is about **0.0010022** in levels, or **0.10022%** of normalized steady
consumption. The derivative for an isolated increase at date 0
is about −0.13323 per unit of the decimal rate. Multiply by 0.0001 for a
one-basis-point increase. The final derivative is exactly zero because
the last intercept first enters realized returns beyond this horizon.
Earlier shocks can affect consumption at the final date.

The length of `weights` sets the horizon $T\ge 2$. Weights can have either
sign and receive no automatic discounting or normalization. For example,
set weights of −1 and +1 at dates 0 and 3 and zero elsewhere for the change
in the consumption response between those dates. In `to_frame()`, `weight`
refers to the date of consumption, while `gradient` refers to the shock date.

## The transpose solve

Stack deviations of inflation, real wages and output in $x$. Let $s$ be the
monetary shock path, $w$ the chosen weights and $\Delta C$ the aggregate
consumption response. The existing dense sequence Jacobians give

$$
A x+B s=0,\qquad \Delta C=C x+D s.
$$

Solving $A^\top\lambda=C^\top w$ gives the gradient of $w^\top\Delta C$,

$$
g=D^\top w-B^\top\lambda.
$$

`direct` holds $x$ fixed and includes the tax response to real returns.
`equilibrium` adds feedback through the three aggregate unknowns. The adjoint
stacks multipliers for the Phillips curve, asset clearing and labor clearing,
in that order. Each call checks the steady state, rebuilds household
Jacobians from a copy, and factors the dense $3T$ system once. The aggregate
LU costs $O(T^3)$ time and $O(T^2)$ storage. The transpose solve uses one
right-hand side regardless of the number of shock dates.

`residual_norm` measures $\|A^\top\lambda-C^\top w\|_\infty$.
`backward_error` divides this by
$\|A\|_1\|\lambda\|_\infty+\|C^\top w\|_\infty$ and is zero for zero weights.
The solver rejects errors above $10^{-10}$, nonfinite results and systems
whose estimated reciprocal 1-norm condition number (`reciprocal_condition`)
is at most $3T$ times machine epsilon.

## Interpretation and checks

The input must pass the one-asset steady-state checks. In particular, the
maximum market residual and mass at the top asset node must each be at
most $10^{-8}$, and the maximum relative Euler error after accounting for
the borrowing constraint must be at most 0.01. A coarse grid may fail
these checks even after calibration converges.

The calibration, initial asset and skill distribution, and terminal marginal
value stay fixed. Subsequent distributions respond to policy. This is a
consumption statistic. Welfare and recalibration effects are outside its
scope. Household derivatives use centered changes of $10^{-5}$ in the
backward recursion and fixed interpolation brackets for asset lotteries.
Borrowing limits and grid crossings can change slopes. A small linear
residual says little about these errors. Vary the grid, horizon and shock
size before using the results for policy analysis.

Run `python -m tools.reference_validation.validate_hank_adjoint` from the
repository root. On this 100-by-3 grid, the 40-period gradient matched
all direct columns of the same system within $6\times10^{-16}$ in a local
run. The example's scalar response differed from the frozen authors'
linear path by $5.4\times10^{-14}$ or less. On a separate 10-period
deterministic chain, the nonlinear equilibrium solver checked four
directions at three step sizes. The largest absolute directional error
was $2.72\times10^{-7}$ or less. This last check shares the household
equations and uses independent equilibrium solves.

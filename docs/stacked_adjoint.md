> 🇬🇧 English · 🇪🇸 [Español](es/stacked_adjoint.md)

# How does the timing of spending affect welfare?

Suppose a household starts with 70% of steady-state capital. How much does
discounted utility change when public spending increases marginally on
one particular date? An adjoint solve gives the answer for **every spending
date** from a single scalar objective and a solved nonlinear transition.

## A Ramsey transition

Spending absorbs resources without directly entering utility. The household
has log utility and perfect foresight. We evaluate the finite sum
$U=\sum_{t=1}^T \beta^{t-1}\log c_t$ with no continuation value.
The terminal lead $c_{T+1}$ is fixed at the steady state. The equations use
$k_0$, but neither $c_0$ nor $k_{T+1}$ enters them.

Within each date, the variables are consumption and capital. The equations
are Euler and resource balance. Each spending entry enters only its own
resource equation with coefficient +1. In zero-based indexing these are
the odd rows of the sparse matrix `f_g`. The objective loads on the even
entries of the stacked state vector.

```python
import numpy as np
from scipy import sparse
from puremacro.dsge import StackedProblem, solve_stacked_newton_krylov, linearize_stacked

alpha, beta, delta = .33, .96, .10
k_ss = (alpha / (1 / beta - 1 + delta)) ** (1 / (1 - alpha))
c_ss = k_ss ** alpha - delta * k_ss

def ramsey(lead, current, lag, g):
    c, k = current
    return [
        1 / c - beta / lead[0] * (alpha * k ** (alpha - 1) + 1 - delta),
        k + c + g - lag[1] ** alpha - (1 - delta) * lag[1],
    ]

def transition(g):
    problem = StackedProblem(ramsey, [c_ss, .7 * k_ss], [c_ss, k_ss], g,
                             variable_names=["c", "k"], jvp_method="complex")
    result = solve_stacked_newton_krylov(problem, tol=1e-13, jacobian_scale=1.)
    return problem, result

T = 60
weights = beta ** np.arange(T)
spending = .02 * c_ss * .96 ** np.arange(T)
lin = linearize_stacked(*transition(spending))
u_y = np.zeros(lin.n)
u_y[::2] = weights / lin.path[:, 0]
f_g = sparse.csc_matrix(
    (np.ones(T), (np.arange(1, 2*T, 2), np.arange(T))), shape=(lin.n, T)
)
du = lin.gradient(u_y, f_g)
print(lin.residual_norm, lin.nnz, lin.factor_nnz)
print(du[0], du[-1])
```

The derivatives are about −1.063923 at date 1 and −0.013626 at date 60,
in units of discounted utility per unit of spending. Each derivative varies
one date while holding other spending fixed. The impact of a change in the
whole path in direction $v$ is `du @ v`.

## Two checks

Re-solve the nonlinear problem after perturbing first-period spending in
both directions. Then use the same factorization for a second objective,
terminal capital $k_T$. Differentiating resource balance and using the Euler
equations cancels intermediate capital movements. The terminal term survives
because we stop counting utility at $T$.

```python
h = 1e-4
bump = np.zeros(T)
bump[0] = h
up = transition(spending + bump)[1].to_numpy()[:, 0]
down = transition(spending - bump)[1].to_numpy()[:, 0]
fd = weights @ (np.log(up) - np.log(down)) / (2 * h)
assert abs(fd - du[0]) < 2e-8

k_y = np.zeros(lin.n)
k_y[-1] = 1
dk = lin.gradient(k_y, f_g)
np.testing.assert_allclose(du, -u_y[::2] - u_y[-2] * dk, atol=2e-13, rtol=0)
```

A precise gradient can still depend on the horizon. With the same decaying
spending rule extended to 120 periods, the date-1 derivative becomes
−1.063941. The date-60 derivative changes to about −0.077478. Check the
horizon and terminal assumption for the dates relevant to the application.

## Operator and scope

Let $F(Y,p)=0$ describe the stacked equations and treat gradients as columns.

$$
J = F_Y,\qquad J^\top\lambda=U_Y,\qquad
\frac{dU}{dp}=U_p-F_p^\top\lambda .
$$

- `linearize_stacked(problem, result)` takes a [stacked Newton solution](dsge_stacked_newton.md),
  assembles its sparse Jacobian from the per-date blocks and factors it
  once with SuperLU. The snapshot owns its path and factorization. Rebuild
  it at each new solution. Storage depends on sparse fill-in. `nnz` counts
  entries of $J$ and `factor_nnz` counts entries in both triangular factors.
- `lin.jvp(v)` and `lin.vjp(w)` apply $J$ and $J^\top$.
  `lin.solve(b)` and `lin.solve(b, transpose=True)` solve the respective
  systems. Use dense vectors of length $N$ or matrices with $N$ rows
  and one direction per column, where $N$ is periods times variables.
- `lin.gradient(u_y, f_p, direct=u_p)` takes a length-$N$ partial gradient,
  a dense or SciPy sparse $N\times P$ residual derivative and an optional
  length-$P$ direct effect (zero by default). Supply all derivatives at
  the same path, holding $Y$ fixed for the parameter partials. Match the
  equation order, signs and scaling exactly. The caller must verify these
  partials and use deterministic, smooth equations.
- Fixed boundaries only. Complementarity constraints and state-dependent
  terminal policies are rejected. The solver metadata, variable order,
  boundaries and exogenous path must match. A fresh maximum absolute
  residual must reproduce the recorded norm and meet `residual_tol=1e-8`
  in the supplied equation units. This cannot identify changed callbacks
  with the same root. One-sided probes with steps $10^{-6}\max(1,|Y_i|)$
  screen for inconsistent derivatives and kinks. The check can also reject
  smooth equations if the step leaves their domain or curvature is high.
  It cannot establish differentiability in general.
- The operator rejects pivots no larger than $N$ times machine epsilon
  times the absolute row sum of the corresponding original equation.
  Each solve checks $|Ax-b|\leq \mathrm{solve\_tol}\,(|A||x|+|b|)$ componentwise
  for $A=J$ or $J^\top$. The default is `1e-10`. Small backward error
  can coexist with large gradient errors in ill-conditioned systems.
  Rescale poorly measured equations and variables, and check derivatives
  against nonlinear re-solves before interpreting them.

## How sensitive is the last date?

With the spending path above, the period-60 welfare derivative is −0.01363
when the calculation ends at 60 and −0.07748 when it ends at 120. The
latter changes by less than 0.000001 upon extending the horizon to 240.
This is a sensitivity check for this example. The finite objective excludes
continuation utility. Reproduce the checks for 60, 120, 240 and 480 periods
from the source checkout.

```sh
python -m tools.reference_validation.validate_stacked_adjoint
```

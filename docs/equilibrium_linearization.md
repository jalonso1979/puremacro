> 🇬🇧 English · 🇪🇸 [Español](es/equilibrium_linearization.md)

# Shared equilibrium derivatives

`puremacro.core.EquilibriumSystem` describes square equilibrium equations
\(F(x,\theta)=0\). `linearize_equilibrium` retains their local Jacobians
and solves \(F_x\,\partial x/\partial\theta=-F_\theta\).
This initial implementation uses dense matrices with a configurable state
limit. [Branch continuation](equilibrium_continuation.md) reuses these equations.
Statistical confidence sets remain a separate, unimplemented extension.

## Explicit equations

```python
import numpy as np
from puremacro.core import EquilibriumSystem, linearize_equilibrium

system = EquilibriumSystem(
    residual=lambda x, p: np.array([2*x[0] + x[1] - p[0], x[1] - p[0]]),
    state_names=("capital", "price"),
    parameter_names=("technology",),
)
lin = linearize_equilibrium(system, [0., 1.], [1.], branch_id="benchmark")
result = lin.sensitivity()
assert result.valid
print(result.to_frame())  # derivatives: capital=0, price=1
```

Optional callbacks `state_jacobian(x, theta)` and
`parameter_jacobian(x, theta)` are checked against centered residual
differences. By default, missing Jacobians come from these **numerical
derivatives**. Set `autodiff=True` to differentiate both blocks automatically.

`lin.jvp(v)` and `lin.vjp(w)` apply \(F_x\) and \(F_x^T\).
`lin.solve(rhs)` and `lin.solve(rhs, transpose=True)` reuse one LU
factorization. These operations form dense matrices. The retained equations
are available through `lin.system.evaluate(x, theta)`.
Generic callbacks must be pure and remain caller-owned; the adapters below
snapshot their numerical inputs.

## How does saving affect steady-state consumption?

In a Solow economy with full depreciation, output per worker is
\(y=A k^\alpha\), steady-state capital is \(k=s y\), and consumption
is \(c=(1-s)y\). Raising the saving rate reduces the share consumed
but raises steady-state output. Which effect dominates?

```python
import numpy as np
from puremacro.core import EquilibriumSystem, linearize_equilibrium

def growth(x, p):
    k, c = x
    s, a, alpha = p
    y = a * k**alpha
    return np.stack((k - s*y, c - (1-s)*y))

system = EquilibriumSystem(growth, ("capital", "consumption"),
                           ("saving", "technology", "alpha"))
s, a, alpha = .25, 1., .36
k = (s*a)**(1/(1-alpha))
c = (1-s)*a*k**alpha
lin = linearize_equilibrium(system, [k, c], [s, a, alpha], autodiff=True)
assert lin.status == "regular", lin.reasons
dk, dc = lin.sensitivity_jvp([.01, 0., 0.])
gradient = lin.sensitivity_vjp([0., 1.])
assert np.isclose(dc, .01*gradient[0])
print(dc, gradient)
```

At a saving rate of 25%, an extra percentage point raises steady-state
consumption by approximately 0.00315 units per worker to first order.
The marginal effect is zero at \(s=\alpha\) and negative above it.
This calculation compares nearby steady states and leaves the transition open.

For \(D=-F_x^{-1}F_\theta\), `sensitivity_jvp(v)` computes \(Dv\) and
`sensitivity_vjp(w)` computes \(D^T w\) in physical units. Each uses a
single solve with the shared LU factors, without building the full
`sensitivity().jacobian`. The second call above gives consumption derivatives
with respect to all three parameters. Add any direct parameter effect of an
objective separately. Both products raise `ValueError` if diagnostics fail.

`autodiff=True` requires a smooth residual built from operations that preserve
dual numbers, such as arithmetic, `np.exp`, `np.log` and `np.stack`. Avoid
casts to float inside the equations and omit both explicit Jacobian callbacks.
Both derivative sources read `forward_autodiff`. The implementation evaluates
the equations in batches of forward directions and checks the result against
ordinary evaluations and independent centered differences. Regime and
conditioning checks still apply. Unsupported operations raise an exception.

## How does patience change capital in a Dynare file?

In the packaged growth model, the Euler equation determines saving along
a transition. Its `[static]` replacement imposes `k = alpha*beta*y` in the
steady state. With full depreciation and zero innovations, the solution is
`k = (alpha*beta)^(1/(1-alpha))`. This gives an independent check on the
response to the discount factor.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm

growth = pm.load(files("puremacro.dsge").joinpath("_references/tagged_growth.mod"))
levels = growth.steady_state()
lin = growth.linearize_steady_state(parameters=["alpha", "beta"])
response = lin.sensitivity()
assert response.valid, response.reasons
print(response.to_frame())
dk = response.to_frame().loc["k", "beta"]
np.testing.assert_allclose(dk, levels["k"] / (.95 * (1 - .33)), rtol=1e-7)
```

At the supplied calibration capital is 0.17706 and its derivative with
respect to beta is 0.27818. Increasing beta from 0.95 to 0.96 therefore
raises capital by about 0.00278 to first order. The derivative is local to
the equilibrium branch reached from the initial guess.

For a supported square Dynare model, `steady_state()` returns verified
levels as a dictionary. It accepts `guess`, `tol` and `exo_values`.
`linearize_steady_state` uses **zero innovations**, central differences
of the static equations and an implicit linear solve. Use independent
calibration inputs as parameters. Assignments inside `steady_state_model`
are recomputed on perturbation. Other top-level assignments stay fixed.
Inspect `lin.status` before using the sensitivities. Neither call executes
the command stream. Use `pm.dynare(path)` for that purpose.

For the [Dynare timing conventions](https://www.dynare.org/manual/the-model-file.html)
and an example with heterogeneous households, see the
[gradual payroll tax](dp_economy.md#what-if-the-tax-adjusts-gradually).

## Growth-model projection

```python
from puremacro.vfi import CollocationProblem, linearize_projection

kss = (.36 * .96)**(1 / (1 - .36))
problem = CollocationProblem(
    domain=(.5*kss, 1.5*kss), orders=6, method="euler", beta=.96,
    params={"alpha": .36, "delta": 1., "sigma": 1.},
    options={"tol": 1e-12, "max_iter": 500},
)
solution = problem.solve()
lin = linearize_projection(solution, problem, parameters=("alpha", "beta"))
result = lin.sensitivity()
assert result.valid, result.reasons
policy_derivative = solution.basis.evaluate(kss) @ result.jacobian
```

States are Chebyshev coefficients. Policy derivatives hold the evaluation
state, basis and domain fixed. Supported inputs are built-in one-dimensional
Euler growth equations, `beta`, and explicitly declared
`alpha`, `delta`, `sigma`/`gamma`, `z`/`A` parameters. A shadowed alias is
rejected. Bellman, custom callbacks, FEM and splines need another adapter or
explicit residual equations. Baseline physical clipping and continuation
outside the basis domain are rejected.

## Continuous Aiyagari

```python
from puremacro.vfi import solve_aiyagari_continuous, linearize_aiyagari

equilibrium = solve_aiyagari_continuous(
    beta=.95, n_a=30, N_k=60, n_z=3,
    xtol=1e-11, egm_tol=1e-11, tol_ge=1e-6,
)
lin = linearize_aiyagari(equilibrium, parameters=("alpha", "beta", "gamma", "delta"))
result = lin.sensitivity()
assert result.valid, result.reasons
print(result.to_frame().loc[["interest_rate"]])
```

Unknowns are consumption at household EGM nodes, histogram probabilities, and
the equilibrium interest rate, in that order. The equations combine the
Coleman fixed point, stationary transport with one equation replaced by mass
normalization, and capital-market clearing. Reshape blocks in row-major
order: asset index first, income state second.

The actual income chain is preserved, including custom chains. Supported
parameters are `alpha`, `beta`, `gamma`, `delta`; grids and income processes
remain fixed. The borrowing constraint uses a local active-set extension:
saving is identically zero at binding nodes while their consumption equation
enforces the budget. Stencils check binding sets, interpolation cells and
histogram lottery cells. An unresolved switch withholds ordinary derivatives.
Generic `continuous_stationary_equilibrium` outputs are unsupported.

There are `(n_a + N_k) * n_z + 1` states. This example has 271; the solver's
default grids exceed the default `max_states=1500` linearization budget.
Increasing this guard requires budgeting dense storage and cubic
factorization cost. Small example grids establish API behavior, not economic
grid accuracy or scalability to HANK.

## Diagnostics and scope

Positive `state_scale`, `parameter_scale`, `residual_scale` define coordinate
and equation units. Stencil steps are `step * coordinate_scale` (default
`step=1e-5`) and can shrink eight times. Singular values use
`diag(1/residual_scale) @ F_x @ diag(state_scale)`.
Supply corresponding scales when changing units; condition diagnostics
depend on those choices.

Defaults are `residual_tol=1e-7`, `derivative_tol=1e-3`, `singular_tol=1e-10`
and `condition_limit=1e10`. Failure reasons include `not_equilibrium`,
`regime_change`, `inconsistent_stencil`, `derivative_mismatch`, `singular`,
`ill_conditioned` and `linear_solve_failed`. Ineligible sensitivities
contain NaNs; linear solves refuse ineligible linearizations. No silent
regularization or equilibrium polishing occurs. Invalid inputs and
callback/domain exceptions raise directly; stencils require a two-sided
neighborhood in the declared coordinates.

Arrays are read-only snapshots. `snapshot_id` hashes numerical inputs,
matrices and scales, not source code. `branch_id` is a caller label, not
proof of branch discovery. Stencil checks and small residuals do not prove
smoothness, uniqueness, grid accuracy, statistical identification or valid
inference. Existing [specialized IFT APIs](vfi_analytic_gradients.md) retain
their behavior.

Results offer `summary`, `to_frame`/`to_dataframe`, `to_markdown`, `to_latex`,
`to_typst` and `plot(states=...)`. Plots never call `show` and require
at most 30 selected state rows.

Run `python -m puremacro.examples.equilibrium_linearization --output /tmp/equilibrium-derivatives`
for CSV/JSON records of growth-policy, aggregate-capital and interest-rate
sensitivities, plus a singular example. Tests compare independent model
re-solves across two growth calibrations and two income processes, including
the whole Aiyagari distribution and its zero total-mass derivative.

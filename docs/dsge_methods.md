> 🇬🇧 English · 🇪🇸 [Español](es/dsge_methods.md)

# Solve one Dynare model by three methods

[Download the notebook](tutorials/dsge_methods.ipynb) · [Dynamic model guide](dynamic_models.md)

How much should a household save when productivity is high? We can check the answer from three numerical methods against an exact policy. The same Dynare file supplies all the equations, parameters and innovation variances. A small PureMacro companion specifies what the household observes, what it chooses and where to approximate its policy.

## 1. Keep the Dynare file intact

Open the installed `tagged_growth.mod`. This model has log utility, full depreciation and persistent log productivity. Its `[static]` equation pins down long-run saving. During the transition, the household satisfies the `[dynamic]` Euler equation. For Dynare commands alone, use `pm.load(source).run()`. For the recursive exercise, pair that source with `projection_growth.pm`. The contents of the companion are shown below.

```text
use "tagged_growth.mod";
recursive;
    observe k(-1), a;
    choose k;
    equation resources = 1;
    identities technology, resources;
    expect Euler;
    innovation productivity, gaussian(e);
    domain k(-1)=[.08,.35];
    domain a=[-.15,.15];
    feasible c>0, k>0;
    initial k=.16;
end;
solve(method=projection, orders=[8,4], seed=perturbation2, tol=1e-9, strict=true);
```

The first dynamic equation carries the Dynare name `goods market`. The line `equation resources = 1;` assigns a short alias for this companion only. Indices count from one in the expanded dynamic equation list, excluding `[static]` rows. An untagged equation already has a name such as `equation_1`. Check indices after changing source order or macro definitions. The model's `technology` identity supplies output before `resources` computes consumption.

Run the three Python blocks in order. The second-order approximation supplies the starting policy for both global solvers. Each uses 45 collocation nodes and three Gauss–Hermite nodes.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro.dsge import audit_policy, read_recursive_mod

references = files("puremacro.dsge").joinpath("_references")
source = references.joinpath("tagged_growth.mod")
companion = references.joinpath("projection_growth.pm")
model = pm.load(source, companion=companion)
projection = model.solve(method="declared")
local = model.solve(method="perturbation", order=2)
iteration = model.solve(method="time_iteration", orders=(8, 4),
                        seed="perturbation2", tol=1e-9, strict=True)
print(projection.summary())
print(iteration.summary())
print(projection.history)
```

- **Perturbation** expands the policy around the deterministic steady state. The local rule takes inherited capital and today's observed productivity as inputs.
- **Time iteration** holds tomorrow's policy fixed while updating today's decision at each state. It repeats until the policy and residual checks pass.
- **Projection** solves for all nodal saving decisions jointly. Every Newton step accounts for how a change in saving affects tomorrow's capital and the interpolated continuation policy. A line search shortens steps when needed. A fresh audit checks residuals, feasibility and the integration domain.

Here projection took three Newton steps and time iteration took ten updates. Their costs per step differ. Compare elapsed times separately before selecting a faster method.

## 2. Check accuracy away from the fitted grid

The Euler equation and the resource constraint imply \(k_t=\alpha\beta\exp(a_t)k_{t-1}^{\alpha}\). Set \(\alpha=0.33\) and \(\beta=0.95\) as in the source. Evaluate the policies on a separate grid of 195 states, increasing integration order from three to five.

```python
k, a = np.meshgrid(np.linspace(.083, .344, 15), np.linspace(-.127, .146, 13))
points = np.column_stack([k.ravel(), a.ravel()])
exact = .33 * .95 * np.exp(points[:, 1]) * points[:, 0]**.33
audit_problem = read_recursive_mod(companion, quadrature_order=5)
for label, rule in [("local", local), ("time_iteration", iteration), ("projection", projection)]:
    report = audit_policy(audit_problem, rule, points, tol=1e-4)
    error = np.max(abs(rule(points)[:, 0] - exact))
    print(label, error, report.summary())
    if label != "local":
        assert report.passed and error < 2e-6
```

| Policy | Maximum saving error | Maximum absolute Euler residual |
| --- | ---: | ---: |
| Second-order perturbation | 0.0074611 | 0.13455 |
| Time iteration | 0.00000114 | 0.0000259 |
| Joint projection | 0.00000114 | 0.0000259 |

The projection node residual was below \(10^{-9}\). Between nodes the Euler residual reaches about \(2.59\times10^{-5}\). Try `model.solve(method="projection", orders=(5, 3))` and repeat the audit. How much does the saving error increase? A grid audit cannot certify uniqueness or accuracy everywhere. Gaussian innovations also have tails outside any finite rectangle.

## 3. Recognize a binding constraint

The second source describes a firm choosing capacity. Its companion `recursive_capacity.pm` declares `bounds k=[0,.3];` and `complementarity adjustment, k;`. PureMacro finds it next to the matching model automatically. Use piecewise linear interpolation near a kink.

```python
capacity = pm.load(references.joinpath("recursive_capacity.mod"))
bounded = capacity.solve(method="projection", basis="linear", orders=(8, 8),
                         seed="perturbation1", tol=1e-9, strict=True)
unconstrained = capacity.solve(method="perturbation", order=1)
state = [0., -.145]
print(unconstrained(state), bounded(state))
print(bounded.audit.max_residual, bounded.audit.max_kkt_residual)
assert unconstrained(state)[0] < 0
assert abs(bounded(state)[0]) < 1e-9
```

With no inherited capacity and low demand, the local rule prescribes roughly −0.0328. The constrained firm chooses zero. At the lower bound a positive expected adjustment residual is consistent with optimality. The maximum raw residual on the grid is 0.0944 while the maximum scaled complementarity residual is below \(10^{-9}\). At an upper bound the admissible sign reverses. Inside the interval the equation must hold with equality.

## Options and limits

- `model.solve()` retains the standard local Dynare solution. With a companion, `model.solve(method="declared")` and `solve_recursive_mod(companion)` use the companion's declaration. Omitting `solve(...)` there defaults to time iteration. A different method discards the previous method's settings. Explicit Python options override the same method's declaration.
- The companion accepts `method=perturbation` with `order=1` or `order=2`. Both global methods accept `orders`, `basis` (`chebyshev`, `linear` or `smolyak`), `quadrature_order`, `tol`, `max_iter` and `seed`. With Smolyak, use a single level. A seed of `perturbation1` or `perturbation2` projects **only the starting values** onto the stated control bounds. An explicit Python `initial_policy` overrides the declared seed and constant values.
- Use `strict=true` to raise on solver failure. Without strict checking, inspect `converged` and `audit` for global results. The dense projection solver defaults to 512 nodes and supports at most 1,024 scalar policy values. Its Jacobian combines finite differences of the model equations with interpolation weights.
- The [recursive companion guide](dsge_recursive_mod.md) details the supported stationary subset, information structure and timing. The companion is a PureMacro extension. Keep it separate from the original Dynare file.

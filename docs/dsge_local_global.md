> 🇬🇧 English · 🇪🇸 [Español](es/dsge_local_global.md)

# A. When does a local policy need a global solution?

[Download the notebook](tutorials/dsge_local_global.ipynb) · [Dynamic model guide](dynamic_models.md)

A local approximation may work well close to a steady state. Farther away,
it can miss curvature or prescribe an infeasible choice. Here we use the
local decision rule to start time iteration and measure both policies on
states chosen independently of the solver. We first study saving in a model
with an exact solution. Then we find when a firm shuts down productive capacity.

Run all Python blocks in order. The two installed examples pair a Dynare
`.mod` with a [recursive companion](dsge_recursive_mod.md). Each companion
names the inherited stocks, current observations, controls and equilibrium
conditions. The local and global solvers use the same calibrated equations.

## 1. Measure saving errors away from the steady state

The household has log utility and capital depreciates fully. Output is
\(y_t=\exp(a_t)k_{t-1}^{\alpha}\), with \(\alpha=0.33\) and discount
factor \(\beta=0.95\). Log productivity follows an AR(1) with persistence
0.5 and innovation standard deviation 0.02. Households know current
productivity before saving. The exact policy is \(k_t=\alpha\beta y_t\).

Use Chebyshev degrees 8 and 4, giving 9 by 5 nodes. Check the result
on 195 separate states. The solver integrates over three Gauss–Hermite nodes. The audit
uses five nodes for all three policies. `local_order=2` selects the quadratic
policy as the initial condition and retains the first-order comparison.

```python
from importlib.resources import files
import numpy as np
from puremacro.dsge import solve_local_global, solve_recursive_mod

examples = files("puremacro.dsge").joinpath("_references")
source = examples.joinpath("recursive_growth.pm")
k, a = np.meshgrid(np.linspace(.083, .344, 15), np.linspace(-.127, .146, 13))
points = np.column_stack((k.ravel(), a.ravel()))
result = solve_local_global(
    source, points=points, local_order=2, orders=(8, 4), tol=1e-8,
    quadrature_order=3, audit_quadrature_order=5, audit_tol=1e-4, strict=True,
)
print(result.summary())
print(result.local_policy.to_frame())
```

**Check the timing.** The slope of saving with respect to current productivity
is approximately 0.177058. Dynare’s lagged productivity coefficient is about
0.088529. Using that coefficient directly on today’s observation would halve
the response. `local_policy.to_frame()` reports slopes in the companion’s
`observe` order. `local_solution.decision_rules()` preserves the lagged-state
and innovation representation.

Check saving in levels against the exact solution. Then repeat time iteration
from the companion’s constant starting value of 0.16.

```python
exact = .33 * .95 * np.exp(points[:, 1]) * points[:, 0]**.33
for name, policy in [
    ("linear", result.first_order_policy),
    ("quadratic", result.local_policy),
    ("global", result.global_solution),
]:
    print(name, np.max(np.abs(policy(points)[:, 0] - exact)))
assert result.passed
assert result.global_audit.max_kkt_residual < 1e-4

cold = solve_recursive_mod(source, orders=(8, 4), tol=1e-8, strict=True)
print(cold.iterations, result.global_solution.iterations)
np.testing.assert_allclose(cold(points), result.global_solution(points), atol=1e-7, rtol=0)
```

| Policy | Maximum absolute saving error | Maximum absolute Euler residual |
|---|---:|---:|
| First order | 0.0155085 | 0.313163 |
| Second order | 0.0074611 | 0.134549 |
| Global | 0.00000114 | 0.0000259 |

The second-order start took **7 time iterations**, compared with 15 from the
constant start in this calibration. Computing the perturbation itself takes
time. These counts measure time iterations only. The two global policies
agreed within \(10^{-7}\) on the check states.

**Try changing persistence.** Set `params={"rho": .3}` in the two solver
calls. The exact saving share remains \(\alpha\beta\) because future output
cancels from the Euler equation. The lagged loading changes while the slope
with respect to observed productivity stays fixed. Raising persistence instead
can cause future states to leave the declared domain.

## 2. Find when a capacity constraint binds

A firm starts with \(k_{t-1}\), observes a demand deviation \(a_t\), then
chooses capacity \(0\le k_t\le 0.3\). It minimizes the expected discounted
sum of tracking and adjustment costs,

\[
\frac{1}{2}(k_t-\bar k-a_t)^2+
\frac{\gamma}{2}(k_t-k_{t-1})^2 .
\]

Adjustment costs make tomorrow’s optimal choice relevant today. With
\(\bar k=0.05\), \(\gamma=1.2\) and \(\beta=0.94\), the interior equation is

\[
F_t=k_t-\bar k-a_t+\gamma(k_t-k_{t-1})
-\beta\gamma E_t[k_{t+1}-k_t]=0.
\]

The Dynare source gives that equality. The companion pairs it with a box
constraint. At the lower bound \(F_t\geq 0\), at the upper bound \(F_t\leq 0\).
In particular a positive residual at zero capacity can be optimal.

```text
observe k(-1), a;
choose k;
expect adjustment;
innovation demand, gaussian(e);
bounds k=[0,.3];
complementarity adjustment, k;
```

The unconstrained solution recommends negative capacity in a slump.
`project_bounds=True` projects the **starting values only** onto the feasible
interval. Time iteration then solves the constrained problem. The local
comparison preserves the original negative choices. Piecewise linear
interpolation helps represent the change in slope near the floor.

Each axis has one more node than the specified order. Compare 180 nodes
with 2,244 nodes using the same 2,091 test states for both grids. Set `audit_tol=.003`, one
percent of the width of the capacity interval, for this exercise. This is a
tolerance on the complementarity residual. It gives no direct bound on the
policy error.

```python
capacity = examples.joinpath("recursive_capacity.pm")
k, a = np.meshgrid(np.linspace(.0001, .299, 41), np.linspace(-.149, .148, 51))
check = np.column_stack((k.ravel(), a.ravel()))

def capacity_solve(orders):
    return solve_local_global(
        capacity, points=check, orders=orders, basis="linear",
        project_bounds=True, quadrature_order=3, audit_quadrature_order=5,
        tol=1e-7, audit_tol=.003,
    )

coarse = capacity_solve((9, 17))
fine = capacity_solve((33, 65))
for run in [coarse, fine]:
    print(run.summary())
    diag = run.global_audit.diagnostics
    worst = diag.max_kkt_residual.idxmax()
    print(run.global_audit.points.loc[worst].to_dict(), diag.max_kkt_residual[worst])

assert coarse.global_solution.converged and not coarse.passed
assert fine.passed
print(fine.local_policy([0., -.15]), fine.global_solution([0., -.15]))
```

| Capacity × demand nodes | Node convergence | Worst complementarity residual | Failed test states |
|---|---|---:|---:|
| 10 × 18 | Yes | 0.006228 | 23 |
| 34 × 66 | Yes | 0.001849 | 0 |

Both grids converge. Only the finer grid meets the stated test. At zero
inherited capacity and \(a_t=-0.15\), the local rule gives −0.03496 and
the constrained solution chooses zero. The largest absolute raw equation
residual for the finer grid is about 0.095. The complementarity residual
measures the appropriate optimality condition at the floor.

![Local and global capacity policies, with a close-up around the shutdown threshold](assets/local_global_capacity.svg)

*With no inherited capacity, a sufficiently large demand decline shuts the
firm down. The coarse grid smooths the transition near the floor. The right
panel magnifies the same policies around the threshold.*

Recreate the comparison for a different inherited capacity by replacing
`np.zeros_like(demand)` with `np.full_like(demand, .04)`.

```python
import matplotlib.pyplot as plt

demand = np.linspace(-.15, .035, 251)
states = np.column_stack((np.zeros_like(demand), demand))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
for ax in axes:
    ax.axhline(0, color="#8b939a", linewidth=1)
    for policy, label, color, style in [
        (fine.local_policy, "Local", "#953e54", "--"),
        (coarse.global_solution, "Global 10 × 18", "#b57317", "-."),
        (fine.global_solution, "Global 34 × 66", "#006c79", "-"),
    ]:
        ax.plot(demand, policy(states)[:, 0], style, color=color, label=label, linewidth=2)
    ax.set_xlabel("Demand shock")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
axes[0].set_ylabel("Chosen capacity")
axes[0].set_title("Zero inherited capacity", loc="left")
axes[0].set_xticks([-.15, -.11, -.07, -.03, .01])
axes[0].legend(frameon=False, fontsize=9)
axes[1].set_title("Near the shutdown threshold", loc="left")
axes[1].set(xlim=(-.081, -.063), ylim=(-.00065, .002))
axes[1].set_xticks([-.08, -.076, -.072, -.068, -.064])
plt.show()
```

## 3. Apply the workflow to your model

- Keep the [recursive companion](dsge_recursive_mod.md) restrictions. Supply
  a verified `steady_state_model` or a starting guess via `initval`, a lagged
  endogenous variable and a determinate local solution. Ordinary source
  commands such as `stoch_simul` remain unused. `params` follows `read_mod`.
- Supply test points as rows of a numeric array in `observe` order. A DataFrame
  must have matching column names in the same order. Use off-grid points,
  domain edges, adverse shocks and states around possible switches.
- Inspect `global_solution.history` and `global_solution.audit` for node
  convergence. Read `global_audit.diagnostics` for per-state tests, including
  feasibility and future probability outside the domain. Audits count any
  exit as failure. They extrapolate for diagnostics only, retaining the
  returned policy’s extrapolation setting. Finite Gaussian quadrature checks
  only the chosen nodes. Widen domains and vary quadrature separately.
- `result.passed` requires global convergence, node domain closure and a
  passing independent global audit. `strict=True` raises when these fail. A
  failed local audit remains visible. By default an infeasible local seed
  raises. Projection cannot repair a violation such as negative consumption.
- For a command-line check, put the states in `points.csv` with headers
  `k(-1),a` for the growth example. From the source root run

```bash
puremacro-dynare local-global puremacro/dsge/_references/recursive_growth.pm --points points.csv --orders 8,4 --order 2 --audit-quadrature 5 --format json
```

### How PureMacro changes coordinates

Let \(v\) collect lagged-state deviations and current innovations in the local
rule. If \(S\) maps these inputs to the observed states at first order and
\(C\) maps them to the controls, the new slope \(A\) must satisfy \(AS=C\).
PureMacro checks that \(S\) has full row rank and the reconstructed response
agrees. At second order it subtracts curvature already embedded in the
observations before transforming the control Hessian. It also preserves the
additive risk correction in `local_policy.risk_adjustment`. Inspect
`local_policy.observation_condition` if variables have very different scales.

The local comparison evaluates Taylor polynomials at given levels.
It does not simulate pruned paths. Orders one and two are supported.
A singular information map or an inconsistent transformation raises an
error. A successful audit covers the supplied states and quadrature rule.
It cannot establish uniqueness or accuracy on the entire state space.

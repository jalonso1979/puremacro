> 🇬🇧 English · 🇪🇸 [Español](es/dsge_adaptive.md)

# 6. When should a firm shut down?

[Download the notebook](tutorials/dsge_adaptive.ipynb) · [Dynamic model guide](dynamic_models.md)

A firm pays to adjust capacity. A slump can make the unconstrained optimum negative. We will find the shutdown region, then check how well two global methods locate it.

## Read the two files together

```python
from importlib.resources import files
import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm
from puremacro import dsge

source = files("puremacro.dsge").joinpath("_references/recursive_capacity.pm")
print(source.with_suffix(".mod").read_text())
print(source.read_text())
model = pm.load(source)
```

The Dynare file defines demand \(a_t=\rho a_{t-1}+e_t\) and the following marginal cost of capacity after accounting for tomorrow’s adjustment.

\[
F_t=k_t-\bar k-a_t+\gamma(k_t-k_{t-1})
-\beta\gamma E_t(k_{t+1}-k_t).
\]

The companion assigns the equation named `adjustment` to the control \(0\le k_t\le0.3\). The firm observes inherited capacity and current demand. In the interior \(F_t=0\). At zero capacity, \(F_t\ge0\) is consistent with optimality because increasing capacity would raise cost. At the upper bound the sign reverses. These are the Karush–Kuhn–Tucker (KKT) conditions. A large equation residual can be legitimate at shutdown.

## Choose a test before solving

Reserve 2,091 states for a final check. Use three quadrature nodes during solution and five to check the expectation. Fix a tolerance of 0.003 in the units of the optimality test. A separate tolerance governs iteration at the nodes.

```python
k, a = np.meshgrid(np.linspace(.0001, .299, 41), np.linspace(-.149, .148, 51))
points = np.column_stack([k.ravel(), a.ravel()])

def fit(method, *, strategy="auto", tolerance=.003, q=3, check_q=5):
    return model.compare(
        points=points, adaptive=True, method=method, sparse_strategy=strategy,
        audit_tol=tolerance, quadrature_order=q, audit_quadrature_order=check_q,
        tol=1e-7, max_nodes=190, batch_size=10,
    )

mesh = fit("simplicial")
print(mesh.summary())
print(mesh.refinement.history.to_string(index=False))
mesh.refinement.plot()
plt.show()
```

In two dimensions the simplicial method forms triangles, interpolates linearly and checks edge midpoints and centers. Imagine a triangle spanning firms that close and firms that operate. A single plane smooths over the corner in the policy. Adding nodes there lets the planes meet closer to the economic boundary.

## Find a failure that the solver cannot see

A sparse grid combines piecewise linear functions at different resolutions along each axis. The original `frontier` strategy probes only points whose immediate predecessors already belong to the grid. A change in capacity may show up only when both demand and inherited capacity vary. The next eligible points can all look accurate while this interaction goes undetected.

```python
frontier = fit("sparse", strategy="frontier")
print(frontier.refinement.history.to_string(index=False))
print(frontier.refinement.probes.passed, frontier.refinement.audit.passed)
```

The 22-node rule passes its internal checks and fails at 149 reserved states. The maximum KKT error reaches 0.0129. To discover missing interactions, the default multidimensional method also checks children whose predecessors are missing. In two and three dimensions it looks ahead one additional level. A high residual can trigger the insertion of a whole chain of missing predecessors. Every insertion counts against the budget.

## Interpolate across the shutdown boundary

The policy itself has a corner at zero. With fixed bounds the multidimensional sparse solver works with a signed coordinate \(z\). The box projection defines the actual control at every date, including future dates inside the expectation. Solve the following system with \(m>0\).

\[
k_t=\min(0.3,\max(0,z_t)),\qquad F_t + m(z_t-k_t)=0.
\]

If \(z_t<0\), the firm closes and \(F_t=-m z_t>0\). In the interior \(k_t=z_t\), so \(F_t=0\). Try the same argument at the upper bound. All positive scales give the same economic conditions, although interpolation error can change. The first solve uses the declared equation scale. For refinement PureMacro estimates the median positive slope of expected marginal cost with respect to the control at interior nodes. It keeps the original scale if no usable slope exists.

```python
sparse = fit("sparse")
print(sparse.refinement.history.to_string(index=False))
rules = [("frontier", frontier), ("sparse", sparse), ("simplicial", mesh)]
for label, result in rules:
    r = result.refinement
    print(label, r.summary())
    print((~r.audit.diagnostics.passed).sum(), "/", len(points))
```

All three runs start at 17 nodes. The improved sparse rule reaches 27 nodes and a maximum KKT violation of 0.00133. The triangulation ends at 38 nodes and about 0.00290. Both pass every reserved state when checked against the original equation and feasibility conditions. Node counts alone do not measure computing time.

## Exercise — predict the reopening date

Demand falls by 0.14 from the steady state. Which approximations agree on whether the firm operates? How far apart are their quantities once it reopens?

```python
demand = np.linspace(-.15, -.08, 301)
states = np.column_stack([np.full_like(demand, .05), demand])
fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
for label, solution in rules:
    paths = dsge.simulate_local_global(solution, [-.14, 0, 0])
    print(label, solution.refinement.accepted, paths.levels.round(6))
    ax.plot(demand, solution.global_solution(states)[:, 0], label=label)
ax.axvline(-.14, color="black", ls="--", lw=1)
ax.set(xlabel="Demand on impact", ylabel="Chosen capacity")
ax.legend()
plt.show()
```

The linear rule proposes −0.00967 units on impact. The original sparse rule keeps the firm open at roughly 0.00253. Both accepted rules shut it at date 0. At date 1 the improved sparse rule reopens at 0.00214 and the simplicial rule at 0.00320. They agree on the date but differ by about 0.00106 units. A tolerance on marginal costs gives no direct bound on this quantity difference.

## Exercise — tighten the test

Set a stricter tolerance of 0.0005. Change the quadrature rule as well. How do the number of policy nodes and the number of integration nodes interact?

```python
for q, check_q in [(3, 5), (5, 7)]:
    refined = fit("sparse", tolerance=.0005, q=q, check_q=check_q)
    report = refined.refinement
    print(q, check_q, report.summary(), (~report.audit.diagnostics.passed).sum())
```

The three-point solve uses 47 policy nodes and misses four checks. With five integration points the policy uses 38 nodes and passes the seven-point audit on this sample. Both integration and interpolation changed. For a research claim use fresh states after tuning, increase the order further and track the quantities you care about. [Chapter 12](dsge_paths.md) studies a sequence of shocks.

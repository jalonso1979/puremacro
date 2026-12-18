> 🇬🇧 English · 🇪🇸 [Español](es/dsge_adaptive.md)

# 6. When should a firm shut down?

[Download the notebook](tutorials/dsge_adaptive.ipynb) · [Dynamic model guide](dynamic_models.md)

A firm pays to adjust capacity. A slump can make the unconstrained optimum negative. We will find the shutdown region, then check whether two different global approximations find it at the same cost in accuracy.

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

def fit(method):
    return model.compare(
        points=points, adaptive=True, method=method, audit_tol=.003,
        audit_quadrature_order=5, tol=1e-7, max_nodes=190, batch_size=10,
    )

mesh = fit("simplicial")
print(mesh.summary())
print(mesh.refinement.history.to_string(index=False))
mesh.refinement.plot()
plt.show()
```

In two dimensions the simplicial method forms triangles, interpolates linearly and checks edge midpoints and centers. It adds nodes where those checks fail. Imagine a triangle spanning firms that close and firms that operate. A single plane smooths over the corner in the policy. Adding nodes there lets the planes meet closer to the economic boundary.

## Can an even smaller grid do the job?

```python
sparse = fit("sparse")
for result in [mesh, sparse]:
    r = result.refinement
    print(r.summary())
    print(r.history.iloc[-1][["nodes", "failed_probes"]])
    print((~r.audit.diagnostics.passed).sum(), "/", len(points))
```

The sparse alternative combines hierarchical piecewise-linear basis functions. It probes the next finer levels. With this calibration the two runs start at 17 nodes. The triangulation ends at 38 and passes all 2,091 tests. The sparse grid stops at 22 with no failing internal probes, yet fails at 149 reserved states. Its maximum KKT error is about 0.0129. The number of nodes alone measures neither elapsed time nor reliability.

## Exercise — predict the reopening date

Demand falls by 0.14 on impact from the deterministic steady state. Compare the first three dates and explain what would go wrong if you reported the sparse solution.

```python
for solution in [mesh, sparse]:
    paths = dsge.simulate_local_global(solution, [-.14, 0, 0])
    print(solution.refinement.accepted, paths.levels.round(6))
```

The linear rule proposes −0.00967 units on impact. The accepted global rule shuts the firm at date 0 and reopens at date 1 with 0.00320 units. The sparse approximation keeps it open at roughly 0.00253 on impact. Here the failed check matters for the extensive margin. For a research application, vary the domain and quadrature, use a fresh test set after tuning and compare the dates again. [Chapter 12](dsge_paths.md) does this for a sequence of shocks.

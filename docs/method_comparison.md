> 🇬🇧 English · 🇪🇸 [Español](es/method_comparison.md)

# How much does the solution method change saving?

[Download the notebook](tutorials/method_comparison.ipynb) · [Dynamic models](dynamic_models.md)

Two algorithms agree on next period's assets at every grid point. Can both still give a poor approximation to continuous saving? First compare perturbation orders in a Dynare file. Then solve a nonlinear model globally and a household problem on a finite asset grid. Run the cells in order. All inputs are model equations, declared probabilities and numerical evaluation points.

## 1. Use a Dynare file directly

For each method we evaluate the residual \(R_j(s_i)\) of each equation \(j\) at each point \(s_i\). The largest absolute residual is \(\max_{i,j} |R_j(s_i)|\). A solver can converge at its own nodes and still miss the tolerance on these points.

Load `tagged_growth.mod` without editing it. The file uses `[static]` for a long-run saving condition and `[dynamic]` for the Euler equation. The comparison solves the loaded equations at one calibration. Use `economy.run()` separately to execute the file's command sequence.

For perturbation methods alone, supply a matrix of **lagged state levels followed by current innovations**. Use declaration order within each group. A DataFrame also checks the column labels. The first row below has inherited capital 0.13, lagged log productivity 0.01 and innovation 0.02. These are test coordinates in model units.

```python
from importlib.resources import files
import numpy as np
import pandas as pd
import puremacro as pm

refs = files("puremacro.dsge").joinpath("_references")
examples = files("puremacro.dp").joinpath("_examples")
economy = pm.load(refs.joinpath("tagged_growth.mod"))
points = pd.DataFrame({
    "k(-1)": [.13, .20],
    "a(-1)": [.01, .02],
    "e": [.02, -.03],
})
local = ("perturbation1", "perturbation2")
direct = economy.compare_methods(methods=(*local, "perturbation3"), points=points, audit_tol=.001)
print(direct.to_frame().to_string())
print(direct.differences)
assert direct.to_frame().passed.tolist() == [False, True, True]
```

All three orders solve successfully. At the two points, the largest absolute residual falls from about 0.00642 at first order to 0.000943 at second order and 0.000166 at third order. The production equation at row zero accounts for each maximum. The 0.001 threshold is in source equation units. Rescaling equations can change this test.

`direct.policies` contains endogenous levels. `direct.residuals` evaluates the original dynamic equations, integrating tomorrow's nonlinear residual over Gaussian innovations with today's innovation held fixed. Use `quadrature_order` to vary the number of Gauss–Hermite nodes per independent shock direction. The default is three. Tensor quadrature has a 10,000-node limit. Inspect `direct.metadata["covariance"]` because a model without declared shock scales can use the identity matrix. These are direct Taylor evaluations at each point.

## 2. Compare local and global policies

Keep the **same Dynare file** and attach a [recursive companion](dsge_recursive_mod.md). The companion specifies what households observe, their choice and the approximation domain. It refers to the goods market by equation number, so the original label can keep its space. Check the source hash to verify that the model file is identical.

Requesting `time_iteration` or `projection` puts **all** methods into the companion's `observe` coordinates. This comparison supports first- and second-order perturbation. Log productivity today equals half its lag plus today's innovation. Translate the two points, then check whether the local saving predictions match the direct calculation.

```python
growth = pm.load(refs.joinpath("tagged_growth.mod"),
                 companion=refs.joinpath("projection_growth.pm"))
assert growth.source_hashes["model"] == direct.metadata["source_hashes"]["model"]
observed = pd.DataFrame({
    "k(-1)": points["k(-1)"],
    "a": .5 * points["a(-1)"] + points["e"],
})
global_methods = ("time_iteration", "projection")
report = growth.compare_methods(
    methods=(*local, *global_methods), points=observed,
    audit_tol=1e-4,
)
assert report.metadata["initial_policy"] == "clipped perturbation2"
assert all(report.metadata["options"][m]["orders"] == [8, 4] for m in global_methods)
print(report.to_frame().to_string())
print(report.differences)
for m in local:
    np.testing.assert_allclose(report.policies[m].k, direct.policies[m].k, atol=1e-10, rtol=0)

exact = .33 * .95 * np.exp(observed.a) * observed["k(-1)"] ** .33
errors = {m: (p.k - exact).abs().max() for m, p in report.policies.items()}
print(errors)
assert all(errors[m] < 2e-6 for m in global_methods)
```

With log utility and full depreciation, optimal saving equals 31.35% of output. At these points the largest absolute saving errors are about 0.00201 for first order, 0.000296 for second order and below 0.000001 for each global solution. Starting from the quadratic policy on a 9 by 5 grid, time iteration took 10 iterations and joint projection took 3 Newton steps in the reference run.

The companion reconstructs production and consumption from the chosen saving. Its audit checks the remaining expected equations, including complementarity for declared bounds, feasibility and domain exits. Here `max_residual` measures a scaled Euler error. Compare rows **within** a report. The direct report above checks a different collection of equations.

Omit `points` for the default interior and boundary checks. Both global methods inherit any declared grid orders, basis, tolerance, iteration limit and perturbation seed. Explicit numerical settings in `options` override them per method. Without a declared seed, both start from the companion's initial values or, if absent, a first-order rule clipped to its bounds. The local rules themselves remain unconstrained.

## 3. Examine the cost of a finite choice grid

In `bellman_saving.mod` the household chooses consumption and saves the rest. The income process has two states and the asset grid has 121 nodes. Value function iteration (VFI) and policy iteration can choose only those nodes. First check the Bellman equation and the gain from selecting the best available action in each of the 242 cells.

Adding the endogenous grid method (EGM) switches the common check to the **continuous Euler condition**. This comparison requires a stationary one-asset saving problem with an EGM-compatible budget and utility. The normalized residual measures discounted expected marginal utility from saving relative to current marginal utility, minus one. It removes permitted slack at both asset bounds. The upper endpoint acts as a saving cap.

```python
saving = pm.load(examples.joinpath("bellman_saving.mod"))
grid = ("vfi", "policy_iteration")
discrete = saving.compare_methods(methods=grid, audit_tol=1e-8, strict=True)
print(discrete.to_frame().to_string())
assert discrete.differences.max_abs.max() == 0

continuous = saving.compare_methods(methods=(*grid, "egm"), audit_tol=.001)
results = continuous.to_frame()
print(results.to_string())
i = int(results.loc["vfi", "worst_point"])
print(continuous.points.iloc[i])
for m, policy in continuous.policies.items():
    print(m, policy.iloc[i].to_dict())
assert results.converged.all()
assert results.passed.tolist() == [False, False, True]
```

Both discrete methods solve the finite Bellman problem to better than `1e-8`. At assets 8.45 and income 1.30 they choose saving of about 8.235. EGM can choose 8.352 between neighboring nodes. The maximum normalized Euler error is about 0.269 for each grid policy and 0.000164 for EGM. All three solvers converged. Only EGM meets the continuous accuracy target of 0.001 here.

```python
import matplotlib.pyplot as plt

high = continuous.points.z == 1.3
fig, ax = plt.subplots(figsize=(7, 3))
for m, style in [("vfi", "o"), ("egm", "-")]:
    policy = continuous.policies[m]
    ax.plot(continuous.points.a[high], policy.loc[high, "c"], style,
            label=m, markersize=3)
ax.set(xlabel="a", ylabel="c", title="z = 1.30")
ax.legend()
fig.tight_layout()
plt.show()
```

**Try a finer grid.** Reload the same file with `params={"nodes": 241}` and repeat both checks. How do the largest Euler error and its location change? A small Bellman error establishes accuracy for the available actions. The exercise asks whether those actions approximate the choices in the economic model.

## 4. Keep the evidence

`solve_seconds` measures a single wall-clock run, including any initialization needed by that method. It excludes shared preparation and the independent audit. Iteration counts depend on the algorithm. DP comparisons use NumPy and skip the stationary distribution. They require a stationary fixed-price problem without aggregate risk, conditional draws or taste shocks.

`differences` records the largest absolute policy difference for every pair of completed, evaluated solutions, separately in each variable's original units. Its `point` is a zero-based row of `points`. A failed tolerance check retains the policy for inspection. A failed solve leaves its reason in `detail` and contributes no pairwise gap. Use `strict=True` to raise after all attempts. The exception's `report` retains the evidence.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import json

with TemporaryDirectory() as folder:
    path = continuous.export(Path(folder) / "saving.json")
    saved = json.loads(path.read_text(encoding="utf8"))
    assert saved["metadata"]["source_hashes"] == saving.source_hashes
    print(saved["metadata"]["metric"], saved["passed"])
```

Supply a new permanent file path to keep the JSON. It includes source hashes, calibration, settings, coordinates, measurements and errors. The native solver objects remain available in `report.solutions` during the session.

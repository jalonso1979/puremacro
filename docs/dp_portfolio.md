> 🇬🇧 English · 🇪🇸 [Español](es/dp_portfolio.md)

# B. Can a household rebalance two assets accurately?

[Download the notebook](tutorials/dp_portfolio.ipynb) · [Dynamic model guide](dynamic_models.md)

A household can hold liquid bonds and a higher-return illiquid asset. Moving money into or out of the second account costs resources. Near zero liquid wealth a small error in the saving rule can be expensive. Here we solve the stationary two-asset problem with the endogenous grid method (EGM) and ask if the policy is accurate between the grid nodes.

```python
from importlib.resources import files
import numpy as np
import matplotlib.pyplot as plt
from puremacro import dp

source = files("puremacro.dp").joinpath("_examples/portfolio.mod")
print(source.read_text())
```

## Reconstruct the budget at both dates

Write \(R_i=1+r_i\). The deposit \(d=a'-R_a a\) excludes interest. The adjustment cost \(\chi(d,a)\) in the file rises with the magnitude of the deposit. Each extra unit saved in the illiquid account costs \(1+\chi_d\) units of consumption. The liquid account costs one.

\[
c=R_a a+R_b b+wz-a'-b'-\chi(d,a),\qquad
M'=\beta(c/c')^\gamma .
\]

Interpolate only the two asset decisions. For every possible next productivity state evaluate both decisions again at the chosen portfolio, then rebuild consumption. The marginal gaps are

\[
G_b=1-E[M'R_b],\qquad
G_a=1+\chi_d-E\left[M'\left(R_a(1+\chi_d')+\frac{\chi_1\chi'}{a'+\bar a}\right)\right].
\]

The last term reflects the lower cost of making tomorrow’s deposit with a larger inherited account. Each gap should be zero at an interior choice. At the borrowing limit a positive gap is valid because reducing the holding is infeasible. A hit on an artificial upper grid boundary needs a separate domain check.

## Can the solver converge to an inaccurate policy?

Fix the test before choosing a method. Reserve 323 wealth pairs in each of two income states and require a maximum violation of 0.01. First reproduce a plausible mistake. Split the intervals containing the worst current cell centers for four rounds.

```python
pairs = np.stack(np.meshgrid(np.linspace(.1, 38, 19),
                             np.linspace(.05, 9.95, 17)), axis=-1).reshape(-1, 2)
old = dp.refine_portfolio(source, pairs, strategy="midpoint", max_rounds=4)
print(old.history[["cells", "iterations", "midpoint_worst"]])
row = old.audit.loc[old.audit.violation.idxmax()]
print(row[["illiquid", "liquid", "next_liquid", "gap_liquid", "gap_illiquid"]])
assert old.solution.raw.converged and not old.accepted
```

The largest midpoint error falls from 0.0717 to 0.0197, then rises to 0.0269. The worst reserved state has little liquid wealth. The household buys about 0.0347 units of bonds. Its marginal cost exceeds the discounted benefit by 0.0263 units of consumption. This choice is interior, so the positive gap violates optimality.

## Which interval needs another node?

An Euler error at today's portfolio can come from the interpolation at tomorrow's choice. The adaptive method checks the nodes and, within each interval, the fractions 1%, 25%, 50%, 75% and 99%. Crossing these samples on both axes includes edges and corners. Each error can direct a split in today's interval or tomorrow's. The latter receives more weight near its center, where linear interpolation is most sensitive to curvature. This weight affects the ranking only. Acceptance always uses the unweighted violations.

Keep the original asset limits and the four-round budget. At the upper liquid grid point, would the household like to buy even more bonds?

```python
fixed = dp.refine_portfolio(source, pairs, max_rounds=4)
edge = dp.audit_portfolio(fixed.solution, [[0, 10]])
print(edge[["productivity", "next_liquid", "gap_liquid", "upper_grid"]])
```

At high income the household reaches 10 and the liquid gap is about −0.0192. An extra bond would offer a larger discounted benefit than its cost. Refining intervals or tightening the iteration tolerance leaves the same numerical ceiling in place.

## Extend the domain and verify the result

Request two extra nodes above each original maximum, spaced by that axis's final interval. This keeps the original nodes, borrowing limits, preferences and prices. All new grid cells enter the internal checks and the computational budget. The original reserved pairs remain unchanged. The default limit is now twelve rounds. Compare the fourth adaptive round at both domain sizes before interpreting the final round.

```python
r = dp.refine_portfolio(source, pairs, guard_nodes=2, audit_tol=.01, strict=True)
print(fixed.history.iloc[3][["cells", "worst", "top_mass"]])
print(r.history.to_string(index=False))
print(r.solution.aggregates, r.audit.violation.max())
print(r.audit[["on_grid", "tested_probe", "upper_grid"]].sum())
print(dp.audit_portfolio(r.solution, [[0, 10]])[["productivity", "next_liquid"]])
assert r.accepted and not r.audit[["on_grid", "tested_probe", "upper_grid"]].any().any()
```

The high-income choice at the old ceiling is about 10.029. Ten rounds yield 29 nodes per axis and 1,682 wealth and income states. The largest midpoint gap is 0.00538. Across all 57,122 final internal checks the maximum is 0.00959. The 646 reserved rows pass with a maximum of 0.00477. The overlap flags confirm that none coincided with final nodes or earlier probe pairs.

```python
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
h = r.history
ax[0].semilogy(h.cells, h.worst, "o-", label="All probes")
ax[0].semilogy(h.cells, h.midpoint_worst, "s-", label="Centers")
ax[0].axhline(.01, color="black", ls="--", label="Tolerance")
ax[0].set(xlabel="Asset and income states", ylabel="Maximum violation")
ax[0].legend()
low = r.audit.query("productivity == .5")
im = ax[1].scatter(low.illiquid, low.liquid, c=low.violation, marker="s", cmap="magma")
ax[1].set(xlabel="Illiquid assets", ylabel="Liquid bonds", title="Low income, reserved states")
fig.colorbar(im, ax=ax[1])
plt.show()
```

## Exercise — test the policy close to the borrowing limits

Does the result survive a fresh test that concentrates many households near each lower bound? Draw 12,000 portfolios on the original rectangle. Rescale each asset in turn to cover the bottom 1% of its range. Evaluate the identical policy on all three sets.

```python
x = np.random.default_rng(117).uniform([0, 0], [40, 10], (12000, 2))
for test in (x, x / [1, 100], x / [100, 1]):
    checks = dp.audit_portfolio(r.solution, test)
    print(len(checks), checks.violation.max(), checks.upper_grid.sum())
    assert checks.violation.max() <= .01
```

The worst gap across these 72,000 evaluations is about 0.00867. Mean consumption moves from 0.8914 in the failed experiment to 0.8847 in the accepted one. The last value of `top_mass` measures stationary mass on either upper grid edge, about 1.2 billionths here. When studying another calibration inspect this mass, enlarge the grid again and test the sensitivity of the particular aggregate you plan to report. Passing a finite set of Euler checks alone gives no uniform error bound or welfare guarantee.

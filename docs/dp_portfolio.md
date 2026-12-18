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

## Refine where the marginal gaps are large

```python
pairs = np.stack(np.meshgrid(np.linspace(.1, 38, 19),
                             np.linspace(.05, 9.95, 17)), axis=-1).reshape(-1, 2)
r = dp.refine_portfolio(source, pairs, audit_tol=.01)
print(r.history.to_string(index=False))
print(r.solution.aggregates, r.accepted)
print(r.audit.nlargest(3, "violation").to_string(index=False))
print(r.audit[["on_grid", "tested_midpoint", "upper_grid"]].sum())
```

The internal check ranks cell centers by the worst violation across income states. Splitting an interval adds an entire row or column. The budget counts each asset pair once per income state. The final audit covers 323 additional pairs in each of two states. The overlap flags identify exact matches with final nodes or tested centers.

```python
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
h = r.history
ax[0].plot(h.cells, h.worst, "o-", label="Maximum")
ax[0].plot(h.cells, h.p95, "s-", label="p95")
ax[0].axhline(.01, color="black", ls="--")
ax[0].set(xlabel="Asset and income states", ylabel="Euler violation")
ax[0].legend()
low = r.audit.query("productivity == .5")
im = ax[1].scatter(low.illiquid, low.liquid, c=low.violation, marker="s", cmap="magma")
ax[1].set(xlabel="Illiquid assets", ylabel="Liquid bonds")
fig.colorbar(im, ax=ax[1])
plt.show()
```

## Exercise — should you report mean consumption?

The inner solver converges in every round. The worst midpoint gap falls from 0.0717 to 0.0197 and then rises to 0.0261 and 0.0269 as the test locations change. Which asset explains the largest final test error?

```python
row = r.audit.loc[r.audit.violation.idxmax()]
print(row[["next_liquid", "gap_liquid", "gap_illiquid"]])
assert row.next_liquid > 0 and row.gap_liquid > .01
```

The liquid choice is interior and its gap is about 0.0263. Mean consumption of 0.8914 is provisional under our 0.01 criterion. Try more initial points near zero liquid wealth, then a larger upper bound. Keep these experiments separate so you can distinguish interpolation error from truncation. Repeat on fresh test pairs before using the policy to compare welfare. This routine covers the stationary two-asset family above at given prices.

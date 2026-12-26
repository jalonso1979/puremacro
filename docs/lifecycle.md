> 🇬🇧 English · 🇪🇸 [Español](es/lifecycle.md)

# When will workers claim a pension?

[Download the notebook](tutorials/lifecycle.ipynb) · [Dynamic model guide](dynamic_models.md)

A more generous pension raises retirement income. Will workers respond by claiming sooner, working fewer hours or saving less? Compute all three margins in one cohort. Then check how much the answers change on a finer asset grid.

The numbers below are **theoretical model inputs and solutions**. The solver integrates over the earnings process and follows the probabilities of every decision on the grid. It draws no household histories. Prices and taxes are fixed. An outside source finances any pension deficit.

## 1. Read a cohort declaration

Run `python -m pip install -e . matplotlib` at the root of this development checkout in your notebook environment.

```python
from importlib.resources import files
from pathlib import Path
import numpy as np
import puremacro as pm

path = Path(str(files("puremacro.dp").joinpath("_examples/lifecycle_claim.mod")))
print(path.read_text(encoding="utf8"))
model = pm.load(path)
print(model.spec.explain())
print(model.diagnose(strict=True))
```

Each row of an age schedule covers one year from age 58 through 71. The annual survival probability \(s_t\) is conditional on reaching age \(t\). The final zero closes the horizon. The two productivity states have entry probabilities `initial` and a transition matrix whose **rows** correspond to today's state. A worker observes productivity before acting.

At ages 62 through 65 the worker can work another year or claim immediately. Claiming is irreversible, stops work and starts the pension in that same period. Any remaining workers must claim at 66. Claiming at age \(k\) locks in multiplier \(f_k\) from `claim_factors`, so the payment in a later year \(t\) is \(b_t f_k\). If the pension schedule changes, the multiplier stays fixed.

## 2. Understand the joint decision

Workers and retirees choose nonnegative saving \(a'\) on the same finite grid. They face these budgets with gross return \(R_t\), wage \(w_t\), age efficiency \(e_t\), productivity \(z\) and payroll tax \(\tau_t\).

\[
\begin{aligned}
c+a' &= R_t a+(1-\tau_t)w_t e_t z n && \text{working},\\
c+a' &= R_t a+b_t f_k && \text{retired}.
\end{aligned}
\]

The objective adds current utility \(u_\gamma(c)-\chi n^{1+\nu}/(1+\nu)\) and expected continuation value discounted by \(\beta s_t\). Consumption utility is normalized CRRA, with log utility at \(\gamma=1\). There are no annuities or bequests. Saving left by those who die leaves the cohort. At the last age everyone consumes all resources.

For each feasible saving choice, working hours \(n\) solve \(\chi n^\nu c^\gamma=(1-\tau_t)w_t e_t z\) in the interior or bind at one. Backward induction compares all grid choices and the eligible retirement option. Exact ties favor continued work and lower saving within a regime. No interpolation across the retirement decision is required.

```python
base = model.solve()
print(base.validate(required=["bellman", "hours", "valuation", "forward"], strict=True))
p = base.profile()
print(p[["alive", "claim", "retired", "hours", "assets", "consumption"]].round(4))
np.testing.assert_allclose(p.claim.cumsum(), p.retired, atol=1e-12)
np.testing.assert_allclose(p.assets.iloc[1:], p.saving.iloc[:-1], atol=1e-12)
np.testing.assert_allclose(p.consumption + p.saving,
                           1.025*p.assets + p.earnings - p.tax + p.pension)
```

`alive` gives the probability of reaching each age. All other columns are conditional on being alive at that age. `claim` is the share newly claiming among **all survivors**, including those already retired in the denominator. `retired` includes new claims. Common survival across states makes cumulative claim shares equal the retired share. The probability of an entrant living to claim at age 65 is `p.alive.loc[65] * p.claim.loc[65]`.

For a closer look, index `base.distribution[t, i, j]` by the zero-based period, pre-decision state and asset node. The first two states are workers with low and high productivity. The next five states record claim ages 62 to 66. A new claimant enters the corresponding retirement state next period, conditional on survival. `base.retired` records the **current decision**. Exclude the zero-padded cells outside `base.valid_states` when inspecting policies.

## 3. Raise the base pension

Increase the annual benefit from 0.30 to 0.34, holding payroll taxes and claim multipliers fixed. Measure expected lifetime work in full work-years and total payroll revenue less pension payments in undiscounted goods per entrant.

```python
def compare(n):
    def solve(benefit):
        return pm.load(path, params={"benefit": benefit, "nodes": n}).solve()
    old, new = solve(.30), solve(.34)
    for x in (old, new):
        q = x.profile()
        print(n, x.model.pension[0], {
            "retired_65": round(q.retired.loc[65], 5),
            "assets_62": round(q.assets.loc[62], 5),
            "work_years": round(q.alive @ q.hours, 5),
            "balance": round(q.alive @ q.balance, 5),
        })
    print(n, "CEV (%)", round(100*old.consumption_equivalent(new), 5))

for n in (61, 121, 241):
    compare(n)
```

With 121 nodes the share retired at 65 rises from **35.77% to 56.85%**. Expected lifetime work falls from 5.697 to 5.458 full years. The fiscal balance falls from −0.877 to −1.162. The consumption equivalent is about +3.88%. It scales consumption in every baseline state by the same factor while keeping baseline hours and claiming decisions fixed to match expected reform utility at entry. This private gain excludes the cost of financing the additional deficit.

With 241 nodes the baseline retired share reaches 36.58%, while the consumption equivalent still rounds to +3.88%. Discrete decisions can be more sensitive to grid spacing than welfare. Treat these results as conditional on the age horizon, especially the imposed final age.

Plot retirement and wealth together. Households can change saving before the first possible claim date.

```python
import matplotlib.pyplot as plt

alternative = pm.load(path, params={"benefit": .34}).solve().profile()
fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
for frame, label in ((p, "b = 0.30"), (alternative, "b = 0.34")):
    axes[0].step(frame.index, frame.retired, where="post", label=label)
    axes[1].plot(frame.index, frame.assets, marker=".", label=label)
for ax, title in zip(axes, ("Retired share", "Beginning assets")):
    ax.axvline(62, color="0.5", ls=":")
    ax.set(xlabel="Age", title=title)
axes[0].legend()
plt.show()
```

## 4. Detect a binding numerical limit

```python
narrow = pm.load(path, params={"nodes": 31, "ceiling": .1}).solve(strict=False)
report = narrow.validate()
print([c for c in report.checks if c.status == "fail"])
assert any(c.code == "upper_mass" and c.status == "fail" for c in report.checks)
```

The default solve rejects a share above \(10^{-6}\) choosing the largest asset node. Widen the grid and then refine it. A passing Bellman check establishes optimality **on the chosen grid**. It cannot rule out gains between nodes.

To adapt this model, supply one `lifecycle` block with all fields in the example. `wage`, `gross_return`, `efficiency`, `tax` and `pension` accept scalars or full age schedules. Use one positive factor per possible claim age and a strictly increasing asset grid starting at zero that includes `initial_assets`. Keep benefits positive from eligibility onward. Only declared parameters accept overrides. For in-memory source text import `load_lifecycle` from `puremacro.dp` and call `load_lifecycle(text)`. For a different experiment with endogenous prices and intergenerational financing see the [OLG guide](olg_reform.md).

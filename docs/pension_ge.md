> 🇬🇧 English · 🇪🇸 [Español](es/pension_ge.md)

# Does a larger pension still improve welfare when wages change?

[Download the notebook](tutorials/pension_ge.ipynb) · [Dynamic model guide](dynamic_models.md)

A benefit increase can appear attractive if someone else pays the bill. The [pension budget exercise](pension_budget.md) lets households respond to payroll taxes. Now let firms respond to the capital and labor households supply. Compare all three ways to fund the same increase **from one equilibrium starting point**.

Run `python -m pip install -e . matplotlib` at the root of the development checkout. The exercise solves a theoretical economy on a finite asset grid. The ages, prices and preferences are illustrative. It propagates the distribution without drawing histories.

## 1. Add production to a household file

Append this block after `lifecycle; ... end;` and before `solve;`. The existing wage, return and tax remain available for a separate fixed-price exercise through `model.spec.model`. The equilibrium solver replaces all three schedules.

```text
pension_ge;
    alpha = 0.32;
    depreciation = 0.08;
    tfp = 1.5;
end;
```

One unit of households enters each year at age 58 with zero wealth. Population is stationary. Let \(K\) be productive capital, \(L\) labor in efficiency units, \(k=K/L\) and \(A\) total factor productivity. Firms take prices as given.

\[
Y=A K^\alpha L^{1-\alpha},\qquad
w=(1-\alpha)A k^\alpha,\qquad
R=1-\delta+\alpha A k^{\alpha-1}.
\]

```python
from importlib.resources import files
from pathlib import Path
import numpy as np
import puremacro as pm

path = Path(str(files("puremacro.dp").joinpath("_examples/pension_ge.mod")))
model = pm.load(path, params={"nodes": 121, "benefit": .30})
print(model.diagnose(strict=True))
base = model.steady_state(initial=(2., .23))
print(base.history.tail(3))
print(base.ratio, base.wage, base.gross_return, base.tax)
```

The numerical search changes \(k\) and the payroll rate together. Each trial solves the saving, hours and claiming decisions again. Read `history` as search evaluations. Its rows do not index years.

## 2. Check ownership and resource feasibility

All end-of-year saving finances productive capital. When a household dies the treasury receives its entire investment with the gross return. In a stationary population, the principal lost to deaths this year equals the principal inherited by the treasury next year. Counting only the assets of living owners would miss this component. Check the accounts directly with survival-weighted age means.

```python
p = base.household.profile()
K = p.alive @ p.saving
L = (p.alive @ p.earnings) / base.wage
np.testing.assert_allclose(K, p.alive @ (p.assets + p.exit_assets))
np.testing.assert_allclose(K / L, base.ratio)
np.testing.assert_allclose(base.estates, base.gross_return * (p.alive @ p.exit_assets))
np.testing.assert_allclose(base.tax * base.wage * L + base.estates, base.pensions)
np.testing.assert_allclose(base.output, base.consumption + model.spec.depreciation * K)
print(base.validate(strict=True))
```

The implied gross return is about 1.138. The model only includes ages 58–71, so interpret this price within the example. The treasury collects about 0.898 units from estates against 1.495 units in benefits. This assumption has a large effect on the tax rate.

## 3. Compare the same benefit increase under three financing arrangements

```python
reform = base.reform(.34, fiscal_bracket=(.10, .20), initial=(2., .23))
table = reform.summary(age=65)
print(table[["tax", "wage", "hours", "retired", "balance", "cev_percent"]].round(5))
assert table.loc["fixed", "balance"] < 0
np.testing.assert_allclose(table.loc[["baseline", "financed", "equilibrium"], "balance"],
                           0., atol=1e-9)
```

- `fixed` holds prices and the payroll tax constant. An outside source covers 0.324 units per entrant. The entrant gains 1.67% in consumption equivalents.
- `financed` holds prices constant and raises the payroll rate from 8.23% to 13.37%. The entrant now loses 3.25%.
- `equilibrium` also lets firms adjust. Lower capital per efficiency unit reduces the wage. The payroll rate reaches 14.33% and the entrant loses 4.84%. The share of survivors retired at age 65 rises from 26.90% in the baseline to 58.66%.

Each percentage compares with the same baseline. The comparison rescales consumption at every initial policy state, holding the initial hours and claim decisions fixed until utility equals reform utility. The last two rows describe separate stationary populations. They do not measure the welfare of people already alive when a reform is announced.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3))
values = table["cev_percent"].iloc[1:]
ax.barh(values.index, values, color=np.where(values >= 0, "#007b78", "#b15134"))
ax.axvline(0, lw=1, color="black")
ax.set_xlabel("Consumption equivalent relative to the baseline (%)")
fig.tight_layout()
plt.show()
```

## 4. Investigate the grid and starting point

Change `nodes` to 241 and use `initial=(2.94, .1433)` in `reform`. The entrant's loss with market clearing becomes 5.16%. The original start can stall at a discrete policy change on finer grids. The solver checks residuals even when prices barely move. Search bounds constrain the candidate. They do not prove uniqueness. A small residual on one grid gives no bound on discretization error.

**Exercise.** Compute labor in efficiency units and total hours separately. Explain why losing one high-productivity worker can shift the equilibrium wage even when total hours barely change. How would an estate rebate to surviving households alter both the public budget and the household decision problem?

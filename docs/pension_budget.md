> 🇬🇧 English · 🇪🇸 [Español](es/pension_budget.md)

# Who pays for the pension increase?

[Download the notebook](tutorials/pension_budget.ipynb) · [Dynamic model guide](dynamic_models.md)

In the [claiming exercise](lifecycle.md), increasing the annual base pension from 0.30 to 0.34 raised private welfare by about 3.88% in consumption units. The tax rate stayed at 12% and outside funding covered the shortfall. What happens when each pension plan has to balance its own budget?

Use the same theoretical model, with one cohort of mass one entering each year at age 58. Keep wages and the gross return fixed. Trace the distribution over saving, productivity and claiming decisions directly. No individual histories are drawn.

Run `python -m pip install -e . matplotlib` at the root of this development checkout.

## 1. Account for estates

Each age profile is conditional on survival. Multiply by the probability \(\ell_t\) of reaching age \(t\) to obtain annual totals per unit of entrants. Write \(y_t\) for mean gross earnings, \(B_t\) for mean pension payments including claim multipliers, \(S_t\) for mean end-of-period saving and \(s_t\) for the chance of reaching the next age.

The treasury collects all saving left by people who die, including its gross return \(R\) the next year. In a stationary population, the previous year's estates have the same size as this year's. With zero entry wealth the government surplus is

\[
G = \sum_t \ell_t \left[\tau_t y_t + R(1-s_t)S_t - B_t\right].
\]

```python
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
import numpy as np
from puremacro.dp import balance_pension, load_lifecycle, pension_accounts

path = Path(str(files("puremacro.dp").joinpath("_examples/lifecycle_claim.mod")))
def plan(benefit, nodes=121):
    return load_lifecycle(path, params={"benefit": benefit, "nodes": nodes})

original = plan(.30)
household = original.solve()
p = household.profile()
a = pension_accounts(household)
print(a.round(5))
np.testing.assert_allclose(a.balance, p.alive @ p.balance + a.estates)
np.testing.assert_allclose(a.estates, 1.025 * (a.saving - a.assets))
```

Payroll contributions alone leave a deficit of 0.8773 goods per entrant. The estate receipts of 0.1744 reduce it to 0.7029. Crediting both estate principal and the full gross proceeds would count principal twice. The second assertion uses the difference between aggregate investment and assets inherited by survivors to recover estate principal independently.

## 2. Fund both plans

`balance_pension` replaces the age schedule of the selected instrument by a common rate or level. At each trial, households choose their saving, hours and claim date again. A bracket specifies which interval to search. Keep the original model for comparison.

```python
base = balance_pension(original, bracket=(.24, .30))
reform = plan(.34)
low = balance_pension(reform, bracket=(.36, .38))
middle = balance_pension(reform, bracket=(.44, .46))
high = balance_pension(reform, bracket=(.50, .51))
for result in (base, low, middle, high):
    h = result.household
    cev = 100 * base.household.consumption_equivalent(h)
    print(f"{result.value:.3%}", round(h.profile().retired.loc[65], 4),
          round(result.accounts.hours, 4), round(cev, 3), result.residual)
    assert result.validate(required=["fiscal", "relative_fiscal", "estate_flow"]).passed
print(low.history.round(8))
```

| Base benefit | Payroll rate | Retired among survivors at 65 | Full work-years per entrant | Consumption equivalent |
|---|---:|---:|---:|---:|
| 0.30 | 27.16% | 57.07% | 5.705 | 0.00% |
| 0.34 | 36.80% | 65.94% | 5.338 | −4.84% |
| 0.34 | 44.62% | 92.43% | 4.812 | −12.02% |
| 0.34 | 50.01% | 100.00% | 4.471 | −16.93% |

On the 121-node grid, **at least three payroll rates** finance the higher benefit. As the tax rises, some workers retire sooner. That reduces taxable earnings and raises the number of beneficiaries. The revenue needed can change abruptly.

The reference plan now balances at 27.16%. For the 36.80% solution, reducing consumption under the reference plan by 4.84% in every state, with hours unchanged, would match the reform's expected utility at entry. All three comparisons are between stationary cohorts at fixed prices. They leave open the transition for households already alive and the selection of an equilibrium.

## 3. Check for jumps across zero

```python
import matplotlib.pyplot as plt

rates = np.linspace(.34, .54, 51)
def surplus(rate):
    return pension_accounts(replace(reform, tax=rate).solve()).balance
gaps = np.array([surplus(rate) for rate in rates])
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
ax.axhline(0, color="0.5", lw=1)
ax.scatter(100*rates, gaps, s=13, label="Trial budgets")
ax.scatter([100*r.value for r in (low, middle, high)], [0]*3,
           marker="D", color="tab:orange", label="Verified solutions")
ax.set(xlabel="Payroll tax (%)", ylabel="Surplus per entrant")
ax.legend()
plt.show()

assert surplus(.38) > 0 > surplus(.40)
try:
    balance_pension(reform, bracket=(.38, .40))
except ValueError as error:
    assert "unbalanced candidate" in str(error)
    print(error)
else:
    raise AssertionError("Expected a jump at this grid resolution")
```

The tax interval from 38% to 40% contains a sign change. Near 39.71% a discrete choice changes and the proposed solution misses the budget. The solver checks both the absolute surplus and its ratio to pension spending against `tol`, by default \(10^{-9}\). A narrow search interval alone cannot certify a root. The points in the plot are intentionally unconnected.

## 4. Change the instrument and the grid

```python
fixed_tax = balance_pension(plan(.30, 61), instrument="pension", bracket=(.12, .25))
print(fixed_tax.value, fixed_tax.accounts.balance)
for nodes in (61, 121, 241):
    old = balance_pension(plan(.30, nodes), bracket=(.24, .30))
    new = balance_pension(plan(.34, nodes), bracket=(.36, .38))
    print(nodes, old.value, new.value,
          100 * old.household.consumption_equivalent(new.household))
```

Holding the tax at 12% and retaining the claim multipliers, the 61-node grid gives a base pension of 0.20762. At 121 nodes the same pension bracket leads to a jump and the candidate is rejected. On the lower tax interval, refining from 121 to 241 nodes moves the reform rate from 36.80% to 37.09% and the consumption equivalent from −4.84% to −5.09%.

**Exercise.** Try the interval from 50% to 51% at 241 nodes. Both endpoint balances are positive. Explain why this prevents a bracketed search there and why it leaves open the possibility of additional solutions inside the interval. Which features of the pension formula and the asset grid would you change before using the model for policy analysis?

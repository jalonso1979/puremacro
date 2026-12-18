> 🇬🇧 English · 🇪🇸 [Español](es/olg_reform.md)

# 8. A pension cut when households can postpone retirement

[Download the notebook](tutorials/olg_reform.ipynb) · [Dynamic model guide](dynamic_models.md)

A government reduces the pension per period from 30% to 20% of the wage per efficiency unit. Paying a smaller benefit saves money. A second channel opens when workers delay retirement. More people pay the payroll tax and fewer receive benefits. Does a household close to retirement gain from the lower tax?

Use the six-age example to follow a cohort through the announcement, then isolate the roles of prices and protection for existing retirees. These are illustrative model periods and preferences. The numbers have no country calibration.

## 1. Read the economy

Run the Python blocks in order. The file is installed with PureMacro. Its `olg` and `reform` blocks specify an overlapping-generations economy. `dp.load_olg` validates it without solving. Use [ordinary DP files](dp_modfiles.md) to specify a different household objective.

```python
from dataclasses import replace
from importlib.resources import files

import numpy as np
from puremacro import dp

source = files("puremacro.dp").joinpath("_examples/pension_olg.mod").read_text()
print(source)
model = dp.load_olg(source)
print(model.age_weights.round(4))
```

- One cohort enters each period with zero assets. Age `j` and calendar date `t` start at zero. Someone born at `b` has age `j = t - b`. The stationary age weights are proportional to \(1,s_0,s_0s_1,\ldots\) and sum to one. `survival[j]` is the probability of reaching the next age.
- Everyone works through age 2. A worker chooses the **first retired age** from 3, 4 or 5. Retiring starts the pension and leisure immediately and rules out returning to work. The utility flow is \(\log c+\ell\,1_{\rm retired}\), with `leisure` setting \(\ell\). Retirement by the final age is mandatory.
- The government announces the reform at the start of date 0. It takes effect at `start = 1`. Assets and past retirement decisions are inherited from the old stationary economy. Future taxes and prices are anticipated correctly.

## 2. Clear the markets

```python
cut = model.solve()
print(cut.summary())
for ss in (cut.initial, cut.terminal):
    print(ss.retirement_age, round(ss.capital, 5), round(ss.wage, 5), round(ss.tax, 5))
print(cut.path.loc[:4, ["capital", "labor", "wage", "gross_return", "tax"]].round(4))
```

Each endpoint has a stationary population and a common retirement age. Retirement moves from age **3 to 4**, the payroll tax falls from **23.56% to 8.07%**, and capital per person rises from 0.3682 to 0.4625. On date 1, effective labor increases before the full capital adjustment. The wage falls from 0.5789 to 0.5365 while the gross return rises from 1.3005 to 1.3796. Both prices move back toward their long-run levels as capital accumulates.

Output is \(Y_t=A K_t^\alpha L_t^{1-\alpha}\). Firms pay \(w_t=(1-\alpha)Y_t/L_t\) and the gross return \(R_t=1-\delta+\alpha Y_t/K_t\). Effective labor \(L_t\) sums employed workers' age-specific efficiency using population weights. A worker earns \((1-\tau_t)w_t e_j\). A retiree receives \(\rho_{b,t} w_t\). The payroll tax exactly finances pensions in equilibrium.

## 3. Follow one household

The cohort born at −2 has inherited some capital. On date 1 its members become eligible to retire. Look at the row for age 3. They continue to work and save before retiring at age 4.

```python
fields = ["birth", "date", "age", "retired", "assets", "income", "saving", "consumption"]
life = cut.decisions.query("birth == -2")
print(life[fields].round(4).to_string(index=False))
np.testing.assert_allclose(life.consumption + life.saving,
                           life.gross_return * life.assets + life.income, atol=1e-10, rtol=0)
print(cut.cohorts.loc[-5:2, ["already_retired", "retirement_age", "cev_percent"]].round(3))
```

The household budget is

\[
c_{b,t}+s_j a_{b,t+1}=R_t a_{b,t}+y_{b,t},\qquad a_{b,t+1}\ge0 .
\]

A fair annuity costs \(s_j a_{b,t+1}\) today and delivers capital \(a_{b,t+1}\) to each survivor next period. Thus `saving` is the premium, and `next_assets` is the survivor's balance. There are no accidental bequests. Income `y` is after-tax earnings or the pension.

For each feasible retirement date the solver chooses saving on a continuous domain. It computes the highest sustainable initial consumption from the present-value budgets ending at every remaining age. Between binding borrowing constraints consumption grows by \(\beta R_{t+1}\). At a zero balance it can grow faster. The solver checks budgets and Euler conditions and compares the remaining-life utilities of the candidate retirement dates. It compares utility differences at each age before discounting and adding them up. This preserves incentives at ages that few workers reach. Exact ties favor earlier retirement. This log-utility model requires no asset grid.

## 4. Separate price effects from the transition rule

Fix factor prices at their old equilibrium values, leaving workers and taxes free to adjust. Then return to production and protect just those already retired before date 0. Their pension rate stays at 30% of the current wage. An eligible worker who retires at date 0 receives no protection.

```python
old = cut.initial
fixed = replace(model, prices="fixed", wage=old.wage, gross_return=old.gross_return,
                alpha=None, delta=None, productivity=None)
partial = fixed.solve()
protected = dp.solve_olg(source, params={"protect_old": True})
for case in (partial, cut, protected):
    print(f"{case.path.loc[1, 'tax']:.3%}",
          case.cohorts.loc[[-4, -2, 0], "cev_percent"].round(2).tolist())
```

| Experiment | Date 1 tax | Born −4 | Born −2 | Born 0 |
|---|---:|---:|---:|---:|
| Fixed factor prices | 8.07% | −3.72% | −1.42% | +9.59% |
| Production, uniform cut | 8.07% | −2.08% | +0.45% | +7.43% |
| Production, existing retirees protected | 9.99% | +1.29% | +0.12% | +6.77% |

The last three columns give **remaining-life consumption equivalents**. A positive number means the household would need that percent more consumption at every remaining age under its old plan to be as well off as under the reform. The calculation includes the utility of leisure. With \(D_i\) equal to discounting times conditional survival from the first affected decision, the measure is \(100[\exp((V_{\rm reform}-V_{\rm old})/\sum_i D_i)-1]\). Benefits before the announcement are sunk. Newborns compare their entire lives.

The cohort born at −2 loses at fixed prices and gains slightly when markets clear. It holds assets as returns rise. A retiree born at −4 gains under protection even though the pension rate is unchanged. Returns and wages also affect that household.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 4))
for result, label, color, marker in [
    (cut, "Uniform cut", "#175C87", "o"),
    (protected, "Existing retirees protected", "#BD571E", "s"),
]:
    y = result.cohorts.loc[-5:6, "cev_percent"]
    ax.plot(y.index, y, label=label, color=color, marker=marker, linewidth=2)
ax.axhline(0, color="0.3", lw=0.8)
ax.axvline(-0.5, color="0.65", ls="--", lw=1)
ax.set(xlabel="Birth date (announcement at 0)",
       ylabel="Consumption equivalent (%)",
       title="Who gains and who loses?")
ax.legend(frameon=False)
fig.tight_layout()
plt.show()
```

## 5. Audit the answer

```python
p = cut.path
np.testing.assert_allclose(p.tax * p.wage * p.labor, p.pensions, atol=1e-8, rtol=0)
np.testing.assert_allclose(p.output + (1-model.delta)*p.capital,
                           p.consumption + p.next_capital, atol=1e-8, rtol=0)
np.testing.assert_allclose(p.next_capital[:-1], p.capital[1:], atol=1e-12, rtol=0)
print(cut.residual, cut.tail_error)

longer = replace(model, periods=80).solve()
np.testing.assert_allclose(p, longer.path.iloc[:len(p)], atol=1e-8, rtol=0)
unchanged = dp.solve_olg(source, params={"new_rate": model.pension})
assert unchanged.cohorts.cev_percent.abs().max() < 1e-8
```

`path` contains dates 0 through `periods - 1`. `decisions` follows every included cohort to death, including ages beyond that window. `cohorts` is indexed by birth date. The solver updates anticipated payroll rates and, under production, capital per efficiency unit using the decisions implied by those paths. `damping` is the fraction of each proposed update taken. `residual` is the largest absolute discrepancy before the update in the tax rate or in \((K/L)/A^{1/(1-\alpha)}\). This normalization keeps the convergence test independent of the units of production. Here \(A=1\). The budget and resource residuals in `path` use the original units of output.

Beyond the window, prices and taxes are held at the new steady state. `tail_error` checks the same discrepancies over the next \(J-1\) dates, including both surviving cohorts and new entrants. A short horizon can imply inconsistent terminal prices. Try `periods=5` in the file to see the refusal and increase the horizon to check stability. The fixed-price experiment has an external capital market and omits the domestic output and resource residual columns.

## 6. Check for multiple equilibria

```python
example = replace(fixed, leisure=.47)
print([(ss.retirement_age, round(ss.tax, 5)) for ss in example.steady_states()])
assert [ss.retirement_age for ss in example.steady_states()] == [3, 4]
```

The payroll tax and the incentive to keep working interact even at fixed factor prices. Here, both common retirement ages 3 and 4 can support a stationary economy. `steady_state()` raises if it cannot find a unique candidate. Inspect `steady_states()` and `steady_states(reformed=True)`. Select a supported age using `steady_state(retirement_age=3)` or supply `initial_age` and `terminal_age` to `solve` when comparing paths. These options select stationary equilibria. The transition still requires optimal household decisions.

## 7. Extend the working life

Try 24 age groups, a hump-shaped earnings profile, declining survival and 100 market-clearing dates. The last survival probability remains zero. This exercise changes preferences and depreciation as well as the age profile. It illustrates how to change the specification. To isolate longevity, hold the other parameters fixed and vary survival alone.

```python
j = np.arange(24) / 24
profile = 1 + .35*np.sin(1.8*np.pi*j) - .30*j
survival = np.r_[1 - .12*np.exp(8*(j[:-1]-1)), 0.]
extended = replace(model, efficiency=profile, survival=survival, beta=.95,
                   eligibility=14, leisure=.35, delta=.075, periods=100)
experiment = extended.solve()
print(experiment.summary())
assert len(experiment.cohorts) == 123
```

There are 23 inherited cohorts and 100 new entrants. The stationary retirement age moves from 15 to 17. The payroll tax falls from 15.05% to 7.13% and the date-0 entrant gains about 5.04%. Inspect the welfare of the cohorts aged 14–17 at announcement. Which were already retired, and which adjust their plans?

## Scope and failure modes

- The model has one deterministic career profile per cohort, mortality risk, positive pension rates and no borrowing, bequests, growth, aggregate risk or government debt. The pension is indexed to the wage per efficiency unit. `protect=true` preserves the old rate, so payments still respond to wages.
- `efficiency` and `survival` must have the same length. The first efficiency is positive and all efficiencies are nonnegative. Survival is positive through the penultimate age and zero at the last age. The first eligible age lies between 1 and \(J-1\).
- Use `prices=production` with `productivity`, `alpha` and `delta` or `prices=fixed` with `wage` and `gross_return`. For each possible common retirement age the production solver searches for one positive capital-market crossing by bracketing and checks individual incentives. It does not enumerate mixed strategies or establish uniqueness of continuous roots or transitions.
- With a discrete retirement choice, paths can switch branches or the tax needed to fund benefits can reach 100%. The solver reports failures and returns no such path. Inspect the stationary candidates, try lower `damping` or a larger `max_iter` and check residuals. The default solver settings are 60 dates, `tol=1e-9`, `damping=.4` and `max_iter=500`. For \(T\) dates, \(J\) ages and \(H\) retirement ages, the implementation limits \((T+J-1)JH\) to one million and \((T+J-1)J^2 H\) to one hundred million.
- To run a saved file from a terminal use `puremacro-dp pension_olg.mod --explain`, then `puremacro-dp pension_olg.mod --param protect_old=true`. See the [three-cohort pension example](pension_reform.md) for a separate analytical benchmark with fixed retirement ages.

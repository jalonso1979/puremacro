> 🇬🇧 English · 🇪🇸 [Español](es/course_consumption.md)

# 3. Consumption and saving under income risk

[Download the notebook](tutorials/course_consumption.ipynb) · [Dynamic model guide](dynamic_models.md)

Two households enter the period with zero wealth. One receives a low wage draw and spends everything. The other receives a high draw and saves almost a third of its earnings. What makes both choices optimal?

In this chapter you will solve the same problem by the endogenous grid method (EGM) and value function iteration (VFI), check optimality at a borrowing limit, and isolate how income risk changes saving. Run the cells in order.

## 3.1. Read the household budget

```python
from importlib.resources import files

import numpy as np
from puremacro import dp

source = files("puremacro.dp").joinpath("_examples/household.mod").read_text()
print(source)
beta, gamma, r, w = .96, 2., .02, 1.
params = dict(beta=beta, gamma=gamma, r=r, w=w)
egm = dp.solve_mod(source, params=params)
a, z = egm.grids["a"], egm.grids["z"]
print("Earnings", np.round(w*np.exp(z), 3))
print("Transition probabilities from the lowest state", egm.P[0].round(4))
```

The observed state is current assets \(a\) and current log efficiency \(z\). Earnings are \(w e^z\). The Rouwenhorst chain approximates an AR(1) with persistence 0.9 and innovation standard deviation 0.15. `P[i, j]` is the probability of state `j` tomorrow given state `i` today.

With fixed prices, a risk-free asset and no borrowing, the problem is

\[
V(a,z)=\max_{a'\ge0,\ c>0}
 \left\{u(c)+\beta\sum_jP_{zj} V(a',z_j)\right\},
\qquad c=(1+r)a+w e^z-a'.
\]

Here \(u(c)=(c^{1-\gamma}-1)/(1-\gamma)\), so \(u(c)=1-1/c\) for this calibration. Next period's income remains uncertain when the household saves. The condition \(\beta(1+r)=0.9792<1\) creates a motive to consume now. The possibility of a run of low earnings creates a motive to hold reserves.

## 3.2. Find the borrowing constraint in the policy

```python
c, ap = egm.policy("c"), egm.policy("a(+1)")
mu = egm.distribution
assert c.shape == ap.shape == mu.shape == (120, 5)
np.testing.assert_allclose(c + ap, (1+r)*a[:, None] + w*np.exp(z), atol=1e-12, rtol=0)
assert np.all(c > 0) and ap.min() >= 0 and ap.max() < a[-1]
print("At zero wealth, columns are earnings, consumption, next assets")
print(np.column_stack((w*np.exp(z), c[0], ap[0])).round(5))
binding = ap <= 1e-10
print(f"Share choosing zero assets {mu[binding].sum():.2%}")
```

At zero assets the lowest draw pays 0.50246 and the household spends it all. The highest draw pays 1.99022 and the household saves about 0.61038. The constrained share is **12.05%**. This counts the stationary mass of households **choosing** zero next assets. Counting grid points equally would give a different statistic.

At an interior optimum, one unit of consumption sacrificed today yields the same marginal utility in expectation next period. Define the relative gap

\[
g=1-\beta(1+r)c^\gamma
\sum_j P_{zj}\,c(a',z_j)^{-\gamma}.
\]

For \(a'>0\) we want \(g=0\). At \(a'=0\) we require \(g\ge0\). A positive gap there means that further borrowing would benefit the household. Setting every gap equal to zero would misdiagnose a valid corner.

```python
expected = np.zeros_like(c)
for j in range(len(z)):
    tomorrow = np.interp(ap, a, c[:, j])
    expected += egm.P[:, j]*tomorrow**(-gamma)
gap = 1 - beta*(1+r)*c**gamma*expected
violation = np.where(binding, np.maximum(-gap, 0.), np.abs(gap))
print("Gap at zero assets", gap[0].round(5))
print("Maximum and population mean errors", violation.max(), np.sum(mu*violation))
assert violation.max() < 3e-5
np.testing.assert_allclose(mu.sum(), 1., atol=1e-12, rtol=0)
np.testing.assert_allclose(egm.mean("c"), r*egm.mean("a") + egm.mean("w*exp(z)"), atol=1e-8, rtol=0)
```

At the lowest income and zero wealth the gap is about 0.114. The largest **violation** is only \(1.91\times10^{-5}\) or less. The last check uses stationarity. Mean next assets equal mean current assets, so interest and wage income finance mean consumption.

## 3.3. Compare continuous and discrete saving

EGM starts from candidate **next** assets and inverts marginal utility to recover current consumption. The budget gives the current asset associated with each candidate. Interpolating that rule onto the original grid allows off-grid saving. To propagate the distribution, PureMacro assigns an off-grid choice to its two neighbors in proportions that preserve its mean.

VFI evaluates each possible next asset on the finite grid and chooses the highest value. Compare both policies at one point and independently check all 120 alternatives there.

```python
vfi = dp.solve_mod(source, params=params, method="vfi")
discrete = vfi.policy("a(+1)")
i, j = 10, 2
resources = (1+r)*a[i] + w*np.exp(z[j])
candidate_c = resources - a
feasible = candidate_c > 0
score = np.full(len(a), -np.inf)
score[feasible] = 1 - 1/candidate_c[feasible] + beta*(vfi.V[feasible] @ vfi.P[j])
print("Assets today, EGM saving, VFI saving", a[i], ap[i, j], discrete[i, j])
np.testing.assert_allclose(discrete[i, j], a[score.argmax()])
np.testing.assert_allclose(vfi.V[i, j], score.max(), atol=1e-8, rtol=0)
```

At assets 0.28247 and ordinary earnings of 1, EGM chooses 0.29242. VFI keeps assets at 0.28247. VFI satisfies its discrete Bellman comparison even when a continuous Euler equality would suggest changing saving slightly.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
near = a <= 3
for j in (0, 2, 4):
    axes[0].plot(a[near], ap[near, j], lw=2, label=f"Income {w*np.exp(z[j]):.2f}")
axes[0].plot(a[near], a[near], color="0.4", ls="--", lw=1, label="Unchanged")
axes[0].set(xlabel="Current assets", ylabel="Next assets")
axes[1].plot(a[near], ap[near, 2]-a[near], label="EGM", lw=2)
axes[1].plot(a[near], discrete[near, 2]-a[near], label="VFI", marker="o", ms=4)
axes[1].axhline(0, color="0.4", lw=.8)
axes[1].set(xlabel="Current assets", ylabel="Net saving at earnings of 1")
for ax in axes:
    ax.legend(frameon=False)
plt.show()
```

The diagonal on the left separates accumulation from running down assets. On the right, discrete choices can leave wealth unchanged over several adjacent nodes. Repeated small policy differences affect the stationary wealth distribution.

## 3.4. Exercises and worked answers

**Grid refinement.** Double the number of nodes without changing the borrowing limit or the upper endpoint. Does the difference in mean wealth shrink?

```python
fine = source.replace("linspace(0, 1, 120)", "linspace(0, 1, 240)")
for text in (source, fine):
    for method in ("egm", "vfi"):
        sol = dp.solve_mod(text, params=params, method=method)
        print(len(sol.grids["a"]), method, round(sol.mean("a"), 5),
              f'{sol.mean("a(+1)<=1e-10"):.2%}')
```

At 120 nodes average wealth is 2.03475 with EGM and 1.84138 with VFI. At 240 nodes the means are 2.02724 and 2.02370. The gap shrinks sharply in this example. The constrained shares still differ, about 11.86% and 11.30%. Agreement on a mean alone cannot validate a whole distribution.

**Precautionary saving.** Reduce the innovation standard deviation to 0.10 while holding mean earnings fixed. Why adjust the wage? For log efficiency, changing the variance changes the mean of \(e^z\) even when the mean of \(z\) stays fixed.

```python
low_risk = source.replace("sigma=0.15", "sigma=0.10")
trial = dp.solve_mod(low_risk, params=params)
adjusted_wage = egm.mean("w*exp(z)") / trial.mean("exp(z)")
safer = dp.solve_mod(low_risk, params={**params, "w": adjusted_wage})
np.testing.assert_allclose(safer.mean("w*exp(z)"), egm.mean("w*exp(z)"), atol=1e-10, rtol=0)
print("Adjusted wage", adjusted_wage)
for sol in (egm, safer):
    print(round(sol.mean("a"), 5), f'{sol.mean("a(+1)<=1e-10"):.2%}')
```

The adjusted wage is about 1.03320. With less risk, average assets fall to 0.65650 and the constrained share rises to 20.60%. Holding fewer reserves puts more households at the borrowing limit even though large negative income draws are less severe.

The interest rate stayed fixed in both exercises. In a closed economy, a change in aggregate saving can move the rate and wages. [Solving heterogeneous-agent equilibrium](dp_ha.md) adds production and market clearing.

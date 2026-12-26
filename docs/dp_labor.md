> 🇬🇧 English · 🇪🇸 [Español](es/dp_labor.md)

# What if workers choose their hours?

[Download the notebook](tutorials/dp_labor.ipynb) · [Dynamic model guide](dynamic_models.md)

Run `python -m pip install -e . matplotlib` at the root of this development checkout in your notebook environment.

Raise a payroll tax from 5% to 10% and give every household the same rebate. Workers in [chapter 13](dp_economy.md) have fixed labor supply. Here they can work less when the after-tax wage falls. Will the rebate double?

## Separate the published assumptions from the experiment

The annual discount factor \(\beta=0.96\), capital share \(\alpha=0.36\) and depreciation rate \(\delta=0.08\) follow [Aiyagari (1994), section IV, p. 675](https://doi.org/10.2307/2118417). Log utility is one of his specifications. The hours choice, its parameters \(\chi=8,\nu=1\), the three-state efficiency approximation and the tax reform are assumptions for this exercise. The annual log efficiency process has persistence 0.6 and innovation standard deviation 0.16. PureMacro integrates over its Markov probabilities and propagates population mass directly. There are no sampled households or random shock histories. The numbers below describe a theoretical equilibrium.

## Declare both choices

The household block of `labor_supply.mod` includes these lines.

```text
choose a(+1), hours;
net_wage=(1-tau)*w*exp(z);
transfer=rebate;
income=net_wage*hours+transfer;
c=(1+r)*a+income-a(+1);
maximize crra(c,gamma)-chi*hours^(1+nu)/(1+nu);
```

With \(v=(1-\tau)w e^z>0\), the worker chooses hours \(h\) in the unit time budget. The interior condition and time cap imply

\[
h=\min\!\left\{1,\left(\frac{v c^{-\gamma}}{\chi}\right)^{1/\nu}\right\}.
\]

Both \(\chi\) and \(\nu\) must be positive. The Frisch elasticity is \(1/\nu\) at an interior choice holding marginal utility of consumption fixed. At the time cap the marginal gain from another hour can be positive. A zero-hours participation decision or a nonlinear earnings tax would require a different household problem.

The endogenous grid method recovers consumption from the Euler equation at each candidate saving choice. Substituting hours gives current assets. After interpolating saving onto the original grid, the solver jointly enforces the budget and the hours condition, including at the borrowing limit.

```python
from importlib.resources import files
from pathlib import Path

import numpy as np
import puremacro as pm

source = Path(str(files("puremacro.dp").joinpath("_examples/labor_supply.mod")))
model = pm.load(source)
print(model.spec.explain())
print(model.diagnose(strict=True))

x = model.solve()
print(x.validate(required=["hours", "hours_foc", "budget", "euler",
                           "market", "accounting", "tail"], strict=True))
for name, state in (("initial", x.initial.levels), ("impact", x.path.iloc[0]),
                    ("terminal", x.terminal.levels)):
    print(name, state[["tau", "H", "L", "K", "C", "rebate"]].round(6).to_dict())
print("CEV (%)", x.welfare_percent, "100 × winner_share", 100 * x.winner_share)
```

Three markets clear. Household assets finance capital \(K\). Effective labor \(L=\int h e^z\,d\mu\) enters production. The treasury sets the common rebate to \(\tau w L\). Mean time worked \(H=\int h\,d\mu\) differs from effective labor. At the announcement, capital is inherited and hours adjust immediately. On this grid \(H\) falls from about 0.3119 to 0.3023 on impact and settles near 0.3034. The long-run rebate rises from about 0.01946 to 0.03785. The tax base shrinks.

## Verify the household and government budgets

```python
m = model.spec
chi, nu = m.labor
t = 0
s = x.path.iloc[t]
wage = (1 - s.tau) * s.w * np.exp(m.efficiency)
hours = x.hours[t]
revenue = s.tau * s.w * np.sum(x.distributions[t] * hours * np.exp(m.efficiency))
net = wage * hours + s.rebate
np.testing.assert_allclose(x.consumption[t] + x.savings[t],
                           (1 + s.r) * m.assets[:, None] + net, atol=1e-10, rtol=0)
np.testing.assert_allclose(revenue, s.rebate, atol=1e-8, rtol=0)
wedge = wage * x.consumption[t] ** (-m.gamma) - chi * hours**nu
assert np.all(np.abs(wedge[hours < 1]) < 1e-8)
assert np.all(wedge[hours == 1] >= -1e-8)
print("H", np.sum(x.distributions[t] * hours), "L", s.L)
```

The following graphs compare choice rules at the same assets and productivity before the reform and on impact. The low-asset end helps distinguish workers with little room to adjust saving.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
keep = m.assets <= 8
for j, z in enumerate(m.efficiency):
    for ax, policy in zip(axes, (x.initial.hours, x.hours[0])):
        ax.plot(m.assets[keep], policy[keep, j], label=f"z = {z:.3f}")
for ax, tax in zip(axes, (x.initial.levels.tau, x.path.tau.iloc[0])):
    ax.set(title=f"τ = {tax:.0%}", xlabel="a", ylabel="h(a, z)", ylim=(0, 0.6))
    ax.legend()
plt.show()
```

## Interpret welfare

The consumption equivalent permanently scales the baseline consumption stream **holding baseline hours fixed**. The reform value includes the disutility of its own hours. With CRRA curvature different from one, use the consumption component `initial.consumption_value` to invert the scaling. The total `initial.value` also contains hours costs. The result is an equivalent change in consumption, measured in percent.

The ex-ante equivalent is about −0.1365% here. Repeating with `params={"nodes": 480, "T": 240}` in `pm.load` gives −0.1367%. The share gaining moves from roughly 14.2% to 13.9%. A single comparison changes two numerical settings. Use [matched comparisons](dp_robustness.md) to separate their effects.

**Exercise.** Set `gamma=2` and `nu=2` together using `params`. How do hours and the welfare change respond? Then vary only one parameter to distinguish risk aversion from labor elasticity. For comparisons across permanent types use the [type-specific welfare conventions](dp_household_types.md).

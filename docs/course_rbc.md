> 🇬🇧 English · 🇪🇸 [Español](es/course_rbc.md)

# 5. How much of a productivity gain is consumed?

[Download the notebook](tutorials/course_rbc.ipynb) · [Dynamic model guide](dynamic_models.md)

A productivity surprise raises today's output. Should households consume
the extra resources or invest them? We will answer that question with a
real business cycle (RBC) model, change the persistence of the shock, and
check our simulation against a saved Dynare run.

Run each Python block in order. PureMacro includes the model and the
reference data. You can complete the lesson without installing Dynare.

## 1. Read the timing in the model file

The representative household maximizes expected discounted log consumption.
Labor is fixed. Productivity is \(e^{a_t}\) and capital depreciates at rate
\(\delta\). At the start of date \(t\), the household inherits \(k_{t-1}\).
After observing the innovation \(e_t\), it selects consumption and the stock
\(k_t\) that will be available for production next period.

```python
from importlib.resources import files
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from puremacro.dsge import read_mod

folder = files("puremacro.dsge").joinpath("_references/dynare_live")
source = folder.joinpath("rbc.mod")
print(source.read_text())
model = read_mod(source)
print(model.parameter_values)
```

Read the last two model equations first. They determine today's productivity
and output. Then the resource constraint allocates output between consumption
and gross investment \(i_t\).

\[
a_t=\rho a_{t-1}+e_t,\qquad y_t=\exp(a_t)k_{t-1}^{\alpha},
\qquad i_t=k_t-(1-\delta)k_{t-1}=y_t-c_t .
\]

The first equation is the household's Euler condition,

\[
\frac{1}{c_t}=\beta E_t\left[
  \frac{\alpha \exp(a_{t+1})k_t^{\alpha-1}+1-\delta}{c_{t+1}}\right].
\]

The `k(-1)` in production and the unshifted `k` in the Euler equation refer to
different stocks. The extra unit invested today earns its return tomorrow.
The conditional expectation is implicit in the stochastic model equation.

## 2. Calculate the steady state twice

Set innovations to zero and hold all levels constant. The Euler equation
gives the required marginal product of installed capital. The resource
constraint then gives consumption after replacement investment.

\[
\bar k=\left(\frac{\alpha}{1/\beta-1+\delta}\right)^{1/(1-\alpha)},
\qquad \bar y=\bar k^\alpha,\qquad
\bar c=\bar y-\delta\bar k,\qquad \bar a=0 .
\]

```python
p = model.parameter_values
alpha, beta, delta = p["alpha"], p["beta"], p["delta"]
kbar = (alpha/(1/beta - 1 + delta))**(1/(1-alpha))
ybar = kbar**alpha
analytical = pd.Series(dict(k=kbar, y=ybar, c=ybar-delta*kbar, a=0.))
ss = pd.Series(model.steady())
print(pd.DataFrame({"formula": analytical, "solver": ss}))
np.testing.assert_allclose(ss, analytical[ss.index], atol=1e-10, rtol=0)
static = model.residuals(ss, ss, ss, [0.])
print(np.max(np.abs(static)))
assert np.max(np.abs(static)) < 1e-10
```

You should find capital 28.34842, output 3.01533 and consumption 2.30662.
In the model file `initval` supplies a starting point. The residual check
substitutes the solution into all four equations.

## 3. Trace an extra unit of output

We give log productivity a one-standard-deviation surprise of 0.01 and set
later innovations to zero. `simulate` returns deviations from the deterministic
steady state. With `burn=0` date zero is the impact date. The pre-shock
capital deviation is exactly zero. A `shocks` array already contains the
innovations in the model's units.

```python
linear = model.solve(order=1, strict=True)
eps = np.r_[.01, np.zeros(39)][:, None]
response = linear.simulate(periods=len(eps), shocks=eps, burn=0)
inherited = response.k.shift(1, fill_value=0.)
investment = response.k - (1-delta)*inherited
np.testing.assert_allclose(response.y, response.c + investment, atol=1e-12, rtol=0)
np.testing.assert_allclose(response.y.iloc[0], .01*ss.y, atol=1e-12, rtol=0)
print(response.head(3))
print(response.c.iloc[0]/response.y.iloc[0], response.k.idxmax())
```

On impact output rises by 0.030153 units. Consumption absorbs 0.005231 and
gross investment 0.024922. The household consumes **17.35% of the additional
output**. The level of capital reaches its maximum deviation fourteen
periods after the shock. When investment exceeds replacement needs,
capital keeps accumulating as the direct productivity effect fades.

```python
fig, (flows, stock) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
flows.plot(response.y, color="#163e61", lw=2, label="Output")
flows.plot(investment, color="#a64b19", lw=2, ls="--", label="Investment")
flows.plot(response.c, color="#006d66", lw=2, ls=":", label="Consumption")
flows.set_title("Allocation of extra output", loc="left")
flows.legend(frameon=False)
stock.plot(response.k, color="#006d66", lw=2)
peak = response.k.idxmax()
stock.scatter(peak, response.k.max(), color="#a64b19", zorder=3)
stock.set_title(f"Capital peaks at date {peak}", loc="left")
for ax in (flows, stock):
    ax.set(xlabel="Periods after impact", ylabel="Level deviation")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.axhline(0, color="#607180", lw=.8)
plt.show()
```

![Output and investment fall after impact while capital reaches its peak at date 14](assets/course_rbc.svg)

*The left panel measures flows per period. The right panel measures a stock.
The vertical scales differ. Investment below its steady-state level late in
the experiment helps bring capital back toward equilibrium.*

## 4. Look for asymmetry with second-order perturbation

Linearity makes the responses to opposite shocks cancel exactly. At second
order the curvature of production and the household's choices can break
that symmetry. Pruning keeps the first- and second-order components separate,
using only first-order deviations in later quadratic terms. This prevents
unintended higher powers from accumulating in the recursion.

```python
quadratic = model.solve(order=2, strict=True)

def pruned_path(innovations):
    simulation = quadratic.simulate(periods=len(innovations), shocks=innovations, burn=0)
    return simulation.to_frame()[ss.index]

baseline = pruned_path(np.zeros_like(eps))
up = pruned_path(eps) - baseline
down = pruned_path(-eps) - baseline
print(pd.DataFrame({"up": up.iloc[0], "down": down.iloc[0],
                    "sum": (up+down).iloc[0]}))
print(baseline.iloc[0])
np.testing.assert_allclose((up+down).y.iloc[0], ss.y*.01**2, atol=1e-12, rtol=0)
```

Output rises by 0.030304 after good news and falls by 0.030003 after bad news.
Their sum is about 0.000302. With inherited capital fixed, the second-order
expansion of \(\exp(a_t)\) predicts exactly this sum, \(\bar y(0.01)^2\).
The zero-innovation simulation includes a risk correction. Subtracting it
isolates the effect of the surprise in each direction. These are responses
for the chosen future innovations, without averaging over future histories.

## 5. Reproduce a Dynare path and test an economic identity

The installed reference contains 2,500 innovations and a pruned second-order
path in **levels** from Dynare 7.0. Use the same dates and variable ordering.
Add back the steady state to the simulated deviations. Retain the initial
observations for this direct comparison.

```python
with np.load(folder.joinpath("rbc_order2.npz"), allow_pickle=False) as reference:
    shocks = reference["innovations"]
    expected = reference["path"]
    names = list(reference["variable_names"])

levels = pruned_path(shocks) + ss
actual = levels[names].to_numpy()
print(actual.shape, np.max(np.abs(actual - expected)))
np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9)

k_lag = levels.k.shift(1, fill_value=ss.k)
resources = levels.c + levels.k - (1-delta)*k_lag - levels.y
production = levels.y - np.exp(levels.a)*k_lag**alpha
print(resources.abs().max(), production.abs().max())
assert resources.abs().max() < 1e-10
```

The largest discrepancy against the saved Dynare path is around
\(2\times10^{-13}\) on the reference run. The linear resource identity holds
to rounding precision. Evaluating the original nonlinear production function
on the approximated path gives a maximum error around \(4.93\times10^{-4}\).
Matching another solver and satisfying the economic equations are separate
checks. A perturbation can reproduce the reference while retaining a
nonlinear approximation error.

## Exercise and solution

**If news is less persistent, how much of the extra output is consumed?**
Change \(\rho\) from 0.90 to 0.50. Predict the sign of the change in
consumption and explain which impact response must be unchanged. Then try
\(\rho=0.98\).

```python
for rho in (.50, .90, .98):
    alternative = read_mod(source, params={"rho": rho}).solve(order=1, strict=True)
    change = alternative.simulate(periods=len(eps), shocks=eps, burn=0)
    share = change.c.iloc[0]/change.y.iloc[0]
    print(f"rho={rho:.2f}  y(0)={change.y.iloc[0]:.6f}  c(0)/y(0)={share:.2%}")
    np.testing.assert_allclose(change.y.iloc[0], .01*ss.y, atol=1e-12, rtol=0)
```

The impact consumption shares are **6.66%, 17.35% and 34.15%**. All three
experiments have the same initial capital and the same surprise, so they
produce the same impact output. More persistent news also raises expected
future income. The household consumes a larger fraction immediately.

To see when a local approximation misses a constraint, continue with
[paired local and global paths](dsge_paths.md).

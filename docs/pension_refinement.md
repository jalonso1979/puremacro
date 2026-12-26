> 🇬🇧 English · 🇪🇸 [Español](es/pension_refinement.md)

# Does a pension gain survive a finer grid?

[Download the notebook](tutorials/pension_refinement.ipynb) · [Dynamic model guide](dynamic_models.md)

A household can move its retirement date by one year. It can change its saving by a cent. In [exercise U](pension_transition.md) both choices were discrete. A small change in prices could move many households to the next saving node and jump over the market-clearing price. Here we keep retirement discrete, let saving vary continuously, and check whether the welfare ranking changes.

Use the development wheel or run `python -m pip install -e . matplotlib` in the checkout. Run the cells in order. This is a theoretical example with exact probability propagation. The figures below describe the specified economy.

## 1. Declare the choice

Add `saving = continuous;` inside `lifecycle; ... end;`. Omitting it retains the original discrete method. For an existing pension economy, `model.steady_state(saving="continuous")` applies the override to the baseline and its subsequent reforms. The example file raises the annual base from 0.30 to 0.34 for everyone at date zero. Notice the longer horizon.

```python
from importlib.resources import files

import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm

source = files("puremacro.dp").joinpath("_examples/pension_continuous.mod")
model = pm.load(source)
base = model.steady_state()
h = base.household
grid = np.asarray(h.model.assets)
j, q = h.policy_index, h.policy_weight
np.testing.assert_allclose(h.saving, (1-q)*grid[j] + q*grid[np.minimum(j+1, len(grid)-1)])
print(h.model.explain())
print(h.profile()[["assets", "saving", "exit_assets", "upper_mass"]].head())
```

For a balance \(a'\) between two nodes, the weight on the right node is \(q=(a'-a_j)/(a_{j+1}-a_j)\). A household buys \(a'\) today. The solver evaluates continuation utility by linear interpolation and splits probability between the same nodes tomorrow. This preserves mean wealth. It can change higher moments. At the upper endpoint the index is the final node and the weight is zero. Use `h.saving` for levels.

Within each segment let \(b\) be the slope of the continuation value including discounting and survival. For \(b>0\) an interior maximum satisfies

\[
c=b^{-1/\gamma},\qquad n=\min\{1,(w_{\rm net} b/\chi)^{1/\nu}\}.
\]

Retirees have zero hours. After checking eligibility, the solver compares feasible interior maxima and boundary optima across the entire grid. Taking the first root can miss a better solution when the option to claim later makes the value function nonconcave.

## 2. Separate market clearing from the terminal check

The economy starts with existing claims and assets. The terminal check compares capital, estate principal and the largest total variation distance between age-specific distributions and the final stationary population. Passing today's budget check alone cannot justify tomorrow's imposed continuation prices.

```python
try:
    base.transition(.34, periods=28)
except ValueError as exc:
    if "terminal error" not in str(exc):
        raise
    print(exc)
else:
    raise AssertionError("Recheck the short-horizon benchmark")
```

With 121 nodes the 28-period terminal error is about 0.0071 against a bound of 0.000001. Extending the horizon to 84 periods reduces it to about 0.000000041. Keeping the same tolerance makes the two tests comparable.

## 3. Measure disagreement across grids

The next cell solves two full transitions. Use `nodes=[81, 121, 161, 241, 321]` to reproduce the wider comparison. Add `periods=[28, 84]` for a joint check. Each row retains either its diagnostics or the reason a search failed. A failure leaves the classification unresolved. Comparisons cover only entry dates common to every horizon.

```python
study = model.robustness(nodes=[81, 241])
print(study.runs[["cleared", "market_error", "tail_error", "entrant_cev", "oldest_cev"]])
assert study.complete
ranges = study.ranges(band=.01)
print(ranges.loc[[-13, -4, -3, 0, 5]])
assert ranges.loc[-3, "direction"] == "unresolved"
assert ranges.loc[0, "direction"] == "loss"
assert ranges.loc[-13, "direction"] == "gain"

fig, ax = plt.subplots(figsize=(8, 3.6), constrained_layout=True)
for (_, nodes, _), values in study.cohorts.items():
    ax.plot(values.loc[-13:5], marker=".", label=f"N = {nodes}")
ax.axhline(0, color="0.35", lw=.8)
ax.set(xlabel="t₀", ylabel="CEV (%)", xticks=[-13, -10, -7, -4, -3, 0, 5])
ax.legend()
plt.show()
```

The horizontal axis is entry year relative to the announcement. Entry −3 means the household arrived at age 58 three years ago. The band is in percentage points of remaining consumption-equivalent welfare. The sign must be the same outside that band on every run.

| Asset nodes | Age 71 | Age 61 | Age 58 |
|---:|---:|---:|---:|
| 81 | +6.431 | +0.091 | −2.719 |
| 121 | +6.400 | +0.052 | −2.785 |
| 161 | +6.383 | +0.004 | −2.833 |
| 241 | +6.390 | −0.047 | −2.896 |
| 321 | +6.384 | −0.079 | −2.937 |

**The sign at age 61 is unresolved.** The oldest cohort gains on every grid and entrants lose. At 241 nodes, extending to 112 periods leaves the impact and entry-year-zero welfare unchanged to six decimals. Agreement across these trials gives a sensitivity check. It does not prove uniqueness or convergence in the limit.

## 4. Hold the announcement and implementation dates fixed

Now the same increase starts at date 2. Under `protect=True`, the old base stays fixed for claims made before implementation. Here that means missing the increase. Compare claims in year 1 and entrants' remaining welfare under the two rules.

```python
for keep_old in (False, True):
    path = base.transition(.34, periods=84, start=2, protect=keep_old)
    print(keep_old, path.path.claims.iloc[:3].round(4).to_list(),
          round(path.cohorts.loc[0, "cev_percent"], 4))
```

At 121 nodes, keeping the old base lowers year-1 claims from 0.835 to 0.582 per entrant. For today's entrants, the welfare change moves from −0.972% to +0.342%. Fewer existing recipients receive the increase. Waiting to claim becomes more attractive. Taxes and factor prices adjust along with the households' decisions.

Next, [compare households with different discount factors and business risk](business_risk.md).

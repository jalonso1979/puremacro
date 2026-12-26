> 🇬🇧 English · 🇪🇸 [Español](es/pension_transition.md)

# Who gains when a pension reform starts today?

[Download the notebook](tutorials/pension_transition.ipynb) · [Dynamic model guide](dynamic_models.md)

The [stationary comparison](pension_ge.md) gives each entrant a whole lifetime under one pension rule. Someone aged 71 today has only one payment left. Her savings and the date she claimed are already fixed. What does she gain from a higher pension? Who pays for it?

Use the development wheel or run `python -m pip install -e . matplotlib` in the checkout. Run the cells in order. The economy is a theoretical example. We propagate probabilities exactly on the asset grid. There are no sampled histories, observed policy effects or fitted pension parameters.

## 1. Announce a permanent change

The supplied file appends this block after `solve;` in the stationary model. News arrives before decisions at date zero. The old base is 0.30 goods per year. The increase applies immediately to all recipients, preserving the multiplier associated with their first claim.

```text
transition;
    pension = new_base;
    periods = 28;
    start = 0;
    protect = false;
end;
```

```python
from importlib.resources import files

import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm

file = files("puremacro.dp").joinpath("_examples/pension_path.mod")
model = pm.load(file, params={"new_base": 0.34})
reform = model.solve()
old, new = reform.initial, reform.terminal
path = reform.path
print(reform.validate(strict=True, required=["government", "ownership", "goods", "terminal"]).passed)
print(path.loc[[0, 1, 2, 27], ["capital", "labor", "tax", "estates", "pensions"]].round(5))
print(len(reform.residual_history), reform.residual_history[-1], reform.tail_error)
```

`model.steady_state()` returns the original equilibrium. The equivalent Python call from that equilibrium is `old.transition(.34, periods=28)`. To select a terminal equilibrium yourself, pass it as `terminal=`. Only the base pension and equilibrium prices may differ.

## 2. Reconcile the first budget

One unit enters each year at age 58 with zero assets. At date zero we inherit the old distribution conditional on each age. A state records wealth and either worker productivity or the age at which a retiree first claimed. Opening capital \(K_t\) includes the principal \(D_t\) left by those who died after saving. The treasury receives its **current** gross return, even on the announcement date.

\[
K_{t+1}=S_t,\quad D_{t+1}=\sum_j (1-s_j)S_{tj},\qquad
\tau_t w_t L_t + R_t D_t = B_t.
\]

Here \(S_{tj}\) is total saving by age \(j\), weighted by the mass alive, \(s_j\) is survival to the next age and \(B_t\) is the pension bill. Competitive wages and returns respond to \(K_t/L_t\). Labor can change today even though capital is predetermined. Check the resource constraint separately.

```python
np.testing.assert_allclose(reform.distribution[0], old.household.distribution)
np.testing.assert_allclose(path.capital, path.owners + path.estate_principal)
np.testing.assert_allclose(path.capital.iloc[1:], path.saving.iloc[:-1])
assert abs(path.estates.iloc[0] - path.gross_return.iloc[0]*old.estates/old.gross_return) < 1e-10
goods = path.output + (1-old.economy.depreciation)*path.capital - path.consumption - path.saving
print(abs(goods).max(), abs(path.balance).max())
print(reform.by_age.loc[0, ["inherited_claims", "claims", "retired"]].round(4))
print(100*np.array([old.tax, path.tax.iloc[0], new.tax]))
```

The payroll tax moves from 8.23% to 13.38% on impact and eventually reaches 14.33%. In `by_age` the retired share equals inherited recipients plus new claims among those alive at that age. Aggregate `path` weights those shares by survival. Its `claims` column is a count per unit of entrants and can exceed one.

## 3. Compare remaining lifetimes

Entry year is zero for today's entrants and −13 for today's 71-year-olds. A positive consumption equivalent means the cohort would need more consumption under the old plan to match utility under the reform. Scale all remaining baseline consumption proportionally, hold baseline hours fixed and average utility over the inherited states, future productivity and survival. For cohorts still alive after year 27, continue from their own wealth and claims using the terminal policies.

```python
gain = reform.cohorts.cev_percent
print(gain.loc[[-13, -4, -3, 0, 1, 27]].round(4))
print(100*old.household.consumption_equivalent(new.household))
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
left.plot(path.index, 100*path.tax, color="#0d7168")
left.axhline(100*old.tax, ls="--", color="0.45")
left.set(xlabel="t", ylabel="τ (%)")
right.bar(gain.index, gain, color=np.where(gain >= 0, "#0d7168", "#b45431"))
right.axhline(0, color="0.3", lw=0.8)
right.set(xlabel="t₀", ylabel="CEV (%)")
plt.show()
```

On this grid, age 71 gains 6.46%. The sign changes between ages 61 and 62. An entrant today loses 2.97%, compared with 4.84% for an entrant in the final stationary economy. The latter comparison misses the gains of households already receiving benefits.

## 4. Can claims change before payments do?

Consider a separate small cut to 0.299 announced today and implemented at date 2. Under `protect=True`, a person claiming at date 1 keeps the old base for life. A person claiming at date 2 gets the new base. With `protect=False`, all recipients switch at date 2. Both rules preserve the first-claim multiplier.

```python
later = old.transition(.299, periods=28, start=2, protect=True)
print(later.path.loc[:3, ["claims", "inherited_claims", "pensions", "tax"]].round(6))
print(later.cohorts.loc[[0, 1, 2], "cev_percent"].round(5))
```

Claims rise to 0.878 per entrant one year before implementation, then fall to 0.766. To study anticipation, compare these flows with 0.823 in the original stationary economy. A delayed cut and an immediate increase differ in size, direction and timing. Their difference cannot isolate protection alone.

## 5. Decide whether to trust a path

The solver moves backward through each cohort's life at trial prices, carries probability forward and updates capital per efficiency unit and payroll taxes. It requires at least one full lifetime after implementation. By then the last claims protected at implementation have expired. It checks scaled market errors and, at the opening of period `periods`, capital, estate principal and the largest total variation distance across age distributions. A longer horizon tests the imposed continuation prices.

For the immediate increase, extending the horizon from 28 to 42 gives the same impact to six decimals. **Grid robustness remains unresolved for discrete saving.** [Exercise W](pension_refinement.md) repeats the experiment with continuous saving and longer horizons. The 81-node run cycled and a 161-node trial failed to clear. Discrete saving and retirement choices can jump across market-clearing prices. A failure does not establish nonexistence. Inspect alternative grids, `damping` and stationary roots before using magnitudes in research. Increasing `max_iter` alone cannot certify a cycle.

Next, [fit a household model to observed US moments](ha_estimation.md) and test a distributional prediction outside the estimation objective.

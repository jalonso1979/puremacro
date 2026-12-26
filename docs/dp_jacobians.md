> 🇬🇧 English · 🇪🇸 [Español](es/dp_jacobians.md)

# When does market clearing reverse a tax effect?

[Download the notebook](tutorials/dp_jacobians.ipynb) · [Dynamic model guide](dynamic_models.md)

Use the development checkout containing `economy_jacobian`. In the notebook environment, run `python -m pip install -e . matplotlib` at the repository root.

In [the redistribution economy](dp_economy.md), what happens to consumption in the low productivity state when the payroll tax rises? Holding the wage, interest rate and transfer fixed gives a negative answer. Once the government returns the revenue and capital adjusts, the answer is positive. We can isolate each component by differentiating the market equations.

These are deterministic calculations from a theoretical model. The household distribution evolves by exact probability flows on the discretized grid. No sample is drawn. All amounts are in model units.

## 1. Compare two nearby steady states

The initial tax rate is 5%. `inputs` names an externally specified level in the model. `parameters` selects a calibration entry. For the latter, PureMacro re-reads the declarations to update anything depending on that parameter. This requires the original source text or file. Use `params` to override baseline values. Other explicit overrides remain fixed.

```python
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from puremacro.dp.economy_jacobian import economy_jacobian

folder = Path(str(files("puremacro.dp").joinpath("_examples")))
source = folder / "redistribution.mod"
steady = economy_jacobian(
    source, inputs=["tau"], parameters=["beta"],
    outputs=["K", "C", "Y", "rebate", "low_consumption", "low_share", "next_assets"],
    verify=True,
)
print(steady.summary())
print(steady.intervention_levels)
print(steady.jacobian.round(6))

parts = pd.DataFrame({
    "direct": steady.direct["tau"],
    "feedback": steady.feedback["tau"],
    "total": steady.jacobian["tau"],
})
print(parts.round(6))
assert parts.loc["low_consumption", "direct"] < 0 < parts.loc["low_consumption", "total"]
assert steady.verified_error < 1e-5
```

The derivative of total consumption with respect to the tax rate is about −0.060. The corresponding derivative of `low_consumption` is +0.061. That variable sums consumption contributed by households currently in the lowest productivity state over the entire population. To get the conditional mean, divide by their mass. Membership can change as household states evolve.

## 2. Recover the economic channels

Write the vector of market residuals as \(F(x,u)\), with \(x=(K,\mathrm{rebate})\) and interventions \(u=(\tau,\beta)\). For an output \(g\), the local equations are

\[
 F_x X_u=-F_u,\qquad
 \frac{dg}{du}=\underbrace{g_u}_{\mathrm{direct}}+
 \underbrace{g_x X_u}_{\mathrm{feedback}} .
\]

At each perturbation the solver recomputes household choices and stationary distributions. The direct component keeps the two market unknowns fixed. This experiment need not balance the government budget. The feedback term lets both unknowns adjust. Their sum respects the independent accounting equations to numerical accuracy.

```python
A, B = steady.market_jacobian, steady.market_forcing
print(A.round(5))
print(B.round(5))
print(steady.diagnostics)
np.testing.assert_allclose(A @ steady.unknown_jacobian + B, 0, atol=1e-9)
np.testing.assert_allclose(steady.check_jacobian, 0, atol=1e-6)

d = steady.jacobian.tau
v = steady.levels
low_mean = v.low_consumption / v.low_share
slope = (d.low_consumption - low_mean * d.low_share) / v.low_share
print(round(low_mean, 6), round(slope * 0.01, 6))
```

The low state's mean consumption is about 1.1913. A one-percentage-point increase in the tax rate gives a first-order change of about +0.00245 units. Multiply by 0.01 because the model records the rate as a fraction. The comparison concerns consumption levels. Use the full transition to measure welfare.

## 3. Separate announcement and implementation

Now use all 160 dates of the declared reform. Its rate rises from 5% to 8% at date 1 and 12% at date 2. Each column below differentiates a **single** rate at date 0 or 4. All other dates stay on that reform. Both changes are known at date 0. The initial distribution and terminal continuation are fixed.

```python
import matplotlib.pyplot as plt

path = economy_jacobian(
    source, inputs=["tau"], dates=[0, 4],
    outputs=["K", "C", "Y", "rebate", "next_assets"], verify=True,
)
print(path.summary())
print(path.market_jacobian.shape, path.jacobian.shape)
consumption = path.jacobian.xs("C", level="output")
capital = path.jacobian.xs("K", level="output")
saving = path.jacobian.xs("next_assets", level="output")
print(consumption.head(7))
np.testing.assert_allclose(capital.iloc[0], 0, atol=1e-9)
np.testing.assert_allclose(capital.iloc[1:], saving.iloc[:-1], atol=1e-6)
assert path.verified_error < 1e-5

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for ax, response, ylabel in zip(axes, (consumption, capital), ("∂C/∂τ", "∂K/∂τ")):
    for date in [0, 4]:
        ax.plot(response.index[:18], response[(date, "tau")].iloc[:18],
                ".-", label=f"τ({date})")
    ax.axhline(0, color="0.5", lw=0.7)
    ax.axvline(4, color="0.6", lw=0.7, ls=":")
    ax.set(xlabel="t", ylabel=ylabel)
    ax.legend()
plt.show()
```

Current capital is inherited. Tomorrow's capital equals today's aggregate saving. Both restrictions hold column by column. A small tax change announced for date 4 already affects date-zero consumption, with a derivative near +0.00529. It changes the household's incentive to save before implementation. This anticipated response differs from the effect of an unexpected change revealed at date 4.

## 4. Decide whether to trust the derivative

- The solver uses two-sided numerical partial derivatives of the economic blocks and solves the implicit linear system. The 160 dates and two unknowns produce a dense 320 by 320 matrix. Selecting two intervention dates keeps only two columns of responses. All 160 output dates still enter the calculation.
- For each coordinate \(q\), the default step is \(2\times10^{-6}\max(1,|q|)\). Every trial must satisfy the household Euler tolerance and, when hours are endogenous, the budget and hours conditions. This applies even with `strict=False`. A perturbation can fail these tests while the baseline passes.
- Read the columns of `diagnostics` together. `partial_gap` compares left and right slopes as one coordinate moves. `joint_gap` moves the intervention and all implied market unknowns together. It can reveal a kink that each coordinate misses on its own. The solver limits every change to its coordinate step and retries once at half the joint step if needed. `joint_step` reports the final intervention size. Rows for market unknowns alone leave these joint columns blank.
- With `verify=True` the solver independently clears markets at the center and on both sides at half the original step with tolerance at most \(10^{-10}\). `solve_gap` compares the resulting one-sided slopes of the requested outputs. This matters because two opposite slopes can average to zero. `verified_error` compares the central derivative from those solutions with the implicit derivative.
- `slope_gap` is the largest applicable gap for each row. Both the slope gaps and the verification error divide each difference by the larger absolute slope or one. Linear and accounting residuals use absolute values. The default threshold is 0.001. Singular or badly conditioned systems stop the calculation. Use `strict=False` to examine unresolved slopes and `require()` to enforce the checks again.
- A change in the set of constrained households may cause a kink. Vary `step` and the asset grid before interpreting a sensitive sign. See [numerical robustness](dp_robustness.md). Treat a failed diagnostic as an unresolved local comparison.

**Exercise.** Apply the stationary calculation to [endogenous hours](dp_labor.md) using `labor_supply.mod`, `inputs=["tau"]` and `outputs=["L", "H", "Y", "C"]`. Drop `parameters`. Compare the response of total hours `H` to the response of effective labor `L`. Why would weighting hours by productivity change the result?

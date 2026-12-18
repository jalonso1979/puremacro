> 🇬🇧 English · 🇪🇸 [Español](es/dynamic_models.md)

# Solving complex dynamic models

Start with one economic question. Each lesson takes you from a declaration to a policy experiment and an independent check. The lessons use small, illustrative economies so you can see exactly which assumption changes the answer.

| Question | What you will solve | Download |
|---|---|---|
| [Why might upward mobility rise when training gets more expensive?](dp_categorical.md) | A discrete training decision, continuous search, job risk and a six-period savings problem. | [Notebook 1](tutorials/dp_categorical.ipynb) |
| [Who gains from a pension cut?](olg_reform.md) | Retirement, survival and saving across overlapping generations. Compare fixed prices, market clearing and protection for existing retirees. | [Notebook 2](tutorials/olg_reform.ipynb) |
| [When does a local approximation break down?](dsge_local_global.md) | Reuse equations from two Dynare files. Compare first- and second-order rules with a global policy near a shutdown threshold. | [Notebook 3](tutorials/dsge_local_global.ipynb) |
| [Why can a higher benefit reduce the payroll tax?](dp_sensitivity.md) | Differentiate three equilibria, separate behavior from changes in population weights, fit moments and compare policy choices. | [Notebook 4](tutorials/dp_sensitivity.ipynb) |

## Run your first comparison

For this development version, install the project from its root in a Python 3.11 or newer virtual environment. Use the same environment for Jupyter. The Python examples include the models and require no separate installation of Dynare. Each notebook starts fresh and runs from top to bottom.

```bash
python -m pip install -e . matplotlib jupyterlab
python -m jupyter lab
```

How would you check a stationary solution if you knew neither the correct value function nor the policy? Solve the same problem by two different iteration methods, then verify the implied population flows.

```python
from importlib.resources import files

import numpy as np
from puremacro import dp

text = files("puremacro.dp").joinpath("_examples/training.mod").read_text()
fast = dp.solve_mod(text, method="policy_iteration")
slow = dp.solve_mod(text, method="vfi")
np.testing.assert_allclose(fast.V, slow.V, rtol=0, atol=2e-8)
mu = fast.distribution.ravel()
np.testing.assert_allclose(mu @ fast.raw.transition, mu, atol=1e-10)
print(fast.aggregates)
```

You should find 15.17% unemployed and 39.26% in training. Both methods share a specification, so both could reproduce the same timing error. Lesson 1 also derives the optimal effort independently.

## Which file should I write?

- **I know what the household maximizes.** Declare the payoff, constraints and timing in a [PureMacro DP file](dp_modfiles.md) and call `dp.solve_mod`. For a Python interface use [dp.Model](dp.md). `choose assets(+1)` is a decision. `job(+1) ~ categorical(...)` is a draw conditional on the decision.
- **I need to finance a pension reform.** Use `dp.solve_olg` with the [dedicated OLG blocks](olg_reform.md) for the supported log-utility economy. A finite-life household alone takes prices as given. A reform also needs taxes, prices, inherited cohorts and a terminal economy.
- **I already have equilibrium equations.** Start with the [Dynare importer](dsge_mod_inspection.md) and check [named responses](dsge_parity_surface.md). For global time iteration, a [recursive companion](dsge_recursive_mod.md) identifies inherited states, observations, controls, domains and bounds. Only the source DSGE `.mod` goes to Dynare. PureMacro's DP and OLG syntax use their own readers.
- **I need a derivative.** Select a stationary equilibrium explicitly. Use [local sensitivities](dp_sensitivity.md) for smooth changes within its support. Re-solve a large reform and compare the chosen actions at both endpoints. For aggregate shocks and a changing household distribution see [nonlinear HANK](hank_nonlinear.md).

## Before interpreting a result

1. **Check timing and units.** Who has observed the shock? Is 0.01 a change of one percentage point or a proportional change? Does the pension refer to a wage per efficiency unit?
2. **Test an economic identity.** Reproduce a first-order condition, trace mass through the transition matrix or balance the budget at each date.
3. **Change the numerical approximation.** Refine savings choices, extend the transition horizon or evaluate equilibrium residuals away from the grid. Keep failed points visible.
4. **Explain the change.** Separate behavior from composition, compare fixed with endogenous prices, and check whether switching equilibria or binding constraints changes the conclusion.

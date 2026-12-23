> 🇬🇧 English · 🇪🇸 [Español](es/dynamic_models.md)

# Solving complex dynamic models

Start at chapter 1 if you are new to dynamic programming. If you use Dynare, try chapters 5, 6 and 12 together. Chapters 3, 7 and 9 follow a household from a saving decision to monetary transmission. Chapters 10 and 11 move from data to a counterfactual. Each notebook is self-contained. The three extensions go deeper into numerical accuracy.

| Chapter | Investigation | Run it |
|---|---|---|
| [1. Growth and the saving rule](course_growth.md) | Compare two solvers with an analytical optimum. | [Notebook 1](tutorials/course_growth.ipynb) |
| [2. Persistent productivity risk](course_stochastic.md) | Separate volatility from the frequency of bad years. | [Notebook 2](tutorials/course_stochastic.ipynb) |
| [3. Consumption and saving](course_consumption.md) | Compare EGM with exhaustive search at a borrowing limit. | [Notebook 3](tutorials/course_consumption.ipynb) |
| [4. Training and job search](dp_categorical.md) | Combine discrete choices, effort and employment transitions. | [Notebook 4](tutorials/dp_categorical.ipynb) |
| [5. Real business cycles](course_rbc.md) | Check a local solution against a saved Dynare trajectory. | [Notebook 5](tutorials/course_rbc.ipynb) |
| [6. Shutdown and reopening](dsge_adaptive.md) | Locate a binding constraint and test two adaptive grids. | [Notebook 6](tutorials/dsge_adaptive.ipynb) |
| [7. Heterogeneous households in equilibrium](dp_ha.md) | Clear capital or bond markets and trace a productivity recession. | [Notebook 7](tutorials/dp_ha.ipynb) |
| [8. Pension reform](olg_reform.md) | Separate price effects and cohort welfare under a pension cut. | [Notebook 8](tutorials/olg_reform.ipynb) |
| [9. Monetary policy in HANK](course_hank.md) | Check nonlinear responses, goods clearing and asset bounds. | [Notebook 9](tutorials/course_hank.ipynb) |
| [10. Estimating a dynamic program](dp_estimation.md) | Fit worker histories with exact moments, simulation and indirect inference. | [Notebook 10](tutorials/dp_estimation.ipynb) |
| [11. Equilibrium derivatives](dp_sensitivity.md) | Measure responses within each equilibrium and test policy switches. | [Notebook 11](tutorials/dp_sensitivity.ipynb) |
| [12. Research application with common shocks](dsge_paths.md) | Compare shock paths, binding dates and numerical sensitivity. | [Notebook 12](tutorials/dsge_paths.ipynb) |
| [13. Household decisions and market clearing](dp_economy.md) | Write aggregate equations, balance the government budget and measure who gains. | [Notebook 13](tutorials/dp_economy.ipynb) |
| [A. From perturbation to a global policy](dsge_local_global.md) | Reuse Dynare equations for global time iteration. | [Notebook A](tutorials/dsge_local_global.ipynb) |
| [B. Two-asset EGM](dp_portfolio.md) | Evaluate portfolio Euler errors away from grid nodes. | [Notebook B](tutorials/dp_portfolio.ipynb) |
| [C. One model, four methods](methods_lab.md) | Price the welfare cost of a minimum investment rule. | [Notebook C](tutorials/methods_lab.ipynb) |

**First installation**. [Validate a policy from the installed wheel](model_validation.md) and learn how to interpret a failed check before expanding the grid.

[Explore 21 payroll tax reforms](assets/redistribution.html#en) in the chapter 13 interactive experiment. Compare the announcement date with the date the tax reaches its new level.

## Run your first comparison

Install PureMacro 7.1 or later in a Python 3.11 or newer virtual environment. `-U` installs the latest version, with its corrections. Use the same environment for Jupyter. The Python examples include the models and require no separate installation of Dynare. Each notebook starts fresh and runs from top to bottom.

```bash
python -m pip install -U "puremacro>=7.1" matplotlib jupyterlab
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

You should find 15.17% unemployed and 39.26% in training. Both methods share a specification, so both could reproduce the same timing error. Chapter 4 also derives the optimal effort independently.

## One file entry point, different economic experiments

Use `pm.load(path)` to inspect the model family through `.kind`. Set calibration overrides at load time. Reload after editing a file. The solver reads the declarations in each example. For a Dynare file alone, `solve` produces a local approximation. A matching `.pm` file supplies the additional economic choices required by `compare`.

```python
import puremacro as pm
from importlib.resources import files

examples = files("puremacro.dp").joinpath("_examples")
growth = pm.load(examples.joinpath("stochastic_growth.mod"))
print(growth.kind, growth.solve().aggregates)
capacity = files("puremacro.dsge").joinpath("_references/recursive_capacity.pm")
paths = pm.load(capacity).compare(shocks={"e": -.14}, periods=4, audit_tol=.003)
print(paths.levels.round(5))
```

The first-order rule asks for negative capacity. The global rule closes the firm on impact. In automatic mode a declared complementarity condition selects adaptive refinement. Smooth models default to Chebyshev approximation. The default test uses 192 deterministic Halton points and face centers. Supply your own `points` for a research comparison.

```python
jobs = pm.load(examples.joinpath("job_flows.mod"))
moments = jobs.solve().aggregates
fit = jobs.estimate(targets={k: moments[k] for k in ("U", "Senior", "Hires")},
                    bounds={"find": (.35, .70), "sep": (.07, .17)})
print(fit.params)
```

This recovery exercise should give 0.55 and 0.12. For observations use `data=table` instead of `targets`. The columns must already represent the named moments. Their means become the targets. For panel uncertainty supply a covariance matrix of the estimates that accounts for dependence. [Chapter 10](dp_estimation.md) builds the moments from histories and distinguishes sampling from simulation error.

From a source checkout, inspect an economy and run a fit from a JSON design. For the capacity CLI use a state CSV with headers `k(-1),a` and an innovation CSV with header `e`. Each shock row is one period.

```bash
puremacro-dp puremacro/dp/_examples/aiyagari.mod --explain
puremacro-dp puremacro/dp/_examples/job_flows.mod --fit design.json
puremacro-dynare local-global puremacro/dsge/_references/recursive_capacity.pm \
  --points states.csv --innovations shocks.csv --adaptive auto \
  --audit-tol .003 --project-bounds --format json
```

```json
{"targets":{"U":0.17,"Hires":0.094},"bounds":{"find":[0.35,0.70],"sep":[0.07,0.17]}}
```

Save the JSON block as `design.json`. With these illustrative targets the separation rate reaches its upper bound of 0.17 and the fit leaves a gap in hires. Check units and bounds before interpreting the result. A full-rank moment Jacobian alone cannot establish an interior optimum.

## Which file should I write?

- **Prices and transfers must adjust together.** Use [named market equations](dp_economy.md) for a one-asset household and your own fiscal rules. For a productivity or endowment path with standard market clearing, see the dedicated [Aiyagari and Huggett transitions](dp_ha.md).
- **I know what the household maximizes.** Declare the payoff, constraints and timing in a [PureMacro DP file](dp_modfiles.md) and call `dp.solve_mod`. For a Python interface use [dp.Model](dp.md). `choose assets(+1)` is a decision. `job(+1) ~ categorical(...)` is a draw conditional on the decision.
- **I need to finance a pension reform.** Use `dp.solve_olg` with the [dedicated OLG blocks](olg_reform.md) for the supported log-utility economy. A finite-life household alone takes prices as given. A reform also needs taxes, prices, inherited cohorts and a terminal economy.
- **I already have equilibrium equations.** Start with the [Dynare importer](dsge_mod_inspection.md) and check [named responses](dsge_parity_surface.md). For global time iteration, a [recursive companion](dsge_recursive_mod.md) identifies inherited states, observations, controls, domains and bounds. Only the source DSGE `.mod` goes to Dynare. PureMacro's DP and OLG syntax use their own readers.
- **I need a derivative.** Select a stationary equilibrium explicitly. Use [local sensitivities](dp_sensitivity.md) for smooth changes within its support. Re-solve a large reform and compare the chosen actions at both endpoints. For aggregate shocks and a changing household distribution see [nonlinear HANK](hank_nonlinear.md).

## Before interpreting a result

1. **Check timing and units.** Who has observed the shock? Is 0.01 a change of one percentage point or a proportional change? Does the pension refer to a wage per efficiency unit?
2. **Test an economic identity.** Reproduce a first-order condition, trace mass through the transition matrix or balance the budget at each date.
3. **Change the numerical approximation.** Refine savings choices, extend the transition horizon or evaluate equilibrium residuals away from the grid. Keep failed points visible.
4. **Explain the change.** Separate behavior from composition, compare fixed with endogenous prices, and check whether switching equilibria or binding constraints changes the conclusion.

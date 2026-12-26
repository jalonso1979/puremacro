> 🇬🇧 English · 🇪🇸 [Español](es/dynare_heterogeneity.md)

# Heterogeneous households in Dynare programs

[Download the notebook](tutorials/dynare_heterogeneity.ipynb)

PureMacro can calibrate household policies and a stationary distribution on a tensor grid, then compute first-order responses to current and anticipated shocks. The runner reads one `heterogeneity_dimension`, a household model and a separate aggregate model. It executes the supported commands in Python.

## Run the examples

The following paths refer to the `examples/heterogeneity` directory of a local Dynare 7.2 source distribution. The examples and their MAT files are external inputs.

Write \(G_{t,s}\) for the response at date \(t\) to news today of a unit shock at date \(s\). Column \(s=0\) is the response to an immediate innovation. Compare that column across horizons before treating it as a long-run prediction.

```python
from pathlib import Path
import puremacro as pm

directory = Path("dynare-7.2/examples/heterogeneity")
source = directory / "krusell_smith_1998_steady_state.mod"
report = pm.dynare.inspect(source)
assert report.exit_code == 0, report.summary()
study = pm.dynare(source)
ss = study.stationary
print(ss.parameters["beta"], ss.aggregate_residual)
print(ss.binding_nodes, ss.distribution.sum())
print(study.simulation.irfs["Y_eps_Z"][:5])
```

The computed capital market clears at a discount factor near 0.981692 on the declared grid. The MAT version uses a different grid and calibration. To load it, pass the directory explicitly.

```python
loaded = pm.dynare(directory / "krusell_smith_1998.mod", data=directory)
print(loaded.stationary.household_residual)
print(loaded.solution.G["K"]["eps_Z"][:5, :5])
```

The row and column indices of `G[variable][shock]` give the response date and the shock date, starting at zero. The entries measure responses to a unit shock known at the beginning. An ordinary IRF uses the first column times the declared standard deviation, starting at impact. The news example supplies a deterministic sequence.

```python
news = pm.dynare(directory / "hank_two_assets.mod", data=directory)
print(news.simulation.news)
print(news.simulation.levels[["Y", "K", "pi"]])
print(news.solution.linear_residual, news.solution.warnings)
```

Both one-asset HANK examples request 1,000 random periods. Ordinary inspection reports `HETEROGENEITY_STOCHASTIC_PATH`. Ordinary execution stops at that command with `ModExecutionError`. Its `results` attribute retains the stationary state and sequence solution. For theoretical responses and the finite moving-average covariance, use the explicit theoretical mode.

```python
theory = pm.dynare.theoretical(directory / "hank_one_asset_steady_state.mod")
print(theory.omissions)
print(theory.solution.covariance)
print(theory.irfs["Y_G"][:5])
```

The simulation invocation records `partial`, the requested number of periods and an effective count of zero. No random history is generated. `commands_executed` lists fully completed commands.

## Refine a loaded state

By default the MAT loader preserves the original policies. To solve the stationary equilibrium again at **the same parameters and on the same grid**, pass `refine_steady_state=True` to `pm.dynare` or `pm.dynare.theoretical`. After validating the MAT input, the runner adjusts policies, the distribution and aggregate levels jointly by Newton iteration in memory. It recomputes the invariant distribution and requires a maximum residual of 1e-9 before returning. Failed refinement stops execution. This option requires `heterogeneity_load_steady_state`.

```python
refined = pm.dynare(directory / "hank_two_assets.mod", data=directory, refine_steady_state=True)
print(refined.loaded_stationary.household_residual, refined.stationary.household_residual)
print(refined.stationary.minimum_multiplier, refined.stationary.minimum_slack)
print(refined.stationary.outside_grid_mass)
print(refined.solution.horizon_diagnostics[["impact_Y", "condition_lower_bound", "within_tolerance"]])
```

`loaded_stationary` retains the validated input and `stationary` gives the state used for linearization. In theoretical mode access both through `theory.results`. The minimum multiplier is the smallest Euler gap at a binding node. Minimum slack is the smallest distance from the bound among the remaining nodes. An empty set has no entry. `outside_grid_mass` reports the stationary mass choosing policies beyond the grid endpoints.

## Compare horizons and use observed innovations

`solution.horizon_diagnostics` solves the aggregate system again at 50%, 75% and about 117% of the requested horizon when the news sequence and system size permit. It compares up to ten initial periods, at most half the requested horizon. Each response path must differ by at most 1e-6 plus 1% of its peak absolute value in this window. `impact_Y` is the initial output deviation for the declared news. `impact_Y_eps_Z` uses a unit innovation without standard-deviation scaling. `horizon_stable` is `False` if any comparison fails and `None` if no comparison could be attempted. Passing this local check does not establish infinite-horizon convergence.

A stochastic program can apply the response matrices to **observed structural innovations**. Supply one column per aggregate shock in model units and one date per consecutive model period, in increasing order. The one-asset HANK columns are `G`, `markup` and `rstar`. The user determines the data frequency and shock identification. The filter assumes zero presample innovations and returns deviations from steady state by causal convolution with the first column of each response matrix. It rejects news programs and results with `horizon_stable=False`.

```python
import pandas as pd

innovations = Path("observed_structural_innovations.csv")
if innovations.is_file():
    observed = pd.read_csv(innovations, index_col=0)
    deviations = theory.solution.filter_innovations(observed)
    print(deviations.head())
```

## Scope and checks

* The reader accepts one Markov shock, one or two lagged household policies, next-period separable household terms, numeric lower bounds written as `⟂ a >= 0`, and `SUM(a)` in aggregate equations. Expectation terms such as `c(+1)^(-1/eis)` are evaluated on the future grid before averaging. Leads and lags are limited to one period.
* The supported order is `heterogeneity_compute_steady_state(variable=...)` or `heterogeneity_load_steady_state(filename=...)`, then optionally `heterogeneity_solve(truncation_horizon=...)` and `heterogeneity_simulate`. Use independent `stderr` shocks or nonoverlapping `periods` and `values` ranges. The latter produce first-order levels through the final declared shock date.
* In a `verbatim` block, only a restricted grammar for numeric assignments, grid construction and initial-guess fields is available. It provides `struct`, `rouwenhorst`, `linspace`, `logspace`, `reshape`, `ones`, `size`, elementwise arithmetic and selected scalar functions. The Rouwenhorst standard deviation is unconditional in logs and the stationary mean in levels is one. Host scripts and arbitrary functions cannot run.
* The aggregate levels in the guess remain fixed. Bounded least squares adjusts the declared free parameters to match the named targets or, by default, the equations with sums. Each target label must match one equation. Calibration requires optimizer convergence and a numerically full-rank target Jacobian. This is a local identification check. A time iteration initializes a coupled sparse Newton solve. The policy lottery uses multilinear interpolation with endpoint clipping. The stationary mass solves the balance equations on the same grid. PureMacro checks all aggregate equations after calibration.
* A MAT filename must be a simple stem in the authorized `data=Path(...)` directory. Inspection hashes the input, and execution checks the hash and validates the structure, parameters, histogram, grid and residuals. A loaded state cannot redefine free parameters. Use trusted MAT inputs up to 64 MiB. Policy order is the shock followed by the lagged household variables in declaration order.
* `stationary.household_residual` reports the maximum absolute equation error with binding constraints imposed. The scaled diagnostic divides each error by one plus the absolute contributions of policies and continuation terms to its local linearization. Using supplied policies directly triggers a warning for raw errors above 1e-6. A scaled error above 0.01, an aggregate error above 1e-7 or a stationarity error above 1e-8 blocks use of the supplied state.
* `solution.household_jacobians` combines backward policy responses with forward changes in the distribution. The aggregate solve holds deviations outside the truncation horizon at zero. Check `linear_residual`, `condition_lower_bound`, `peak_response` and `warnings`. A small equation residual alone cannot establish stability or horizon convergence.

## Evidence from the six unchanged 7.2 examples

These are native calculations. Independent tests check the full response matrix against a closed-form solution, the constrained Euler inequalities, distribution balance, and two-dimensional interpolation. No cross-engine equality is claimed.

| Program family | Computed grid and calibration | Maximum household error, computed / MAT / refined MAT |
| --- | --- | --- |
| Krusell–Smith | 90 nodes, beta 0.981692 | 3.15e-14 / 2.07e-4 / 8.53e-14 |
| One-asset HANK | 90 nodes, beta 0.981659, vphi 0.787756 | 2.84e-14 / 1.29e-4 / 6.67e-14 |
| Two-asset HANK | 600 nodes, beta_ss 0.971372, chi1 4.518015, vphi 1.967205 | 2.15e-12 / 0.655 / 1.19e-12 |

The largest aggregate residual across the three computed states was 3.1e-13. All three supplied MAT states triggered policy warnings when used directly. Refining the two-asset MAT state moved stationary output from 1 to 1.000429. The original and refined states both passed the horizon comparison.

**The two-asset program that computes its own steady state is sensitive to the horizon.** At 150, 300 and 350 periods, first-period output was 0.954433, 0.958807 and 1.200574. The linear residual was below 2e-10 at 300 periods. The estimated 1-norm condition lower bound rose from 3.77e9 to 7.90e10 between 300 and 350 periods. The Euler inequalities held at all 99 binding liquid and one binding illiquid grid points. Stationary mass outside the grid was below 1e-23.

This program fixes aggregate liquid holdings with `Bh - SUM(b)`. The MAT program uses a resource constraint in its place. PureMacro preserves each file's equations and flags the sensitive response as a finite-horizon diagnostic. It should not be interpreted as a converged prediction.

From the repository root, reproduce the six original runs, three MAT refinements and three additional 350-period solves. The check compares the longer-horizon impact diagnostic against a separate full solution at 350 periods.

```shell
PYTHONPATH=. python tools/reference_validation/check_heterogeneity.py dynare-7.2/examples/heterogeneity --out checks.json
```

## Why a longer horizon cannot select a unique path

A small residual shows that a path solves the equations at one horizon. To check uniqueness, work directly with the linearized equations on the **600-node grid** of `hank_two_assets_steady_state.mod`. The mass of the household distribution sums to one, leaving 599 independent coordinates. The lags of `i`, `w`, `K` and `p` bring the number of initial conditions to 603.

An ordered generalized Schur decomposition of the 1,821-dimensional system gives **605 stable roots**. The stable solutions span all 603 initial conditions. This leaves two independent changes to the path that decay over time and leave the initial conditions unchanged. At least one changes impact output. The largest stable root modulus is 0.990675 and the smallest unstable modulus is 1.020544. The maximum residual of the stable subspace is below \(3\times10^{-11}\).

Thus the computed example is locally indeterminate at first order on this grid. Selecting an output path would require an additional economic assumption. The result does not extend to the separate MAT specification. To repeat this check without a terminal date, run the following command from the checkout. The dense decomposition can take several minutes.

```shell
PYTHONPATH=. python tools/reference_validation/diagnose_two_asset_hank.py dynare-7.2/examples/heterogeneity/hank_two_assets_steady_state.mod --out determinacy.json
```

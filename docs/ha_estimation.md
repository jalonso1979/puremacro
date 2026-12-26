> 🇬🇧 English · 🇪🇸 [Español](es/ha_estimation.md)

# Can a one-asset model explain US wealth concentration?

[Download the notebook](tutorials/ha_estimation.ipynb) · [Dynamic model guide](dynamic_models.md)

A model can get the capital stock almost right while assigning the richest 1% of families only a tenth of their observed wealth share. Find out why by estimating two parameters of the [Aiyagari economy](dp_ha.md). Keep the top 1% share out of the objective so it provides a separate check.

Run the blocks in order with this release installed. From a checkout, run `python -m pip install -e .` at the project root. The data are packaged aggregates. The model solves directly for probability masses without drawing households or histories.

## 1. Decide what each observation measures

Use two US sources for 2022. The [Penn World Table 11.0](https://doi.org/10.34894/FABVLR) supplies capital stock divided by annual output-side GDP (`cn/cgdpo`, both at current PPPs), one minus the labor share and depreciation. The [Federal Reserve’s Survey of Consumer Finances](https://www.federalreserve.gov/econres/scfindex.htm) supplies **family net worth**, including housing, financial assets and debt. Its five imputations describe the same 4,595 public families. Compute each weighted statistic separately within each imputation and then average the five estimates.

```python
from importlib.resources import files

import matplotlib.pyplot as plt
import pandas as pd
import puremacro as pm
from puremacro import dp
from puremacro.models.wealth_targets import wealth_targets

observed = wealth_targets()
survey_se = pd.Series(observed.attrs["standard_errors"])
print(pd.DataFrame({"USA_2022": observed, "SCF_SE": survey_se}).round(5))
print(observed.attrs["sources"]["scf"]["definition"])
print(wealth_targets(floor_negative=True)["wealth_gini"])
```

The Gini falls from 0.8298 to 0.8246 if negative wealth is set to zero. The baseline retains debts. `SCF_SE` covers survey sampling and imputation using the published replicate weights. The blank for capital/output means there is no corresponding survey error estimate. The series also carries the survey covariance, source URLs and hashes in `attrs`. To reproduce the packaged statistics, see `tools/reference_validation/wealth_targets.py` in the checkout.

The model gives households just one asset, productive capital. We compare its distribution with net worth as a proxy. Household net worth and national capital have different coverage, and one cross-section can depart from a long-run distribution. Either difference can contribute to the discrepancies below.

## 2. Specify the annual economy

```python
path = files("puremacro.dp").joinpath("_examples/aiyagari.mod")
text = path.read_text()
print(text.split("transition;")[0])
fixed = dict(alpha=observed.attrs["alpha"], delta=observed.attrs["delta"],
             rho=.95, amax=400, nodes=240)
loaded = pm.load(path, params=fixed)
print(loaded.spec.explain())
```

The file contains a transition. Estimation uses the initial stationary equilibrium only. Fix the capital share and depreciation at their PWT values. Set risk aversion to 2 as in the file, log earnings persistence to 0.95 and the borrowing limit to zero. These are modeling choices. The three-state Rouwenhorst approximation describes log earnings with innovation standard deviation \(\sigma\).

For each trial discount factor \(\beta\) and \(\sigma\), PureMacro rebuilds the earnings process and solves for prices that clear the capital market. The endogenous grid method gives a continuous savings policy. Linear interpolation assigns mass to adjacent asset nodes. Solving stationary flow balance gives the joint distribution of **current** assets and earnings. Summing out earnings gives the weights for the Gini and wealth shares. If a percentile splits an asset node, only the required fraction counts. `nonpositive_share` measures current holdings at or below zero. `constrained_share` measures households choosing the borrowing limit for next period.

## 3. Estimate two parameters and reserve four checks

Minimize the sum of squared relative errors in capital/output and the Gini. Each scale \(s_j\) equals its observation \(d_j\) here. The resulting loss gives equal cost to equal proportional errors.

\[
Q(\beta,\sigma)=\sum_{j\in J}\left(\frac{m_j(\beta,\sigma)-d_j}{s_j}\right)^2.
\]

```python
selected = ("capital_output", "wealth_gini")
units = {name: float(observed[name]) for name in selected}
bounds = {"beta": (.84, .94), "sigma": (.12, .28)}
design = dict(targets=observed, bounds=bounds, moments=selected, scales=units)
fit = loaded.estimate(**design)
print(fit.summary())
print(fit.history.query("phase == 'search'").round(6))
```

The intervals are illustrative restrictions. `start` defaults to their midpoints. Supply `start={"beta": .85, "sigma": .26}` to try a different initial point. `scales` defaults to one for every fitted moment. All other observed rows have missing scale and contribution because they are held out. These rows come from the same survey and can be correlated with the Gini.

The estimate is about \(\beta=0.8872\) and \(\sigma=0.28\). **Dispersion reaches its upper bound.** Capital/output is 3.266 against 3.275, but the Gini is 0.535 against 0.830. The richest 1% own 3.77% of model wealth against 35.10% in the survey. The bottom half own 10.66% against 2.20%.

## 4. Separate equilibrium accuracy from empirical fit

```python
ss = fit.steady_state
print(ss.summary())
print(fit.jacobian)
print(fit.singular_values, fit.metadata["jacobian_relative_change"])
numerical = fit.validate(required=["market", "stationarity", "identification"])
empirical = fit.validate(tolerances={"scaled_residual": .05})
print(numerical.passed, empirical.passed)
print(*[c for c in empirical.checks if c.status == "fail"], sep="\n")
```

Expect `True False`. Markets clear and the maximum Euler violation is about \(8\times10^{-5}\). Requiring both relative gaps to be at most 5% fails on the Gini. That 5% is a decision rule for this exercise. It has no sampling interpretation.

Each entry of `jacobian` measures how a moment changes when the model is solved again after a parameter change. For rank and conditioning, divide rows by moment scales and multiply columns by parameter ranges. The scaled matrix has rank two and a condition number near 21.4. The last diagnostic compares finite differences at `step` and half that step, using inward differences at bounds. Full local rank does not establish a unique global optimum or justify standard errors at a boundary. `history` includes derivative probes and the final solve. `max_evals` caps the search evaluations alone.

## 5. Check the earnings approximation

Keep the asset grid and observations fixed. Edit one declaration and estimate again.

```python
five = text.replace("rho,sigma,3", "rho,sigma,5")
alt = dp.estimate_ha(five, params=fixed, **design)
print(alt.params, alt.active_bounds)
comparison = pd.DataFrame({"SCF": observed, "n_z=3": fit.moments.fitted,
                            "n_z=5": alt.moments.fitted}).drop("capital_output")
ax = comparison.iloc[::-1].plot.barh(figsize=(8, 4), width=.74,
                                    color=["#273554", "#069687", "#E39E35"])
ax.set_xlim(0, 1)
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

Five earnings states raise the fitted Gini to 0.577 and the top 1% share to 6.10%. Both gaps remain large. The following checks change one feature at a time, re-estimating both parameters each time.

| Change from the three-state baseline | Discount factor | Capital/output | Gini |
|---|---:|---:|---:|
| Baseline | 0.8872 | 3.266 | 0.5352 |
| `nodes=480` instead of 240 | 0.8872 | 3.267 | 0.5347 |
| Seven earnings states | 0.8843 | 3.256 | 0.5894 |
| Raise the upper bound for `sigma` to 0.35 | 0.8745 | 3.259 | 0.5506 |
| Lower `units["wealth_gini"]` to 0.10 | 0.8560 | 2.576 | 0.5366 |

With more weight on inequality, the model gives up substantial capital/output accuracy for a small Gini improvement. A finer asset grid alone explains little of the gap. If an equilibrium hits the numerical asset ceiling, estimation stops. Enlarge `amax` and refine `nodes` together before comparing results.

**Exercise.** Add `top10_share` to `selected`, rebuild `units` and `design`, and repeat the fit. Does the remaining top 1% discrepancy shrink? To examine other specifications without fitting again, `dp.ha_moments(fit.model)` recomputes the six statistics for the fitted economy. A model with zero net bond supply has no positive wealth denominator and is outside this estimator’s scope.

> 🇬🇧 English · 🇪🇸 [Español](es/dp_estimation.md)

# 10. Estimate a dynamic program from worker histories

[Download the notebook](tutorials/dp_estimation.ipynb) · [Dynamic model guide](dynamic_models.md)

Can ten observations per worker tell us how quickly unemployed workers find jobs, how often new hires lose them, and what an increase in benefits would cost? We will generate a **synthetic** panel, recover two known parameters with three estimators, and trace uncertainty into a policy experiment.

Run the Python blocks in order. They use the installed `job_flows.mod` example, [Bellman declarations](dp_modfiles.md), [implicit derivatives](dp_sensitivity.md), NumPy, pandas and Matplotlib. Replace the simulated observations with your own panel only after checking that its units, timing and sampling design match the experiment.

## 1. Establish the population benchmark

The state `status` is 0 for unemployment, 1 for a junior job and 2 for a tenured job. A junior worker earns 1, separates with probability `sep` and gains tenure with probability 0.25. A tenured worker earns 1.3 and faces half the separation risk. An unemployed worker receives `b` and can pay a utility cost to increase the hiring probability from 0.15 to `find`. An endogenous tax finances benefits.

```python
from importlib.resources import files

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from puremacro import dp

examples = files("puremacro.dp").joinpath("_examples")
source = examples.joinpath("job_flows.mod").read_text()
print(source)
truth = {"find": .59, "sep": .105}
population = dp.solve_mod(source, params=truth)
print(population.aggregates, population.prices)

f, s = truth["find"], truth["sep"]
relative = np.array([(s+.25)/f, 1., .5/s])
mass = relative / relative.sum()
np.testing.assert_allclose(population.distribution.ravel(), mass)
np.testing.assert_allclose(population.aggregates["Hires"], mass[0]*f)
```

At these parameters all unemployed workers search intensively. Normalize the mass of junior workers to one. Flow balance implies \(0.25=0.5s\,N_2\) for tenure and \(f N_0=s+0.25\) for junior jobs. Normalizing the three masses gives an independent check on the solver. In particular, `Hires` is an **unconditional flow** per person per period. Its ratio to `U` is a conditional hiring probability.

## 2. Measure the targets and their sampling uncertainty

Imagine observing 5,000 independent workers for ten periods. We observe both endpoints of each transition. We first construct one vector per worker, then estimate the covariance of its sample mean. This allows arbitrary serial correlation within the ten periods for a given worker.

```python
panel = population.simulate(5000, 10, seed=401, record=["status", "status(+1)"])
job, following = panel["status"], panel["status(+1)"]
worker = pd.DataFrame({
    "U": (job == 0).mean(axis=1),
    "Senior": (job == 2).mean(axis=1),
    "Hires": ((job == 0) & (following == 1)).mean(axis=1),
})
targets = worker.mean()
V = worker.cov() / len(worker)
print(pd.DataFrame({"target": targets, "se": np.sqrt(np.diag(V))}))
```

The estimator expects the **covariance of the target estimates**, including the sample-size adjustment. Dividing again by 50,000 would greatly understate uncertainty. Common shocks, household clusters, survey weights and unequal observation lengths require a covariance calculation tailored to that design. If a raw file ends in period 10 and lacks the successor of its final row, use the nine observed adjacent pairs within each worker.

## 3. Fit exact model moments

The keys in `bounds` select the parameters. The file supplies starting values of 0.55 and 0.12. Use `start` to change them and `params` to override fixed inputs. Each objective evaluation solves the model, including the tax, then differentiates that solution on the current policy support.

```python
bounds = {"find": (.35, .70), "sep": (.07, .17)}
fit = dp.estimate_mod(source, targets=targets, bounds=bounds, covariance=V)
print(fit.summary())
print(fit.jacobian)
print(fit.singular_values)
assert fit.rank == 2 and not fit.active_bounds
assert np.all(abs(fit.params - pd.Series(truth)) < 3*fit.stderr)
```

The estimates are about **0.58637** and **0.10325**, with standard errors of 0.00703 and 0.00183. The model has three moments and two unknowns. With inverse-covariance weighting, the minimized criterion is \(J\approx0.235\) on one degree of freedom, with \(p\approx0.628\). These synthetic moments give little evidence against the extra restriction. The test cannot establish that the model is true.

For a residual \(r=m(\theta)-\hat m\), the objective is \(r'Wr\). The default uses \(W=V^{-1}\), or identity if `covariance` is absent. Supply a positive definite `weight` to change it. DataFrames align by target name and arrays follow target order. With \(G=\partial m/\partial\theta'\), the parameter covariance is

\[
D V D',\qquad D=(G'WG)^{-1}G'W.
\]

This local approximation assumes correctly specified moments, a valid sampling covariance, an interior optimum and smooth local identification. The implementation uses a singular value decomposition of \(R G\,\mathrm{diag}(h)\), with \(R'R=W\) and parameter range widths \(h\). Numerical rank drops below a relative cutoff of \(\sqrt{\epsilon_{\rm machine}}\). Full rank cannot rule out weak empirical identification or another solution elsewhere. The `J` test requires the default inverse-covariance weight and more moments than parameters.

When the model is on disk, you can also pass the worker-level table directly to `puremacro.load(path).estimate(data=worker, bounds=bounds, covariance=V)`. The loader averages columns. You still supply the sampling covariance. The command `python -m puremacro.dp job_flows.mod --fit design.json` accepts an exact fit with JSON fields `targets`, `bounds` and optional `start`, `weight`, `covariance` and `max_evals`. Keep every array in target order.

## 4. Price a benefit reform and plot its uncertainty

Raise benefits from 0.45 to 0.50. The policy experiment keeps the estimated transition parameters fixed and solves both stationary economies. For each outcome the standard error uses the difference between the two parameter gradients. The two predictions share the same estimates.

```python
reform = fit.counterfactual({"b": .50})
print(reform.loc[["tax", "U", "E[V]"]])
np.testing.assert_allclose(reform.loc["tax", "change"],
                           .05 * reform.loc["U", "baseline"] / reform.loc["Payroll", "baseline"])

benefits = np.round(np.linspace(.30, .70, 9), 2)
experiments = [fit.counterfactual({"b": b}) for b in benefits]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for ax, name, units, title in zip(axes, ["tax", "E[V]"], [100, 1],
                                 ["Payroll tax (pp)", "Expected lifetime utility"]):
    y = units * np.array([r.loc[name, "change"] for r in experiments])
    se = units * np.array([r.loc[name, "std_error"] for r in experiments])
    ax.axhline(0, color="0.7", lw=.8)
    ax.axvline(.45, color="0.6", ls="--", lw=1)
    ax.errorbar(benefits, y, yerr=1.96*se, color="#006b72", marker="o", capsize=4)
    ax.set(title=title, xlabel="Benefit per period")
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Change from b = 0.45 with pointwise 95% intervals")
plt.show()
```

The tax rises about **0.413 percentage points**. Unemployment stays fixed because workers keep choosing intensive search. Lifetime utility for a draw from the stationary population rises about 0.119. The intervals reflect uncertainty in the two fitted parameters. They exclude uncertainty about the fixed inputs, equilibrium selection and the model itself. These are stationary comparisons and exclude the transition path.

## 5. Estimate by simulated method of moments

The same observables can be computed from simulated histories. Here the exact solution provides a benchmark for the simulation. In other applications the target may require an entire history. `DPSimulation` starts independent panels from the solved distribution. It reuses the same random streams across parameter values, a technique called common random numbers.

```python
record = ["status==0", "status==2", "(status==0)*(status(+1)==1)"]
design = dp.DPSimulation(record, n_agents=1500, periods=10, replications=3, seed=12)
smm = dp.estimate_mod(source, bounds=bounds, simulation=design,
                      targets=dict(zip(record, targets)), covariance=V.to_numpy())
print(smm.summary())
print(design.sample(dp.solve_mod(source, params=smm.params.to_dict())))
```

Without a callback each expression in `record` becomes a panel mean. The estimates should be near 0.5934 and 0.1064. Here `covariance` sets the objective weight. The `mc_se` column measures variation across independent replications divided by the square root of their count at the fitted inputs. Three replications illustrate the calculation but give an imprecise measure of simulation noise.

## 6. Infer parameters through an auxiliary regression

Suppose a labor study instead reports coefficients in a linear probability model predicting next period's unemployment from current unemployment and an intercept. Fit that same auxiliary model separately on each simulated panel. **Indirect inference** matches the average simulated coefficients to their empirical counterparts.

```python
def auxiliary(panel):
    x = (panel["status"] == 0).astype(float).ravel()
    y = (panel["status(+1)"] == 0).astype(float).ravel()
    X = np.column_stack([np.ones(len(x)), x])
    (alpha, rho), _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < 2:
        raise ValueError("Both employment groups must appear")
    return {"alpha": alpha, "rho": rho}

observed = auxiliary(panel)
aux_design = dp.DPSimulation(["status", "status(+1)"], n_agents=1500,
                             periods=10, statistics=auxiliary, replications=3, seed=12)
indirect = dp.estimate_mod(source, bounds=bounds, targets=observed, simulation=aux_design)
print(indirect.summary())
print(pd.DataFrame({"truth": truth, "exact": fit.params, "SMM": smm.params,
                    "indirect": indirect.params}))
```

The intercept is the separation rate among **all** employed workers. Because tenure protects workers, it is smaller than the structural separation probability for a junior worker. The slope measures the difference in next-period unemployment risks between today's two employment groups. The indirect estimates near 0.5931 and 0.1057 recover the underlying parameters using only these two coefficients.

## Exercises and worked solutions

### A. Recover the rates without optimization

Use the intercept and slope to derive the two rates. Explain why they can differ from the simulated estimates.

**Solution.** Write the coefficients as \(a,r\). Then \(a+r=1-f\). Flow balance implies \(a=(s+.25)/(1+.5/s)\). Solve the quadratic for its positive root.

```python
a, r = observed["alpha"], observed["rho"]
analytical = pd.Series({"find": 1-a-r,
                        "sep": (a-.25 + np.sqrt((.25-a)**2 + 2*a))/2})
print(pd.DataFrame({"analytical": analytical, "indirect": indirect.params}))
np.testing.assert_allclose(analytical, indirect.params, atol=.02)
```

The inversion uses the population mapping evaluated at sample coefficients. Indirect inference uses finite panels and a finite search grid. Increase the simulation size, change its seed independently of the observed sample and compare the estimates again.

### B. Can a stationary unemployment share identify effort cost?

**Solution.** Within a pure policy regime the cost changes utility but leaves the search decision and unemployment unchanged. A single target and a single parameter can still give rank zero. On the mixed branch of [the search model](dp_sensitivity.md), indifference makes cost informative about behavior. For the second fit, use illustrative targets of 24% unemployed and 25% intensive search among unemployed workers.

```python
flat = dp.estimate_mod(source, targets={"U": targets["U"]},
                       bounds={"cost": (.05, .20)}, covariance=[[V.loc["U", "U"]]])
print(flat.summary())
assert flat.rank == 0 and flat.stderr is None

search = examples.joinpath("search.mod").read_text()
print(dp.solve_mod(search).summary())
mixed = dp.estimate_mod(search, targets={"mu[0]": .24, "pi[0,1]": .25},
                        bounds={"cost": (.27, .33), "sep": (.09, .11)}, equilibrium=1)
print(mixed.summary())
print(mixed.counterfactual({"b": .61}).loc[["tax", "L"]])
assert mixed.rank == 2
```

The flat fit's returned cost is merely the starting point. The mixed fit recovers cost 0.29630 and separation 0.10263. On that branch the tax falls by one cent when benefits rise by one cent. Its policy response differs from the job-flow model's fixed intensive search.

## Scope and checks for research use

- Exact fitting inherits [the sensitivity limits](dp_sensitivity.md). Choose enumerated equilibria by zero-based ascending price index. Each evaluated point must pass the smoothness checks and preserve the starting policy support. A support change aborts the fit. Try economically justified separate bounds and starting values. These checks cannot prove global uniqueness or detect all intervening switches.
- `stderr`, `covariance` and the overidentification test are withheld for missing sampling covariance, numerically deficient rank, or parameters within one millionth of their range of a bound. A custom weight permits sandwich errors but suppresses the test.
- Simulation needs one stationary solution that supports `simulate`. Enumeration and finite lives are excluded. The auxiliary function must deterministically return the same names as the targets. Sample dimensions, timing and missing-data rules should match the empirical exercise. For nonlinear auxiliary estimators check finite-sample bias when panel sizes differ.
- Simulation uses a bounded coordinate search. The final poll changes each input by \(1/2048\) of its range, clipped to the bounds. The simulation `jacobian` uses secants with a default half-window of 2.5% of each range, clipped at bounds. Changing `step` probes sensitivity to this window. A local poll or a secant rank cannot establish identification across discrete jumps.
- Simulated estimates have no automatic structural standard errors or `J` test. `mc_se` is available with at least two replications. In simulated counterfactuals it uses paired changes across replications. For sampling uncertainty consider resampling independent observational units and repeating the full estimation, with an explicit treatment of simulation noise.
- `max_evals` limits search evaluations and excludes post-fit checks. Budget exhaustion raises an error. Use several starting points, inspect residuals, test held-out moments and check that the policy experiment stays economically meaningful.

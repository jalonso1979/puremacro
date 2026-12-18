> 🇬🇧 English · 🇪🇸 [Español](es/dsge_paths.md)

# 12. When does a shock change a decision?

[Download the notebook](tutorials/dsge_paths.ipynb) · [Dynamic model guide](dynamic_models.md)

Suppose a firm gets two pieces of bad news. Does it cut capacity, shut
down, or keep operating in anticipation of recovery? The answer depends on
the capacity it inherits after the first shock. We will trace those decisions
using common innovations and measure when a local approximation fails.

Run the Python blocks in sequence. First we check the timing on a growth
model with an exact solution. Then we follow the firm through a downturn.
Both examples come with PureMacro. For background, see
[local and global policies](dsge_local_global.md).

## 1. Give each policy the same news

In the growth model, log productivity evolves as
\(a_t=0.5a_{t-1}+e_t\). The household observes \(a_t\) and inherited capital
\(k_{t-1}\) before it chooses \(k_t\). One standard deviation of the innovation
equals 0.02. Row zero contains the first surprise. We solve once and reuse the
policy under several sequences of news.

```python
from importlib.resources import files
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from puremacro.dsge import solve_local_global, simulate_local_global

sources = files("puremacro.dsge").joinpath("_references")
capital, productivity = np.meshgrid(np.linspace(.083, .344, 15),
                                    np.linspace(-.127, .146, 13))
growth = solve_local_global(
    sources.joinpath("recursive_growth.pm"),
    points=np.column_stack((capital.ravel(), productivity.ravel())),
    local_order=2, orders=(8, 4), tol=1e-8, audit_quadrature_order=5, strict=True,
)
shock = np.r_[.02, np.zeros(11)]
paths = simulate_local_global(growth, shock, strict=True)
print(paths.initial_lags)
print(paths.linear_irf.head(3))
print(paths.accuracy_report()[["passed", "failed_dates", "max_kkt_residual"]])
```

A **response** is the level under the supplied shocks less the level under
the baseline for the same policy. The default baseline has zero innovations.
Each policy starts from the same inherited levels, then carries its own
decisions forward. In a nonlinear economy the baseline can move even with
zero innovations.

Choose the quantity that answers your question.

| Quantity | Calculation |
|---|---|
| `paths.levels.loc["global"]` | Global policy with the original nonlinear identities |
| `paths.baseline.loc["local_2"]` | Quadratic control policy under the baseline, with the same identities |
| `paths.responses.loc["local_1"]` | Linear control policy with nonlinear accounting, shock minus baseline |
| `paths.linear_irf` | First-order perturbation of every variable, for a Dynare comparison |
| `paths.pruned_irf` | Second-order perturbation of every variable with pruning, available for `local_order=2` |

The first row of `linear_irf` gives approximately 0.011296 for output,
0.007754 for consumption, 0.003541 for saving and 0.020000 for log productivity.
The regression test checks all four series over twelve dates against a
Dynare 7.2 run of the same source at an absolute tolerance of \(10^{-10}\).
The nonlinear production identity makes output rise by
\(\bar y[\exp(0.02)-1]\), slightly more than \(\bar y\,0.02\) in the linear
response. These columns answer different economic questions.

Pruning carries first- and second-order components separately. Only the
first-order components enter subsequent quadratic terms. In contrast,
`local_2` evaluates the quadratic control rule directly at the state reached
after each decision. The two paths can diverge over time.

## 2. Check the accounting and the saving rule

With log utility and full depreciation the exact solution is
\(k_t=0.33\times0.95\,y_t\). Compute the benchmark recursively, using the
benchmark's own capital each period. Feeding the global policy's inherited
capital into the benchmark would hide accumulated error.

```python
k_prev, a_prev = paths.initial_lags[["k", "a"]]
exact = []
for e in shock:
    a_prev = .5*a_prev + e
    k_prev = .33*.95*np.exp(a_prev)*k_prev**.33
    exact.append(k_prev)

for method in ("local_1", "local_2", "global"):
    frame = paths.levels.loc[method]
    np.testing.assert_allclose(frame.c + frame.k, frame.y, atol=1e-12, rtol=0)
    print(method, np.max(np.abs(frame.k - exact)))
np.testing.assert_allclose(paths.levels.loc["global"].k, exact, atol=1e-5, rtol=0)
fig = paths.plot_irfs(["y", "c", "k"])
plt.show()
```

All three policies balance resources because the companion reconstructs
consumption from the solved saving decision. This alone says little about
optimality. At each realized state the audit integrates the future Euler
equation using five quadrature nodes. The next realized shock has no role in
this expectation. Here the largest absolute Euler residual is about
\(4.21\times10^{-4}\) for the linear rule, \(5.84\times10^{-7}\) for the
quadratic rule and \(1.51\times10^{-5}\) for the global policy. Near the steady
state the quadratic approximation is particularly accurate. Compare with
[the wider state sample](dsge_local_global.md) before choosing a method.

## 3. Diagnose a shutdown

The firm tracks current demand and pays to adjust capacity. Its companion
imposes \(0\leq k_t\leq 0.3\). We start from \(k_{-1}=0.05\) and
\(a_{-1}=0\). An extreme stress test delivers innovations −0.15 and −0.04,
then zeros. Demand follows \(a_t=0.45a_{t-1}+e_t\), so the second demand
deviation is −0.1075. The first innovation is 7.5 standard deviations. This
scenario measures the consequences of a downturn, without estimating its
probability.

```python
firm = solve_local_global(
    sources.joinpath("recursive_capacity.pm"),
    points=[[0., -.15], [.06, -.12], [.05, 0.]],
    adaptive=True, max_nodes=120, tol=1e-7, project_bounds=True,
    audit_tol=.003, audit_quadrature_order=5, strict=True,
)
demand = pd.DataFrame({"e": [-.15, -.04] + [0.]*6})
slump = simulate_local_global(firm, demand, strict=True)
print(slump.levels.k.unstack("method").round(6))
print(slump.binding_dates)
print(slump.accuracy_report().loc["shock"].T)
print(slump.residuals.loc["shock"].loc["global"].head(3))
print(slump.kkt_residuals.loc["shock"].loc["global"].head(3))
assert slump.binding_dates.index.get_level_values("date").tolist() == [0, 1]
fig = slump.plot_constraints("k", figsize=(8, 3.7))
fig.axes[0].set_ylabel("Chosen capacity")
plt.show()
```

![Capacity by date, with two binding global choices and three negative local choices](assets/dsge_paths.svg)

*The global solution shuts down for two dates and reopens at date 2 with
capacity about 0.00836. The linear rule first recommends −0.01394 and takes
one extra period to return to positive capacity.*

`project_bounds=True` repairs only the initial guess used by the solver.
Negative local choices remain visible. The local rule inherits negative
capital at date 1, outside the declared state domain. The date of the first
violation and that of the first domain exit can differ.

For a lower bound the expected adjustment residual must be nonnegative.
A positive residual on a shutdown date can therefore coexist with a zero
Karush–Kuhn–Tucker (KKT) residual. `binding_tol` measures proximity to an
endpoint. The path checks control bounds separately with a numerical allowance
of \(10^{-10}\). Increasing `audit_tol` cannot make a negative choice feasible.

## 4. Exercises with worked solutions

**How much does the second surprise cost?** Use the first surprise in both
runs. Compare the extra effect on reopening. Dates before the second surprise
must have zero response.

```python
one_hit = demand.copy()
one_hit.loc[1, "e"] = 0.
extra = simulate_local_global(firm, demand, baseline=one_hit)
print(extra.responses.loc["global", "k"].head(4))
print(extra.accuracy_report()[["passed", "max_kkt_residual"]])
assert abs(extra.responses.loc[("global", 0), "k"]) < 1e-12
assert extra.responses.loc[("global", 2), "k"] < 0.
```

The two economies enter date 1 with zero capacity. The extra shock depresses
capacity at date 2 by about 0.0085. Near a switching point small interpolation
errors can change which date appears to be the first reopening. Recheck the
result with a tighter tolerance and a larger node budget before interpreting
very small positive choices.

**What happens beyond the declared domain?** Keep inherited capital at 0.20,
set inherited productivity to 0.01 and surprise the growth economy in the
second period. Inspect the first failed date.

```python
stress = simulate_local_global(
    growth, [.01, .18, 0.], initial_lags={"k": .20, "a": .01},
)
print(stress.states.loc["shock"].loc["global"])
print(stress.diagnostics.loc["shock"].loc["global"][["state_inside", "failure"]])
assert not stress.passed
assert stress.levels.loc["global"].iloc[1:].isna().all().all()
```

At date 1 productivity reaches 0.1875, above 0.15. The global experiment
records the state, stops that path and leaves unavailable decisions missing.
The baseline remains available. A local rule can continue outside the box if
its equations remain defined, and those dates fail its domain audit. Widening
a domain requires solving again and checking the new approximation.

## Reading your own experiment

- Pass a matrix in the source `varexo` order. One row advances one period.
  DataFrame headers must match the shock names and dates must be unique,
  increasing and aligned across runs. Use realized innovations in model units.
  No additional covariance transformation or rescaling is applied.
- `initial_lags` uses normalized lagged variable names such as `"k"`, in
  levels. Omitted entries use the deterministic steady state. `states` uses
  the companion’s `observe` order. The first reported stock is the date-zero
  choice. The source restrictions of [recursive companions](dsge_recursive_mod.md)
  apply. Responses are conditional on the two supplied sequences. They do
  not average over possible future histories.
- `accuracy_report()` returns a fresh table by scenario and method.
  `first_exit` refers to a realized state. `max_exit_mass` concerns the
  conditional quadrature nodes. Any positive mass outside the domain fails
  that audit. This finite rule cannot certify the full support of Gaussian
  shocks.
- `passed` requires an accepted original solution and successful audits on
  both global paths. `strict=True` raises on failure. Local failures remain
  available for comparison. The separate linear and pruned references have
  no constraint enforcement. No path test establishes accuracy at every state.

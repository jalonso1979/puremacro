> 🇬🇧 English · 🇪🇸 [Español](es/dp_decisions.md)

# Search equilibria and retirement decisions

## How many taxes finance the same benefit?

In `search.mod` employed workers earn one unit less a tax. Unemployed workers receive a benefit of 0.60 and choose how hard to search. Effort costs 0.30 and raises the probability of finding a job next period from 0.20 to 0.70. Ten percent of jobs end each period. Today's employment finances today's benefits.

The last lines of the [DP file](dp_modfiles.md) describe the uncertainty and the government budget. Each worker chooses effort before the employment draw.

```text
transitions;
  job(+1) ~ bernoulli(job*(1-sep) + (1-job)*(.2+.5*effort));
end;
aggregates; L = job; Search = effort; end;
clear = tax*L - b*(1-L);
solve(method=policy_iteration, equilibria=enumerate, ties=mix);
```

Run these blocks in sequence with the installed examples.

```python
from importlib.resources import files
from puremacro import dp

examples = files("puremacro.dp").joinpath("_examples")
source = examples.joinpath("search.mod").read_text()
result = dp.solve_mod(source, params={"b": .60})
assert len(result.equilibria) == 3
for eq in result.equilibria:
    print(eq.price, eq.distribution[0], eq.action_probabilities[0][1])
    assert abs(eq.clearing_residual) < 1e-12
    assert eq.bellman_residual < 1e-12
assert len(dp.solve_mod(source, ties="pure").equilibria) == 2
```

| Tax | Unemployment | Probability of high effort among unemployed workers |
|---:|---:|---:|
| 0.085714 | 12.50% | 100% |
| 0.188421 | 23.90% | 23.69% |
| 0.300000 | 33.33% | 0% |

High search effort increases employment, spreads the cost of benefits across more workers and keeps the return to getting a job high. The reverse holds in the high-tax equilibrium. At the middle tax, workers are indifferent. The government budget pins down how many unemployed workers search intensively. The solver combines **stationary masses over state and action**, then divides by the mass in each state to recover conditional choice probabilities. The aggregate `Search` counts high effort in the whole population.

`dp.enumerate_equilibria(dp.load_mod(source), ties="mix")` performs the same enumeration. It checks each supported action for optimality, verifies stationarity and checks the clearing residual. Results are restricted to the supplied price interval. An empty tuple means no qualifying equilibrium there. `ties="pure"` omits interior randomization.

**Scope.** Enumeration requires one binary state, two actions, one price and no extra shocks. Exactly one state allows both actions. Each pure policy must induce an irreducible chain. The price may enter the payoff affinely. Feasibility, probabilities and aggregate definitions must be independent of price. Clearing must be affine in the price for fixed aggregates and affine in the aggregates for fixed price. This admits `tax*L`. The solver rejects unsupported forms and unidentified mixtures.

For a fixed tax, replace the price declaration by a parameter and omit clearing and enumeration. The transition also works with `model.bernoulli("job", expression)` in Python. Stationary NumPy VFI and policy iteration allow additional exogenous Markov shocks independent of the employment draw conditional on today's state and action. Aggregation averages over possible successors. Simulated paths draw realized outcomes.

## When does a finer asset grid change retirement?

```python
retirement = examples.joinpath("retirement.mod").read_text()
report = dp.refine_decision(
    retirement, state="assets", event="retire",
    nodes=[17, 33, 65, 129, 257], params={"pension": 1.068},
)
print(report[["nodes", "initial_value", "mean_period_given_event", "changed_share"]])
assert report.mean_period_given_event.tolist() == [4, 4, 3, 3, 3]
assert report.changed_share.tolist()[1:] == [0., 1., 0., 0.]
```

At a pension of 1.068 the cohort retires one period earlier when the grid grows from 33 to 65 points. A small change in value can move everyone across the decision threshold. This exercise measures sensitivity to the asset grid while keeping the economic model fixed.

The first size must match the declared grid. Each subsequent grid subdivides each existing interval equally. Use finite-horizon NumPy VFI with fixed prices and no terminal array. For ambiguous stationary shock distributions, supply `newborns` explicitly.

The binary expression `event` uses zero-based `age`. The table reports the first occurrence in **one-based periods**. `first_event_mass` accounts for survival and `no_event_probability` includes death before the event. `changed_share` compares successive grids for households with the same initial conditions, shocks and survival history. It detects offsetting switches even if two grids have identical aggregate event rates.

For a separate experiment on the fiscal cost of protecting existing retirees, see [Who pays to protect current retirees?](pension_reform.md).

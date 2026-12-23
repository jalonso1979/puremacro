> 🇬🇧 English · 🇪🇸 [Español](es/dp_modfiles.md)

# Dynamic programs in a `.mod` file

Write the household or firm's objective and constraints as equations, save a
text file, and solve it with `puremacro.dp.solve_mod`. The reader compiles the
declarations to the existing [`dp.Model`](dp.md), so file and Python models use
the same VFI, EGM and HJB solvers. Ordinary solves return a `DPSolution`.
With `equilibria=enumerate`, the result is an `EquilibriumSet`. See
[search equilibria and retirement decisions](dp_decisions.md) for random
transitions, mixed strategies and checks across asset grids.

This is **Puremacro's DP language with Dynare-style syntax**. These files are
not DSGE equilibrium systems and are not executable by Dynare itself. Use
`puremacro.dsge.load_mod` for ordinary Dynare DSGE files.

The [dynamic model tutorials](dynamic_models.md) cover [continuous search with categorical transitions](dp_categorical.md) and [equilibrium derivatives](dp_sensitivity.md). For [pension reforms](olg_reform.md) use the dedicated `dp.solve_olg` reader.

## Write the decision and its timing

A machine earns operating profits at its current wear level. Replacement costs four units today and resets wear next period. Keeping the machine increases wear by one, up to four. The firm chooses the action. The transition equation determines the next state.

```text
parameters beta cost;
beta = .95; cost = 4;
state wear = [0, 1, 2, 3, 4];
discrete replace = [0, 1];
bellman;
  choose replace;
  profit = 5 - wear - cost*replace;
  maximize profit;
end;
transitions;
  wear(+1) = (1-replace)*min(wear+1, 4);
end;
solve(method=policy_iteration, tol=1e-10);
```

```python
from importlib.resources import files
from puremacro import dp

machine = files("puremacro.dp").joinpath("_examples/replacement.mod").read_text()
print(dp.explain_mod(machine))
for cost in [2, 4, 8]:
    s = dp.solve_mod(machine, params={"cost": cost})
    print(cost, s.grids["wear"][s.policy("replace")[:, 0] == 1].min())
```

The replacement thresholds are **1, 2 and 3**, respectively. At cost four, the five optimal actions agree with independent evaluation of all 32 stationary replacement policies. The machine cycles through wear levels 0, 1 and 2, giving a long-run replacement rate of one third. With the stationary distribution requested, `s.mean("replace")` reports that rate for the corresponding calibration. To inspect your own file before solving it, run `puremacro-dp machine.mod --explain`.

For grid policies, the stationary distribution is the long-run occupation measure from the initial distribution (uniform by default). PureMacro finds each closed class and weights it by the probability of eventually entering it. This also gives an average over the phases of a periodic replacement cycle. In the lower-level `puremacro.vfi.stationary_distribution` function, pass `mu0` for a different initial population. The default `max_iter=None` solves directly. An integer budget requires a forward iterate or the mean of a detected complete cycle to match that solution within `tol` before the budget expires.

`maximize` takes the one-period payoff. The solver adds discounted expected continuation value. Specify free next states as `choose a(+1);`. If a discrete action is also declared, include it in the comma-separated list. A grid transition may depend on current states and shocks, today's action and freely chosen next states. The implied value must land on the declared grid. An action leading off-grid is infeasible. This form supports stationary grid solvers and finite-horizon VFI.

On a stationary NumPy grid, `policy_iteration` evaluates each policy by solving its sparse linear system, then improves the policy. It returns `s.raw.bellman_residual` and `s.raw.value_error_bound`. For a discounted Bellman operator the bound is the residual divided by one minus the discount factor when the transition probabilities sum to one. It measures error on the **chosen grid**. To examine discretization error in the shipped growth example, run the same equations with several grid sizes and compare with its analytical saving policy.

```python
import numpy as np

growth = files("puremacro.dp").joinpath("_examples/growth.mod").read_text()
for nodes in [51, 101, 201]:
    s = dp.solve_mod(growth, params={"nodes": nodes}, method="policy_iteration")
    exact = .36 * .95 * s.grids["k"]**.36
    print(nodes, np.max(np.abs(s.policy("k(+1)")[:, 0] - exact)))
```

The maximum saving errors are 0.0179, 0.0120 and 0.00646 units of capital. Each grid solves its own Bellman equation to a residual below 4 × 10⁻¹⁵. The finite-grid algorithm is described in the [QuantEcon lecture on discrete dynamic programming](https://python-advanced.quantecon.org/discrete_dp.html).

## Combine saving and irreversible retirement

In `retirement.mod`, the household chooses savings and whether to retire. `retired(+1) = retire` records its decision for the next period. The constraint `retire >= retired` keeps retired households out of the workforce. Current income is the wage while working and the pension upon retiring. The five-period model uses backward induction and a zero terminal value.

```python
retirement = files("puremacro.dp").joinpath("_examples/retirement.mod").read_text()
for pension in [1, 1.25]:
    s = dp.solve_mod(retirement, params={"pension": pension})
    print(s.mean("retire"))
```

In this deterministic calibration the cohort starts working with zero assets. With a pension of 1 it retires in period four. Raising the pension to 1.25 moves retirement to period three. The policy also specifies saving and retirement at every other grid point, including states this cohort never visits.

## A complete VFI model

Save this as `growth.mod` to run the terminal commands below. The Python example reads the equivalent model shipped with PureMacro. Use `dp.solve_mod("growth.mod")` to solve your edited file.

```text
parameters beta alpha;
beta = 0.95;
alpha = 0.36;
state k = geomspace(0.01, 2.0, 300);

model(name='Growth by value function iteration');
  c = k^alpha - k(+1);
  reward = log(c);
end;
constraints;
  c > 0;
end;
solve(method=vfi, tol=1e-9, distribution=false);
```

```python
from importlib.resources import files
from puremacro import dp

examples = files("puremacro.dp").joinpath("_examples")
sol = dp.solve_mod(examples.joinpath("growth.mod").read_text())
print(sol.summary())
consumption = sol.policy("c")
next_capital = sol.policy("k(+1)")
```

Here `k` is current capital and `k(+1)` is next period's capital, chosen on the
declared grid by VFI. The compiler supplies the Bellman problem; there is no
need to write an Euler equation or a Python return-function closure. In this
log-utility/full-depreciation model, the continuous exact policy is
`k_next = alpha*beta*k**alpha`, which provides an independent accuracy check.
The finite grid introduces approximation error.

The equivalent command-line calls are:

```bash
puremacro-dp growth.mod --check
puremacro-dp growth.mod
python -m puremacro.dp growth.mod --param beta=0.97
```

`--check` validates and compiles declarations but performs no numerical solve.
It does not certify convergence, grid accuracy or economic assumptions.

## Income risk and saving

```text
parameters beta gamma r w;
beta = 0.96; gamma = 2; r = 0.02; w = 1;
state a = 40*linspace(0, 1, 120)^2;
exogenous z = rouwenhorst(rho=0.9, sigma=0.15, n=5);

model;
  c = (1+r)*a + w*exp(z) - a(+1);
  reward = crra(c, gamma);
end;
constraints; c > 0; end;
aggregates; A = a; C = c; end;
solve(method=egm, tol=1e-9);
```

EGM uses continuous saving policies between grid nodes. Its supported budget
and preference restrictions are unchanged; choosing another method does not
change the declared economic problem. Use `method=vfi` for the discrete
grid-search solution. Multiple `state` declarations and one `discrete` choice
are supported by the underlying VFI compiler.

For one-asset EGM, the solver verifies the affine budget from the equations,
including local aliases, and checks the next-asset coefficient separately from
income scale. Nonlinear terms or extra constraints cannot be accepted just
because they vanish at grid nodes. Custom functions of exogenous income remain
supported; use VFI for general asset-dependent schedules or constraints. See
the [one-asset EGM restrictions](dp.md).

```python
household = files("puremacro.dp").joinpath("_examples/household.mod").read_text()
model = dp.load_mod(household)  # validates, never solves
egm = dp.solve_mod(household)   # honors the file's solve options
vfi = dp.solve_mod(household, method="vfi", tol=1e-10)
alternative = dp.solve_mod(household, params={"r": 0.01})
```

Python solve options override file options. Calibration overrides apply before
dependent calibrations and grids are evaluated. Names must be declared in the
file. `model.solve(...)` uses the ordinary Python API defaults, not the optional
file command; `solve_mod` applies that command explicitly.

## Declaration reference

| Declaration | Meaning |
|---|---|
| `parameters beta gamma; beta=.96; gamma=2;` | Declare and calibrate once, in dependency order. Arrays are allowed for age-varying parameters. |
| `state a = linspace(0, 40, 120);` | Endogenous state on an increasing finite grid. Its next value is a choice unless a transition determines it. |
| `bellman; choose a(+1), h; maximize log(c); end;` | List all choices and give the flow payoff. Define local expressions such as `c` before `maximize`. |
| `transitions; retired(+1) = retire; end;` | Deterministic update on the declared state grid. |
| `continuous search = [0,1];` | One bounded control for a categorical problem. |
| `transitions; g(+1) ~ categorical([p,1-p]); end;` | One probability per level in the declared order of `g`. |
| `transitions; job(+1) ~ bernoulli(p); end;` | Probability of reaching state 1 given today's decisions, with one binary state. |
| `exogenous z = ar1(rho=.9, sigma=.2, n=5);` | Gaussian AR(1), Tauchen by default; `method=rouwenhorst` selects that discretization, which reproduces `rho` and the variance exactly. Tauchen warns when `n` is too small to do so. |
| `exogenous z = markov([.5, 1.5], [.9,.1; .2,.8]);` | Explicit row-stochastic Markov chain. Nested lists also work. |
| `discrete h = [0, 1];` | One contemporaneous discrete choice; include its reward/cost in the model. |
| `taste_shocks = sigma_h;` | EV1 taste shocks for the existing discrete-choice EGM solver. |
| `model; c = ...; reward = ...; end;` | Named local expressions and exactly one objective. `# c = ...` is also accepted. |
| `constraints; c > 0; end;` | Feasibility conditions, using the DP expression language. |
| `aggregates; A = a; C = c; end;` | Integrals under the solved distribution; timing follows the declared expression. |
| `price r = [-.01, .04]; clear = A - K_demand;` | One endogenous price bracket and scalar stationary market-clearing residual. Define demand as an expression using declared parameters/locals. |
| `discount patience;` | Use a calibrated parameter named `patience` instead of `beta`. |
| `horizon = 30; survival = full(30,.99);` | Finite horizon and optional survival vector. `age` starts at zero. |
| `terminal = ...; newborns = ...;` | Optional arrays with the shapes required by `Model.horizon`. |
| `control c; drift a = r*a + z - c; discount_rate rho;` | Continuous-time model, solved by HJB. Use `jump(values, rates)` for its shocks. |
| `solve(method=egm, tol=1e-9);` | Optional final command. Only `solve_mod` executes it. |

Calibration expressions allow arithmetic, `^`, arrays, previously calibrated
parameters, `linspace`, `geomspace`, `logspace`, `full`, `exp`, `log`, `sqrt`,
`abs`, and binary `min`/`max`. Matrix columns require commas; semicolons separate
rows. Grids and calibration arrays are limited to one million elements by this
reader, and AR(1) transition matrices are bounded by the same limit. The Python
API remains available for larger inputs. Multiple independent shock chains are
combined by the existing compiler; their product can still be large.

The final `solve` accepts `method`, `backend`, `tol`, `howard`, `max_iter`,
`distribution`, `xtol`, and `max_evals`, subject to the selected engine.
For [equilibrium enumeration](dp_decisions.md), use only `equilibria=enumerate`,
optional `method=policy_iteration` and `ties=pure` (default) or `ties=mix`.
Explicit options that the engine would ignore are rejected: `backend` and
`howard` for EGM/HJB; `tol`, `max_iter` and `howard` for finite horizons; and
`xtol`/`max_evals` without equilibrium prices. Finite-horizon and equilibrium
solves require a distribution, so `distribution=false` is rejected there.
Python overrides are checked after merging with file options; omitted options
retain the ordinary solver defaults. See [DP solvers](dp.md).
Aggregate-risk/Krusell–Smith declarations
remain available through the Python API and are not part of this file grammar.

Comments use `//`, `%`, or `/* ... */`. Declarations end in semicolons. The
reader reports file names and statement line numbers and rejects unknown
commands, duplicate declarations, incomplete blocks and unsupported options.
It does not execute Python/MATLAB scripts, macros or includes. Custom economic
functions can be registered explicitly with
`dp.load_mod(source, functions={"tax": my_tax})`, under the existing
`Model.functions` contract; a file cannot define or import such functions.

## Examples and evidence

The package includes nine DP files and a [separate OLG example](olg_reform.md).

```python
from importlib.resources import files
from puremacro import dp

source = files("puremacro.dp").joinpath("_examples/household.mod").read_text()
sol = dp.solve_mod(source)
```

The other names are `growth.mod`, `lifecycle.mod`, `replacement.mod`, `retirement.mod`, `search.mod`, `training.mod`, `training_insurance.mod` and `job_savings.mod`. Tests compare file and
Python declarations under VFI, EGM and HJB, independently enumerate a two-state
Bellman maximum, check a final-age choice analytically, and compare growth
policies to the closed form. These are numerical/compiler checks; they do not
establish empirical validity. Use [result audits](result_audits.md) and explicit
grid refinement for the supported solved-result types.

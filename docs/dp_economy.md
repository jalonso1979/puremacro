> 🇬🇧 English · 🇪🇸 [Español](es/dp_economy.md)

# 13. Who gains when payroll taxes fund an equal transfer?

[Download the notebook](tutorials/dp_economy.ipynb) · [Dynamic model guide](dynamic_models.md)

[Explore 21 tax reforms](assets/redistribution.html#en)

Start with an economy in which every worker pays 5% of earnings and receives the same per-person transfer. At date 0 the government announces that the rate will reach 8% at date 1 and 12% at date 2. Nobody pays more today. Will consumption change right away? Who values the new insurance enough to accept a lower long-run capital stock?

## From a saving problem to two markets

Households have the preferences and employment risk of [chapter 7](dp_ha.md). Labor supply is fixed. Efficiency is \(e^z\), with \(z\) following a three-state Markov chain. The only way to move wealth across dates is saving in capital. Let \(D_t\) be the common rebate. Given prices, each household solves

\[
V_t(a,z)=\max_{a'\ge0}\left\{u(c)+\beta\sum_{z'}P_{zz'}V_{t+1}(a',z')\right\},
\quad c=(1+r_t)a+(1-\tau_t)w_t e^z+D_t-a'.
\]

Two numbers are unknown on each date. Beginning capital \(K_t\) determines prices through the firm’s marginal products. The rebate determines disposable income. Both have to be consistent with the distribution \(\mu_t\) of assets and efficiency.

\[
K_t=\int a\,d\mu_t,\qquad D_t=\int\tau_t w_t e^z\,d\mu_t.
\]

```python
from importlib.resources import files
import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm
from puremacro import dp

source = files("puremacro.dp").joinpath("_examples/redistribution.mod")
text = source.read_text()
print(text)
economy = pm.load(source)
print(economy.spec.explain())
```

| Block | What the declarations mean |
|---|---|
| `inputs` | These levels may vary by date. The grid, preferences and shock law stay fixed. |
| `unknowns` | Initial numerical guesses. A guess must imply feasible income and a stationary return with `beta*(1+r)<1`. |
| `model` | Define prices in order. `mean(exp(z))` uses the invariant probabilities of the exogenous chain. |
| `household` | Define disposable labor income by shock. The supported household has one asset, a common net return, CRRA or log utility and no labor choice. |
| `aggregates` | Each right side is integrated over the current joint distribution. `a` is inherited wealth and `a(+1)` is today’s saving. |
| `equilibrium` | Write one equality per unknown. For `K=assets` the signed residual is `K-assets`. |
| `checks` | Write independent identities as expressions that must vanish. An unsuccessful check raises an error even if the iteration converged. |
| `transition`, `terminal` | A short vector starts at date 0. The terminal level fills remaining dates. A scalar applies through the last transition period. Unspecified terminal levels revert to baseline. |

Write the treasury check as `treasury=tau*w*L-rebate;`. The difference measures unspent revenue in goods. A positive value means the government kept part of the tax. Comparisons such as `treasury=tau*w*L==rebate;` are rejected in `checks` because a false comparison could otherwise count as zero error. Use indicators such as `low_share=z<0;` in `aggregates` to measure population shares.

## Check the timing and the fiscal rule

PureMacro solves the two stationary endpoints with damped Newton steps. For a trial path of capital and transfers it works backward on household decisions and pushes the population forward using both neighboring asset nodes. Broyden updates the entire path of unknowns. This is a perfect-foresight experiment after the announcement. Households still face individual risk.

```python
x = economy.solve()
p = x.path
print(x.summary())
print(x.initial.levels[["K", "C", "r", "w"]])
print(x.terminal.levels[["K", "C", "r", "w"]])
print(x.markets.abs().max(), x.checks.abs().max())

mu = x.distributions
capital = mu.sum(axis=2) @ economy.spec.assets
np.testing.assert_allclose(capital[:-1], p.K, atol=1e-8, rtol=0)
np.testing.assert_allclose(capital[1:], p.next_assets, atol=1e-10, rtol=0)
np.testing.assert_allclose(p.rebate, .64 * p.tau * p.Y, atol=1e-8, rtol=0)
np.testing.assert_allclose(mu.sum(axis=(1, 2)), 1., atol=1e-11, rtol=0)
assert p.market_residual.max() < 1e-8 and p.check_residual.max() < 1e-8
```

The 160 dates imply 161 distributions. The last is inherited by the terminal economy. In this calibration consumption rises on announcement from 1.44444 to 1.44916 while capital is still 4.91590. The steady-state capital stock eventually falls to 4.84287. The transfers reduce exposure to earnings risk and the incentive for precautionary saving.

```python
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
for col, label in [("K","Capital"), ("C","Consumption")]:
    ax[0].plot(100*(p[col]/x.initial.levels[col]-1), label=label)
ax[0].axhline(0, color="#777", lw=.8)
ax[0].legend()
ax[0].set(xlabel="Date", ylabel="Change from baseline (%)")
a = economy.spec.assets
for j, z in enumerate(economy.spec.efficiency):
    ax[1].plot(a[a <= 20], x.cev_percent[a <= 20,j], label=f"z = {z:.2f}")
ax[1].axhline(0, color="#777", lw=.8)
ax[1].legend()
ax[1].set(xlabel="Inherited assets", ylabel="Consumption equivalent (%)")
plt.show()
```

## Verify welfare in the other direction

`cev_percent` solves for a permanent percentage increase in baseline consumption that gives each initial household the same utility as the reform. `welfare_percent` makes the comparison before the household knows its initial state. Averaging percentage gains need not give that answer. For \(\gamma=2\), utility is \(1-1/c\). Recover the same welfare change by integrating consumption utility forward and including the value of the terminal population.

```python
beta = economy.spec.beta
flow = ((1 - 1/x.consumption) * mu[:-1]).sum(axis=(1, 2))
new = beta**np.arange(len(p)) @ flow + beta**len(p) * np.sum(mu[-1] * x.terminal.value)
old = np.sum(mu[0] * (1 - 1/x.initial.consumption)) / (1-beta)
gain = 100 * ((1 - (1-beta)*old)/(1 - (1-beta)*new) - 1)
np.testing.assert_allclose(gain, x.welfare_percent, atol=1e-9, rtol=0)
print(gain, x.welfare_shares())
print((mu[0]*x.cev_percent).sum(axis=0)/mu[0].sum(axis=0))
```

The three fractions in `welfare_shares()` weight households by their **initial** population mass. By default the solver classifies changes above +0.0001% of baseline consumption as gains and below −0.0001% as losses. Both endpoints and everything in between remain unresolved. `winner_share`, `loser_share` and `unresolved_share` use that same convention. `welfare_shares(threshold_percent=0.01)` widens the band to ±0.01%. Changing this reporting threshold leaves welfare and the underlying policies unchanged.

The aggregate equivalent is about +0.486%. Roughly 85% of initial households gain. Average individual gains in the three earnings states are +0.958%, +0.405% and −0.003%. The third estimate is very close to zero. Test the grid before drawing conclusions about that group.

## Exercise — what if the government returns each worker’s own payment?

Keep the government budget and change the incidence rule. With a transfer proportional to efficiency, \(D_t e^z/L\) exactly offsets the tax. Predict consumption and welfare, then change one equation in memory.

```python
proportional = text.replace("+rebate;", "+rebate*exp(z)/L;")
neutral = dp.solve_economy(proportional, params={"T": 10})
print(neutral.welfare_percent, neutral.path.rebate.iloc[[0, -1]])
assert neutral.path.rebate.iloc[-1] > 2 * neutral.path.rebate.iloc[0]
assert abs(neutral.welfare_percent) < 1e-7
```

Try the neutral case again with a looser market tolerance. When the reporting band is too narrow, numerical differences can make a neutral tax look redistributive. The market tolerance uses the units of each residual. The welfare threshold uses percent of consumption. **The threshold supplies no bound on solver error.** Compare the household values under a tighter solve before interpreting small changes.

```python
loose = dp.solve_economy(proportional.replace("tol=1e-8", "tol=1e-5"), params={"T": 10})
for run in (loose, neutral):
    print(abs(run.cev_percent).max(), run.welfare_shares(threshold_percent=1e-8))
    print(run.welfare_shares())
    assert np.isclose(run.unresolved_share, 1.0)
print(abs(loose.cev_percent - neutral.cev_percent).max())
```

The rebate more than doubles while the household budget stays the same. This control experiment isolates redistribution. Now check the original result with finer assets and a longer horizon. Then remove the tax entirely and reproduce the independent production solver from chapter 7.

```python
fine = pm.load(source, params={"nodes": 480, "T": 220}).solve()
print(fine.welfare_percent, fine.winner_share, fine.terminal_asset_gap)
print((fine.distributions[0] * fine.cev_percent).sum(axis=0) / fine.distributions[0].sum(axis=0))
benchmark = pm.load(source, params={"initial_tax": 0}).transition(
    periods=120, paths={"A": [.95, .97, .99]})
other = pm.load(source.with_name("aiyagari.mod")).solve()
for col in ["K", "C", "Y", "r", "w"]:
    np.testing.assert_allclose(benchmark.path[col], other.path[col], atol=1e-7, rtol=0)
```

The finer grid gives about +0.4844% and 84.36% gaining. The asset grid and horizon both changed, so vary each separately to attribute the difference. A ten-period horizon works for the neutral reform but fails the original reform’s terminal check. Neither this example nor its slider identifies an optimal real-world tax. Labor supply is fixed, the treasury balances every period and the idiosyncratic shock process is invariant.

## What if the tax adjusts gradually?

Suppose the government announces a 12% target and closes half of the
remaining gap each period. In the development version, declare `target` in
`inputs`, move `tau` to `unknowns` and add the adjustment equation. The
packaged file also defines persistence, the announcement and both endpoints.

```text
equilibrium;
    K=assets;
    rebate=revenue;
    tau=(1-persistence)*target+persistence*tau(-1);
end;
```

```python
rule = files("puremacro.dp").joinpath("_examples/smoothed_tax.mod")
reform = pm.load(rule).solve()
print(reform.path[["target", "tau", "K", "C", "rebate"]].head())
np.testing.assert_allclose(reform.path.tau.iloc[:3], [.085, .1025, .11125], atol=1e-8)
assert reform.markets.abs().max().max() < 1e-8
assert reform.checks.abs().max().max() < 1e-8

local = pm.load(rule, params={"T": 6, "reform_tax": .05})
change = local.jacobian(inputs=["target"], outputs=["tau", "C"],
                        dates=[0, 3], verify=True).require()
print(change.jacobian)
```

Starting from 5%, the rate reaches 8.5% on impact and 10.25% one period
later. The second experiment isolates small, temporary changes around an
unchanged 5% target. A change announced for date 3 leaves today's tax fixed,
yet households change consumption today. Read the column for date 3 to see
the anticipation effect. The tax derivative is 0.5 at date 3 and 0.25 at date 4.

In a one-asset `dp.Economy` file, inputs and unknowns take `(-1)` and
`(+1)` in `model`, both sides of market equations and `checks`. A lag before the
first date uses the initial steady state. A lead past the last date uses
the terminal steady state. In stationary solves both refer to current levels.
Derived aggregates and household policies have separate timing rules.
In particular, `a(+1)` in `aggregates` means the saving decision today.

The household and market blocks are PureMacro extensions. Use `pm.load` for
them. For an ordinary Dynare file, try [steady-state derivatives](equilibrium_linearization.md).

## How much capital does public debt displace?

Suppose households can also hold government bonds. Both assets pay the same
return, so households still choose just one level of saving. The government
rolls over a fixed stock `B` and pays interest before distributing the
remaining payroll tax revenue. Household assets now include both claims.
What part of another unit of public debt would come from additional saving?

```text
equilibrium;
    [name='government budget'] rebate + r*B = revenue;
    [name='tax rule'] tau - persistence*tau(-1) = (1-persistence)*target;
    [name='capital'] assets = K + B;
end;
```

Write both sides of each market directly. Names in square brackets are
optional. The [Dynare syntax for equation tags](https://www.dynare.org/manual/the-model-file.html)
also uses `name`. Here the `equilibrium` block belongs to PureMacro.
The file sets `B=0` so the previous experiment is a special case.

```python
debt_file = files("puremacro.dp").joinpath("_examples/implicit_tax.mod")
B = .15
debt = pm.load(debt_file, params={"B": B})
print(debt.structure()[["name", "line", "equation", "sign"]])
print(debt.diagnose().summary())
experiment = debt.solve()
s = experiment.path
stock = experiment.distributions.sum(axis=2) @ debt.spec.assets
np.testing.assert_allclose(stock[:-1], s.K + B, rtol=0, atol=1e-8)
np.testing.assert_allclose(s.rebate + s.r*B, s.tau*s.w*s.L, rtol=0, atol=1e-8)
np.testing.assert_allclose(s.Y + .92*s.K, s.C + stock[1:] - B, rtol=0, atol=1e-8)
print(experiment.initial.levels[["assets", "K", "r", "rebate"]])

effect = debt.jacobian(parameters=["B"], outputs=["assets", "K", "C", "r"],
                       verify=True).require()
slope = effect.jacobian["B"]
np.testing.assert_allclose(slope.assets - slope.K, 1., rtol=0, atol=1e-7)
print(slope)
```

At `B=.15` initial assets are about 5.055 and physical capital is 4.905.
The last calculation compares **stationary economies** near this debt level.
On the 240-node grid, assets rise by about 0.928 and capital falls by 0.072
per additional unit of debt. The timing of new borrowing depends on the
fiscal rule that governs transfers and interest payments.

`structure()` matches each equation to a distinct unknown using dependencies
through prices and household decisions. `direct` lists unknowns written in
the equation. `dependencies` also includes indirect effects. The reported
market error equals `sign` times the left side minus `sign` times the right
side. Numerical scaling during the solve leaves these units intact.

Try removing the budget equation and then duplicating it. The loader locates
missing or redundant rows before solving. A complete matching only checks
structure. Numerical dependence at the trial prices can still prevent
a solution. Keep goods clearing as an independent check.

## Who pays for a transfer financed by borrowing?

Keep the payroll tax at 5%. At date 0 the government announces a one-time
transfer of 0.025 per person at date 1. Can consumption move before the
government issues any bonds?

In `dynamic_debt.mod`, `B` is the debt outstanding **at the end** of a date.
Households enter with `opening=B(-1)`. Let \(b_t\) denote the debt target,
\(s_t\) the extra transfer and \(R_t\) payroll tax revenue. The government
sets the total transfer \(D_t\) and issues enough debt to balance its budget.

\[
D_t=R_t-r_t b_t+s_t-0.4(B_{t-1}-b_t),\qquad
B_t+R_t=(1+r_t)B_{t-1}+D_t.
\]

When debt exceeds the target, future transfers fall. Interest on the excess
debt depends on the return on capital. The `stocks` block pairs `B` with the
input `debt_target`. Each stationary solution must meet its target within
`tol`. Both targets are 0.20 here. The last closing stock must be within
`tail_tol` of the terminal equilibrium. The model also checks the household
distribution.

```python
debt_path = files("puremacro.dp").joinpath("_examples/dynamic_debt.mod")
fiscal = pm.load(debt_path)
issue = fiscal.solve()
d = issue.path
wealth = issue.distributions.sum(axis=2) @ fiscal.spec.assets
opening = np.r_[issue.initial.levels.B, d.B.iloc[:-1]]
np.testing.assert_allclose(wealth[:-1], d.K + opening, rtol=0, atol=1e-8)
np.testing.assert_allclose(d.issuance, d.r*opening - d.primary_surplus, rtol=0, atol=1e-8)
np.testing.assert_allclose(d.Y + .92*d.K, d.C + wealth[1:] - d.B, rtol=0, atol=1e-8)
cols = ["opening", "B", "issuance", "primary_surplus", "K", "C"]
print(issue.initial.levels[["K", "C"]])
print(d[cols].head())
longer = pm.load(debt_path, params={"T": 180}).solve()
np.testing.assert_allclose(d[cols].iloc[:40], longer.path[cols].iloc[:40], rtol=0, atol=1e-8)
```

On the 160-node grid, consumption rises from 1.443852 to 1.443973 at the
announcement. Debt stays at 0.20 that date, rises to 0.225 at payment and
falls to about 0.21637 one period later. The code compares the first 40
dates under horizons of 120 and 180. Try `terminal_debt=.23` and `shock=0`
together. How much does the government borrow immediately when households
inherit the same opening stock but the target rises permanently?

## How does the response depend on the announcement date?

At the stationary debt target, a marginal change in the interest rate
multiplies a zero debt gap. The first-order effect of a unit transfer on
debt is therefore 1 at payment. Its subsequent effects decay by a factor
of `1+r−0.4` per period. Consumption can respond before the payment.

```python
import pandas as pd

fields = ["K", "B", "C", "r", "primary_surplus"]
linear = fiscal.sequence_jacobian(periods=40, inputs=["stimulus"], outputs=fields)
pulse = pd.DataFrame({"stimulus": [1e-4]}, index=[1])
predicted = linear.response(pulse)
nonlinear = fiscal.transition(periods=40, paths={"stimulus": [0., 1e-4]})
actual = nonlinear.path[fields] - nonlinear.initial.levels[fields]
np.testing.assert_allclose(predicted, actual, atol=3e-9, rtol=0)
decay = 1 + nonlinear.initial.levels.r - .4
np.testing.assert_allclose(predicted.B / 1e-4, np.r_[0., decay**np.arange(39)],
                           atol=1e-8, rtol=0)
print(predicted.head())
```

`sequence_jacobian` computes all intervention dates at the **initial steady
state**, holding both endpoints there. The file's announced reform and
terminal change are set aside. The household calculations follow the
[fake-news algorithm of Auclert and coauthors](https://web.stanford.edu/~aauclert/sequence_space_jacobian_november2020.pdf).
For each change in prices, the solver measures the immediate effect on
decisions and the change in the next distribution separately. It propagates
the latter through expected future outcomes. The equilibrium solve still
uses dense matrices, so memory increases with the square of the horizon.

`response` takes changes in input levels. Omitted dates have zero changes.
Multiple announcements add at first order. Reuse `linear` for a new
announcement schedule. The loaded model caches its most recent request
and returns independent copies. `cache=False` bypasses the cache. Reload
the file to change the calibration.

Inspect `linear.summary()` for one-sided partial slopes and accounting
errors. Sharp changes in the active constraints can invalidate the local
approximation. Compare against nonlinear solutions. Use `jacobian(dates=...,
verify=True)` for derivatives along the declared transition with additional
joint slope checks and independent re-solves.

## Should taxes rise or transfers fall after the issue?

`fiscal_closures.mod` holds the announcement, debt target, initial
distribution and adjustment speed fixed. If inherited debt exceeds its
target by 0.025, the required correction is `0.4 × 0.025 = 0.01`.
With `tax_share=0` everyone receives 0.01 less. With `tax_share=1`
the payroll rate rises by `0.01/(w*L)`. Earnings determine the payment.
Both households have fixed hours. The two types differ in patience.

```python
policy_file = files("puremacro.dp").joinpath("_examples/fiscal_closures.mod")
for tax_share in (0, 1):
    policy = pm.load(policy_file, params={"tax_share": tax_share})
    solved = policy.solve()
    print(tax_share, solved.path[["tau", "rebate", "C_impatient", "C_patient"]].head(3))
    print(solved.type_welfare[["welfare_percent", "losers"]])

study = pm.load(policy_file, params={"T": 40, "tax_share": 1})
outcomes = ["B", "C", "C_impatient", "C_patient", "tau"]
local = study.transition_jacobian(inputs=["stimulus"], dates=[1], outputs=outcomes)
print(local.summary())
h = 2e-5
slope = local.response(pd.DataFrame({"stimulus": [1.]}, index=[1]))
up, down = [study.transition(periods=40, paths={"stimulus": [0, .025 + sign*h]})
            for sign in (1, -1)]
np.testing.assert_allclose(slope, (up.path[outcomes] - down.path[outcomes]) / (2*h),
                           atol=1e-6, rtol=0)
print(slope.head())
```

`transition_jacobian` differentiates **the policy already in the file**.
Here the payment is 0.025, so `h` is an increment to that payment. The
unit input extracts a slope. Multiply it by a small change for a predicted
level difference. Omit `dates` for every input date. Each shock is known
from date zero. The initial distribution and terminal continuation stay
fixed. Household policies and the distribution vary across dates and
across price trials. Grouping trials saves time while retaining the dense
market solve. The cost still grows rapidly with the horizon.

The default diagnostics check each partial slope and the joint response
of prices and policy. `verify=True` adds nonlinear re-solves at half step.
Compare with `jacobian(dates=[1], ...)` for serial evaluation. Use the
full nonlinear transition to evaluate welfare.

With the 120-period calibration, the payroll rule gives the impatient
type a consumption equivalent of 0.0279%, versus 0.0084% under uniform
cuts. For the patient type the figures are 0.0108% and 0.0014%. A positive
average can mask losses. Under uniform cuts about 66% of initial states
by probability in the impatient group lose, falling to about 63% on a
finer grid.

## Who works less when the payroll tax rises?

In `fiscal_hours.mod`, each household chooses saving and hours between
zero and one. Working `h` costs `8*h^3/3` in utility, an illustrative
calibration with Frisch elasticity 0.5. Earnings depend on productivity.
The firm hires efficiency units `L`, so count hours and effective labor
separately. Three lines in the `aggregates` block do that for both groups.

```text
aggregates;
    C = by_type(c);
    H = by_type(hours);
    labor = by_type(hours*exp(z));
end;
```

`by_type` is a PureMacro extension to the household grammar. It generates
the overall mean `H` and the conditional means `H_impatient` and `H_patient`
using the names and shares in `types`. Use the same names in equilibrium
equations, accounting checks and Jacobian requests. The suffixes apply to
the entire expression. For a group’s contribution, multiply its conditional
mean by its population share.

```python
hours_file = files("puremacro.dp").joinpath("_examples/fiscal_hours.mod")
hours_runs = [pm.load(hours_file, params={"tax_share": s}).solve() for s in (0, 1)]
for run in hours_runs:
    p = run.path
    np.testing.assert_allclose(p.H, .35*p.H_impatient + .65*p.H_patient, atol=1e-10)
    np.testing.assert_allclose(p.L, p.labor, atol=1e-8)
    print(p[["tau", "H", "H_impatient", "H_patient", "L"]].head(3))
    print(run.type_welfare[["welfare_percent", "losers"]])

cuts, tax = hours_runs
np.testing.assert_allclose(cuts.initial.distribution, tax.initial.distribution, atol=1e-10)
for i, group in enumerate(cuts.type_welfare.index):
    mass = cuts.initial.distribution[i]
    prefer_cuts = cuts.cev_percent[i] - tax.cev_percent[i] > cuts.welfare_threshold_percent
    print(group, mass[prefer_cuts].sum() / mass.sum())
```

At date 2 the tax rate rises from 5% to 6.678% under payroll repayment.
Mean hours fall 0.630% relative to the initial level. With transfer cuts
they rise 0.052%. Both types prefer the tax before learning their initial
wealth and productivity. Yet 59.6% of the less patient group prefer cuts
once they know their state. Compare the two policies in the same state,
as in the last loop. Count differences up to 0.0001 percentage points
as unresolved. The `losers` column instead compares each policy
with the unreformed economy.

Doubling the asset grid from 160 to 320 points changes that 59.6% to
60.2%. The share of the same group losing under cuts relative to no
intervention moves from 49.2% to 55.7%. A majority claim for this second
comparison depends on the grid. These are model implications for a
specific labor supply elasticity.

## What if we know hours and capital intensity but not preferences?

In `calibration_targets.mod` the initial payroll tax is 5%. Choose the
disutility of labor `chi` and discount factor `beta` to match mean hours
of 0.4 and a capital stock worth three years of output. Both targets are
illustrative. In this one-asset model, add these lines after the parameter
assignments. They extend the PureMacro household syntax. Dynare itself
does not read this block.

```text
targets;
    [solve_for='chi',lower=1,upper=30] H=Hbar;
    [solve_for='beta',lower=.85,upper=.98] K/Y=3;
end;
```

The assigned values `chi=7` and `beta=.955` are starting guesses. At
load time the solver moves both parameters, capital, effective labor
and the rebate together. The left side can use aggregate expressions
including type means. The right side must be fixed independently of the
fitted parameters. Bounds are optional numeric constants. Request one
independent target per parameter and start at a feasible household problem.

```python
target_file = files("puremacro.dp").joinpath("_examples/calibration_targets.mod")
matched = pm.load(target_file)
fit = matched.spec.calibration
print(fit.summary())
print(fit.jacobian)
assert fit.rank == 2 and fit.market_residual < 1e-8
np.testing.assert_allclose(fit.targets.achieved, [.4, 3.], atol=1e-8)
reform = matched.solve()
print(reform.path[["tau", "H", "K", "Y"]].iloc[[0, -1]])
np.testing.assert_allclose(reform.initial.levels.r, .36/3 - .08, atol=1e-8)
assert reform.terminal.levels.H < .4

fixed = pm.load(target_file, params={**fit.parameters, "Hbar": .43})
assert not fixed.spec.calibration.fitted
np.testing.assert_allclose(fixed.spec.calibration.targets.residual, [-.03, 0.], atol=1e-8)
```

With 160 asset nodes the fit gives `chi` near 4.865 and `beta` near
0.9601. The firm’s marginal product implies a net interest rate of 4%.
Raising the tax to 10% reduces long-run hours to about 0.3892. The
transition keeps the original preferences. Passing all fitted parameters
back in `params` freezes them even when loading a new file or changing a
target. Here the reported hours discrepancy is −0.03.

Each Jacobian row gives the change in one achieved moment after markets
clear again. Columns correspond to parameters. Full numerical rank is
a local check. It cannot establish global uniqueness. The solver rejects
deficient rank and verifies the fit with a separate stationary solve.
A fixed run reports discrepancies without a rank test. The CLI flags
`--check` and `--explain` only inspect the declarations and initial guesses.

In `fiscal_targets.mod`, vary `nu` to change the Frisch elasticity
`1/nu` and fit only `chi` to initial hours. Keep that estimate fixed
when comparing repayment rules or lowering the time endowment `Tmax`.
At `Tmax=0.6` about 11% of households work at the limit. With `chi=8`,
mean hours fall below the original target. Multiply `run.hours` by `Tmax`
to convert the household policy to time units. `H` is already in those
units and `at_cap` is the share of households at the limit.

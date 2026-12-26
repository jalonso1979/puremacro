> 🇬🇧 English · 🇪🇸 [Español](es/dp_two_asset_economy.md)

# Who holds wealth without liquid savings?

[Download the notebook](tutorials/dp_two_asset_economy.ipynb) · [Dynamic model guide](dynamic_models.md)

Run `python -m pip install -e .` at the root of this development checkout in your notebook environment.

The government increases the supply of short bonds. Does their equilibrium return rise? Do households with no liquid balance also have no wealth? We will solve for two prices, recover the stationary distribution and compare the answers across grids.

All numbers here are assumptions or solutions of a theoretical endowment economy. PureMacro integrates over a Markov chain and moves probability mass through the decision rules. The exercise uses no sampled households, simulated histories or empirical observations.

## Read the model

```python
from importlib.resources import files
from pathlib import Path

import numpy as np
import puremacro as pm

source = Path(str(files("puremacro.dp").joinpath("_examples/two_asset_economy.mod")))
print(source.read_text(encoding="utf-8"))
model = pm.load(source)
print(model.spec.explain())
print(model.diagnose(strict=True))
```

The `two_asset_economy` block takes six scalar fields. `output` is the aggregate endowment \(Y\), `bonds` is the stock \(B\) of one-period real bonds at par, `consols` is the number \(U\) of perpetual bonds, and `coupon` is each consol's constant real payment \(\kappa\). The remaining two fields, `bond_guess` and `price_guess`, start the search for the net bond rate \(r_b\) and consol price \(q\). Changing a guess leaves supply unchanged.

The liquid state \(b\) is measured at par. The illiquid state \(a\) is the **market value** of the consol position. At a stationary price, the yield is \(r_a=\kappa/q\). A household that reinvests the full coupon chooses \(a'=(1+r_a)a\) and pays no adjustment cost. Other choices incur the convex cost `chi` on \(d=a'-(1+r_a)a\) in the file. The cost uses real goods.

The household chooses nonnegative balances to maximize discounted CRRA utility. The budget and government financing rule are

\[
c+a'+b'+\chi=(1+r_b)b+(1+r_a)a+wz,\qquad
w=\frac{Y-r_b B-\kappa U}{E[z]}.
\]

Here \(z\) scales individual endowments. A common proportional tax on endowments finances interest and coupons. `w` scales disposable income. Labor supply and production are outside this example.

## Check both markets

Each price trial solves the household's two-asset endogenous grid problem and computes invariant mass with a sparse transition matrix. The price search targets \(E[b]-B=0\) and \(E[a]-qU=0\). Multiplying \(U\) by \(q\) keeps the market equation in the same units as the household state. The final two columns of `history` report signed excess demands in those units.

```python
base = model.solve()
print(base.history.to_string(index=False))
print(base.levels)
print(base.validate(required=["market", "accounting", "stationarity", "budget", "euler"],
                    strict=True))

s = base.levels
np.testing.assert_allclose([base.household.mean("b(+1)"), base.household.mean("a(+1)")],
                           [model.spec.bonds, s.q * model.spec.consols], atol=1e-8, rtol=0)
np.testing.assert_allclose(s.Y, s.C + s.CHI, atol=1e-8, rtol=0)
```

The benchmark gives \(r_b\approx0.024867\) and \(q\approx0.999167\). Try checking `base.household.mean("a")` against `s.q * model.spec.consols` as well. At stationarity, today's holdings and tomorrow's choices must both clear. The goods check adds adjustment costs to consumption. Debt service already enters the income and return terms.

## Measure liquidity at equal ranks of wealth

```python
p = base.profile(groups=5)
print(p.round(5).to_string())
rates = ["zero_liquid", "illiquid_only", "binding_next"]
print(100 * (p.mass @ p[rates]))
np.testing.assert_allclose(p.zero_liquid @ p.mass, base.distribution[:, 0, :].sum())
np.testing.assert_allclose(p.illiquid_only @ p.mass, base.distribution[1:, 0, :].sum())
```

`profile` orders inherited wealth \(a+b\) from low to high and divides population mass equally. At a tie, each group takes the same fraction of every tied state's mass. Totals differing only by roundoff are treated as ties, with zero wealth kept separate. More than a quintile holds zero wealth. The columns `liquid_share`, `illiquid_share` and `consumption_share` use economy-wide totals. Each sums to one down the column. The three rates use the population **within** each group.

| Column | Event | Benchmark population |
| --- | --- | ---: |
| `zero_liquid` | \(b=0\) | 42.58% |
| `illiquid_only` | \(b=0,\ a>0\) | 5.76% |
| `binding_next` | \(b'\leq10^{-12}\) | 41.75% |

Subtract the second rate from the first to recover the mass with no assets. The last rate uses a decision. On a finite grid, an interpolated positive saving choice below the first positive node can place some probability at zero next period. Thus stationary mass at zero can exceed the fraction choosing zero.

## Recognize a misleading fit

```python
coarse = pm.load(source, params={"nodes": 12}).solve(strict=False)
check = coarse.validate()
print(check)
assert not check.passed
```

The coarse grid clears both markets to within \(10^{-8}\), yet the largest portfolio optimality violation is about 0.0216 in current-consumption units. PureMacro checks the Kuhn–Tucker conditions at every grid point and cell center for every income state. A binding lower bound permits a one-sided inequality. The default limit is 0.01. The 36-node grid reaches about 0.0084. Neither check covers every possible off-grid point.

The `valuation` check verifies the value equation under the computed policy. The `envelope` check compares both marginal asset values against the envelope conditions. Utility curvature must be independent of prices and disposable income.

The default `solve()` rejects a failed check. `strict=False` permits inspection of an Euler violation or a choice at a numerical upper bound. Mass above \(10^{-6}\) on either upper edge, failed iteration, invalid budgets, nonstationary mass and uncleared markets still stop the solve.

## Increase liquid debt and change grid resolution

```python
def solve_at(nodes, debt):
    return pm.load(source, params={"nodes": nodes, "B": debt}).steady_state()

for nodes in (36, 56):
    low = base if nodes == 36 else solve_at(nodes, 0.09)
    high = solve_at(nodes, 0.10)
    print(nodes, "Δr_b (bp)", 10000 * (high.levels.r_b - low.levels.r_b))
    for x in (low, high):
        print(x.levels[["B", "q", "r_b", "Tax"]].round(6).to_dict(),
              (100 * x.profile(1)[rates].iloc[0]).round(3).to_dict())
```

Raising \(B\) from 0.09 to 0.10 increases the liquid rate by about 9.6 basis points on both grids. The consol price falls from roughly 0.9992 to 0.9819 on the 36-node grid. The tax bill rises. The fraction without liquid savings falls on both grids, but its exact size is sensitive to grid resolution. Repeat with a wider liquid grid by editing the factor 0.9 in the printed source and passing the edited text to `pm.load`. Compare prices and group shares separately.

## What can change in the file?

- Keep the two-asset EGM budget, cost and CRRA objective shown above. Declare the illiquid state first, then the liquid state, each on an increasing grid from zero with at least three nodes. Use one irreducible finite Markov process with positive income levels. The implementation accepts at most 50,000 joint states and at most 1,000,000 joint states times the number of income levels.
- Use `params` to override declared inputs before evaluating grids and supply expressions. `w`, `r_a` and `r_b` are endogenous. Supply, output, coupon and starting price must be positive. Start with positive disposable income, \(-1<r_b<r_a\) and \(0<r_a<1/\beta-1\).
- `solve(method=egm)` accepts `tol` and `max_iter` for household iteration, `xtol` for the maximum absolute market residual and `max_evals` for the number of household solves. Even with a loose absolute tolerance, each market residual must stay within one part per million of its supply, and the goods residual within one part per million of output. Rechecking a solution with `validate` recomputes the residuals.
- The exercise compares stationary allocations at two supplies. It does not identify an equilibrium transition, aggregate shocks, a monetary policy rule or global uniqueness. The declarations are a PureMacro extension to Dynare-style syntax.

Continue with [two-asset HANK transitions](two_asset_transition.md) to add price adjustment and a policy rule to the same household.

> 🇬🇧 English · 🇪🇸 [Español](es/dp_unified.md)

# One saving problem, three solution methods

[Download the notebook](tutorials/dp_unified.ipynb) · [DP file reference](dp_modfiles.md)

A household starts with no assets. How much of a high income should it save if next period's income could fall? Write the Bellman equation once and solve it three ways. The transition table describes a theoretical economy. Every expectation is a weighted sum over its two outcomes. The calculation uses no simulated histories.

## 1. Read the economic decisions

Open the packaged example and inspect its timing before solving.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm
from puremacro import dp

path = files("puremacro.dp").joinpath("_examples/bellman_saving.mod")
print(path.read_text(encoding="utf-8"))
print(dp.explain_mod(path))
household = pm.load(path)
household.diagnose().require()
```

The household observes assets `a` and income `z` before choosing consumption `c`. Income is either 0.7 or 1.3. From high income, the probability of low income tomorrow is 0.25. From low income, it is 0.85. Each row describes today and each column describes tomorrow.

```text
bellman(name='Saving against an income loss');
    choose c for a(+1);
    # cash=(1+r)*a+z;
    value V(a,z) = maximize crra(c,gamma) + beta*expect(V(a(+1),z(+1)));
end;
transitions;
    a(+1)=cash-c;
end;
constraints; c>0; end;
```

The compiler solves the transition for `c`, obtaining `c = cash - a(+1)`. The grid begins at zero, so the household cannot borrow. At every choice the solver evaluates current utility and adds the discounted continuation once. The continuation lists all future states and shocks, in declaration order. Writing `z` instead of `z(+1)` there raises an error.

The `bellman` block is a PureMacro extension for dynamic programs. Keep ordinary [Dynare models](dsge_language.md) in their original `.mod` syntax. The two file types share expression conventions such as `^`, `#` and `(+1)`. In this household problem the current asset stock is predetermined and `a(+1)` is today's saving decision.

## 2. Change the solver and keep the equations

```python
solutions = {}
for method in ("vfi", "policy_iteration", "egm"):
    household.diagnose(method=method).require()
    s = household.solve(method=method)
    solutions[method] = s
    np.testing.assert_allclose(s.policy("c+a(+1)"), s.policy("cash"))
    print(method, s.policy("a(+1)")[0], s.mean("a"), s.mean("c"))

grid = solutions["policy_iteration"]
egm = solutions["egm"]
np.testing.assert_array_equal(grid.policy("a(+1)"), solutions["vfi"].policy("a(+1)"))
np.testing.assert_allclose(grid.V, solutions["vfi"].V, atol=1e-7, rtol=0)
```

Value function iteration (VFI) and policy iteration maximize over the same 121 asset values. In this example they select identical saving policies. The endogenous grid method (EGM) permits choices between those values. Starting with zero assets, the EGM household consumes all 0.7 units in the low state. In the high state it saves about 0.3194 and consumes 0.9806.

Check the stationary budget independently. The two income probabilities in the invariant distribution are 0.625 and 0.375. Since mean saving equals mean assets in stationarity, mean consumption must equal mean income plus interest on mean assets.

```python
income = .625*.7 + .375*1.3
for s in solutions.values():
    np.testing.assert_allclose(s.mean("c"), income + .02*s.mean("a"), atol=1e-9, rtol=0)
```

## 3. Check the Euler condition between grid points

An extra unit of saving costs marginal utility today and buys a discounted expected return tomorrow. The signed error for an interior choice is

\[
g = \frac{\beta E_t[(1+r_{t+1})u'(c_{t+1})]}{u'(c_t)} - 1 .
\]

At zero saving the household can only increase saving, so a nonpositive error satisfies the inequality. At the upper limit a nonnegative error satisfies it. `euler_residuals` returns zero for either kind of slack. It interpolates current consumption and saving at the requested assets, then interpolates tomorrow's marginal utility at the implied saving level for each possible income.

```python
points = np.linspace(0., 20., 401)
for method, s in solutions.items():
    errors = s.euler_residuals(points)
    i, j = np.unravel_index(np.argmax(abs(errors)), errors.shape)
    print(method, abs(errors[i, j]), points[i], s.grids["z"][j])

fine = pm.load(path, params={"nodes": 241}).solve(method="egm")
for s in (egm, fine):
    print(len(s.grids["a"]), s.mean("a"), abs(s.euler_residuals(points)).max())
assert abs(fine.euler_residuals(points)).max() < 1e-4
```

On the same 401 test points, the largest absolute EGM error falls from 0.00186 to 0.0000714. At 121 nodes the two grid solvers have an error near 0.269. Both solve a discrete maximization, so the continuous Euler condition measures a different source of error. Even a small error can hide a binding artificial upper limit. Check the policy at the top of the grid and raise the cap if needed.

## 4. Know the limits of the syntax

The explicit `value` form assumes a stationary discrete-time problem, a scalar discount parameter strictly between zero and one and a single final expectation of the next value. Use the shorter `maximize` form for finite lives and taste shocks. `choose u for x(+1)` requires a deterministic transition of the form `x(+1) = resources - u` or `resources + u`. Resources can depend on current states, current shocks and ordinary discrete actions. They must be independent of the controls being recovered.

The Euler check applies to stationary, one-asset saving with an affine budget, increasing strictly concave utility, positive consumption and no additional decisions. Nonlinear resource constraints can still be solved on a discrete grid. A continuous-time problem instead specifies a drift, a control and a discount rate for the HJB solver. See the [DP file reference](dp_modfiles.md).

> 🇬🇧 English · 🇪🇸 [Español](es/methods_lab.md)

# One model, four methods

[Download the notebook](tutorials/methods_lab.ipynb) · [Check a solution](model_validation.md)

A planner is rebuilding after a loss of capital. How much should go to investment? Test four answers against an exact policy. Then impose a minimum investment rule and price the welfare cost. Run the cells in order with PureMacro, NumPy and Matplotlib.

## Fix the economics first

Use the [growth problem from chapter 1](course_growth.md). Utility is logarithmic, capital depreciates completely and productivity is one. Dynare's `k(-1)` is inherited capital. In the Bellman file that same stock is `k`. The respective choices are `k` and `k(+1)`.

\[
y=k^\alpha,\quad c=y-k',\quad g(k)=\alpha\beta y,\quad
k^*=(\alpha\beta)^{1/(1-\alpha)} .
\]

Measure **absolute errors in next capital** at 401 common points. The numerical grids can differ. There is no income shock or quadrature approximation here.

```python
from importlib.resources import files
from time import perf_counter
import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm

refs = files("puremacro.dsge").joinpath("_references")
dp_file = files("puremacro.dp").joinpath("_examples/growth.mod")
model = pm.load(refs.joinpath("planner.mod"))
print(model.diagnose(strict=True))
alpha, beta = .36, .95
kstar = (alpha * beta)**(1 / (1 - alpha))
k = np.linspace(.05, .4, 401)
exact = alpha * beta * k**alpha
print(kstar, exact[[0, -1]])
```

## A tangent and a nonlinear policy

`planner.mod` supplies the resource constraint, production and Euler equations. PureMacro solves its Dynare-compatible equations locally. The companion `planner.pm` supplies the domain and the choice for global time iteration. A first-order policy has slope \(\alpha\) at the fixed point. Predict which end of the interval has the largest linearization error.

```python
started = perf_counter()
local = model.solve()
local_seconds = perf_counter() - started
print(local.report())
started = perf_counter()
pair = model.compare(orders=(15,), tol=1e-9, strict=True)
pair_seconds = perf_counter() - started
linear = pair.first_order_policy(k[:, None])[:, 0]
global_rule = pair.global_solution(k[:, None])[:, 0]
np.testing.assert_allclose(linear, kstar + alpha*(k-kstar), atol=1e-9)
print(pair.report())
```

Strict comparison requires the global solution to pass. The report also shows where the local approximation misses the nonlinear equations. Its excellent steady-state check applies at the expansion point.

## Exhaustive discrete choices

`growth.mod` states the objective instead of the Euler equation. Each value function update maximizes over the full capital grid. Linear interpolation below puts the policy on our comparison points. The original actions are discrete.

```python
started = perf_counter()
bellman = pm.load(dp_file, params={"nodes": 401}).solve()
vfi_seconds = perf_counter() - started
x = bellman.grids["k"]
discrete = np.interp(k, x, bellman.policy("k(+1)")[:, 0])
print(bellman.report())
assert bellman.validate(required=["optimality"]).passed
```

## Turn the Euler equation around

The general household EGM solver expects an affine budget in assets. Here production is nonlinear. Implement this model's endogenous grid step directly. Fix tomorrow's capital \(x\), evaluate tomorrow's consumption and invert the Euler equation to obtain today's consumption and implied output.

\[
c_t=\frac{c_{t+1}(x)}{\beta\alpha x^{\alpha-1}},\qquad
y_t=x+c_t .
\]

Interpolate \(x\) against **output**. In this example saving is linear in output. Check the coverage before interpolation so endpoint clipping cannot silently supply a policy.

```python
def planner_egm(x, alpha, beta):
    output = x**alpha
    c = .5 * output
    for iteration in range(1, 201):
        c_now = c / (beta * alpha * x**(alpha-1))
        resources = x + c_now
        assert np.all(np.diff(resources) > 0)
        assert resources[0] <= output.min() and resources[-1] >= output.max()
        save = np.interp(output, resources, x)
        update = output - save
        if np.max(abs(update-c)) < 1e-12:
            return save, iteration
        c = update
    raise RuntimeError("EGM failed to converge")

started = perf_counter()
egm, steps = planner_egm(k, alpha, beta)
egm_seconds = perf_counter() - started
print(steps, max(abs(egm-exact)))
```

## Compare errors and time

The clock measures a single run on your machine. Global time includes the local initialization and audit. The EGM timer covers only the specialized loop. These costs describe the workflows shown here. The plot floors errors at \(10^{-15}\) for display.

```python
rules = {"Local": linear, "Global": global_rule, "VFI": discrete, "EGM": egm}
seconds = [local_seconds, pair_seconds, vfi_seconds, egm_seconds]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for (label, g), cost in zip(rules.items(), seconds):
    gap = abs(g-exact)
    print(f"{label:7} {cost:.4f} s   max |error| {gap.max():.3g}")
    ax[0].plot(k, g, label=label)
    ax[1].semilogy(k, np.maximum(gap, 1e-15), label=label)
for axis in ax:
    axis.axvline(kstar, ls=":", color="0.3")
    axis.set_xlabel("k")
ax[0].set_ylabel("g(k)")
ax[1].set_ylabel("|g(k) − αβ k^α|")
ax[0].legend(frameon=False)
plt.show()
assert max(abs(egm-exact)) < 1e-10
assert max(abs(global_rule-exact)) < 1e-6
assert max(abs(discrete-exact)) < max(abs(linear-exact))
```

Typical maximum errors are 0.0214 for the tangent, about 0.0017 for VFI, below \(10^{-6}\) for the global policy and below \(10^{-10}\) for EGM. The local error grows fastest near the low-capital end, where the policy bends sharply. VFI solves the discrete Bellman equation extremely well even though it has a visible approximation error.

## A minimum investment mandate

Keep the same equations and change the companion. It pairs the Euler condition with \(k'\geq0.15\) and supplies a numerical upper bound of 0.4. The upper bound never binds for the exact policy. At the floor the household would prefer to save less, so the marginal cost of saving can exceed the benefit. Inspect the complementarity (KKT) residual there.

```python
floor = .15
restricted = pm.load(refs.joinpath("planner_floor.pm"))
bounded = restricted.compare(audit_tol=.002, strict=True)
target = np.maximum(exact, floor)
policy = bounded.global_solution(k[:, None])[:, 0]
kink = (floor/(alpha*beta))**(1/alpha)
assert floor < kstar and kink < floor
assert min(linear) < floor and min(policy) >= floor-1e-10
assert max(abs(policy-target)) < .002
print(kink, bounded.comparison[["max_residual", "max_kkt_residual"]])
```

The floor binds below \(k\approx0.10133\). Every feasible next stock exceeds that threshold. From tomorrow on the household follows the unconstrained optimum, so the exact constrained rule today is simply \(\max\{0.15,g(k)\}\). This argument depends on the calibration.

## Welfare, in consumption units

The unconstrained value is \(A+B\log k\), with \(B=\alpha/(1-\alpha\beta)\). Evaluate today's utility difference plus the change in discounted continuation value using the two **exact** choices. A permanent proportional change in baseline consumption of \(\exp((1-\beta)\Delta V)-1\) gives the same change in lifetime utility.

```python
B = alpha/(1-alpha*beta)
gain = np.log((k**alpha-target)/(k**alpha-exact)) + beta*B*np.log(target/exact)
cev = 100*np.expm1((1-beta)*gain)
print(cev[0], cev[-1])
assert cev[0] < 0 and (cev[k >= kink] == 0).all()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
ax[0].plot(k, exact, "--", color="0.4", label="αβ k^α")
ax[0].plot(k, policy, color="#006c72", label="KKT")
ax[0].set(xlabel="k", ylabel="g(k)")
ax[0].legend(frameon=False)
ax[1].plot(k, cev, color="#a94720")
ax[1].set(xlabel="k", ylabel="CEV (%)")
ax[1].axvline(kink, ls=":", color="0.3")
plt.show()
```

At initial capital 0.05 the mandate costs about **0.155% of lifetime consumption**. At the steady state its cost is zero. An analysis confined to a small neighborhood of the steady state would miss the households bearing the cost.

**Try it.** Raise the floor above steady capital. Which line of the welfare argument breaks? The next choice can bind again. Compute continuation welfare under the constrained policy before interpreting any new number. For stochastic examples see [paired shock paths](dsge_paths.md).

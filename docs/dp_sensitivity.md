> 🇬🇧 English · 🇪🇸 [Español](es/dp_sensitivity.md)

# 11. Differentiate a solved dynamic program

[Download the notebook](tutorials/dp_sensitivity.ipynb) · [Dynamic model guide](dynamic_models.md)

If unemployment insurance becomes more generous, how much must the payroll tax rise? In one equilibrium of [the search model](dp_decisions.md), it **falls**. The number of people searching intensively changes enough to expand the tax base. This tutorial shows how to recover that response, fit two parameters to illustrative moments, and choose a benefit on one equilibrium branch.

Run the Python blocks in sequence. Each reads an installed [DP declaration](dp_modfiles.md). All derivatives are local changes per **one unit** of the input. Multiply a derivative by 0.01 to approximate the effect of a change from 0.60 to 0.61.

## 1. Choose the economic equilibrium

The search model has wages of one and a benefit of 0.60. Unemployed workers choose low or high search effort. Employment today determines tax revenue and effort changes tomorrow's employment. Inspect the equilibria before choosing an index. Enumeration sorts them by ascending price, starting at zero.

```python
from importlib.resources import files

import numpy as np
from scipy.optimize import brentq
from puremacro import dp

examples = files("puremacro.dp").joinpath("_examples")
source = examples.joinpath("search.mod").read_text()
print(dp.solve_mod(source).summary())

results = []
for i in range(3):
    r = dp.differentiate_mod(source, wrt=["b", "cost", "sep"], equilibrium=i)
    results.append(r)
    print(i, r.mixed, r.levels["tax"], r.jacobian.loc["tax", "b"])
np.testing.assert_allclose([r.jacobian.loc["tax", "b"] for r in results],
                           [1/7, -1., 1/2], atol=1e-12)
```

| Branch | Tax | Response to the benefit | Interpretation |
|---|---:|---:|---|
| 0 | 0.085714 | +0.142857 | All unemployed workers search intensively. |
| 1 | 0.188421 | −1.000000 | Search intensities adjust to maintain indifference. |
| 2 | 0.300000 | +0.500000 | All unemployed workers choose low effort. |

On either pure branch, a small change in benefits leaves the discrete choices unchanged. The tax response equals the ratio of unemployed to employed workers. On the mixed branch, the difference between employed and unemployed values must compensate workers for the effort cost. Raising the benefit by one cent requires the after-tax wage to rise by one cent to maintain this value difference.

## 2. Separate behavior from changes in the population

Rows of `jacobian` are outcomes and columns are inputs. In this model `mu[0]` is unemployment, `pi[0,1]` is the conditional probability of high effort among unemployed workers and `Search` is their product.

```python
mixed = results[1]
print(mixed.jacobian.loc[["tax", "L", "Search", "mu[0]", "pi[0,1]", "E[V]"]])
print(mixed.condition_number, mixed.residual)
print(mixed.within_state.loc["Search", "b"], mixed.composition.loc["Search", "b"])
np.testing.assert_allclose(mixed.within_state + mixed.composition,
                           mixed.jacobian.loc[mixed.composition.index], atol=1e-12)

L = mixed.levels["L"]
direct = (1-L)/L
composition = -.60 * mixed.jacobian.loc["L", "b"] / L**2
print(direct, composition, direct + composition)
```

The mixed branch gives a high-effort response of +4.4415 among unemployed workers and an unemployment response of −1.2684. Thus the **population** share searching intensively changes by +1.06145 from behavior at fixed population weights and −0.30044 from shifts in those weights. The two sum to +0.76101.

The balanced budget implies \(\tau=b(1-L)/L\). Its direct response at fixed employment is +0.31404 and the change in the tax base contributes −1.31404. The sum is −1. This is a conditional equilibrium comparison. It does not predict which branch an economy will select after a reform.

### Does the derivative survive a large reform?

Re-solve over a range of benefits. Classify the equilibrium by its actual search behavior. The index can change when other equilibria disappear. The dashed line extends the mixed-branch prediction from 0.60.

```python
import matplotlib.pyplot as plt

benefits = np.linspace(.45, .75, 31)
branches = np.full((3, len(benefits)), np.nan)
for j, b in enumerate(benefits):
    eq = dp.solve_mod(source, params={"b": b})
    for e in eq.equilibria:
        group = 1 if e.mixed else (0 if e.action_probabilities[0][1] > .5 else 2)
        branches[group, j] = e.price

prediction = mixed.levels["tax"] + mixed.jacobian.loc["tax", "b"] * (benefits - .60)
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.plot(benefits, prediction, "--", color="#8b93a1", label="Local extrapolation")
labels = ["High effort", "Mixed", "Low effort"]
for row, label, color in zip(branches, labels, ["#006c72", "#934592", "#b54a21"]):
    ax.plot(benefits, row, ".-", color=color, label=label)
ax.set(xlabel="Unemployment benefit", ylabel="Payroll tax rate")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.25))
fig.tight_layout()
plt.show()
assert np.isnan(branches[1, -1])
np.testing.assert_allclose(branches[2, -1], .375)
```

**Exercise**. At a benefit of 0.75 the dashed line predicts a tax of 3.84%. The only equilibrium in the declared bracket has a tax of 37.5%. Explain the gap by inspecting the search probability. Then try 0.61. The local prediction is exact on the mixed branch here because its tax schedule is affine.

## 3. Fit two parameters to two moments

Suppose a hypothetical economy has 24% unemployment and 25% intensive search among unemployed workers. Hold the benefit and discount factor fixed. A Newton step uses the derivatives of those two moments with respect to effort cost and the separation probability.

```python
inputs = ["cost", "sep"]
moments = ["mu[0]", "pi[0,1]"]
target = np.array([.24, .25])
theta = np.array([.30, .10])
for iteration in range(5):
    r = dp.differentiate_mod(source, wrt=inputs,
                             params=dict(zip(inputs, theta)), equilibrium=1)
    assert r.mixed
    mismatch = r.levels.loc[moments].to_numpy() - target
    print(iteration, theta, np.max(abs(mismatch)))
    if np.max(abs(mismatch)) < 1e-10:
        break
    theta -= np.linalg.solve(r.jacobian.loc[moments].to_numpy(), mismatch)
assert np.max(abs(mismatch)) < 1e-10
```

The inferred effort cost is about 0.29630 and the separation probability is 0.10263. The example is an exactly identified calibration with invented targets. For empirical work, examine moment uncertainty, units and the conditioning of the selected two-by-two moment Jacobian. A well-conditioned equilibrium system alone cannot establish identification of those two parameters. If a step leaves the admissible parameter region or loses the selected branch, reduce the step and recheck the economics.

## 4. Optimize benefits in a three-state training model

In `training_insurance.mod`, the unemployed can train to improve their probability of moving into a skilled job. The other two states pay 1 and 1.6. A proportional payroll tax finances transfers. Households have log utility and a training cost in utility units. The initial price bracket [0, 0.34] selects a low-tax solution. We evaluate the expected lifetime value of a household drawn from each policy's own stationary population, `E[V]`.

```python
insurance = examples.joinpath("training_insurance.mod").read_text()
base = dp.differentiate_mod(insurance, wrt=["effect", "b"])
print(base.levels[["U", "tax", "Y", "Up"]])
print(base.jacobian.loc[["U", "tax", "Y", "Up"]])
print(base.within_state.loc["Up", "effect"], base.composition.loc["Up", "effect"])

def slope(b):
    result = dp.differentiate_mod(insurance, wrt="b", params={"b": b})
    assert result.levels["pi[0,1]"] == 1.
    return result.jacobian.loc["E[V]", "b"]

optimum = brentq(slope, .60, .95)
print(optimum, slope(optimum))
np.testing.assert_allclose(optimum, base.levels["Y"], atol=1e-10, rtol=0)
```

A 0.01 increase in training effectiveness lowers unemployment by about 0.00484 and the tax by 0.00506 to first order. The upward mobility measure `Up` averages the event that next period's grade exceeds today's. Its derivative incorporates changes both in successor probabilities and in who occupies each state.

The welfare slope vanishes at **0.908285** on the branch where the unemployed train. There is an independent check. At fixed decisions, unemployment \(U\) and pretax payroll \(Y\) stay constant with respect to \(b\). The budget gives \(\tau=bU/Y\). The benefit-dependent part of stationary flow welfare is

\[
U\log b + (1-U)\log(1-bU/Y).
\]

Its second derivative is negative and its maximum is \(b=Y\). This explains the assertion in the code. The objective compares stationary economies and excludes transition welfare.

### Check a second price bracket

```python
high_tax = insurance.replace("[0,.34]", "[.40,.70]")
for text in (insurance, high_tax):
    r = dp.differentiate_mod(text, wrt="b", params={"b": optimum})
    print(r.levels[["tax", "U", "pi[0,1]", "E[V]"]])
    print(r.policy_gap, r.jacobian.loc["E[V]", "b"])
```

At the same benefit the two solutions have taxes near 0.29508 and 0.55375. In the high-tax solution nobody trains. The benefit that maximizes welfare on one branch need not maximize it on another. In a categorical model the scalar price solver finds a clearing root in a supplied bracket. Searching two brackets illustrates multiplicity without establishing a complete list.

## 5. Differentiate a continuous control alongside a discrete decision

In `training.mod`, search is continuous and training is discrete. A skilled worker cannot improve the successor probabilities through extra search. At zero search the marginal effort cost is also zero, so the lower bound binds weakly. The differentiator conservatively flags this case. To see a strict bound, add a small linear effort cost in a **different calibration**.

```python
training = examples.joinpath("training.mod").read_text()
try:
    dp.differentiate_mod(training, wrt="benefit")
except dp.ModelSpecError as error:
    print(error)

strict = training.replace("effort_cost*search^2/2", "effort_cost*search^2/2 - .01*search")
r = dp.differentiate_mod(strict, wrt=["benefit", "effort_cost", "fee"])
print(r.levels[["u[0]", "u[1]", "u[2]"]])
print(r.jacobian.loc[["u[0]", "u[1]", "u[2]", "unemployment"]])
assert r.jacobian.loc["u[0]", "benefit"] < 0.
```

Search is approximately 0.51285 for the unemployed, 0.12088 in basic jobs and zero in skilled jobs. In the modified model a 0.01 benefit increase reduces unemployed search by roughly 0.00578. The derivative at the strictly binding skilled-worker bound is zero.

## How the calculation works

The solver computes a baseline once. Forward-mode automatic differentiation propagates tangents through calibration, payoffs, transition probabilities, expected successor expressions and the market equation. Conditional on a fixed support, let \(x\) contain the value vector, population masses, any clearing price and any interior mixing probability. The equations \(F(x,\theta)=0\) contain one Bellman equality per state, stationarity with one row replaced by unit total mass, market clearing and, for a mixed policy, indifference. The code solves

\[
F_x\,\frac{dx}{d\theta}=-F_\theta.
\]

The derivatives include the effects of changing the equilibrium price and stationary distribution. In a supported continuous problem the conditional objective is quadratic. The code recovers the exact polynomial coefficients, differentiates its interior maximizer or holds a strictly binding bound fixed, and checks the optimizer against the numerical solution.

### Reading diagnostics and limits

- `levels` and `jacobian` report price and aggregate names, `E[V]`, state values `V[i]`, masses `mu[i]`, conditional action probabilities `pi[i,a]` and, where present, continuous decisions `u[i]`. State cells follow declaration order with the last exogenous shock changing fastest. Index actions by their declared order. For a freely chosen next state, the joint action index is the discrete index times the state grid size plus the successor index.
- `within_state` includes direct effects, price feedback, decisions and successor probabilities at fixed current masses. `composition` holds conditional outcomes fixed while the masses change. Their sum gives the aggregate derivative.
- `policy_gap` is the smallest loss from a feasible action outside the optimal support. It is infinite when there is no such action. Near ties, moving probability boundaries and weak continuous bounds can invalidate a derivative. Re-solve on either side of the point and compare supports.
- `condition_number` measures the unscaled equilibrium Jacobian and depends on units. `residual` checks levels and differentiated equations, including the omitted stationarity equation. Singular systems, condition numbers above \(10^{10}\) and residuals above \(10^{-7}\) are refused. Always compare nearby full solves for economically important changes.
- Use a stationary NumPy grid with one endogenous state, fixed grids and exogenous chains, and up to one clearing price. Free choices, deterministic laws, Bernoulli and categorical draws are supported. Only a categorical model can add one bounded continuous control, with strictly concave quadratic flow payoff and affine probabilities in that control. The dense derivative system allows up to 256 state cells, 65,536 state-action pairs and 64 scalar inputs.
- Calibration assignments propagate derivatives to dependent parameters. Explicit `params` overrides replace their assignments. Grids, brackets and exogenous processes must be independent of the requested inputs. Interpreting a local derivative assumes the declared laws remain valid in an open neighborhood. EGM, HJB, finite lives and general mixed-equilibrium enumeration lie outside this interface.

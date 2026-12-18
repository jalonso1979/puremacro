> 🇬🇧 English · 🇪🇸 [Español](es/dp_categorical.md)

# 4. How do training and saving change job prospects?

[Download the notebook](tutorials/dp_categorical.ipynb) · [Dynamic model guide](dynamic_models.md)

A worker can pay for training today and choose how hard to search. Neither action guarantees a job. Start with three employment states and then add saving and a finite working life. Run the Python cells in order. The parameters are illustrative.

## 1. Who chooses what, and when?

At the start of each period the worker sees grade `g`, either unemployed (0), in a basic job (1) or in a skilled job (2). Training `d` is binary. Search `e` lies between zero and one. The next grade is drawn **after** the choice. This is the central part of the [DP file](dp_modfiles.md).

```text
state grade = [0,1,2];
discrete train = [0,1];
continuous search = [0,1];
...
transitions;
    grade(+1) ~ categorical([p0, 1-p0-p2, p2]);
end;
```

The list follows the declared grid order. The worker maximizes current income less fees and effort costs plus the discounted value of all possible outcomes. With `f` the fee and `k` the effort cost coefficient, the Bellman equation is

\[
 V(g) = \max_{d,e}\left\{y_g-fd-\tfrac{k}{2}e^2+
 \beta\sum_{j=0}^2 P_j(g,d,e)V(j)\right\}.
\]

```python
from importlib.resources import files

import numpy as np
from puremacro import dp

models = files("puremacro.dp").joinpath("_examples")
source = models.joinpath("training.mod").read_text()
print(source)
print(dp.explain_mod(source))
s = dp.solve_mod(source)
for name in ("train", "search"):
    print(name, s.policy(name)[:, 0].round(4))
print(s.aggregates)
```

Unemployed workers train and search at intensity 0.519. Workers with basic jobs train but search less (0.129). The skilled cannot train and their transition probabilities are independent of search. Paying for effort would yield no benefit. The trailing singleton column represents one exogenous state.

## 2. Check the economics independently

For an unemployed worker, one extra unit of effort changes the three probabilities by (−0.50, 0.47, 0.03). Expected continuation is linear in effort. Divide the marginal gain by the cost coefficient and clip the result at both bounds. Then check the stationary distribution against the selected transition matrix.

```python
v = s.V[:, 0]
effort = np.clip(.94 * (np.array([-.50, .47, .03]) @ v) / 1.2, 0, 1)
np.testing.assert_allclose(s.policy("search")[0, 0], effort, atol=1e-7)
P = s.raw.transition.toarray()
mu = s.distribution[:, 0]
print(P.round(4), mu.round(4), sep="\n")
np.testing.assert_allclose(P.sum(axis=1), 1.)
np.testing.assert_allclose(mu @ P, mu, atol=1e-10)
np.testing.assert_allclose(s.policy("grade(+1)^2")[:, 0], P @ [0, 1, 4])
print(s.raw.bellman_residual)
```

The last expression averages the **square of each outcome**. By comparison, a simulated worker actually draws a grade. The empirical frequency should approach the model's 15.17% unemployment rate. The identity linking the next grade to tomorrow's observation must hold for every draw.

```python
panel = s.simulate(10000, periods=12, seed=86, record=["grade", "grade(+1)"])
np.testing.assert_array_equal(panel["grade(+1)"][:, :-1], panel["grade"][:, 1:])
print(np.mean(panel["grade"] == 0), mu[0])
```

## 3. Raise the fee and interpret the result

```python
for fee in (.19, .35, .50):
    run = dp.solve_mod(source, params={"fee": fee})
    a = run.aggregates
    print(f"{fee:.2f}", run.policy("train")[:, 0].astype(int),
          f"{a['unemployment']:.2%}", f"{a['mobility']:.2%}")
```

At a fee of 0.35 the unemployed stop training. Unemployment rises from 15.17% to 17.50%, yet aggregate upward mobility rises from 15.54% to 16.17%. Why? More workers now start below the highest grade and can move up. A higher aggregate flow can coexist with a worse chance of advancement for an individual. Compare `run.raw.transition.toarray()[0]` and `P[0]` at each fee.

## 4. Add savings and six periods of work

Now a household chooses next assets on a grid and continuous search before a binary job draw. Unemployed workers find work with probability `0.15 + 0.60 * search`. Consumption must be positive. Entrants start unemployed without assets. The final period has zero survival and no bequest, so search has no return.

```python
import matplotlib.pyplot as plt

life = models.joinpath("job_savings.mod").read_text()
print(life)
low = dp.solve_mod(life)
high = dp.solve_mod(life, params={"benefit": .80})
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for run, label, color in [(low, "0.55", "#006c72"), (high, "0.80", "#b54a21")]:
    ax.plot(range(1, 7), 100 * run.mean("job"), "o-", color=color, label=label)
    print(label, run.policy("search")[0, 0, 0], run.mean("job")[1])
    np.testing.assert_allclose(run.policy("search")[-1], 0, atol=1e-7)
ax.set(xlabel="Period", ylabel="Employed workers (%)", ylim=(0, 100))
ax.legend(title="Benefit", frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
plt.show()
```

With a higher benefit, starting search falls from 0.682 to 0.402 and employment in period two falls from 55.89% to 39.12%. Wages and financing stay fixed here. The [pension experiment](olg_reform.md) allows taxes and factor prices to respond.

**Exercise**. Can you conclude that households save nothing before period five? Halve the grid spacing and compare the same cohort means.

```python
fine = dp.solve_mod(life, params={"nodes": 41})
print(np.column_stack([low.mean("assets"), fine.mean("assets")]).round(4))
assert low.mean("assets")[2] == 0 and fine.mean("assets")[2] > .04
```

Average assets in period three are 0.042 on the finer grid. Small positive savings were hidden by the coarse choices. Refine again before making a quantitative claim.

## Scope and common errors

- Use `categorical` for every controlled draw in the same model. Multiple draws are conditionally independent given today's state and action. Encode correlated outcomes as a single joint state. Each row needs one nonnegative probability per level and a unit sum.
- The payoff and constraints can depend on chosen saving. They cannot observe tomorrow's random draw. Keep discrete feasibility independent of the continuous choice. Define valid payoffs and probabilities over its entire interval.
- The solver compares grid actions exhaustively. One optional bounded continuous control uses golden-section search on each branch. Check unimodality yourself. A small residual does not certify the global maximum of a multimodal objective.
- Use NumPy `vfi` or `policy_iteration` for a stationary problem, and `vfi` for backward induction. The policy matrix is sparse. The action table grows with states, shocks, grid choices and joint outcomes. Start small. The [sensitivity lesson](dp_sensitivity.md) explains when local derivatives are valid.

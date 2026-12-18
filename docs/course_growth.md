> 🇬🇧 English · 🇪🇸 [Español](es/course_growth.md)

# 1. How much output should a planner save?

[Download the notebook](tutorials/course_growth.ipynb) · [Dynamic model guide](dynamic_models.md)

In this first lesson you will solve the same problem with pencil and paper and on a computer. The solutions disagree slightly. That difference tells us which numerical error to measure.

## One decision per period

The planner inherits capital \(k>0\). Output is \(k^\alpha\). Capital depreciates fully. Output is either consumed today or installed as tomorrow’s capital. With log utility,

\[
V(k)=\max_{0<k'<k^\alpha}\{\log(k^\alpha-k')+\beta V(k')\}.
\]

Guess \(V(k)=A+B\log k\). The derivative with respect to next capital gives \(k^\prime/(k^\alpha-k^\prime)=\beta B\). Matching the coefficient on log capital gives \(B=\alpha(1+\beta B)\). Substitution yields the exact saving rule and its positive fixed point.

\[
g(k)=\alpha\beta k^\alpha,\qquad k^*=(\alpha\beta)^{1/(1-\alpha)}.
\]

Run the cells in order. Find `k(+1)` in the file. It is a choice. PureMacro adds continuation value to the current reward. Adding it again inside `reward` would change the problem.

```python
from importlib.resources import files

import matplotlib.pyplot as plt
import numpy as np
import puremacro as pm

source = files("puremacro.dp").joinpath("_examples/growth.mod")
print(source.read_text())
alpha, beta = .36, .95
print(alpha * beta, (alpha * beta)**(1 / (1 - alpha)))
```

## Solve, then check the budget

Value iteration repeatedly updates the value function. Policy iteration solves for the value of a fixed decision rule, then improves that rule. Both can only choose stocks from the declared grid. In this deterministic model the second axis has a single column.

```python
model = pm.load(source, params={"nodes": 101})
vfi = model.solve()
pi = model.solve(method="policy_iteration")
k = pi.grids["k"]
kp = pi.policy("k(+1)")[:, 0]
np.testing.assert_allclose(kp + pi.policy("c")[:, 0], k**alpha)
np.testing.assert_allclose(vfi.V, pi.V, atol=3e-8, rtol=0)
print(pi.raw.bellman_residual, np.max(abs(kp - alpha * beta * k**alpha)))
```

The Bellman residual is near machine precision, but next capital differs from the continuous optimum by up to 0.0120. One number tests the discrete Bellman equation. The other tests our approximation of the continuous choice set.

## Find the source of the discrepancy

```python
def compare(discount):
    errors = []
    for n in (51, 101, 201):
        s = pm.load(source, params={"nodes": n, "beta": discount}).solve(method="policy_iteration")
        stock = s.grids["k"]
        gap = s.policy("k(+1)")[:, 0] - alpha * discount * stock**alpha
        errors.append(abs(gap).max())
        print(n, round(errors[-1], 6), s.raw.bellman_residual)
    return np.array(errors)

errors = compare(beta)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
ax[0].plot(k, alpha * beta * k**alpha, color="#b54a21", label="Exact")
ax[0].plot(k, kp, ".", color="#006c72", label="Grid")
ax[0].set(xlabel="Current capital", ylabel="Next capital")
ax[0].legend(frameon=False)
ax[1].plot([51, 101, 201], errors, "o-", color="#006c72")
ax[1].set(xticks=[51, 101, 201], xlabel="Nodes", ylabel="Maximum saving error")
plt.show()
```

**Exercise**. A less patient planner has a discount factor of 0.90. Predict the new saving share and the direction of the steady-state change. Can a larger, coarser grid solve the error by itself?

```python
new_beta = .90
new_errors = compare(new_beta)
print(alpha * new_beta, (alpha * new_beta)**(1 / (1 - alpha)))
assert new_errors[-1] < .005 and errors[-1] < .007
```

**Worked answer**. The saving share falls from 34.2% to 32.4%. Steady capital falls from 0.1870 to 0.1719. With 201 nodes the new maximum saving error is 0.00474. Expanding the domain at fixed node count can widen the gaps between choices. Check the bounds and the spacing separately.

Next, [make productivity stochastic](course_stochastic.md). Does the saving share survive?

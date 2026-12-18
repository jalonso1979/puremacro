> 🇬🇧 English · 🇪🇸 [Español](es/course_stochastic.md)

# 2. Does more persistent risk change how much a planner saves?

[Download the notebook](tutorials/course_stochastic.ipynb) · [Dynamic model guide](dynamic_models.md)

Keep log utility and full depreciation from chapter 1. The planner now observes productivity before choosing capital. A bad year can be very informative about tomorrow. Should the planner change the fraction of output saved?

## Start with a prediction

\[
V(k,z)=\max_{0<k'<zk^\alpha}\{\log(zk^\alpha-k')+\beta\sum_{z'}P_{zz'} V(k',z')\}.
\]

Write \(V(k,z)=A_z+B\log k\). The first-order condition gives \(k'/y=\beta B/(1+\beta B)\). Matching coefficients gives \(B=\alpha(1+\beta B)\). Because each row of \(P\) sums to one, this coefficient is the same in both states. Thus the exact saving share is \(\alpha\beta=0.342\) even when persistence changes. Saving in levels still varies with productivity.

```python
from importlib.resources import files
import numpy as np
import matplotlib.pyplot as plt
import puremacro as pm

source = files("puremacro.dp").joinpath("_examples/stochastic_growth.mod")
print(source.read_text())
s = pm.load(source).solve()
y, kp = s.policy("y"), s.policy("k(+1)")
print(s.distribution.sum(axis=0), s.aggregates)
print(np.max(np.abs(kp / y - .342)))
assert np.max(np.abs(kp / y - .342)) < .008
np.testing.assert_allclose(s.mean("k(+1)"), s.mean("k"))
np.testing.assert_allclose(s.mean("y"), s.mean("c") + s.mean("k(+1)"))
```

Each row of the policy array fixes capital and each column fixes productivity. The largest error in the saving rate is about 0.007 on this grid. The last two checks test stationarity and resource accounting separately. Neither identity would detect every bad policy.

## Separate persistence from the frequency of bad years

The two diagonal entries of \(P\) are \(p\). Each state has probability one half in the long run for our three experiments. The first-order autocorrelation of productivity is \(2p-1\). Increasing \(p\) lengthens spells without changing the unconditional distribution of productivity.

```python
def experiment(p):
    sol = pm.load(source, params={"persistence": p}).solve()
    np.testing.assert_allclose(sol.distribution.sum(axis=0), [.5, .5])
    return np.sqrt(sol.mean("log(c)^2") - sol.mean("log(c)")**2)

ps = [.50, .90, .98]
sd = [experiment(p) for p in ps]
print(list(zip(ps, sd)))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
for j, z in enumerate([.88, 1.12]):
    ax[0].plot(s.grids["k"], kp[:, j]/y[:, j], label=f"z = {z}")
ax[0].axhline(.342, color="black", ls="--")
ax[0].set(xlabel="Capital", ylabel="Saving share", ylim=(.32, .36))
ax[0].legend()
ax[1].plot(ps, sd, "o-", color="#00796b")
ax[1].set(xlabel="Probability of staying", ylabel="Standard deviation of log consumption")
plt.show()
```

Log consumption dispersion rises from 0.130 to 0.173 and then 0.185. A run of bad years leaves the economy with low inherited capital precisely when productivity is low. In the continuous solution, iterate \(\log k'=\log(\alpha\beta)+\log z+\alpha\log k\) to see why shocks accumulate. The small sawtooth pattern on the left comes from discrete investment choices.

## Exercise with a timing check

Using the baseline panel, estimate the probability of staying in the same state. Which two columns must agree after shifting one period?

```python
panel = s.simulate(3000, periods=15, seed=47, record=["z", "k", "k(+1)", "c"])
np.testing.assert_allclose(panel["k(+1)"][:, :-1], panel["k"][:, 1:])
print((panel["z"][:, 1:] == panel["z"][:, :-1]).mean(), panel["c"].mean())
```

There are 42,000 adjacent pairs. The estimate is about 0.9002. Capital chosen at each date becomes inherited capital at the next date, so this equality holds for every path. The simulated consumption mean can differ from its stationary counterpart through sampling variation. In [chapter 3](course_consumption.md), a borrowing limit changes the saving rule itself.

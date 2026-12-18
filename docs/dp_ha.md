> 🇬🇧 English · 🇪🇸 [Español](es/dp_ha.md)

# 7. A recession in an economy with uninsured income risk

[Download the notebook](tutorials/dp_ha.ipynb) · [Dynamic model guide](dynamic_models.md)

Productivity falls for three periods. When it returns to normal, do wages and consumption recover immediately? We will solve for prices and the wealth distribution together. Then we will remove production and ask who lends when households can only borrow from each other.

Run the Python blocks in order. Both model files ship with PureMacro. For the household problem at given prices see [Consumption and saving](course_consumption.md).

## 1. Read the equations

```python
from importlib.resources import files

import numpy as np
from puremacro import dp

examples = files("puremacro.dp").joinpath("_examples")
source = examples.joinpath("aiyagari.mod").read_text()
print(source)
model = dp.load_ha(source)
print(model.explain())
print(model.efficiency.round(4))
print(model.P.round(4))
```

The household observes current assets \(a\) and log efficiency \(z\), then chooses tomorrow's assets \(a'\). A row of `P` gives the probabilities of tomorrow's shocks. The household cannot insure the next draw. The file declares the budget and reward with `c = (1+r)*a + w*exp(z) - a(+1)` and `maximize crra(c,gamma)`. The resulting Bellman equation is

\[
V_t(a,z)=\max_{a'\geq \underline a}
\left\{u((1+r_t)a+w_t e^z-a')+\beta\sum_{z'}P_{zz'}V_{t+1}(a',z')\right\}.
\]

Consumption must be positive. The first asset node sets the borrowing limit, here zero. `a(+1)` is continuous. The endogenous grid method (EGM) interpolates between asset nodes. The quadratic grid concentrates points near the borrowing limit.

The `firm` block specifies \(Y_t=A_tK_t^\alpha L_t^{1-\alpha}\) with net rate \(r_t=\alpha Y_t/K_t-\delta\) and wage \(w_t=(1-\alpha)Y_t/L_t\). The `equilibrium` block imposes

\[
K_t=\sum_{a,z}a\,\mu_t(a,z),\qquad L_t=\sum_{a,z}e^z\mu_t(a,z).
\]

These are beginning-of-period holdings. New saving finances **next** period's capital. The stationary efficiency distribution implies \(L=1.05659\), so replacing labor by one would change the equilibrium.

## 2. Solve the stationary market

```python
ss = model.steady_state()
print(ss.summary())
print("K, L, Y, C", np.round([ss.K, ss.L, ss.Y, ss.C], 5))
print("Distribution and Euler errors", ss.stationarity_error, ss.euler_mean)
a = model.assets
np.testing.assert_allclose(ss.K, np.sum(ss.distribution*a[:, None]), atol=1e-10)
np.testing.assert_allclose(ss.Y, ss.C + model.delta*ss.K, atol=1e-9)
```

For each trial rate, firms demand \(L[\alpha A/(r+\delta)]^{1/(1-\alpha)}\) units of capital. EGM gives a saving policy. An off-grid choice sends probability to its two neighbors in proportions preserving mean saving. The solver computes the invariant distribution of this joint asset and earnings chain. Brent's method finds a rate where household assets equal firm demand.

The steady net rate is about **5.36% per model period** and capital is **4.97265**. About **2.69%** choose the borrowing limit. This is an illustration without country or period calibration.

## 3. Announce a temporary shock

The entire productivity path becomes known just before date 0 decisions. Initial asset holdings are predetermined. Productivity equals 0.95, 0.97 and 0.99 on dates 0, 1 and 2, then returns to 1.

```python
cut = model.solve()
p = cut.path
print(cut.summary())
print(p.loc[:5, ["productivity", "r", "w", "K", "K_next", "C", "constrained_share"]].round(5))
print("Lowest consumption and capital dates", p.C.idxmin(), p.K.idxmin())
print("Array shapes", cut.savings.shape, cut.distributions.shape)
```

Given a trial rate path the solver works backward from the terminal consumption policy. The Euler equation at an interior choice uses **tomorrow's** return,

\[
c_t^{-\gamma}=\beta(1+r_{t+1})\sum_{z'}P_{zz'}c_{t+1}(a',z')^{-\gamma}.
\]

At the borrowing limit the left side can exceed the right side. The solver then moves the initial distribution forward with the chosen saving policies. Broyden's method adjusts all trial rates to drive \(K_t-K_t^{d}\) to zero. This solves the nonlinear equations along the announced path.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
for ax, pairs in zip(axes, [
    [("productivity", 1., "Productivity"), ("w", ss.w, "Wage")],
    [("C", ss.C, "Consumption"), ("K", ss.K, "Capital")],
]):
    for name, baseline, label in pairs:
        series = 100*(p[name].iloc[:25]/baseline - 1)
        ax.plot(series.index, series, lw=2, label=label)
    ax.axhline(0, lw=.7, color="0.4")
    ax.axvline(3, lw=1, color="0.5", linestyle="--")
    ax.set(xlabel="Date", ylabel="Change from steady state (%)")
    ax.legend(frameon=False)
plt.show()
```

Consumption bottoms out on date 1 at 1.42782. By date 3, productivity has recovered and capital reaches its **minimum** of 4.85354. Lower saving over the preceding dates means less capital per worker. The wage is still 1.10804 compared with 1.11775 before the shock. The net return has risen above the old steady rate.

## 4. Check three sources of error

```python
mu = cut.distributions
np.testing.assert_allclose(mu.sum(axis=(1, 2)), 1., atol=1e-10, rtol=0)
np.testing.assert_allclose((mu[:-1]*cut.savings).sum(axis=(1, 2)), p.K_next, atol=1e-10, rtol=0)
np.testing.assert_allclose(p.Y + (1-model.delta)*p.K, p.C + p.K_next, atol=1e-9, rtol=0)
assert cut.residual <= model.tol and cut.tail_error <= model.tail_tol
print("Market, maximum Euler, terminal", cut.residual, p.euler_max.max(), cut.tail_error)

flat = dp.solve_ha(source, params={"impact": 1.})
np.testing.assert_allclose(flat.path.C, ss.C, rtol=0, atol=1e-9)
longer = dp.solve_ha(source, params={"T": 180})
refined = dp.load_ha(source, params={"nodes": 480}).steady_state()
print("Terminal check with 180 dates", longer.tail_error)
print("Steady r and maximum Euler error with 480 nodes", refined.r, refined.euler_max)
```

- **Market clearing.** `residual` is the largest absolute gap between capital supply and demand over dates 0 through \(T-1\), here below \(10^{-7}\). The goods identity and the forward mass check are separate tests.
- **Household approximation.** `euler_max` measures the worst absolute relative Euler gap, counting only violations of the inequality at the borrowing limit. `euler_mean` weights the same errors by population. Doubling the asset nodes reduces the stationary maximum from about \(3.01\times10^{-5}\) to \(8.85\times10^{-6}\). The rate moves from 0.053594 to 0.053652 despite tight market clearing on both grids.
- **Terminal truncation.** The last distribution is \(\mu_T\). `tail_error` takes the larger of \(|K_T-K^*|\) and total variation \(\tfrac12\sum|\mu_T-\mu^*|\). The stars denote the terminal steady state. Increasing the horizon from 120 to 180 lowers that check from about \(7.1\times10^{-5}\) to \(1.2\times10^{-5}\). The finite path approximates convergence to the stationary continuation.

## 5. Exercises and worked answers

**A permanent shock.** Replace the three-period decline by a permanent 3% productivity loss. Before running the next cell, decide whether capital can jump on date 0.

```python
stationary_text = source.split("transition;")[0]
permanent = dp.solve_ha(stationary_text + "transition(periods=160, terminal_productivity=.97);")
print("Impact K, new steady K", permanent.path.K.iloc[0], permanent.terminal.K)
np.testing.assert_allclose(permanent.path.K.iloc[0], ss.K)
print("Terminal discrepancy", permanent.tail_error)
```

The initial distribution pins down capital at 4.97265. The new stationary capital stock is about 4.74170. Specifying only `terminal_productivity` applies that level from date 0 onward and solves for its stationary prices and saving policy.

**Tighter borrowing in a Huggett economy.** Remove the firm. Households receive endowments \(e^z\) and trade bonds in zero net supply. Predict how the rate changes if the maximum debt falls from 1 to 0.5.

```python
exchange = examples.joinpath("huggett.mod").read_text()
print(exchange)
for debt in (1., .5):
    bonds = dp.solve_ha(exchange, params={"debt": debt})
    print(debt, f"{bonds.r:.3%}", f"{bonds.constrained_share:.2%}")
    assert abs(bonds.K) < 1e-9 and abs(bonds.C-bonds.Y) < 1e-9
```

The net rate falls from **2.258% to −0.142%**. With less room to borrow, households collectively want to hold more assets at the old price. The rate falls until desired net holdings again sum to zero. The constrained share rises from 11.59% to 17.84%. For this exchange economy `K` reports mean bonds, `Y` mean endowment, and `w=1` is the price normalization.

## Scope and troubleshooting

- `load_ha` accepts file paths or text and checks a specific symbolic family. Follow the equation forms printed above, including the matched production share in all three firm equations. Use `log(c)` or `crra(c,gamma)`, `grid(lo,hi,n)` for a linear grid or a numeric vector, and `markov`, `tauchen` or `rouwenhorst` for an irreducible income chain. Positive level shocks use `z` in both wage income and the labor aggregate. Log shocks use `exp(z)` in both. A missing TFP coefficient in production means \(A=1\).
- Omitting `transition` solves only the steady state. A scalar productivity level lasts through date \(T-1\). A vector specifies levels from date 0 and fills the remaining dates with `terminal_productivity`, defaulting to the original level. A transition block and the equivalent `transition(...)` command accept `periods`, `productivity`, `terminal_productivity` and `tail_tol`. The exchange economy supports stationary analysis only.
- `solve(method=egm)` accepts `bracket=[lo,hi]` for the stationary net rate, `tol` for clearing, `max_iter` for price solvers, `egm_tol` and `egm_max_iter` for stationary consumption iteration, and `euler_tol` for relative Euler violations. Use a bracket with a change in the market residual's sign and \(-\delta<r<1/\beta-1\) in production or \(-1<r<1/\beta-1\) in exchange. Temporary rates can exceed the stationary upper bound.
- If saving reaches the top node, increase `amax` and `nodes` together, even when that node has little mass. If the terminal discrepancy is too large, increase `T`. The solver checks for a unique recurrent class of the joint chain. It does not establish uniqueness of equilibrium or solve for unanticipated future aggregate shocks.

> 🇬🇧 English · 🇪🇸 [Español](es/dp_household_types.md)

# Can a reform raise welfare while most households lose?

[Download the notebook](tutorials/dp_household_types.ipynb) · [Dynamic model guide](dynamic_models.md)

This exercise uses the development checkout. Install it with `python -m pip install -e . matplotlib` at the repository root in your notebook environment.

In [the uniform transfer economy](dp_economy.md), households differ in wealth and current earnings. Add one permanent difference in how they value the future. We will hold the payroll tax path fixed across two reforms. One returns revenue equally. The other reserves 15% of the budget for the less patient type. Which raises ex-ante welfare more? Which benefits more people?

## Declare a population

The packaged model adds this block to the common saving problem.

```text
types;
    impatient=[share,beta_low];
    patient=[1-share,beta_high];
end;
```

Each row specifies a **population share and a discount factor**, in that order. Here 35% of households have \(\beta=0.92\) and 65% have \(\beta=0.94\). Shares must be positive and sum to one. Each discount factor must lie strictly between zero and one. The names are indicators available in the income equation and in `aggregates`. For example, `patient_assets=patient*a;` integrates assets owned by the patient households over the full population. Divide by their share for the within-type mean.

The `types` block replaces the requirement for a common `beta`. With explicit types, read `m.types` for the discount factors. A parameter named `beta` enters the type calibrations only where explicitly referenced. Omitting the block retains the single-type model and its original array shapes.

```python
from importlib.resources import files
import numpy as np
import puremacro as pm

source = files("puremacro.dp").joinpath("_examples/redistribution_types.mod")
print(source.read_text())
model = pm.load(source)
m = model.spec
print(model.diagnose(strict=True))
uniform = model.solve()
print(uniform.initial.type_levels)
print(uniform.type_welfare)
print(uniform.validate(required=["type_mass", "market", "accounting", "tail"], strict=True))
```

The firm hires both types at one wage and pays a common return. Both types share the asset grid, borrowing limit, risk aversion, fixed labor supply and Markov earnings process. Type never changes. At trial prices the endogenous grid method solves a separate policy for each type. Each policy implies its own invariant distribution. Given conditional laws \(\mu_i\) and population shares \(p_i\), the capital market clears when

\[
K=\sum_i p_i \int a\, d\mu_i(a,z).
\]

This distinction matters. Imposing one invariant law across permanent types leaves the relative sizes of the populations undetermined. Also check that \(\beta_i(1+r)<1\) for **every** type at the stationary price guess.

## Check the population before reading the welfare numbers

The array `distributions` has axes (date, type, assets, earnings state). It stores **joint** mass, so it already includes the shares. Policies run through date \(T-1\), distributions through \(T\). `cev_percent` uses (type, inherited assets, initial earnings state) in declaration order.

```python
mu = uniform.distributions
weights = uniform.initial.type_levels.share.to_numpy()
mass = mu.sum(axis=(2, 3))
np.testing.assert_allclose(mass, np.broadcast_to(weights, mass.shape), atol=1e-11, rtol=0)
holdings = mu.sum(axis=3) @ m.assets
np.testing.assert_allclose(holdings[:-1].sum(axis=1), uniform.path.K, atol=1e-8, rtol=0)
np.testing.assert_allclose(holdings[1:].sum(axis=1), uniform.path.next_assets, atol=1e-9, rtol=0)
print(uniform.initial.levels.K, uniform.terminal.levels.K)
print(uniform.welfare_percent, uniform.welfare_shares())
print(uniform.welfare_shares(household_type="patient", threshold_percent=0.01))
```

With 240 grid points and 160 periods, the less patient type initially holds 1.495 units of capital per person, compared with 6.550 for the more patient type. The uniform transfer reform lowers aggregate capital from 4.781 to 4.724. Within the less patient type, ex-ante welfare goes up by about 0.686% of baseline consumption and 75.0% gain. The corresponding figures for the patient type are 0.476% and 89.1%. A higher ex-ante gain can coexist with a smaller fraction gaining.

## Change who receives the money

The tax rises from 5% to 8% at date 1 and to 12% at date 2 in both experiments. For per-person revenue \(D_t\), a targeted share \(q\) and an impatient population share \(p\), the transfer is

\[
D_t\left(1-q+\frac{q}{p}\,\mathbf{1}_{\{\mathrm{impatient}\}}\right).
\]

Set `target` to 0.15 starting at date 0. The tax path comes from `m.paths`. For an input absent from that path the terminal level applies immediately. This makes the initial budget the same across the two rules. Households can change saving on announcement.

```python
targeted = model.transition(
    periods=m.periods, paths=m.paths, terminal={**m.terminal, "target": 0.15}
)
for x in (uniform, targeted):
    x.validate(strict=True)
    np.testing.assert_allclose(x.path.paid, x.path.rebate, atol=1e-8, rtol=0)
    print(x.welfare_percent, x.winner_share)
    print(x.type_welfare[["welfare_percent", "winners", "losers", "unresolved"]])
assert targeted.welfare_percent > uniform.welfare_percent
assert targeted.winner_share < 0.5 < uniform.winner_share
```

| Rule | Aggregate welfare (%) | Fraction gaining | Impatient welfare (%) | Patient welfare (%) |
|---|---:|---:|---:|---:|
| Equal | +0.560 | 84.18% | +0.686 | +0.476 |
| 15% reserved | +0.921 | 35.03% | +3.971 | −0.999 |

Both rows compare with the **same original steady state**. The winner fractions refer to that baseline. They cannot tell us how many people prefer one reform to the other. To examine that question, compare the two state-specific consumption equivalents at the same inherited state and use initial population weights.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, layout="constrained")
mask = m.assets <= 15
for i, name in enumerate(m.types):
    ax = axes[i]
    for x, rule in [(uniform, "target = 0"), (targeted, "target = 0.15")]:
        ax.plot(m.assets[mask], x.cev_percent[i, mask, 1], label=rule)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set(title=f"{name}, z = {m.efficiency[1]:.2f}", xlabel="a")
    ax.legend()
axes[0].set_ylabel("CEV (%)")
plt.show()
```

The plot holds current earnings at their middle state. The table also includes the high and low states. Within a reporting band of ±0.0001% of baseline consumption the default classification is unresolved. The band supplies no numerical error bound.

## What the welfare criterion assumes

Let \(V_i^s\) denote lifetime discounted utility under scenario \(s\). The aggregate criterion uses

\[
W^s=\sum_i p_i(1-\beta_i)\int V_i^s(a,z)\,d\mu_i^0(a,z).
\]

The factor \(1-\beta_i\) gives a constant consumption stream the same weight per person regardless of patience. `welfare_percent` is the common percentage change in baseline consumption that matches reform welfare under this criterion. Averaging individual percentage gains usually gives a different answer. `type_welfare` reports the equivalent conditional on each type.

This is an illustrative welfare comparison. The experiment assumes the government observes patience. There is no labor supply response, switching across types or aggregate uncertainty. Targeting an observable income measure would be a different policy.

## Two checks to try

1. Set `params={"beta_low": 0.94}` in `pm.load`. Under equal transfers both policies should coincide, reproducing the single-type chapter. Keep `target=0` for this check.
2. Rerun with `params={"nodes": 480, "T": 220}`. Aggregate gains are about 0.558% and 0.920%, with 83.98% and 35.03% gaining. Vary one setting at a time to attribute the changes. Inspect `type_welfare` for each type's maximum Euler violation, terminal asset gap and total variation distance. A failed terminal check for one type stops the solve even if the economy-wide gap looks small.

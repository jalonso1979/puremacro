> 🇬🇧 English · 🇪🇸 [Español](es/business_risk.md)

# How much wealth concentration can patience and business risk explain?

[Download the notebook](tutorials/business_risk.ipynb) · [Dynamic model guide](dynamic_models.md)

In [exercise V](ha_estimation.md), a one-asset economy came close to US capital per unit of output but assigned just 3.77% of wealth to the richest 1% of families. The observed share was 35.10%. Here we introduce two differences between households. Some value future consumption more. Some face uncertain returns on their savings. We reserve the top 1% share for a separate test.

Use the development wheel or run `python -m pip install -e . matplotlib` in the checkout. Run each cell in order. The model solves for an invariant distribution directly. All empirical targets come from observed US data.

## 1. Measure ownership

The [2022 Survey of Consumer Finances](https://www.federalreserve.gov/econres/scfindex.htm) reports family net worth and private business equity. The baseline classifies a family as an owner if its net business equity is positive. A reported ownership indicator and positive equity in actively managed businesses give two alternatives. Read the definitions before comparing the numbers.

```python
from dataclasses import replace
from importlib.resources import files

import matplotlib.pyplot as plt
import pandas as pd
import puremacro as pm
from puremacro.models.business_targets import business_targets
from puremacro.models.wealth_targets import wealth_targets

w = wealth_targets()
b = business_targets()
labels = ["owner_share", "owner_wealth_share", "owner_fraction_top1"]
definitions = {d: business_targets(definition=d) for d in ("positive", "hbus", "active")}
print(100*pd.DataFrame(definitions).loc[labels].round(5))
print(pd.Series(b.attrs["standard_errors"])[labels])
print(b["owner_nonbusiness_share"], b["business_to_wealth"])
```

Owners represent 12.81% of families and hold 51.13% of total net worth. Remove business equity from every family's net worth and keep the original classification. Owners still hold 37.24% of the remainder. This accounting exercise cannot explain why the groups differ.

The sample comprises 4,595 public families with five official imputations each. Survey uncertainty combines 999 published sets of replicate weights with variation across imputations. For example, the standard error on the owners' wealth share is 1.48 percentage points. The source files, definitions and covariance are documented in `b.attrs`. To rebuild from the official archives see `tools/reference_validation/business_targets.py`. [Penn World Table 11.0](https://doi.org/10.34894/FABVLR) supplies US capital/output, the production share and depreciation for the same year.

## 2. Declare permanent types

The file adds the following block after `equilibrium; ... end;`. The scalar `fraction` gives the same ownership probability to each patience type. A two-element vector allows them to differ. The first weight corresponds to the first discount factor. The explicit `betas` vector governs preferences in this block.

```text
risk_types;
    betas = [beta, patient];
    weights = [1-weight, weight];
    owner_share = fraction;
    return_sd = risk;
    high_prob = probability;
end;
```

An owner's gross return is \(R=1+r+\epsilon\). The private payoff is independent of past shocks and earnings. With probability \(p\) the excess payoff is \(s\sqrt{(1-p)/p}\). Otherwise it is \(-s\sqrt{p/(1-p)}\). Its mean is zero and its standard deviation is \(s\). Nonowners receive \(1+r\). Each group chooses saving before learning its next return. For an interior choice,

\[
c_t^{-\gamma}=\beta_i E_t[R_{t+1}c_{t+1}^{-\gamma}].
\]

A return inside the expectation matters because it changes next period's resources. Each household has one asset. All of an owner's balance is exposed. There is no choice to become an entrepreneur or to diversify. The asset stock is a proxy for family net worth. Negative net worth in the survey has no counterpart in this model.

```python
source = files("puremacro.dp").joinpath("_examples/business_risk.mod")
fixed = dict(alpha=w.attrs["alpha"], delta=w.attrs["delta"], fraction=b.owner_share,
             beta=.82, patient=.92, weight=.10, risk=.04, nodes=600, amax=5000)
model = pm.load(source, params=fixed)
print(model.diagnose(strict=True).passed)
print(model.spec.explain())
```

## 3. Infer the population mix

Fix the two discount factors, earnings process and risk distribution. The observed ratio \(K/Y\) pins down \(r=\alpha/(K/Y)-\delta\). At those prices solve four household problems. Within owners and nonowners separately, choose the mix of discount types that reproduces each group's mean wealth. If either mean lies outside the two available conditional means, the solve fails. Finally solve for equilibrium prices again and verify all three targets.

```python
match = model.spec.match_shares(capital_output=w.capital_output, owner_share=b.owner_share,
                                owner_wealth_share=b.owner_wealth_share)
report = match.validate(strict=True, required=["matching", "capital", "goods", "euler"])
print(report.metadata["targets"])
print(match.groups[["beta", "owner", "weight", "capital", "wealth_share", "upper_mass"]])
print(match.economy.weights, match.economy.owner_share)
```

The more patient type accounts for 10.05% of households. The implied owner fractions are 8.08% within the less patient group and 55.12% within the more patient one. These fractions are conditional on our assumed preferences and risk. The survey does not observe discount factors. Increasing the less patient discount factor from 0.82 to 0.84 and matching again brings the Gini to 0.831 while the top 1% share remains only 22.45%.

## 4. Compare predictions with observations

Keep the recovered group weights and set private risk to zero. Then restore risk and give both patience types the same ownership probability, preserving total incidence. Each calculation lets prices adjust. Neither experiment re-estimates the group weights to restore the original fit.

```python
e = match.economy
safe = replace(e, return_sd=0.).solve()
independent = replace(e, owner_share=b.owner_share).solve()
observed = pd.concat([w, b.drop(["owner_nonbusiness_share", "business_to_wealth"])])
table = pd.DataFrame({"US": observed, "A": match.moments, "B": safe.moments,
                      "C": independent.moments})
print(table.round(4))
fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
(100*table.loc[["top1_share", "owner_wealth_share", "owner_fraction_top1"]]).plot.bar(
    ax=ax, rot=0, color=["#263f4d", "#00796b", "#c16538", "#b39a58"])
ax.set_ylabel("%")
plt.show()
```

| Wealth measure | US | A. Matched | B. No private risk | C. Equal incidence |
|---|---:|---:|---:|---:|
| Gini | 0.830 | 0.865 | 0.858 | 0.860 |
| Top 1% share | 35.10% | 22.69% | 17.39% | 19.14% |
| Owners' share | 51.13% | 51.13% | 47.01% | 15.16% |

**A high Gini can coexist with too little wealth at the very top.** Removing risk lowers the richest percentile's share by 5.31 percentage points. Equalizing ownership probabilities across discount types sharply lowers the wealth share of owners. These are comparisons inside one model. The data do not identify a causal effect of owning a business.

## 5. Estimate a declared parameter instead

For a different restriction, keep the common owner fraction and the file's discount factors of 0.85 and 0.91. Estimate only the patient weight against capital/output. The remaining observations are held out. Use `fit.history` to see every equilibrium evaluated, including derivative probes.

```python
restricted = pm.load(source, params={"risk": .04})
fit = restricted.estimate(targets=observed, moments=("capital_output",),
                          bounds={"weight": (.15, .50)})
print(fit.validate(strict=True).passed, fit.params, fit.rank)
print(fit.moments.loc[["capital_output", "owner_wealth_share", "top1_share"]])
```

The estimated weight is about 26.86%. This economy matches capital/output but gives owners only 13.01% of wealth. Treat a successful numerical solve and a close empirical fit as separate questions. Inspect the top asset mass and Euler errors in every group before extending the exercise to a higher return dispersion.

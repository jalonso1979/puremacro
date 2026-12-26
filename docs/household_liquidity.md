> 🇬🇧 English · 🇪🇸 [Español](es/household_liquidity.md)

# Does the same family rank as liquid under different measures?

[Download the notebook](tutorials/household_liquidity.ipynb) · [Dynamic model guide](dynamic_models.md)

Suppose the top fifth owns 85% of checking balances. Does that group also hold the most money once we include savings? The [Survey of Consumer Finances](https://www.federalreserve.gov/econres/scfindex.htm) lets us rank the same families several ways within each triennial wave. This exercise uses public responses from 2004 through 2022. It runs offline after `python -m pip install -e . matplotlib` in the development checkout.

## 1. Separate the sample from the definition

Start with the direct responses on checking and food at home from [the consumption chapter](incidence_comparison.md). To compare rankings fairly, require the same families to supply usable information about savings and certificates of deposit (CDs), including verified nonownership.

```python
from puremacro.models.observed_consumption import scf_profile
from puremacro.models.household_liquidity import liquidity_profile, liquidity_overlap

base = scf_profile(2022)
checking = liquidity_profile(2022, measure="checking")
deposits = liquidity_profile(2022)
with_cd = liquidity_profile(2022, measure="deposits_cd")
waves = liquidity_profile().groupby(level="year").first()
print(waves[["households", "checking_sample", "retained", "retained_weight"]])
assert waves.retained.sum() == 17948
```

The original screen retains 21,516 of 38,053 family observations across seven waves. The new screen retains 17,948. Its weighted coverage ranges from 45.06% to 52.90% of each wave. In 2022, requiring answers on savings and CDs reduces the sample from 2,518 to 2,097 of 4,595 families, representing **48.59%** of total survey weight. Treat every result as conditional on this selection.

## 2. Compare three definitions of gross balances

| Argument | Items included | Measurement issue |
|---|---|---|
| `checking` | Checking accounts, including money market accounts used for checking | Families may also have sizable savings. |
| `deposits` | Checking plus public savings-grid categories 1, 4, 6 and 12 | Includes traditional savings, money market, share and floating-rate accounts. Disclosure rules pool some categories. |
| `deposits_cd` | The preceding measure plus the CD question | Maturity and withdrawal penalties can limit access. |

These are gross proxies in current dollars. Cash, debts, securities outside these accounts and pension balances are outside the calculation. The public codes can include foreign or informal accounts and sweep balances. The CD question can include repurchase agreements. None of the definitions measures net liquid wealth.

Each ranking allocates 20% of the retained weight to each quintile. `balance_share` uses the total for that balance definition as its denominator. `food_share` always uses the same annualized food-at-home total in the common sample. Equal quintile masses imply that the mean of the five quintile means recovers the overall mean.

```python
import pandas as pd
import numpy as np

panels = {"checking": checking, "deposits": deposits, "deposits_cd": with_cd}
top = pd.DataFrame({key: table.loc[5] for key, table in panels.items()}).T
print((100 * top[["balance_share", "food_share"]]).round(2))

for table in panels.values():
    np.testing.assert_allclose(table.mass, 0.2)
    np.testing.assert_allclose(table.mean_food.mean(), checking.mean_food.mean())

selection = checking.food_share.loc[5] - base.food_share.loc[5]
ranking = deposits.food_share.loc[5] - checking.food_share.loc[5]
print(100 * selection, 100 * ranking)
```

In 2022 the top quintile held 85.42% of checking, 84.63% of broader deposits and 85.36% of the measure including CDs, each under its own ranking. Its share of food spending was 25.67%, 24.77% and 24.08%, respectively.

The last two numbers printed in the cell decompose the change in the top group's food share. Keeping the checking definition but changing the sample moves it by about −0.08 percentage points. Reordering that common sample by deposits moves it by another −0.91 points. No family changed its spending during this comparison.

## 3. Check who belongs to each group

```python
for key in ["deposits", "deposits_cd"]:
    bounds = liquidity_overlap(2022, measure=key)
    print(key)
    print((100 * bounds).round(2))
    assert (bounds.overlap_lower <= bounds.overlap_upper).all()

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
for q in (1, 3, 5):
    group = liquidity_overlap().xs(q, level="quintile")
    ax.plot(group.index, group.overlap_lower * 100, "o-", label=f"Q{q}")
    ax.fill_between(group.index, group.overlap_lower * 100,
                    group.overlap_upper * 100, alpha=0.18)
ax.set(xticks=waves.index, ylim=(0, 100), ylabel="Shared quintile weight (%)")
ax.legend(ncols=3)
plt.show()
```

Only **67.43%** of the weight of the 2022 top checking quintile also belongs to the top deposit quintile. Adding CDs yields 65.72%. For the bottom quintile, 88.87% of the original weight remains in that quintile under either broader definition. The lines show the lower bounds for deposits. Shading covers the difference between bounds.

Exact ties at a boundary receive fractional weights. For one family of weight \(w\), let \(a\) and \(b\) denote the portions assigned to the same numbered quintile by two rankings. Their common weight is bounded by \(\max(0,a+b-w)\) and \(\min(a,b)\). Add the lower and upper values separately over all families and divide by the checking quintile's weight. For quintile four in 2022 the bounds are 40.00% and 40.16%. These bounds concern fractional assignment in each group. Sampling uncertainty requires a separate analysis of the survey design.

**Exercise.** Compare 2007 and 2019. Does the definition that produces the largest balance concentration also give the highest top-group food share? Explain how group membership and the denominator change. Each comparison is within a wave. The cross-sections cannot identify changes for the same family across years, or its spending response to a monetary surprise.

## Reproduce the selection

Use the [2004](https://www.federalreserve.gov/econres/files/codebk2004.txt) and [2022](https://www.federalreserve.gov/econres/files/codebk2022.txt) codebooks to inspect changes in public pooling. The year-specific links and exclusion counts appear in `deposits.attrs["sources"]["waves"]`.

- Count each `YY1` once and average its five `X42001` weights. Require direct reports (`J=0`) on all applicable fields and structural skips (`X=0, J=1`) elsewhere. All selected answers and flags must agree across the five copies. Public rounding still applies.
- For savers (`X3727=1`), require matching counts `X3728=X6755` from one to six. Exclude early exits and pooled remaining balances (`X8473` and `X3765`) because the extra types cannot be distinguished. Check the type and balance of every active slot, including types outside the proxy. The six pairs run from `X3732/X3730` to `X3762/X3760` in steps of six. A reported balance of −1 means nothing. Only categories 1, 4, 6 and 12 enter the sum.
- For CD holders (`X3719=1`) require a positive reported `X3721`. Explicit nonholders of each account group contribute zero for that group after verifying the skips. Missing amounts never supply zeros.

Place the matching full Stata archives and codebooks in `RAW`. At the checkout root run `python tools/reference_validation/household_liquidity.py --raw RAW --check-incidence`. The script checks the original files and baseline sample, recomputes shares independently in reverse row order and verifies the packaged aggregates byte for byte. Only aggregate rows and source receipts ship with the package.

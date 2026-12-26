> 🇬🇧 English · 🇪🇸 [Español](es/household_panel.md)

# How did the same families use their cards in 2007 and 2009?

[Download the notebook](tutorials/household_panel.ipynb) · [Dynamic model guide](dynamic_models.md)

The [earlier liquidity exercise](household_liquidity.md) ranks different cross-sections. Here the [Federal Reserve’s 2007–09 panel](https://www.federalreserve.gov/econres/scf_2009p.htm) follows families across two interviews. Group families once by their 2007 checking balance. How much of each group's change in new card charges came from families reporting positive charges at both dates?

Run `python -m pip install -e .` at the root of the development checkout. This chapter uses packaged aggregate tables and runs offline.

## 1. Establish the denominator

```python
import numpy as np
from puremacro.models.household_panel import card_panel, card_transitions

panel = card_panel()
source = panel.attrs["sources"]
for stage in source["stages"]:
    print(stage["stage"], stage["retained"], round(stage["weight_share"], 4))
assert source["public_families"] == 3857
assert panel.loc["all", "families"] == 1895
print(panel[["families", "weight_share", "card_2007", "card_2009"]].round(3))
```

The public file contains 19,285 records, five versions (implicates) of each family. This screening rule keeps 1,895 families representing 54.55% of panel weight. The two checking groups divide the retained weight. The first includes families with no checking account and those with less than 1,000 dollars in checking. The second includes balances of 1,000 dollars or more. This illustrative threshold uses nominal dollars. Other savings and borrowing capacity are unmeasured here.

The [panel codebook](https://www.federalreserve.gov/econres/files/codebk2009p.txt) identifies the baseline by X and the follow-up by P. We require stable responses across all five records and zero shadow codes (J and K) on the ownership, count, amount and spending questions, allowing documented skips for nonowners. A reported amount of −1 means zero. The [2007 mapping](https://www.federalreserve.gov/econres/files/createpanel.zip) combines several items for checking (`X091001`) and new charges (`X09205`). The 2009 interview asks for total new charges (`P09205`) directly. Some 2007 aggregates include edited or moved values. Disclosure protection can hide changes to public responses, even when flags and values agree.

## 2. Compare paired changes

Let \(C_{it}\) be new charges on family \(i\)’s last bills in interview year \(t\). For a fixed checking group \(g\), calculate the mean change within each implicate \(m\) using its panel weights \(w_{im}\). Each family contributes once per implicate.

\[
\widehat{\Delta}_g =
\frac{1}{5}\sum_{m=1}^{5}
\frac{\sum_{i\in g}w_{im}\,(C_{i,2009}-C_{i,2007})}
     {\sum_{i\in g}w_{im}} .
\]

```python
print(panel[["charges_2007", "charges_2009", "change", "change_se"]].round(2))
np.testing.assert_allclose(panel.charges_2009 - panel.charges_2007, panel.change)
gap = panel.attrs["contrast"]
print(gap["order"], gap["change"], gap["se"])
print(panel[["exceeds_income_2007", "exceeds_income_2009"]].round(3))
```

New charges on the last credit and charge card bills rose by 34.02 dollars per family in the lower group and fell by 107.47 dollars in the higher group. These are nominal amounts. The gap in changes was 141.48 dollars with an approximate standard error of 47.25 dollars. The estimates include families without cards. Initial card ownership was 37.39% versus 84.27%. Purchases paid by debit card or cash are outside the measure. The separate annual question (`X7510` and `P7510`) asks if spending exceeded income and treats net debt repayment as spending below income.

## 3. Decompose changes and distinguish card ownership from use

```python
flows = card_transitions()
for group, row in panel.iterrows():
    cells = flows.loc[group]
    joint = cells.share.unstack()
    conditional = joint.div(joint.sum(axis=1), axis=0)
    np.testing.assert_allclose(conditional.sum(axis=1), 1)
    np.testing.assert_allclose(cells.contribution.sum(), row.change, atol=1e-8)
    both = ("positive", "positive")
    print(group, joint.loc[both], conditional.loc[both], cells.loc[both, "contribution"])
```

In the higher group, 52.83% of the weight reported positive charges twice. Among those with positive charges initially, around 79.5% did so again. The former is a joint share. The latter conditions on the 2007 state. The families with positive charges at both dates contributed −70.07 dollars to the higher group's mean change. Each contribution uses the entire group's denominator. `zero_charges` includes owners without a bill the previous month. `no_card` denotes nonownership.

**Exercise.** Add up the contributions from families entering positive charges and those leaving positive charges. Which margin matters most in each group? Explain why the difference between groups cannot identify a marginal propensity to consume. Family composition may change. The two bills neither span the two-year interval nor establish the timing of purchases relative to a policy surprise.

## Reproduce the estimates

For each mean, average the five ratios calculated with the corresponding `P42001` weights. For the gap, subtract the groups inside each weighting calculation. Following the [SCF sampling-error convention](https://www.federalreserve.gov/econres/files/codebk2007.txt), use the sample variance across 999 published replicate estimates plus 6/5 of the variance across the five implicate estimates. Match `WT1B` and `MM` by numeric suffix and multiply the weight by its multiplicity. No new samples are drawn. This accounts for weighting variability within the screen. It cannot correct selection or changes in question wording.

Download the five files listed in `source["urls"]` to one directory. From the checkout run

```bash
python tools/reference_validation/household_panel.py --raw /path/to/panel
```

The verifier checks the file hashes, links families, applies the screens and reproduces both aggregate tables without writing family records.

> 🇬🇧 English · 🇪🇸 [Español](es/pension_reform.md)

# Who pays to protect current retirees?

A government announces a pension cut before households choose consumption at
date 0. Payments fall from 0.18 to 0.12 at date 1. Under **all**, the cut
applies to everyone. Under **grandfathered**, those already retired at the
announcement keep their original benefit. The baseline keeps 0.18 for everyone.
Run the example from the source tree.

```bash
python -m tools.reference_validation.pension_reform
```

## Age and calendar time

Every date has three equal cohorts. Age 1 works, ages 2 and 3 receive a
pension, and life ends after age 3. Everyone survives to age 3. The gross
return is 1.04 and the wage is 1 through date 0 and 1.05 thereafter under
every rule. This is a partial-equilibrium exercise with exogenous prices.

The worker finances both retirees. The payroll rate equals their combined
benefits divided by the current wage. At date 1, protecting existing retirees
costs 0.12 for the new retiree plus 0.18 for the older one. That requires a
28.57% tax, compared with 22.86% if both pensions fall. From date 2 onward
the two reforms have identical tax rates.

The [DP model](dp_modfiles.md) in `tools/reference_validation/pension_reform.py`
solves each birth cohort's remaining life. It supplies wages, taxes and
pensions by calendar date. The solver's `age` starts at zero in each solve,
so `start_age` gives the actual age at announcement or entry.

```text
working = (age + start_age < 2);
income = working*wage*(1-tax) + (1-working)*pension;
c = R*a + income - a(+1);
maximize log(c);
```

Entrants start with zero assets. The surprise announcement leaves the two
retirees with savings of 0.300086 and 0.152719 from the old policy. They
cannot borrow or leave bequests. The final period has zero continuation value.

## Consumption and welfare

The table reports consumption at date 0 or entry, whichever comes later.
Welfare is the percentage change in **all remaining baseline consumption**
that yields the same discounted log utility as the reform, with discount
factor 0.96. Each row uses its own no-reform baseline.

| Birth date | Baseline consumption | All | Grandfathered | Welfare, all | Welfare, grandfathered |
|---:|---:|---:|---:|---:|---:|
| −2 | 0.338827 | 0.338827 | 0.338827 | 0.00% | 0.00% |
| −1 | 0.339370 | 0.309936 | 0.339370 | −8.67% | 0.00% |
| 0 | 0.339914 | 0.300642 | 0.300642 | −11.55% | −11.55% |
| 1 | 0.357266 | 0.359637 | 0.338816 | +0.66% | −5.16% |
| 2 | 0.357266 | 0.359637 | 0.359637 | +0.66% | +0.66% |

The retiree born at −1 cuts consumption immediately if next period's
pension falls. Protecting that retiree shifts the cost to the worker born
at date 1. The worker born at date 0 pays the old tax and receives the
lower pension under either reform.

The command checks household and payroll budgets and reports each full
consumption path. With slack saving bounds before the final period, the
analytical solution has consumption growth `beta*R` and initial consumption
equal to remaining wealth divided by `sum(beta**j)` over remaining periods.
On both 17 and 65 asset nodes in [0, 1], continuous EGM agreed with that
solution within 1e−12 consumption units. The largest welfare difference
between grids was below 1e−11 percentage points for this calibration.

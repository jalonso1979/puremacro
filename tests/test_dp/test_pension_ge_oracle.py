"""Independent equilibrium oracles with one entrant per date and no population growth."""
from dataclasses import replace
from math import log, sqrt

from numpy.testing import assert_allclose
import pytest

from puremacro.dp import LifeCycleModel
from puremacro.dp.pension_ge import PensionEconomy


def two_ages(survival, hours):
    # At K/L = 1/4 and TFP = 1.5 sqrt(2), output per worker is 1.5,
    # w = 9/8 and R = 2. Log utility has c_old = 2 s c_young.
    # Goods clearing gives c_young + s c_old = (1.5 - .5/4) hours.
    young = (11/8)*hours/(1+2*survival**2)
    old = 2*survival*young
    capital = hours/4
    benefit = old - 2*capital
    tax = 1 - (young+capital)/((9/8)*hours)
    # Choose disutility so hours are either strictly capped or interior.
    chi = .2 if hours == 1 else (9/8)*(1-tax)/(hours*young)
    m = LifeCycleModel(
        first_age=60, eligibility=61, mandatory=61, survival=(survival, 0.),
        efficiency=(1., 0.), productivity=(1.,), initial=(1.,), transition=((1.,),),
        initial_assets=0., assets=(0., .125, capital, .375, .5, 1., 2.),
        beta=1., gamma=1., nu=1., chi=chi, pension=benefit, claim_factors=(1.,),
        wage=1., tax=.12, gross_return=1.025,
    )
    return m, young, old, tax


@pytest.mark.parametrize("survival", [1., .75])
@pytest.mark.parametrize("hours", [1., .8])
def test_grid_aligned_continuous_equilibrium(survival, hours):
    m, young, old, tax = two_ages(survival, hours)
    ge = PensionEconomy(m, alpha=.25, depreciation=.5, tfp=1.5*sqrt(2)).solve(
        ratio_bracket=(.23, .28), tax_bracket=(tax-.03, tax+.02), tol=1e-9
    )
    assert ge.validate(strict=True).passed
    assert_allclose([ge.ratio, ge.wage, ge.gross_return, ge.tax],
                    [.25, 9/8, 2., tax], rtol=0., atol=2e-8)
    assert_allclose([ge.capital, ge.labor, ge.output, ge.consumption],
                    [hours/4, hours, 1.5*hours, young+survival*old], rtol=0., atol=2e-8)
    assert_allclose([ge.revenue, ge.estates, ge.pensions],
                    [(9/8)*hours*tax, (1-survival)*hours/2, survival*m.pension[1]],
                    rtol=0., atol=2e-8)
    p = ge.household.profile()
    assert_allclose(p.hours, [hours, 0.], rtol=0., atol=2e-8)
    assert_allclose(p.consumption, [young, old], rtol=0., atol=2e-8)
    assert_allclose(p.saving, [hours/4, 0.], rtol=0., atol=1e-14)


def test_asset_jump_across_capital_market_does_not_clear():
    m, _, _, tax = two_ages(1., 1.)
    # With hours capped, L = 1. No attainable capital stock is in this
    # bracket, despite a saving switch near the clearing price.
    m = replace(m, assets=(0., .125, .20, .30, .50, 1., 2.))
    excess = []
    for k in (.21, .29):
        wage = (9/8)*(4*k)**.25
        gross = .5+1.5*(4*k)**(-.75)
        # With no mortality, the balanced tax bill equals the pension.
        net = wage-m.pension[1]
        saving = max((a for a in m.assets if a < net),
                     key=lambda a: log(net-a)+log(gross*a+m.pension[1]))
        excess.append(saving-k)
    assert_allclose(excess, [-.01, .01])
    economy = PensionEconomy(m, alpha=.25, depreciation=.5, tfp=1.5*sqrt(2))
    with pytest.raises(ValueError):
        economy.solve(ratio_bracket=(.21, .29), tax_bracket=(tax-.04, tax+.04), tol=1e-8)


def three_age_flows(m, tax):
    """Enumerate all paths at independently specified prices, including both claim ages."""
    net = (9/8)*(1-tax)
    p = m.pension[1]
    # Logging consumption makes the hours derivative decreasing. Even the
    # highest consumption leaves a positive derivative at the cap.
    assert m.chi*(2*max(m.assets)+net*1.4) < net*.6*.7

    def middle(a, z):
        # At 61 one can lock in p or work and claim 1.2 p next year.
        choices = []
        for work in (False, True):
            funds = 2*a + (net*.7*z if work else p)
            for b in m.assets:
                if b < funds:
                    middle_c = funds-b
                    final_c = 2*b + (1.2*p if work else p)
                    u = log(middle_c) - work*m.chi/2 + .95*.75*log(final_c)
                    choices.append((u, b, work, middle_c, final_c))
        return max(choices)

    capital = labor = consumption = pensions = estates = 0.
    for i, z in enumerate(m.productivity):
        choices = []
        for a in m.assets:
            if a < net*z:
                paths = [middle(a, zz) for zz in m.productivity]
                ev = sum(prob*x[0] for prob, x in zip(m.transition[i], paths))
                choices.append((log(net*z-a)-m.chi/2+.95*.8*ev, a, paths))
        _, a, paths = max(choices)
        for j, (_, b, work, c1, c2) in enumerate(paths):
            mass = m.initial[i]*m.transition[i][j]
            capital += mass*(a+.8*b)
            labor += mass*(z+.8*work*.7*m.productivity[j])
            consumption += mass*(net*z-a+.8*c1+.8*.75*c2)
            pensions += mass*.8*p*((1-work)+.75*(1+.2*work))
            estates += mass*2*(.2*a+.8*.25*b)
    return capital, labor, consumption, pensions, estates


def test_joint_markov_risk_claiming_and_estate_accounting():
    m = LifeCycleModel(
        first_age=60, eligibility=61, mandatory=62, survival=(.8, .75, 0.),
        productivity=(.6, 1.4), initial=(.5, .5), transition=((.75, .25), (.25, .75)),
        efficiency=(1., .7, 0.), initial_assets=0., assets=tuple(j/10 for j in range(16)),
        beta=.95, gamma=1., nu=1., chi=.03, pension=.55, claim_factors=(1., 1.2),
        wage=1., tax=.12, gross_return=1.025,
    )
    # Check a proposed allocation first. Recover the production function
    # from the factor shares at w = 9/8 and R = 2, with depreciation .5.
    tax = .303/1.566
    flows = three_age_flows(m, tax)
    assert_allclose(flows, [.62, 1.392, 2.186, .583, .28], rtol=0., atol=1e-14)
    capital, labor = flows[:2]
    ratio = capital/labor
    output = 1.5*capital+(9/8)*labor
    alpha = 1.5*capital/output
    tfp = output/(labor*ratio**alpha)
    ge = PensionEconomy(m, alpha=alpha, depreciation=.5, tfp=tfp).solve(
        ratio_bracket=(.44, .45), tax_bracket=(.18, .20), tol=1e-9
    )
    assert ge.validate(strict=True).passed
    assert_allclose([ge.wage, ge.gross_return, ge.tax, ge.output, ge.revenue],
                    [9/8, 2., tax, output, .303], rtol=0., atol=2e-8)
    assert_allclose([ge.capital, ge.labor, ge.consumption, ge.pensions, ge.estates],
                    flows, rtol=0., atol=2e-8)
    assert_allclose(ge.household.profile().claim, [0., .5, .5], rtol=0., atol=1e-14)


def test_small_goods_units_do_not_mask_incorrect_totals():
    scale = 1.e-12
    m, _, _, tax = two_ages(.75, 1.)
    m = replace(m, chi=.01, assets=tuple(x*scale for x in m.assets),
                pension=tuple(x*scale for x in m.pension))
    econ = PensionEconomy(m, alpha=.25, depreciation=.5, tfp=1.5*sqrt(2)*scale**.75)
    g = econ.solve(initial=(.25*scale, tax), ratio_bracket=(.23*scale, .28*scale))
    assert g.validate().passed
    for name in ("capital", "output", "pensions", "estates", "consumption", "wage"):
        assert not replace(g, **{name: 0.}).validate().passed

"""Independent retirement, estate and welfare checks on short finite lives."""
from dataclasses import replace
from math import expm1, log, sqrt

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.optimize import brentq

from puremacro.dp import LifeCycleModel, PensionEconomy


def two_age_prices(capital, saving, benefit, chi):
    # Conditional on a proposed discrete saving choice, there is only
    # one unknown. Substitute the public budget in the net wage.
    def given(n):
        w = 9/8*(4*capital/n)**.25
        gross = .5 + 1.5*(4*capital/n)**(-.75)
        revenue = .75*benefit - .25*capital*gross
        return w, gross, w-revenue/n

    def gap(n):
        _, _, net = given(n)
        return chi*n*(net*n-saving)-net

    n = 1. if gap(1.) <= 0 else brentq(gap, .65, 1.)
    w, gross, net = given(n)
    return dict(labor=n, wage=w, gross_return=gross, tax=1-net/w,
                capital=capital, saving=saving, output=1.5*capital**.25*sqrt(2)*n**.75,
                payroll=(w-net)*n, estates=.25*capital*gross, pensions=.75*benefit,
                consumption=net*n-saving+.75*(gross*capital+benefit))


def verify_two_age_choice(grid, chi, row, future, benefit):
    # At each possible saving level a, optimal hours solve
    # n^2 - a*n/net - 1/chi = 0 unless bounded above at one.
    net = row["wage"]*(1-row["tax"])
    choices = []
    for a in grid:
        if a < net:
            n = min(1., (a/net+sqrt((a/net)**2+4/chi))/2)
            c = net*n-a
            d = future["gross_return"]*a+benefit
            choices.append((log(c)-chi*n*n/2+.75*log(d), a, n))
    value, best, hours = max(choices)
    assert_allclose((best, hours), (row["saving"], row["labor"]), atol=1e-10)
    return value


@pytest.mark.parametrize("chi,new,saving,start", [
    (.01, .72, .125, 0),
    (1.7, .62, .125, 0),
    (1.7, .60, .20, 1),  # Saving and labor respond before the first new payment.
])
def test_inherited_principal_repriced_at_impact_and_remaining_utility(chi, new, saving, start):
    old = .4
    paid_now = old if start else new
    grid = (0., saving, .25, .375, .5, 1., 2.)
    initial = two_age_prices(.25, .25, old, chi)
    impact = two_age_prices(.25, saving, paid_now, chi)
    final = two_age_prices(saving, saving, new, chi)
    value = verify_two_age_choice(grid, chi, initial, initial, old)
    first = verify_two_age_choice(grid, chi, impact, final, new)
    tail = verify_two_age_choice(grid, chi, final, final, new)
    m = LifeCycleModel(first_age=60, eligibility=61, mandatory=61, survival=(.75, 0.),
                       efficiency=(1., 0.), productivity=(1.,), initial=(1.,), transition=((1.,),),
                       initial_assets=0., assets=grid, beta=1., gamma=1., nu=1., chi=chi,
                       pension=old, claim_factors=(1.,), wage=1., tax=.12, gross_return=1.025)

    def stationary(b, row):
        economy = PensionEconomy(replace(m, pension=b), alpha=.25, depreciation=.5, tfp=1.5*sqrt(2))
        return economy.solve(initial=(row["capital"]/row["labor"], row["tax"]))

    base, terminal = stationary(old, initial), stationary(new, final)
    result = base.transition(new, periods=6, start=start, terminal=terminal)
    assert result.validate(strict=True).passed
    for name in impact:
        assert_allclose(result.path[name], [impact[name]]+[final[name]]*5, rtol=0., atol=2e-8)
    if chi > 1:
        assert abs(result.path.estates.iloc[0]-base.estates) > 1e-3
    # Survivors carry the grid node chosen when young. The deceased
    # own a separate slice of the same initial physical capital.
    assert result.distribution.shape == (7, 2, 2, len(grid))
    assert_allclose(result.distribution[0], base.household.distribution)
    assert_allclose(result.distribution[1:, 1, 0, grid.index(saving)], 1.)
    assert_allclose(result.path.estate_principal, .25*result.path.capital)
    assert_allclose(result.path.owners, .75*result.path.capital)
    c_old = .25*initial["gross_return"]+old
    c_new = .25*impact["gross_return"]+paid_now
    assert result.cohorts.index.name == "entry"
    assert list(result.cohorts.index) == list(range(-1, 6))
    assert_allclose(result.cohorts.cev_percent,
                    [100*(c_new/c_old-1), 100*expm1((first-value)/1.75)]
                    + [100*expm1((tail-value)/1.75)]*5, rtol=0., atol=2e-6)


def three_age_model(benefit):
    # Entrants save .1 or .5. At 61 the low-productivity state claims
    # and the high state works. Labor, capital and producer prices stay
    # fixed for this small benefit change. Reconstruct the technology.
    K, L = .62, 1.392
    Y = 1.5*K+(9/8)*L
    share = 1.5*K/Y
    m = LifeCycleModel(first_age=60, eligibility=61, mandatory=62, survival=(.8, .75, 0.),
                       productivity=(.6, 1.4), initial=(.5, .5), transition=((.75, .25), (.25, .75)),
                       efficiency=(1., .7, 0.), initial_assets=0., assets=tuple(j/10 for j in range(16)),
                       beta=.95, gamma=1., nu=1., chi=.03, pension=benefit, claim_factors=(1., 1.2),
                       wage=1., tax=.12, gross_return=1.025)
    return PensionEconomy(m, alpha=share, depreciation=.5, tfp=Y/(L*(K/L)**share)).solve(
        initial=(K/L, (1.06*benefit-.28)/1.566)
    )


@pytest.mark.parametrize("start", [0, 1, 2])
@pytest.mark.parametrize("protect", [True, False])
def test_legacy_claims_and_announcement_before_start(start, protect):
    old, new = .55, .555
    base, final = three_age_model(old), three_age_model(new)
    result = base.transition(new, periods=7, start=start, protect=protect, terminal=final)
    assert result.validate(strict=True).passed

    def benefit(t):
        return old if t < start else new

    def bill(t):
        # At age 62 one half already claimed last year, the other
        # half claims today with a permanent 1.2 multiplier.
        early = benefit(t-1 if protect else t)
        return .4*benefit(t)+.3*(early+1.2*benefit(t))

    def net(t):
        return 9/8 - (bill(t)-.28)/1.392

    def consumption(entry, i, j, baseline):
        # The first and second indices encode productivity at ages 60
        # and 61. The second determines the date of the initial claim.
        def b(t):
            return old if baseline else benefit(t)

        def q(t):
            return net(-1) if baseline else net(t)

        z = (.6, 1.4)
        a = (.1, .5)[i]
        x = ((.2, .3), (.5, .6))[i][j]
        first = q(entry)*z[i]-a
        middle = 2*a + (.7*z[j]*q(entry+1) if j else b(entry+1)) - x
        last = 2*x + (1.2*b(entry+2) if j else b(entry+1 if protect else entry+2))
        return np.array([first, middle, last])

    def cev(entry):
        # Hours cancel. A log consumption shift applies only while
        # alive, and only from the announcement onwards.
        weights = np.array([1., .95*.8, .95**2*.8*.75])
        weights[:max(0, -entry)] = 0.
        change = 0.
        for i in range(2):
            for j in range(2):
                ratio = consumption(entry, i, j, False)/consumption(entry, i, j, True)
                change += (.375 if i == j else .125)*(weights @ np.log(ratio))
        return 100*expm1(change/weights.sum())

    assert_allclose(result.path.capital, .62, atol=1e-8)
    assert_allclose(result.path.labor, 1.392, atol=1e-8)
    assert_allclose(result.path.estates, .28, atol=1e-8)
    assert_allclose(result.path.pensions, [bill(t) for t in range(7)], rtol=0., atol=1e-9)
    assert_allclose(result.path.payroll, result.path.pensions-.28, atol=1e-8)
    assert_allclose(result.path.consumption, 2.496-.5*.62, atol=1e-8)
    assert_allclose(result.path.claims, .4+.3)
    assert_allclose(result.path.inherited_claims, .3)
    # Follow all four histories. Only workers draw another productivity
    # state. Retirees retain the node and age from their claim decision.
    d = np.zeros((3, 4, 16))
    d[0, :2, 0] = .5
    d[1, :2, 1] = .375, .125
    d[1, :2, 5] = .125, .375
    d[2, 2, [2, 5]] = .375, .125
    d[2, :2, 3] = .125*np.array([.25, .75])
    d[2, :2, 6] = .375*np.array([.25, .75])
    assert_allclose(result.distribution, np.broadcast_to(d, (8, *d.shape)))
    assert_allclose(result.cohorts.cev_percent, [cev(entry) for entry in range(-2, 7)],
                    rtol=0., atol=2e-6)

"""Independent continuous-saving checks for a two-age pension economy.

The old can only consume, so the continuation value at each grid node
is known. We solve the entire dated system for saving and hours directly,
eliminating wages, returns and taxes with the production and fiscal equations.
"""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.optimize import brentq, root

from puremacro.dp import LifeCycleModel, PensionEconomy


@pytest.mark.parametrize("hours0,gamma,nu", [(1., 1., 1.), (.9, 1.5, 7.)])
def test_interior_saving_general_equilibrium_and_lottery_welfare(hours0, gamma, nu):
    # Pick a known initial allocation on a deliberately irregular grid.
    # Consumption in the second period is affine in *realized* assets.
    grid = (0., .10, .40, .55, 1.5, 4.)
    low, high = grid[1:3]
    survive, capital0, wage0, gross0 = .96, .25, 1.125, 1.3
    output0 = (gross0-1)*capital0 + wage0*hours0
    alpha = (gross0-1)*capital0/output0
    tfp = output0/(capital0**alpha * hours0**(1-alpha))

    def u(c):
        return np.log(c) if gamma == 1 else (c**(1-gamma)-1)/(1-gamma)

    def young_c(b, gross):
        # Interior FOC in the segment containing initial and future saving.
        # The log or power utility of the old is strictly concave, so its
        # piecewise linear interpolant has strictly decreasing slopes.
        slope = (u(b+gross*high)-u(b+gross*low))/(high-low)
        return (survive*slope)**(-1/gamma)

    def budget(b):
        return (young_c(b, gross0) + capital0 + survive*b
                - wage0*hours0 - (1-survive)*capital0*gross0)

    old = brentq(budget, .01, 1.)
    new = old+.005
    tax0 = (survive*old - (1-survive)*gross0*capital0)/(wage0*hours0)
    c0 = young_c(old, gross0)
    chi = wage0*(1-tax0)/(c0**gamma*hours0**nu) if hours0 < 1 else .1

    def prices(k, n, b):
        y = tfp*k**alpha*n**(1-alpha)
        wage, gross = (1-alpha)*y/n, 1+alpha*y/k
        tax = (survive*b - (1-survive)*gross*k)/(wage*n)
        return wage, gross, tax

    def residual(x, benefit, next_gross=None):
        saving, labor = np.split(x, 2)
        steady = next_gross is None
        capital = saving if steady else np.r_[capital0, saving[:-1]]
        w, r, tax = prices(capital, labor, benefit)
        net = w*(1-tax)
        c = (young_c(benefit, r) if steady else
             young_c(np.r_[benefit[1:], new], np.r_[r[1:], next_gross]))
        n = np.minimum(1., (net/chi/c**gamma)**(1/nu))
        return np.r_[saving+c-net*labor, labor-n]

    # Benefits change one year after the announcement. Households know
    # that when choosing their saving and labor in the announcement year.
    final = root(residual, [capital0, hours0], args=(new,), tol=1.e-12)
    assert_allclose(final.fun, 0., atol=1.e-12)
    k_final, n_final = final.x
    _, r_final, tax_final = prices(k_final, n_final, new)
    T = 30
    benefits = np.r_[old, np.full(T-1, new)]
    dated = root(residual, np.repeat([capital0, hours0], T),
                 args=(benefits, r_final), tol=1.e-12)
    assert_allclose(dated.fun, 0., atol=1.e-12)
    saving, labor = np.split(dated.x, 2)
    assert np.all((low < saving) & (saving < high))
    assert saving[0] < capital0
    assert_allclose(saving[-1], k_final, atol=1.e-11, rtol=0.)
    capital = np.r_[capital0, saving[:-1]]
    wage, gross, tax = prices(capital, labor, benefits)

    def stationary(b, k, n, rate):
        m = LifeCycleModel(first_age=60, eligibility=61, mandatory=61, survival=(survive, 0.),
                           efficiency=(1., 0.), productivity=(1.,), initial=(1.,), transition=((1.,),),
                           initial_assets=0., assets=grid, beta=1., gamma=gamma, nu=nu, chi=chi,
                           pension=b, claim_factors=(1.,), wage=1., tax=.12, gross_return=1.025)
        e = PensionEconomy(m, alpha=alpha, depreciation=0., tfp=tfp)
        return e.steady_state(saving="continuous", initial=(k/n, rate))

    base = stationary(old, capital0, hours0, tax0)
    terminal = stationary(new, k_final, n_final, tax_final)
    assert_allclose(base.household.saving[0, 0, 0], capital0, atol=1.e-11, rtol=0.)
    path = base.transition(new, periods=T, start=1, terminal=terminal,
                           damping=.4, tol=1.e-10, max_iter=180)
    assert path.validate(strict=True).passed
    assert_allclose(path.saving[:, 0, 0, 0], saving, atol=2.e-9, rtol=0.)
    for name, expected in dict(capital=capital, saving=saving, wage=wage, gross_return=gross, tax=tax,
                               labor=labor, owners=survive*capital, estates=(1-survive)*gross*capital,
                               pensions=survive*benefits).items():
        assert_allclose(path.path[name], expected, atol=2.e-9, rtol=0.)

    split = (np.r_[capital0, saving]-low)/(high-low)
    shares = np.zeros((T+1, 2, 2, len(grid)))
    shares[:, 0, 0, 0] = 1.
    shares[:, 1, 0, 1] = 1-split
    shares[:, 1, 0, 2] = split
    assert_allclose(path.distribution, shares, atol=5.e-9, rtol=0.)

    def old_age(b, r, q, scale=1.):
        # Averaging assets first and then evaluating utility would erase
        # the Jensen gap introduced by linear continuation values.
        return (1-q)*u(scale*(b+r*low)) + q*u(scale*(b+r*high))

    def baseline(x):
        return u(x*c0)-chi*hours0**(1+nu)/(1+nu)+survive*old_age(old, gross0, split[0], x)

    current = old_age(old, gross[0], split[0])
    inherited = brentq(lambda x: old_age(old, gross0, split[0], x)-current, .5, 1.5)
    utility = (u(wage*(1-tax)*labor-saving)-chi*labor**(1+nu)/(1+nu)
               + survive*old_age(new, np.r_[gross[1:], r_final], split[1:]))
    scale = [inherited]+[brentq(lambda x: baseline(x)-v, .5, 1.5) for v in utility]
    assert_allclose(path.cohorts.cev_percent, 100*(np.asarray(scale)-1), atol=2.e-7, rtol=0.)


@pytest.mark.parametrize("wage,claim", [(1.60, False), (1.62, True)])
def test_global_choice_across_two_local_maxima_from_claim_option(wage, claim):
    # At 61 the option to retire lifts the slope of the value function
    # near assets of .36. For the entrant two *interior* local maxima
    # survive. A small change in wages changes which one is global.
    grid = np.arange(61)/20
    m = LifeCycleModel(first_age=60, eligibility=61, mandatory=62, survival=(.95, .01, 0.),
                       efficiency=(1., 1., 0.), productivity=(1.,), initial=(1.,), transition=((1.,),),
                       initial_assets=0., assets=tuple(grid), beta=1., gamma=1., nu=1., chi=.5,
                       pension=.7, claim_factors=(1., 1.), wage=(wage, 1., 1.), tax=0.,
                       gross_return=1., saving="continuous")
    # Saving at 61 is zero, since the discounted marginal value of an
    # extra unit at 62 cannot exceed .01/.7 and current MU is at least
    # 1/(3+1). The utility contribution from age 62 is common to all.
    n = np.minimum(1., (np.sqrt(grid**2+8)-grid)/2)
    work = np.log(grid+n)-.25*n**2
    retire = np.log(grid+.7)
    continuation = .95*np.maximum(work, retire)
    slope = np.diff(continuation)/np.diff(grid)
    # Work at age 60 is capped. Compare values at every feasible grid
    # point and at all stationary points inside interpolation segments.
    roots = wage-1/slope
    interior = roots[(roots > grid[:-1]) & (roots < grid[1:])]
    assert len(interior) == 2
    choices = np.r_[grid[grid < wage], interior]
    values = np.log(wage-choices)-.25 + np.interp(choices, grid, continuation)
    optimum = choices[values.argmax()]
    assert optimum == interior[int(claim)]

    h = m.solve()
    assert_allclose(h.saving[0, 0, 0], optimum, atol=1.e-12, rtol=0.)
    assert_allclose(h.saving[1], 0.)
    np.testing.assert_array_equal(h.retired[1, 0], retire > work)
    i = np.searchsorted(grid, optimum)-1
    q = (optimum-grid[i])/(grid[i+1]-grid[i])
    assert h.policy_index[0, 0, 0] == i
    assert_allclose(h.policy_weight[0, 0, 0], q, atol=1.e-11, rtol=0.)
    d = np.zeros_like(h.distribution)
    d[0, 0, 0] = 1.
    d[1, 0, i:i+2] = 1.-q, q
    # Before the mandatory age the low-saving cohort continues as
    # workers. The high-saving cohort irrevocably locks in its claim.
    d[2, int(claim), 0] = 1.
    assert_allclose(h.distribution, d, atol=1.e-11, rtol=0.)


def test_productivity_and_asset_projection_jointly_determine_claims():
    # On this coarser grid, choose the wage so that the saving FOC of
    # a newly arrived worker holds exactly halfway between .25 and .50.
    # Productivity falls by half with probability .4. At 61 only a
    # high-productivity worker with .25 works, all others claim.
    low = .6*(np.log(1.25)-.25)+.4*np.log(.7+.25)
    high = np.log(.7+.50)
    wage = .375+.25/(.95*(high-low))
    m = LifeCycleModel(first_age=60, eligibility=61, mandatory=62, survival=(.95, .01, 0.),
                       efficiency=(1., 1., 0.), productivity=(1., .5), initial=(1., 0.),
                       transition=((.6, .4), (.25, .75)), initial_assets=0.,
                       assets=tuple(np.arange(13)/4), beta=1., gamma=1., nu=1., chi=.5,
                       pension=.7, claim_factors=(1., 1.), wage=(wage, 1., 1.), tax=0.,
                       gross_return=1., saving="continuous")
    h = m.solve()
    assert_allclose(h.saving[0, 0, 0], .375, atol=1.e-12, rtol=0.)
    # At 62 the .70 who previously claimed retain their claim code.
    # The other .30 split again by productivity before mandatory filing.
    d = np.zeros_like(h.distribution)
    d[0, 0, 0] = 1.
    d[1, :2, 1] = d[1, :2, 2] = (.30, .20)
    d[2, :3, 0] = (.18, .12, .70)
    assert_allclose(h.distribution, d, atol=1.e-12, rtol=0.)
    assert_allclose(h.profile().claim, [0., .70, .30], atol=1.e-12, rtol=0.)
    assert_allclose(h.profile().saving, [.375, 0., 0.], atol=1.e-12, rtol=0.)

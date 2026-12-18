"""Independent market, household and transition checks for declarative HA files."""
from dataclasses import replace
from importlib.resources import files

import numpy as np
import pytest

from puremacro.dp import ModelSpecError
from puremacro.dp.ha import HASteadyState, HATransition, load_ha, solve_ha
from puremacro.vfi.distribution import lottery_distribution

PRODUCTION = files("puremacro.dp").joinpath("_examples/aiyagari.mod")
EXCHANGE = files("puremacro.dp").joinpath("_examples/huggett.mod")
SOURCE = PRODUCTION.read_text()
STATIONARY = SOURCE.split("transition;")[0]


@pytest.fixture(scope="module")
def transition():
    return solve_ha(PRODUCTION)


def _push(m, mass, choice):
    # Scatter directly into the final joint states rather than using the
    # forward solver. This checks both interpolation and shock orientation.
    a, P = m.assets, m.P
    l = np.maximum(0, np.searchsorted(a, choice)-1)
    q = (choice-a[l])/(a[l+1]-a[l])
    assert q.min() >= -1.e-12 and q.max() <= 1.+1.e-12
    out = np.zeros_like(mass)
    for j in range(P.shape[1]):
        np.add.at(out[:, j], l, mass*(1.-q)*P[:, j])
        np.add.at(out[:, j], l+1, mass*q*P[:, j])
    return out


def _euler(m, c, choice, next_c, next_rate):
    expected = np.zeros_like(c)
    for i in range(c.shape[1]):
        for j in range(c.shape[1]):
            consumption = np.interp(choice[:, i], m.assets, next_c[:, j])
            expected[:, i] += m.P[i, j]*consumption**(-m.gamma)
    marginal = c**(-m.gamma)
    gap = (marginal-m.beta*(1.+next_rate)*expected)/marginal
    corner = choice <= m.assets[0]+1.e-12
    gap[corner] = np.minimum(gap[corner], 0.)
    return np.abs(gap)


def test_sparse_stationary_matches_forward_iteration(transition):
    m = load_ha(PRODUCTION)
    s = transition.initial
    assert isinstance(s, HASteadyState)
    assert "Aiyagari" in m.explain() and "Broyden" in transition.summary()
    assert s.r == pytest.approx(.053594058, abs=1.e-8)
    assert s.K == pytest.approx(4.97264632, abs=1.e-7)
    assert s.L == pytest.approx(1.05659201, abs=1.e-7)
    assert s.r == pytest.approx(m.alpha*s.Y/s.K-m.delta)
    assert s.w == pytest.approx((1-m.alpha)*s.Y/s.L)
    assert s.Y == pytest.approx(s.C+m.delta*s.K)
    assert s.residual <= m.tol
    assert s.stationarity_error < 1.e-11
    assert m.beta*(1.+s.r) < 1.
    assert min(s.distribution.sum(axis=0)) > .2
    mu = lottery_distribution(s.savings, m.assets, m.P, tol=1.e-14)
    np.testing.assert_allclose(mu, s.distribution, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(s.C, np.sum(s.distribution*s.consumption))
    euler = _euler(m, s.consumption, s.savings, s.consumption, s.r)
    assert s.euler_max == pytest.approx(euler.max(), abs=1.e-14)
    assert s.euler_mean == pytest.approx((euler*s.distribution).sum(), abs=1.e-14)


def test_trial_price_with_vanishing_upper_mass():
    # Several high-income states point to the top grid node at this trial
    # rate. Normalizing on this almost inaccessible node is ill-conditioned.
    from puremacro.dp.ha import _invariant
    from puremacro.vfi.egm import solve_egm
    text = STATIONARY.replace("rho,sigma,3", "rho,sigma,7")
    m = load_ha(text.replace("amax*linspace(0,1,nodes)^2", "grid(0,100,500)"))
    r = .053
    ratio = (m.alpha/(r+m.delta))**(1./(1.-m.alpha))
    earnings = (1.-m.alpha)*ratio**m.alpha*m.efficiency
    policy = solve_egm(m.assets, m.efficiency, earnings, m.P, beta=m.beta, r=r, gamma=m.gamma)
    mu, error = _invariant(m, policy.aprime)
    assert error < 1.e-11 and mu.min() >= 0.
    assert mu[-1].sum() < 1.e-18 and mu[0].sum() > .03
    reference = lottery_distribution(policy.aprime, m.assets, m.P, tol=1.e-13)
    np.testing.assert_allclose(mu, reference, atol=1.e-10, rtol=0.)


def test_backward_policy_and_forward_market_clearing_every_date(transition):
    m = load_ha(PRODUCTION)
    assert isinstance(transition, HATransition)
    s, p = transition, transition.path
    T, a, z = len(p), m.assets, m.efficiency
    assert s.savings.shape == (T, len(a), len(z))
    assert s.distributions.shape == (T+1, len(a), len(z))
    assert s.initial is s.terminal
    np.testing.assert_allclose(p.productivity, np.r_[.95, .97, .99, np.ones(T-3)])
    np.testing.assert_allclose(s.distributions[0], s.initial.distribution)
    np.testing.assert_allclose(s.distributions.sum(axis=(1, 2)), 1., rtol=0., atol=1.e-11)
    assert min(s.consumption.ravel()) > 0.
    assert np.min(s.savings) == 0. and np.max(s.savings) < a[-1]
    assert np.min(s.distributions) >= 0.
    for t in range(T):
        mu, c, choice = s.distributions[t], s.consumption[t], s.savings[t]
        now = p.iloc[t]
        cash = (1.+now.r)*a[:, None]+now.w*z
        np.testing.assert_allclose(c+choice, cash, atol=1.e-12, rtol=0.)
        assert now.K == pytest.approx((mu*a[:, None]).sum())
        assert now.L == pytest.approx((mu*z).sum())
        assert now.C == pytest.approx((mu*c).sum())
        assert now.K_next == pytest.approx((mu*choice).sum())
        assert now.constrained_share == pytest.approx(mu[choice <= a[0]+1.e-12].sum())
        np.testing.assert_allclose(_push(m, mu, choice), s.distributions[t+1], atol=1.e-12)
        nxt = s.consumption[t+1] if t < T-1 else s.terminal.consumption
        rate = p.r.iloc[t+1] if t < T-1 else s.terminal.r
        euler = _euler(m, c, choice, nxt, rate)
        assert now.euler_max == pytest.approx(euler.max(), abs=1.e-14)
        assert now.euler_mean == pytest.approx((mu*euler).sum(), abs=1.e-14)
    assert p.euler_max.max() < 4.e-5
    np.testing.assert_allclose(p.r, m.alpha*p.Y/p.K-m.delta, atol=1.e-8)
    np.testing.assert_allclose(p.w, (1.-m.alpha)*p.Y/p.L, atol=1.e-8)
    np.testing.assert_allclose(p.Y+(1.-m.delta)*p.K, p.C+p.K_next, atol=1.e-12, rtol=0.)
    assert s.residual == np.max(abs(p.K-p.K_demand)) <= m.tol
    assert s.tail_error <= m.tail_tol
    assert s.terminal_total_variation == pytest.approx(.5*abs(s.distributions[-1]-s.terminal.distribution).sum())
    assert s.terminal_capital_gap == pytest.approx(abs(p.K_next.iloc[-1]-s.terminal.K))
    assert p.K.idxmin() == 3 and p.C.idxmin() == 1


def test_permanent_and_transitory_terminal_conditions(transition):
    # A low first value followed by no more announced deviations is
    # unambiguously temporary. A terminal level re-solves the stationary model.
    permanent = solve_ha(STATIONARY+"transition(periods=160, terminal_productivity=.97);")
    assert permanent.terminal.K == pytest.approx(4.741696, abs=1.e-5)
    assert permanent.terminal.K < permanent.initial.K
    np.testing.assert_allclose(permanent.path.productivity, .97)
    assert permanent.terminal.w != permanent.initial.w
    assert permanent.tail_error < 5.e-5
    assert permanent.path.K.iloc[0] == pytest.approx(permanent.initial.K)
    longer = solve_ha(PRODUCTION, params={"T": 180})
    assert longer.tail_error < transition.tail_error
    np.testing.assert_allclose(transition.path.C[:10], longer.path.C[:10], atol=1.e-8, rtol=0.)


def test_no_shock_and_refinement(transition):
    flat = solve_ha(SOURCE, params={"impact": 1.})
    np.testing.assert_allclose(flat.path.C, flat.initial.C, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(flat.path.K, flat.initial.K, atol=1.e-9, rtol=0.)
    assert flat.tail_error < 1.e-9
    refined = solve_ha(STATIONARY, params={"nodes": 480})
    assert refined.euler_max < transition.initial.euler_max/2
    assert abs(refined.r-transition.initial.r) < 1.e-4


def test_huggett_bond_and_goods_markets():
    m = load_ha(EXCHANGE)
    s = m.solve()
    assert s.economy == "Huggett"
    assert s.r == pytest.approx(.022580221, abs=1.e-7)
    assert abs(s.K) < 1.e-10 and abs(s.C-s.L) < 1.e-10
    assert s.savings.min() == -1.
    np.testing.assert_allclose(s.consumption+s.savings, (1+s.r)*m.assets[:, None]+m.efficiency)
    np.testing.assert_allclose(s.distribution, _push(m, s.distribution, s.savings), atol=1.e-12)
    violation = _euler(m, s.consumption, s.savings, s.consumption, s.r)
    assert violation.max() < 4.e-5
    tight = solve_ha(EXCHANGE, params={"debt": .5})
    assert tight.r < 0. and tight.constrained_share > s.constrained_share
    assert abs(tight.K) < 1.e-10


def test_symbolic_variants_and_file_loading(tmp_path):
    text = STATIONARY.replace("amax*linspace(0,1,nodes)^2", "grid(0,amax,nodes)")
    text = text.replace("rouwenhorst(rho,sigma,3)", "markov([.5,1.5],[.8,.2;.3,.7])")
    text = text.replace("exp(z)", "z").replace("crra(c,gamma)", "log(c)")
    text = text.replace("A*K^alpha", "K^alpha")
    f = tmp_path/"capital.mod"
    f.write_text(text)
    m = load_ha(str(f), params={"alpha": .31})
    assert m.gamma == 1. and m.alpha == .31 and m.productivity == 1.
    np.testing.assert_allclose(m.assets, np.linspace(0, 180, 240))
    assert m.labor == pytest.approx(.9)
    assert m.steady_state().L == pytest.approx(.9)


@pytest.mark.parametrize("original, invalid", [
    ("beta = .94", "beta = true"), ("beta = .94", "beta = 1"),
    ("parameters beta", "parameters w beta"),
    ("sigma = .20", "sigma = __import__('os')"),
    ("gamma = 2", "gamma = -2"), ("alpha = .36", "alpha = 1"),
    ("choose a(+1)", "choose a"), ("choose a(+1)", "choose a(+1); choose a(+1)"),
    ("exp(z)", "z"), ("w*exp(z)", "w*z"), ("(1+r)", "(1+2*r)"),
    ("- a(+1)", "- a(-1)"), ("- a(+1)", "- 2*a(+1)"),
    ("crra(c,gamma)", "crra(c,gamma)+z"),
    ("Y/K - delta", "Y/K + delta"), ("K^alpha", "K^.36"), ("A*K", "A*A_bad*K"),
    ("(1-alpha)*Y/L", "alpha*Y/L"), ("aggregate(a)", "aggregate(a(+1))"),
    ("K = aggregate(a)", "K = aggregate(a); K = 1"),
    ("L = aggregate(exp(z))", "L = aggregate(z)"),
    ("method=egm", "method=vfi"), ("method=egm", "method=egm, backend=numpy"),
    ("tol=1e-7", "tol=0"), ("tol=1e-7", "max_iter=1.5"),
    ("tol=1e-7", "bracket=[-.2,.01]"), ("tol=1e-7", "bracket=[.01,.08]"),
    ("periods = T", "periods = 2"), ("periods = T", "periods = 1e10"),
    ("periods = T", "periods = 7.5"), ("periods = T", "periods=T; ignore=0"),
    ("periods = T", "periods=T; periods=T"), ("impact = .95", "impact=-1"),
    ("transition;", "transition(periods=100); transition;"),
    ("transition;", "transition; solve(method=egm);"),
    ("rouwenhorst(rho,sigma,3)", "markov([1,2],[1,0;0,1])"),
    ("rouwenhorst(rho,sigma,3)", "jump([1,2],[-1,1;1,-1])"),
])
def test_reject_inconsistent_or_unsupported_statements(original, invalid):
    assert original in SOURCE
    with pytest.raises(ModelSpecError):
        load_ha(SOURCE.replace(original, invalid))


def test_diagnostics_are_binding():
    m = load_ha(SOURCE)
    with pytest.raises(ModelSpecError, match="override"):
        load_ha(SOURCE, params={"unknown": 1.})
    with pytest.raises(ModelSpecError, match="negative borrowing"):
        load_ha(EXCHANGE, params={"debt": 0.})
    with pytest.raises(ModelSpecError, match="production"):
        load_ha(EXCHANGE.read_text()+"transition(periods=10);")
    with pytest.raises(RuntimeError, match="bracket"):
        replace(m, bracket=(.001, .002)).steady_state()
    with pytest.raises(RuntimeError, match="terminal discrepancy"):
        solve_ha(SOURCE, params={"T": 5})
    with pytest.raises(RuntimeError, match="solve_egm"):
        replace(m, egm_max_iter=1).solve()
    with pytest.raises(RuntimeError, match="upper boundary"):
        solve_ha(STATIONARY, params={"amax": 20})
    with pytest.raises(RuntimeError, match="Euler"):
        replace(m, euler_tol=1.e-8).steady_state()


BOND_PATH = files("puremacro.dp").joinpath("_examples/huggett_transition.mod")


@pytest.fixture(scope="module")
def recession():
    return solve_ha(BOND_PATH)


def test_huggett_bonds_are_priced_when_issued(recession):
    m = load_ha(BOND_PATH)
    s, p = recession, recession.path
    assert isinstance(s, HATransition)
    assert "Huggett" in s.summary() and "endowment" in m.explain()
    assert s.initial is s.terminal
    assert p.r.iloc[0] == s.initial.r
    np.testing.assert_allclose(p.r.iloc[1:], p.r_next.iloc[:-1])
    assert p.r_next.iloc[0] > 1/m.beta-1
    assert p.r_next.iloc[3] < s.initial.r
    np.testing.assert_allclose(p.endowment, np.r_[.95, .97, .99, np.ones(77)])
    np.testing.assert_allclose(p.Y, m.labor*p.endowment)
    np.testing.assert_allclose(p.C, p.Y, atol=m.tol, rtol=0)
    assert abs(p.market_residual).max() == pytest.approx(s.residual)
    assert s.residual <= m.tol
    np.testing.assert_allclose(p.B_next, 0., atol=m.tol)
    np.testing.assert_allclose(p.lending, p.borrowing, atol=m.tol, rtol=0)
    assert p.lending.min() > 0. and p.borrowing.min() > 0.
    assert s.tail_error <= m.tail_tol


def test_exchange_euler_and_joint_flows_on_dated_grids(recession):
    m = load_ha(BOND_PATH)
    s, p = recession, recession.path
    T = len(p)
    assert s.asset_grids.shape == (T+1, len(m.assets))
    assert s.continuation_consumption.shape == s.terminal.consumption.shape
    assert s.asset_grids[:, -1].max() > m.assets[-1]
    assert (np.diff(s.asset_grids, axis=1) > 0.).all()
    np.testing.assert_array_equal(s.asset_grids[0], m.assets)
    np.testing.assert_array_equal(s.asset_grids[-1], m.assets)
    np.testing.assert_array_equal(s.asset_grids[:, 0], m.assets[0])
    np.testing.assert_array_equal(s.distributions[0], s.initial.distribution)
    np.testing.assert_allclose(s.distributions.sum(axis=(1, 2)), 1., atol=1.e-12, rtol=0.)
    assert s.distributions.min() >= 0.
    assert s.consumption.min() > 0.
    assert p.euler_max.max() < 5.e-5
    assert s.tail_error == pytest.approx(max(
        .5*abs(s.distributions[-1]-s.terminal.distribution).sum(),
        abs(p.B_next.iloc[-1]-s.terminal.K), abs(p.r_next.iloc[-1]-s.terminal.r)))
    for t, row in p.iterrows():
        here, there = s.asset_grids[t:t+2]
        mu, c, choice = s.distributions[t], s.consumption[t], s.savings[t]
        assert choice.min() >= there[0] and choice.max() < there[-1]
        assert row.B == pytest.approx((mu*here[:, None]).sum())
        assert row.B_next == pytest.approx((mu*choice).sum())
        assert row.lending == pytest.approx((mu*np.maximum(0., choice)).sum())
        assert row.borrowing == pytest.approx((mu*np.maximum(0., -choice)).sum())
        income = row.endowment*m.efficiency
        np.testing.assert_allclose(c+choice, (1.+row.r)*here[:, None]+income, atol=1.e-12, rtol=0.)
        assert row.C == pytest.approx((mu*c).sum())
        assert row.Y == pytest.approx((mu*income).sum())
        assert row.constrained_share == pytest.approx(mu[choice <= there[0]+1.e-12].sum())
        future = replace(m, assets=there)
        np.testing.assert_allclose(_push(future, mu, choice), s.distributions[t+1], atol=1.e-12)
        nxt = s.consumption[t+1] if t < T-1 else s.continuation_consumption
        errors = _euler(future, c, choice, nxt, row.r_next)
        assert row.euler_max == pytest.approx(errors.max(), abs=1.e-14)
        assert row.euler_mean == pytest.approx((mu*errors).sum(), abs=1.e-14)


def test_huggett_no_news_preserves_stationary_policy_and_distribution():
    s = solve_ha(BOND_PATH, params={"impact": 1.})
    assert s.iterations == 0
    np.testing.assert_allclose(s.path.r_next, s.initial.r, rtol=0., atol=1.e-12)
    np.testing.assert_allclose(s.path.C, s.initial.C, rtol=0., atol=1.e-10)
    assert abs(s.savings-s.initial.savings).max() < 5.e-9
    assert abs(s.distributions-s.initial.distribution).max() < 1.e-9
    assert abs(s.consumption-s.initial.consumption).max() < 5.e-9
    assert s.tail_error < 1.e-9


def test_huggett_prices_are_nonlinear_and_stable_to_horizon_and_grid(recession):
    boom = solve_ha(BOND_PATH, params={"impact": 1.05})
    stress = solve_ha(BOND_PATH, params={"impact": .75})
    first = recession.path.r_next.iloc[0]
    assert boom.path.r_next.iloc[0] < 0 < first < stress.path.r_next.iloc[0]
    assert abs(first+boom.path.r_next.iloc[0]-2.*recession.initial.r) > .001
    assert stress.residual < 1.e-7 and stress.path.euler_max.max() < .001
    assert stress.asset_grids.max() > 60.
    longer = solve_ha(BOND_PATH, params={"T": 120})
    finer = solve_ha(BOND_PATH, params={"nodes": 400})
    for other, atol in [(longer, 1.e-6), (finer, 1.e-4)]:
        np.testing.assert_allclose(recession.path.r_next[:20], other.path.r_next[:20], atol=atol, rtol=0.)
    assert finer.path.euler_max.max() < recession.path.euler_max.max()/2


def test_huggett_terminal_change_and_anticipated_news(recession):
    source = EXCHANGE.read_text()
    perm = solve_ha(source + "transition(periods=80, terminal_endowment=.95);")
    m = replace(load_ha(source), endowment=.95)
    new = m.steady_state()
    assert perm.terminal.r == pytest.approx(new.r) and perm.initial.r != perm.terminal.r
    assert perm.terminal.Y == pytest.approx(.95*perm.initial.Y)
    assert perm.path.C.iloc[0] == pytest.approx(recession.path.C.iloc[0], abs=1.e-7)
    assert perm.path.r_next.iloc[0] < recession.path.r_next.iloc[0]
    np.testing.assert_allclose(perm.path.endowment, .95)
    np.testing.assert_allclose(perm.terminal.consumption+perm.terminal.savings,
                               (1.+new.r)*m.assets[:, None]+.95*m.efficiency)
    news = solve_ha(source + "transition(periods=80,endowment=[1,1,.95]);")
    np.testing.assert_allclose(news.path.C.iloc[:2], news.initial.C, atol=1.e-7, rtol=0.)
    assert news.path.r_next.iloc[0] != pytest.approx(news.initial.r)
    assert news.path.r_next.iloc[1] < 0. < news.path.r_next.iloc[2]


def test_huggett_boundary_policy_honors_last_contract():
    m = load_ha(EXCHANGE.read_text()+"transition(periods=15,endowment=[1.05],tail_tol=.1);")
    s = m.solve()
    assert s.terminal_rate_gap > .0001
    c = s.continuation_consumption
    assert np.max(abs(c-s.terminal.consumption)) > 1.e-4
    choice = m.efficiency + (1.+s.path.r_next.iloc[-1])*m.assets[:, None]-c
    assert _euler(m, c, choice, s.terminal.consumption, s.terminal.r).max() < .0001


@pytest.mark.parametrize("declaration", [
    "transition(periods=5,endowment=0);",
    "transition(periods=5,endowment=[1,.9,-.1]);",
    "transition(periods=5,terminal_endowment=[.9]);",
    "transition(periods=3,endowment=[1,1,1,1]);",
    "transition(periods=5,productivity=.95);",
    "transition(periods=5,endowment=.9,terminal_productivity=.9);",
    "transition(periods=5,endowment=.9,rate=.2);",
])
def test_huggett_rejects_bad_paths(declaration):
    with pytest.raises(ModelSpecError):
        load_ha(EXCHANGE.read_text()+declaration)


def test_huggett_enforces_numerical_and_economic_limits():
    source = EXCHANGE.read_text()
    with pytest.raises(RuntimeError, match="terminal discrepancy"):
        solve_ha(source+"transition(periods=10,endowment=[1.05],tail_tol=.00001);")
    with pytest.raises(RuntimeError, match="initial repayment"):
        solve_ha(source+"transition(periods=80,endowment=[.001]);")
    with pytest.raises(RuntimeError, match="Increase periods"):
        solve_ha(BOND_PATH, params={"T": 4})
    with pytest.raises(ModelSpecError, match="Huggett"):
        replace(load_ha(PRODUCTION), endowment_path=np.ones(80))
    with pytest.raises(ModelSpecError, match="requires a transition"):
        replace(load_ha(source), terminal_endowment=.95)
    with pytest.raises(ModelSpecError, match="production"):
        replace(load_ha(source), productivity_path=np.ones(80))
    with pytest.raises(ModelSpecError, match="positive endowment"):
        replace(load_ha(source), endowment=0.)


def test_huggett_reversals_clear_even_with_long_constant_tail():
    # The unweighted norm of bond stocks stalled on these reversals.
    # Twelve news dates precede 88 periods at the announced final level.
    m = load_ha(BOND_PATH)
    changes = np.random.default_rng(2472).uniform(-.08, .08, (10, 12))
    for row in changes[[2, 6, 9]]:
        levels = np.r_[1.+row, np.ones(88)]
        result = replace(m, endowment_path=levels).solve()
        assert result.residual <= m.tol
        np.testing.assert_allclose(result.path.C, m.labor*levels, atol=m.tol, rtol=0.)
        assert result.tail_error <= m.tail_tol

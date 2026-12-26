"""Stationary mixtures, realised Euler payoffs and observed share recovery."""
from dataclasses import replace
from importlib.resources import files

import numpy as np
import pytest

from puremacro.dp import ModelSpecError, load_ha
from puremacro.dp.ha_risk import RiskEconomy, RiskEquilibrium
from puremacro.models.business_targets import business_targets
from puremacro.models.wealth_targets import wealth_targets


OBS = wealth_targets()
SCF = business_targets()
TARGETS = dict(capital_output=OBS.capital_output, owner_share=SCF.owner_share,
               owner_wealth_share=SCF.owner_wealth_share)


def base_model(nodes=240, amax=400.):
    source = files("puremacro.dp").joinpath("_examples/aiyagari.mod")
    return load_ha(source, params=dict(alpha=OBS.attrs["alpha"], delta=OBS.attrs["delta"],
                                       beta=.887, gamma=2., sigma=.28, rho=.95,
                                       nodes=nodes, amax=amax))


@pytest.fixture(scope="module")
def matched():
    spec = RiskEconomy(base_model(420, 5000.), (.82, .92), (.9, .1),
                       owner_share=SCF.owner_share, return_sd=.04, high_prob=.2)
    return spec.match_shares(**TARGETS)


def test_homogeneous_nesting_including_no_ownership():
    m = base_model()
    baseline = m.steady_state()
    for spec in (RiskEconomy(m), RiskEconomy(m, owner_share=0., return_sd=.04),
                 RiskEconomy(m, (m.beta, m.beta), (.7, .3), (.1, .7))):
        result = spec.solve()
        assert isinstance(result, RiskEquilibrium)
        assert abs(result.r-baseline.r) < 1.e-11
        assert abs(result.K-baseline.K) < 1.e-9
        np.testing.assert_allclose(result.distribution, baseline.distribution, atol=1.e-10)
        np.testing.assert_allclose(result.policies[0].consumption[:, :, 0], baseline.consumption,
                                   atol=1.e-8)
        stats = result.moments
        assert stats.owner_wealth_share == pytest.approx(stats.owner_share)
        assert stats.owner_fraction_top1 == pytest.approx(stats.owner_share)
        assert stats.owner_fraction_top10 == pytest.approx(stats.owner_share)
        assert stats.owner_wealth_share_top1 == pytest.approx(stats.owner_share)
        assert stats.nonowner_gini == pytest.approx(stats.wealth_gini)
        if stats.owner_share == 0:
            assert "owner_gini" not in stats
        else:
            assert stats.owner_gini == pytest.approx(stats.wealth_gini)


def test_all_owners_and_one_discount_type():
    q = RiskEconomy(base_model(), owner_share=1., return_sd=.035, high_prob=.2).solve()
    assert len(q.policies) == 1
    assert q.moments.owner_share == pytest.approx(1.)
    assert q.moments.owner_wealth_share == pytest.approx(1.)
    assert "nonowner_gini" not in q.moments


def test_shares_and_overidentifying_moments(matched):
    q = matched
    m = q.economy.model
    for label, value in TARGETS.items():
        assert q.moments[label] == pytest.approx(value, abs=1.e-8)
    assert q.r == pytest.approx(m.alpha/OBS.capital_output-m.delta, abs=1.e-10)
    assert q.groups.owner.tolist() == [False, True, False, True]
    assert q.groups.weight.sum() == pytest.approx(1.)
    assert q.groups.wealth_share.sum() == pytest.approx(1.)
    assert q.groups.weight @ q.groups.capital == pytest.approx(q.K)
    assert q.groups.weight @ q.groups.consumption == pytest.approx(q.C)
    assert q.economy.weights[1] == pytest.approx(.099770, abs=1.e-6)
    assert q.economy.owner_share[0] < SCF.owner_share < q.economy.owner_share[1]
    assert q.moments.wealth_gini == pytest.approx(.865859, abs=1.e-6)
    assert q.moments.top1_share == pytest.approx(.229819, abs=1.e-6)
    assert q.moments.top1_share < OBS.top1_share
    assert len(q.moments) == 14
    assert q.residual < m.tol and abs(q.resource_residual) < m.tol
    assert q.stationarity_error < 1.e-10 and q.euler_max < m.euler_tol
    assert "owner_wealth_share" in q.summary()


def test_conditional_state_prices_and_forward_mass(matched):
    q = matched
    m = q.economy.model
    grid = m.assets
    marginal = np.zeros_like(grid)
    for g in q.policies:
        R, prob, mu = g.gross, g.probabilities, g.distribution
        assert np.isclose(R @ prob, 1.+q.r)
        assert np.isclose(((R-1.-q.r)**2) @ prob, q.economy.return_sd**2 if g.owner else 0.)
        assert mu.sum() == pytest.approx(1.)
        # Wealth and productivity are determined before the independent payoff.
        np.testing.assert_allclose(mu, mu.sum(axis=2, keepdims=True)*prob, atol=1.e-14)
        resources = grid[:, None, None]*R + q.w*m.efficiency[None, :, None]
        np.testing.assert_allclose(g.savings+g.consumption, resources, atol=1.e-11)
        marginal += g.weight*mu.sum(axis=(1, 2))
        # Independent forward step using lower/upper grid lottery weights.
        forward = np.zeros_like(mu)
        for i, j, k in np.argwhere(mu > 0.):
            next_a = g.savings[i, j, k]
            h = max(1, np.searchsorted(grid, next_a))
            share = (next_a-grid[h-1])/(grid[h]-grid[h-1])
            mass = mu[i, j, k]*m.P[j, :, None]*prob
            forward[h-1] += (1.-share)*mass
            forward[h] += share*mass
        np.testing.assert_allclose(forward, mu, atol=1.e-13)
    np.testing.assert_allclose(marginal, q.distribution.sum(axis=1), atol=1.e-15)
    # Pairwise Gini rather than the production code's cumulative formula.
    pairwise = marginal @ np.abs(grid-grid[:, None]) @ marginal/(2*q.K)
    assert q.moments.wealth_gini == pytest.approx(pairwise, abs=1.e-12)


def test_realized_return_inside_euler_expectation(matched):
    q = matched
    m = q.economy.model
    g = q.policies[-1]
    assert g.owner
    errors, wrong = [], []
    for i, j, k in np.ndindex(g.savings.shape):
        a = g.savings[i, j, k]
        gap, mean_gap = 1., 1.
        for ep, p in enumerate(m.P[j]):
            for kp, probability in enumerate(g.probabilities):
                c = np.interp(a, m.assets, g.consumption[:, ep, kp])
                cost = g.beta*p*probability*(g.consumption[i, j, k]/c)**m.gamma
                gap -= cost*g.gross[kp]
                mean_gap -= cost*(1.+q.r)
        if a == 0:
            gap = min(0., gap)
        elif a == m.assets[-1]:
            gap = max(0., gap)
        else:
            wrong.append(abs(mean_gap))
        errors.append(abs(gap))
    assert max(errors) == pytest.approx(q.groups.euler_max.iloc[-1], abs=1.e-12)
    assert max(wrong) > 2*max(errors)


def test_report_and_edited_allocations(matched):
    q = matched
    assert q.validate(strict=True, required=["capital", "goods", "stationarity", "euler",
                                             "returns", "budget", "upper_mass", "upper_wealth"]).passed
    audit = q.validate(strict=True, required=["matching"])
    assert audit.metadata["targets"] == TARGETS
    assert audit.metadata["risk_design"]["weights"] == pytest.approx(q.economy.weights)
    assert len(audit.metadata["risk_groups"]) == 4
    assert not q.validate(tolerances={"euler": 0.}).passed
    assert not replace(q, r=q.r+.001).validate().passed
    assert not replace(q, policies=q.policies[:2]).validate().passed
    g = q.policies[-1]
    for field in ("consumption", "savings", "distribution", "gross", "probabilities"):
        data = getattr(g, field).copy()
        data.flat[0] += .05
        edited = replace(q, policies=q.policies[:-1]+(replace(g, **{field: data}),))
        assert not edited.validate().passed


def test_recovery_requires_feasible_wealth_in_each_group():
    spec = RiskEconomy(base_model(), (.84, .91), (.5, .5), return_sd=.025, high_prob=.2)
    with pytest.raises(ValueError, match="infeasible mean wealth for owners"):
        spec.match_shares(**TARGETS)
    with pytest.raises(ValueError, match="interest rate"):
        spec.match_shares(**dict(TARGETS, capital_output=.1))
    with pytest.raises(ModelSpecError, match="distinct"):
        replace(spec, betas=(.9, .9)).match_shares(**TARGETS)
    for key, value in [("owner_share", 0.), ("owner_share", 1.), ("owner_wealth_share", 1.1),
                       ("capital_output", np.nan), ("owner_share", True)]:
        with pytest.raises(ModelSpecError):
            spec.match_shares(**dict(TARGETS, **{key: value}))


def test_limited_support_cannot_be_silently_accepted():
    spec = RiskEconomy(base_model(200, 400.), (.82, .92), (.9, .1),
                       owner_share=SCF.owner_share, return_sd=.04, high_prob=.2)
    with pytest.raises(RuntimeError, match="upper_mass"):
        spec.match_shares(**TARGETS)


@pytest.mark.parametrize("kwargs", [
    {"betas": ()}, {"betas": (0.,)}, {"betas": (1.,)}, {"betas": (.8, .9)},
    {"weights": (0., 1.), "betas": (.86, .9)}, {"weights": (.999,)}, {"weights": (True,)},
    {"owner_share": False}, {"owner_share": -1.}, {"owner_share": np.nan}, {"owner_share": 1.1},
    {"owner_share": (.2, .5)}, {"return_sd": -.2}, {"return_sd": np.inf}, {"high_prob": 0.},
    {"high_prob": 1.}, {"return_sd": .99, "owner_share": .1},
])
def test_invalid_economies(kwargs):
    with pytest.raises(ModelSpecError):
        RiskEconomy(base_model(), **kwargs)


def test_reject_unavailable_economies_and_unsafe_user_bracket():
    m = base_model()
    with pytest.raises(ModelSpecError, match="zero borrowing"):
        RiskEconomy(replace(m, assets=m.assets-.05))
    with pytest.raises(ModelSpecError, match="bracket"):
        RiskEconomy(replace(m, bracket=(0., .1)), betas=(.95,))
    with pytest.raises(RuntimeError, match="bracket"):
        RiskEconomy(replace(m, bracket=(.01, .02))).solve()
    with pytest.raises(RuntimeError, match="converge"):
        RiskEconomy(replace(m, egm_max_iter=1)).solve()

"""Aiyagari with endogenous labor: the equilibrium must actually be solved for.

Until 1.3.2 ``solve_aiyagari_endogenous`` assigned ``r_curr = r_guess``, never
touched it again, and returned it as ``r_star``. Every test here fails against
that version; the first one fails by construction.
"""
import numpy as np
import pytest
from scipy import sparse as sp
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve

from puremacro.vfi.aiyagari_endogenous import (
    _factor_prices,
    _period_payoffs,
    solve_aiyagari_endogenous,
)

SMALL = dict(Na=30, Ne=3)


def test_r_star_does_not_depend_on_the_guess():
    """The bug in one line: r_star used to be whatever the caller passed in."""
    rates = [solve_aiyagari_endogenous(**SMALL, r_guess=g)["r_star"]
             for g in (0.010, 0.035, 0.050)]
    assert max(rates) - min(rates) < 1e-8
    assert not any(abs(r - g) < 1e-9
                   for r, g in zip(rates, (0.010, 0.035, 0.050)))


def test_capital_market_clears_at_r_star():
    """Household supply equals firm demand at the SAME prices, to grid error."""
    res = solve_aiyagari_endogenous(Na=100, Ne=11)
    kl, _ = _factor_prices(res["r_star"], 0.36, 0.08)
    residual = res["K_star"] - kl * res["L_star"]
    assert abs(residual) / res["K_star"] < 1e-3
    assert residual == pytest.approx(res["excess_demand"], abs=1e-12)


def test_clearing_improves_with_the_asset_grid():
    """The remaining residual is discretisation: a' is a grid index, so excess
    demand steps rather than crosses. It must shrink as the grid refines."""
    coarse = solve_aiyagari_endogenous(Na=30, Ne=5)
    fine = solve_aiyagari_endogenous(Na=150, Ne=5)
    assert (abs(fine["excess_demand"]) / fine["K_star"]
            < abs(coarse["excess_demand"]) / coarse["K_star"])


def test_wage_is_consistent_with_the_solved_rate():
    res = solve_aiyagari_endogenous(**SMALL)
    _, w = _factor_prices(res["r_star"], 0.36, 0.08)
    assert res["w_star"] == pytest.approx(w, rel=1e-12)


def test_r_star_below_the_rate_of_time_preference():
    """Aiyagari's central result: precautionary saving pushes r* under 1/beta-1."""
    beta = 0.95
    res = solve_aiyagari_endogenous(**SMALL, beta=beta)
    assert 0.0 < res["r_star"] < 1.0 / beta - 1.0


def test_more_patience_lowers_the_equilibrium_rate():
    impatient = solve_aiyagari_endogenous(**SMALL, beta=0.94)
    patient = solve_aiyagari_endogenous(**SMALL, beta=0.96)
    assert patient["r_star"] < impatient["r_star"]
    assert patient["K_star"] > impatient["K_star"]


def test_aggregate_labor_is_weighted_by_the_distribution():
    """L* is int e*n(a,e) dmu, not mean(n) * mean(e).

    The two agree only if hours and productivity are independent AND households
    are uniform over the grid; neither holds, which is what made the old
    number wrong rather than merely imprecise.
    """
    res = solve_aiyagari_endogenous(**SMALL)
    mu, n, e = res["distribution"], res["policy_n"], res["e_grid"]
    assert res["L_star"] == pytest.approx(float(np.sum(mu * n * e[None, :])), rel=1e-12)
    assert res["L_star"] != pytest.approx(float(np.mean(n) * np.mean(e)), rel=1e-3)


def test_distribution_is_a_distribution():
    res = solve_aiyagari_endogenous(**SMALL)
    mu = res["distribution"]
    assert mu.shape == (30, 3)
    assert np.all(mu >= 0.0)
    assert float(mu.sum()) == pytest.approx(1.0, abs=1e-10)


def test_a_binding_asset_grid_is_named_not_silently_returned():
    """An a_max too low to clear the market must raise, not report a number."""
    with pytest.raises(ValueError, match="does not change sign"):
        solve_aiyagari_endogenous(Na=20, Ne=3, a_max=0.05)


def test_hours_fall_with_wealth_and_rise_with_productivity():
    """The economics the notebook draws: a negative wealth effect on hours and
    a positive substitution effect from productivity.

    Stated as averages, not pointwise. ``n`` is read at the CHOSEN ``a'``,
    which is a grid index, so the policy inherits that discreteness and is not
    monotone cell by cell -- and at the bottom of the asset grid the least
    productive households are pinned at the ``n <= 1`` corner, working more
    than middling ones rather than less.
    """
    res = solve_aiyagari_endogenous(Na=60, Ne=5)
    n = res["policy_n"]
    assert n[-10:, :].mean() < n[:10, :].mean()      # wealth effect
    assert n[:, -1].mean() > n[:, 0].mean()          # substitution effect
    assert np.all((n >= 0.0) & (n <= 1.0))           # time endowment respected


# --- hours solve the intratemporal condition ---------------------------------
#
# Up to 7.1.1 hours came from four sweeps between the labour condition and the
# budget. The sweep has slope -gamma*frisch*(earnings share of consumption), so
# it cycles or converges slowly when gamma*frisch is near or above one: the
# defaults have gamma*frisch = 1.

A_GRID = np.linspace(0.0, 30.0, 40)
E_GRID = np.array([0.15, 0.6, 1.0, 1.7, 5.0])


@pytest.mark.parametrize("chi", [0.05, 1.2, 40.0])
@pytest.mark.parametrize("frisch", [0.2, 0.5, 1.0, 4.0])
@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0, 5.0, 12.0])
def test_hours_solve_the_labor_condition_for_every_state_and_choice(gamma, frisch, chi):
    r, w = 0.03, 1.2
    u, c, n = _period_payoffs(A_GRID, E_GRID, r, w, gamma, frisch, chi)
    unearned = (1.0 + r) * A_GRID[:, None, None] - A_GRID[None, :, None] + 0.0 * E_GRID
    we = np.broadcast_to(w * E_GRID, unearned.shape)
    feasible = unearned + we > 0.0                      # affordable with full-time work
    assert np.all((c[feasible] > 0.0) & (n[feasible] > 0.0) & (n[feasible] <= 1.0))
    np.testing.assert_allclose(c[feasible], (unearned + we * n)[feasible],
                               rtol=1e-12, atol=1e-13 * 30.0)
    # log of (marginal cost of an hour / its marginal value)
    ratio = (np.log(chi) + np.log(n[feasible]) / frisch + gamma * np.log(c[feasible])
             - np.log(we[feasible]))
    interior = n[feasible] < 1.0
    np.testing.assert_allclose(ratio[interior], 0.0, atol=1e-9)
    assert np.all(ratio[~interior] <= 1e-12)            # at n = 1 more hours would pay
    hours_cost = chi * n[feasible] ** (1.0 + 1.0 / frisch) / (1.0 + 1.0 / frisch)
    felicity = (np.log(c[feasible]) if gamma == 1.0
                else c[feasible] ** (1.0 - gamma) / (1.0 - gamma))
    np.testing.assert_allclose(u[feasible], felicity - hours_cost, rtol=1e-12)
    assert np.array_equal(u > -np.inf, feasible)        # and no other cell can be chosen


def test_hours_match_the_closed_form_with_log_utility_and_unit_elasticity():
    """gamma = frisch = 1: chi n (unearned + w e n) = w e is a quadratic in n."""
    r, w, chi = 0.02, 1.1, 1.5
    u, _, n = _period_payoffs(A_GRID, E_GRID, r, w, 1.0, 1.0, chi)
    x = (1.0 + r) * A_GRID[:, None, None] - A_GRID[None, :, None] + 0.0 * E_GRID
    we = np.broadcast_to(w * E_GRID, x.shape)
    root = np.sqrt(x ** 2 + 4.0 * we ** 2 / chi)
    exact = np.where(x > 0.0, 2.0 * we / (chi * (root + np.abs(x))), (root - x) / (2.0 * we))
    ok = np.isfinite(u)
    np.testing.assert_allclose(n[ok], np.minimum(exact, 1.0)[ok], rtol=1e-11)


@pytest.mark.parametrize("unearned, earnings, hours", [(0.5, 1.2, 0.7280), (0.2, 0.8, 0.8930)])
def test_hours_at_two_points_solved_by_bisection(unearned, earnings, hours):
    """gamma = 2, frisch = 0.5, chi = 1.2. Four sweeps gave 0.6865 and 0.8456."""
    n = _period_payoffs(np.array([0.0, unearned]), np.array([earnings]), 0.0, 1.0,
                        2.0, 0.5, 1.2)[2][1, 0, 0]
    root = brentq(lambda h: 1.2 * h ** 2 * (unearned + earnings * h) ** 2 - earnings, 0.0, 1.0,
                  xtol=1e-14)
    assert root == pytest.approx(hours, abs=5e-5)
    assert n == pytest.approx(root, abs=1e-12)


def _reference_equilibrium(P, e, a_max, *, beta=0.95, gamma=2.0, frisch=0.5, chi=1.2,
                           alpha=0.36, delta=0.08, na=250, nh=1000):
    """The same economy by the endogenous grid method, with hours by bisection.

    Shares no code with the library, and saving is continuous here."""
    ne = len(e)
    a = a_max * np.linspace(0.0, 1.0, na) ** 2
    h = a_max * np.linspace(0.0, 1.0, nh) ** 2

    def solve(r):
        kl = ((r + delta) / alpha) ** (1.0 / (alpha - 1.0))
        w = (1.0 - alpha) * kl ** alpha

        def hours(c):
            return np.minimum(1.0, (w * e * c ** -gamma / chi) ** frisch)

        def spend(cash):                                # c = cash + w e n(c)
            lo, hi = np.full(cash.shape, 1e-12), np.maximum(cash, 0.0) + w * e + 1e-9
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                below = mid - cash - w * e * hours(mid) < 0.0
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            return 0.5 * (lo + hi)

        poor = spend((1.0 + r) * a[:, None] + 0.0 * e)
        rich = spend((1.0 + r) * a[:, None] - a_max + 0.0 * e)
        c = poor
        for _ in range(5000):
            ce = (beta * (1.0 + r) * (c ** -gamma) @ P.T) ** (-1.0 / gamma)
            ae = (ce + a[:, None] - w * e * hours(ce)) / (1.0 + r)
            new = np.column_stack([
                np.where(a <= ae[0, j], poor[:, j],
                         np.where(a > ae[-1, j], rich[:, j], np.interp(a, ae[:, j], ce[:, j])))
                for j in range(ne)])
            change, c = np.abs(new - c).max(), new
            if change < 1e-8:
                break
        assert change < 1e-8
        saving = np.clip((1.0 + r) * a[:, None] + w * e * hours(c) - c, 0.0, a_max)
        blocks = []
        for j in range(ne):
            s = np.interp(h, a, saving[:, j])
            i = np.clip(np.searchsorted(h, s, side="right") - 1, 0, nh - 2)
            up = (s - h[i]) / (h[i + 1] - h[i])
            row = np.arange(nh)
            move = sp.csr_matrix((np.r_[1.0 - up, up], (np.r_[row, row], np.r_[i, i + 1])),
                                 shape=(nh, nh))
            blocks.append([P[j, k] * move for k in range(ne)])
        T = sp.bmat(blocks, format="csc")
        A = (sp.identity(nh * ne, format="csc") - T.T).tolil()
        A[0, :] = 1.0
        rhs = np.zeros(nh * ne)
        rhs[0] = 1.0
        mu = spsolve(A.tocsc(), rhs).reshape(ne, nh).T
        ch = np.column_stack([np.interp(h, a, c[:, j]) for j in range(ne)])
        K, L = float((mu * h[:, None]).sum()), float((mu * hours(ch) * e).sum())
        return K - kl * L, w, K, L

    r = brentq(lambda x: solve(x)[0], 0.005, 1.0 / beta - 1.0 - 0.001, xtol=1e-7)
    _, w, K, L = solve(r)
    return r, w, K, L


@pytest.mark.parametrize("frisch", [0.5, 0.8])
def test_equilibrium_matches_an_independent_endogenous_grid_solver(frisch):
    """Four sweeps gave r up to 0.3 points too low here and labor 6% too low."""
    res = solve_aiyagari_endogenous(Na=300, Ne=5, a_max=50.0, frisch=frisch)
    r, w, K, L = _reference_equilibrium(res["P_e"], res["e_grid"], 50.0, frisch=frisch)
    assert res["r_star"] == pytest.approx(r, abs=2e-4)
    assert res["w_star"] == pytest.approx(w, rel=2e-3)
    assert res["K_star"] == pytest.approx(K, rel=5e-3)
    assert res["L_star"] == pytest.approx(L, rel=2e-3)


def test_a_value_function_that_did_not_converge_is_reported(monkeypatch):
    from puremacro.vfi import aiyagari_endogenous as module

    solve = module._solve_household
    monkeypatch.setattr(module, "_solve_household", lambda *a: solve(*a, max_iter=5))
    with pytest.warns(RuntimeWarning, match="the value function did not converge") as caught:
        solve_aiyagari_endogenous(Na=60, a_max=60.0)
    assert sum("did not converge" in str(w.message) for w in caught) == 1

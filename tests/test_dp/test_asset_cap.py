"""The top of the asset grid: an upper bound that must bind correctly and visibly.

References: the Kuhn-Tucker conditions of the capped problem, evaluated here
from the policy alone, and policy iteration on a fine grid with the same cap,
which searches over every feasible choice and needs no Euler equation.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro import dp

R, BETA, GAMMA = 1.02, 0.96, 2.0


def _saver(cap, n, curve=1.5, r=R - 1):
    m = dp.Model("capped saver")
    m.parameters(beta=BETA, gamma=GAMMA, r=r)
    m.exogenous("z", dp.AR1(rho=0.9, sigma=0.15, n=5, method="rouwenhorst"))
    m.state("a", cap * np.linspace(0, 1, n) ** curve)
    m.local("c = (1 + r)*a + exp(z) - a(+1)")
    m.reward("crra(c, gamma)")
    m.subject_to("c > 0")
    return m


def _marginal_gain_of_saving(sol):
    """(beta R E u'(c') - u'(c))/u'(c): zero inside, >= 0 at the cap, <= 0 at the borrowing limit."""
    a, c, ap, P = sol.grids["a"], sol.raw.c, sol.raw.aprime, sol.P
    expected = np.zeros_like(c)
    for z in range(P.shape[0]):
        for zp in range(P.shape[0]):
            expected[:, z] += P[z, zp] * np.interp(ap[:, z], a, c[:, zp]) ** -GAMMA
    return BETA * R * expected * c**GAMMA - 1


@pytest.mark.filterwarnings("ignore:.*top of the asset grid:RuntimeWarning")
@pytest.mark.parametrize("cap", [3.0, 12.0])
def test_egm_policy_satisfies_kuhn_tucker_at_a_binding_cap(cap):
    sol = _saver(cap, 120).solve("egm", tol=1e-11)
    gain = _marginal_gain_of_saving(sol)
    a, ap = sol.grids["a"], sol.raw.aprime
    capped, constrained = ap >= a[-1] - 1e-9, ap <= a[0] + 1e-12
    assert capped.any()
    assert gain[capped].min() > -1e-3           # they would like to save more, never less
    assert np.abs(gain[~capped & ~constrained]).max() < 2e-3
    assert gain[constrained].max() < 1e-3
    np.testing.assert_allclose(sol.raw.c + ap, R * a[:, None] + np.exp(sol.grids["z"]), rtol=1e-12)


@pytest.mark.filterwarnings("ignore:.*top of the asset grid:RuntimeWarning")
def test_egm_at_a_binding_cap_agrees_with_grid_search():
    # Holding consumption flat above the last endogenous point put 15.4% of
    # households on the cap and mean assets at 1.26; the capped problem has 1.12.
    egm = _saver(3.0, 100).solve("egm")
    search = _saver(3.0, 400, curve=1.0).solve("policy_iteration")
    np.testing.assert_allclose(egm.mean("a"), search.mean("a"), rtol=2e-3)
    np.testing.assert_allclose(egm.mean("c"), search.mean("c"), rtol=2e-4)


def test_life_cycle_egm_respects_the_cap():
    # Three periods, log utility, no risk, income (1, 0, 0) and a cap of 0.5:
    # uncapped saving is y*(beta+beta^2)/(1+beta+beta^2) = 0.65 > 0.5, so the
    # household saves 0.5 and then splits it, c2 = 0.5*R/(1+beta).
    m = dp.Model("three periods")
    m.parameters(beta=0.95, r=0.02)
    m.state("a", np.linspace(0.0, 0.5, 201))
    m.local("c = (1 + r)*a + (age == 0) + 1e-12 - a(+1)")
    m.reward("log(c)")
    m.subject_to("c > 0")
    m.horizon(3)
    sol = m.solve("egm")
    assert sol.raw.aprime[0, 0, 0] == pytest.approx(0.5, abs=1e-12)
    assert sol.raw.c[1, -1, 0] == pytest.approx(0.5 * 1.02 / 1.95, rel=1e-4)

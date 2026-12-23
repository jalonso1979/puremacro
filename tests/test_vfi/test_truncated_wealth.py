"""Solvers that build their own asset grid say when its top holds households.

A bound on assets lowers the supply of savings, so the market-clearing rate
rises. The references are the masses recomputed from the returned arrays, the
same economy on a grid that nobody fills, and closed forms for simulated masses.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from puremacro.vfi import markov_stationary
from puremacro.vfi.aiyagari_endogenous import solve_aiyagari_endogenous
from puremacro.vfi.examples import (
    aiyagari_steady_state,
    huggett_steady_state,
    life_cycle_profile,
    two_asset_profile,
)
from puremacro.vfi.hjb_achdou import solve_aiyagari_continuous_hjb
from puremacro.vfi.krusell_smith import _simulate_cross_section, krusell_smith, ks_simulate

TOP = "of households are at the top of the asset grid"


def _silently(solve, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return solve(**kwargs)


@pytest.mark.filterwarnings("ignore:.*tauchen:UserWarning")
def test_endogenous_labor_economy_reports_truncated_wealth():
    # The defaults: 3.5% of households at a_max=20 and r 0.3 points too high.
    with pytest.warns(RuntimeWarning, match=f"solve_aiyagari_endogenous: 3.53% {TOP}") as caught:
        short = solve_aiyagari_endogenous()
    assert [w.filename for w in caught if TOP in str(w.message)] == [__file__]
    assert short["mass_at_a_max"] == short["distribution"][-1].sum() > 0.03
    long = _silently(solve_aiyagari_endogenous, a_max=80.0, Na=180)
    assert long["distribution"][-1].sum() < 1e-6
    assert short["r_star"] > long["r_star"] + 0.003
    assert short["K_star"] < 0.96 * long["K_star"]


def test_continuous_time_economy_reports_truncated_wealth():
    with pytest.warns(RuntimeWarning, match=f"solve_aiyagari_continuous_hjb: 10.4% {TOP}") as caught:
        short = solve_aiyagari_continuous_hjb(a_max=10.0)
    assert [w.filename for w in caught if TOP in str(w.message)] == [__file__]
    long = _silently(solve_aiyagari_continuous_hjb, a_max=60.0, Na=200)
    # The defaults hold everybody, so they agree with a grid twice as long.
    assert _silently(solve_aiyagari_continuous_hjb).r_star == pytest.approx(long.r_star, abs=5e-5)
    assert short.r_star > long.r_star + 0.005


@pytest.mark.filterwarnings("ignore:.*tauchen:UserWarning")
def test_worked_examples_report_truncated_wealth():
    for solve, kwargs in ((aiyagari_steady_state, dict(a_max=30.0, n_a=60)),
                          (huggett_steady_state, dict(a_max=4.0, n_a=60)),
                          (life_cycle_profile, dict(a_max=15.0, n_a=60))):
        with pytest.warns(RuntimeWarning, match=f"{solve.__name__}: .*{TOP}"):
            solve(**kwargs)
    _silently(huggett_steady_state)
    _silently(life_cycle_profile, a_max=80.0, n_a=160)
    # beta*(1 + r_illiquid) = 1.008: everyone ends at the top of the illiquid grid.
    with pytest.warns(RuntimeWarning, match=r"two_asset_profile: .*k_max=15") as caught:
        res = two_asset_profile()
    assert res["mean_illiquid"] == pytest.approx(15.0)
    assert any("no grid is long enough" in str(w.message) for w in caught)


def test_simulated_mass_at_the_top_has_a_closed_form():
    # The productive save everything and the others nothing, so the share at the
    # last node is the share that was productive one period earlier. With this
    # chain that is 3/7 from the first period on.
    P = np.array([[0.7, 0.3], [0.4, 0.6]])
    a, K, Z = np.linspace(0.0, 9.0, 10), np.array([1.0, 5.0, 9.0]), np.array([0, 1, 1, 0, 1])
    policy = np.zeros((10, 2, 2, 3), dtype=int)
    policy[:, 1] = 9
    mu0 = np.zeros((10, 2))
    mu0[3] = markov_stationary(P)
    capital, top = _simulate_cross_section(a[policy], a, P, K, Z, mu0)
    np.testing.assert_allclose(top, [0, *[3 / 7] * 5], atol=1e-14)
    np.testing.assert_allclose(capital, [3, *[27 / 7] * 5], atol=1e-13)
    np.testing.assert_array_equal(ks_simulate(policy, a, P, K, Z, mu0=mu0), capital)


@pytest.mark.filterwarnings("ignore:.*did not converge:RuntimeWarning")
def test_krusell_smith_reports_truncated_wealth():
    options = dict(n_a=120, n_K=3, T=300, burn_in=50, max_outer=2)
    with pytest.warns(RuntimeWarning, match=f"krusell_smith: .*{TOP} \\(a_max=40\\)") as caught:
        short = krusell_smith(a_max=40.0, **options)
    assert [w.filename for w in caught if TOP in str(w.message)] == [__file__]
    assert short.mass_at_a_max > 1e-3
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=f".*{TOP}")
        assert krusell_smith(**options).mass_at_a_max < 1e-6

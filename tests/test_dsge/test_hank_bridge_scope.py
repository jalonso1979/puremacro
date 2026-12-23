"""One-asset HANK: the grid behind the steady state, and what the bridge does not solve."""
from __future__ import annotations

import warnings
from importlib.resources import files

import numpy as np
import pytest

from puremacro import dp
from puremacro.dsge.hank import load_hank_mod, solve_hank_bridge
from puremacro.models.hank_sequence_space import solve_hank_sequence_space
from puremacro.vfi.distribution import lottery_distribution
from puremacro.vfi.egm import solve_egm

MOD = """
var Y C r pi i {extra_var};
varexo eps_m;
parameters beta gamma r_ss phi_pi kappa;
beta = 0.985; gamma = 1.0; r_ss = 0.01; phi_pi = 1.5; kappa = 0.1;
hetagent_block;
  model = one_asset_hank;
  {grid}
end;
model;
  Y = C;
  pi = beta*pi(+1) + {slope}*Y;
  i = r_ss + phi_pi*pi + eps_m;
  r = i - pi(+1);
  {extra_eq}
end;
"""


def _mod(extra_var="", extra_eq="", slope="kappa", grid="n_a = 60; a_max = 60.0;"):
    return MOD.format(extra_var=extra_var, extra_eq=extra_eq, slope=slope, grid=grid)


def _asset_demand(tax_rate, n=700, a_max=300.0):
    """Mean assets of the household block at a given tax, by a separate EGM solver.

    Income is (1 - tax)*s with s in {0.5, 1.5} and a 0.9 chance of staying, the
    calibration documented for the one-asset block. The grid is quadratic, long
    and fine near the borrowing limit.
    """
    a = a_max * np.linspace(0, 1, n) ** 3
    s, P = np.array([0.5, 1.5]), np.array([[0.9, 0.1], [0.1, 0.9]])
    sol = solve_egm(a, s, (1 - tax_rate) * s, P, beta=0.985, r=0.01, gamma=1.0, tol=1e-10, max_iter=50_000)
    return float(np.sum(lottery_distribution(sol.aprime, a, P) * a[:, None]))


def test_default_grid_recovers_household_assets():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = solve_hank_sequence_space()
    # Government debt equals household assets, so at the reported tax an
    # accurate household must hold the reported debt. With 50 nodes it was 13% off.
    assert res.government_debt == pytest.approx(_asset_demand(res.tax_rate), rel=0.015)
    assert res.steady_state_wealth_dist[-1] < 1e-4


def test_coarse_grid_warns_about_the_mass_on_its_last_node():
    with pytest.warns(RuntimeWarning, match=r"top of the asset grid \(n_a=50, a_max=30") as caught:
        coarse = solve_hank_sequence_space(n_a=50)
    assert [w.filename for w in caught] == [__file__]
    assert coarse.steady_state_wealth_dist[-1] > 1e-3
    assert coarse.government_debt > 1.1 * _asset_demand(coarse.tax_rate)


def test_bridge_does_not_invent_paths_for_variables_it_does_not_solve():
    source = _mod("w N K", "w = 2*Y; N = Y; K = 3*Y;")
    with pytest.warns(UserWarning, match="No path was computed for w, N, K") as caught:
        res = solve_hank_bridge(source, horizon=12)
    assert [w.filename for w in caught] == [__file__]
    assert "closure='model'" in str(caught[0].message)
    assert res.transition_paths[["w", "N", "K"]].isna().all().all()
    assert np.isnan(res.steady_state["N"]) and np.isnan(res.steady_state["K"])
    solved = res.transition_paths[["Y", "C", "r", "pi", "i"]]
    assert np.isfinite(solved).all().all() and res.converged
    assert res.summary().loc["N", "impact_response"] != 0.0

    # The equations of the file, solved: in deviations, so the Taylor rule has no constant.
    linear = source.replace("model;", "model(linear);").replace("r_ss + phi_pi*pi", "phi_pi*pi")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        closed = solve_hank_bridge(linear, horizon=12, closure="model",
                                   household_inputs={"r": "r", "Y": "Y"}, household_outputs={"C": "C"})
    np.testing.assert_allclose(closed.transition_paths["K"], 3 * closed.transition_paths["Y"], atol=1e-12)
    np.testing.assert_allclose(closed.transition_paths["Y"], res.transition_paths["Y"], atol=1e-10)


def test_bridge_names_the_equations_its_paths_violate():
    kw = dict(horizon=12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        base = solve_hank_bridge(_mod(), **kw)          # the block repeats the built-in closure
        solve_hank_bridge(files("puremacro.dsge").joinpath("_references", "hank_ssj.mod").read_text(), **kw)
    with pytest.warns(UserWarning, match=r"do not satisfy equation 2 of the model block"):
        steep = solve_hank_bridge(_mod(slope="5*kappa"), **kw)
    np.testing.assert_array_equal(steep.transition_paths["Y"], base.transition_paths["Y"])
    # The stated residual, by hand: pi - beta*pi(+1) - 5*kappa*Y = -4*kappa*Y.
    pi, Y = (steep.transition_paths[k].to_numpy() for k in ("pi", "Y"))
    np.testing.assert_allclose(pi - 0.985 * np.r_[pi[1:], 0] - 0.5 * Y, -0.4 * Y, atol=1e-14)
    # Debt is constant and there is no investment in the built-in closure.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zero = solve_hank_bridge(_mod("I B", "I = Y - C; B = 0;"), **kw).transition_paths
    assert np.abs(zero[["I", "B"]].to_numpy()).max() < 1e-15


@pytest.mark.parametrize("own_household", [False, True])
def test_bridge_gives_levels_for_debt_assets_and_investment(own_household):
    household = None
    if own_household:
        household = dp.Model("saver")
        household.parameters(beta=0.985, gamma=1.0, r=0.01, w=1.0)
        household.exogenous("s", dp.Markov([0.5, 1.5], [[0.9, 0.1], [0.1, 0.9]]))
        household.state("a", 60 * np.linspace(0, 1, 80) ** 2)
        household.local("c = (1 + r)*a + w*s - a(+1)")
        household.reward("log(c)")
        household.subject_to("c > 0")
    res = solve_hank_bridge(_mod("I A B", "I = Y - C;"), horizon=12, household_model=household)
    # Household wealth is government debt, and there is no capital to invest in.
    wealth = float(res.asset_distribution @ res.asset_grid)
    level = res.steady_state
    assert level["A"] == level["B"] == pytest.approx(wealth, rel=1e-6)
    assert level["I"] == 0.0 and level["Y"] == level["C"]
    assert (res.transition_paths[["I", "A", "B"]].abs().to_numpy() < 1e-15).all()


@pytest.mark.parametrize("nonlinear", [False, True])
def test_bridge_warns_once_about_its_grid(nonlinear):
    with pytest.warns(RuntimeWarning, match="top of the asset grid") as caught:
        model = load_hank_mod(_mod(grid="n_a = 50; a_max = 20.0;"))
        model.simulate(horizon=10, nonlinear=nonlinear)
    assert len([w for w in caught if "top of the asset grid" in str(w.message)]) == 1


@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("grid", ["", "n_a = 60; a_max = 60.0;"])
def test_steady_state_and_responses_use_one_asset_grid(grid, nonlinear):
    model = load_hank_mod(_mod(grid=grid))
    result = model.simulate(horizon=10, nonlinear=nonlinear)
    own = model.compute_jacobians(T=10)
    for name in ("J_C_r", "J_C_Y"):
        np.testing.assert_allclose(result.jacobians[name], own[name], atol=1e-13)
    if not grid:
        assert len(result.asset_grid) == 100 and result.asset_grid[-1] == pytest.approx(50.0)

"""Ordered Dynare shocks enter both IRFs and first-order variance shares."""
from pathlib import Path

import numpy as np
import pytest

from puremacro.dsge import load_mod


def pair(shocks="u empty v", rho=-.6):
    return f"""
    var y x; varexo {shocks};
    model;
        x = .2*x(-1) + u + empty;
        y = .5*y(-1) + v;
    end;
    shocks;
        var v; stderr .03;
        var empty; stderr 0;
        var u; stderr .02;
        corr u,v={rho};
    end;
    stoch_simul(order=1,irf=4,nograph);
    """


@pytest.mark.parametrize("order", ["u empty v", "v empty u"])
def test_ordered_correlated_impulses_and_shares(order):
    m = load_mod(pair(order))
    r = m.stoch_simul(irf=4)
    impact = np.array([[r.irfs[f"{v}_{s}"].iloc[0] for s in m.shocks] for v in ("x", "y")])
    expected = ([[.02, 0, 0], [-.018, 0, .024]] if order.startswith("u")
                else [[-.012, 0, .016], [.03, 0, 0]])
    np.testing.assert_allclose(impact, expected, atol=1e-16, rtol=0)
    np.testing.assert_allclose(impact @ impact.T, [[.0004, -.00036], [-.00036, .0009]])
    shares = r.theoretical_moments.fevd
    for i, (name, decay) in enumerate([("x", .2), ("y", .5)]):
        for j, shock in enumerate(m.shocks):
            series = r.irfs[f"{name}_{shock}"]
            assert series.index.name == "h"
            np.testing.assert_allclose(series, impact[i, j] * decay**np.arange(5), atol=1e-16)
        pct = 100 * impact[i]**2 / np.dot(impact[i], impact[i])
        np.testing.assert_allclose(shares.loc[(name, 1)].to_numpy(), pct, atol=1e-12)
    # Explicit single-innovation requests and a diagonal override remain independent.
    np.testing.assert_allclose(m.irf("u", size=.02).y, 0, atol=1e-16)
    np.testing.assert_allclose(m.stoch_simul(sigma=.02).irfs["y_u"], 0, atol=1e-16)
    np.testing.assert_allclose(m.fevd([1], sigma=.02).loc[("y", 1), "v"], 100)


def test_perfectly_correlated_shocks_preserve_inactive_variable():
    # Unit variances give an exactly singular block on every BLAS backend.
    # Decimal standard deviations can leave a tiny positive final pivot.
    source = pair(rho=1).replace("stderr .02", "stderr 1").replace("stderr .03", "stderr 1")
    m = load_mod(source)
    with pytest.warns(RuntimeWarning, match="Cholesky"):
        r = m.stoch_simul(irf=2)
    np.testing.assert_allclose(r.irfs["y_empty"], 0, atol=1e-16)
    assert r.irfs["y_u"].iloc[0] == pytest.approx(1.)
    assert abs(r.irfs["y_v"].iloc[0]) < 5e-7


@pytest.mark.parametrize("filename", ["a4_home_prod_ces", "b1_home_prod_ces"])
def test_course_market_innovation_moves_both_productivities(filename):
    src = Path(__file__).resolve().parents[2] / "curso/modelos" / (filename + ".mod")
    r = load_mod(src.read_text(encoding="utf-8"), order=1).stoch_simul(irf=4)
    assert r.irfs["a_m_e_m"].iloc[0] == pytest.approx(.007)
    assert r.irfs["a_h_e_m"].iloc[0] == pytest.approx(.007 * .66)
    assert r.irfs["a_h_e_h"].iloc[0] == pytest.approx(.007 * np.sqrt(1-.66**2))
    # Dynare 7.2, native steady-state tolerance, domestic investment on impact.
    assert r.irfs["id_e_m"].iloc[0] == pytest.approx(-.04106001173, abs=5e-8)


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("shocks", ["u empty v", "v empty u"])
def test_higher_order_stoch_simul_keeps_cholesky_order_and_zero_columns(order, shocks):
    source = pair(shocks)
    first = load_mod(source)
    solved = load_mod(source, order=order)
    result = solved.stoch_simul(irf=4)
    np.testing.assert_allclose(result.theoretical_moments.fevd, first.fevd(), atol=1e-11)
    for key, response in first.stoch_simul(irf=4).irfs.items():
        np.testing.assert_allclose(result.irfs[key], response, rtol=0, atol=1e-14)
    np.testing.assert_allclose(solved.irf("u", size=.02).y, 0, atol=1e-14)


@pytest.mark.parametrize("order", [2, 3])
def test_ordered_pruned_impact_preserves_cross_shock_product(order):
    # The impact of shock u is (.02, -.018), with the second orthogonal
    # column (0, .024). Adding separate single-shock paths loses u*v.
    source = """var x; varexo u v;
        model; x=.2*x(-1)+u+v+u*v; end;
        shocks; var u; stderr .02; var v; stderr .03; corr u,v=-.6; end;
    """
    solved = load_mod(source, order=order)
    result = solved.stoch_simul(irf=2)
    np.testing.assert_allclose(result.irfs['x_u'].iloc[0], .02-.018-.02*.018, atol=1e-14)
    np.testing.assert_allclose(result.irfs['x_v'].iloc[0], .024, atol=1e-14)
    pct = 100*(.02-.018)**2 / ((.02-.018)**2 + .024**2)
    np.testing.assert_allclose(result.theoretical_moments.fevd.loc[("x", 1), "u"], pct)

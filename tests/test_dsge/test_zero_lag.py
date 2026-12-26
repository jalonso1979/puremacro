"""First-order jump and static systems with an empty predetermined vector."""
from __future__ import annotations

import numpy as np
import pytest

from puremacro.dsge import build_dynare, load_mod, read_mod
from puremacro.dsge._moments import ZeroVarianceWarning
from puremacro.dsge._qz import SingularPencilError
from puremacro.dsge.build import ModelError
from puremacro.dsge.dynare import DynareFeatureError
from puremacro.dsge.klein import BlanchardKahnError


JUMP = """
    var y; varexo e;
    model; y = .5*y(+1) + 2*e; end;
    initval; y = 0; end;
    shocks; var e; stderr .3; end;
"""

STATIC = """
    var x y; varexo e;
    model; x=y+e; y=.5*x; end;
    initval; x=0; y=0; end;
"""


@pytest.mark.parametrize("source,impacts", [(JUMP, [2.]), (STATIC, [2., 1.])])
@pytest.mark.parametrize("states", [None, []])
def test_empty_policy_dimensions_and_exact_impacts(source, impacts, states):
    m = load_mod(source, states=states)
    assert m.is_determinate
    assert m.states == () and m.controls == m.variables
    s = m.solution
    assert s.G.shape == (0, 0)
    assert s.F.shape == (len(impacts), 0)
    assert s.N.shape == (0, 1)
    assert s.L.shape == (len(impacts), 1)
    np.testing.assert_allclose(s.L[:, 0], impacts)
    np.testing.assert_allclose(m.A_0 @ s.L + m.B_u, 0., atol=1e-14)
    dr = m.decision_rules()
    assert dr.ghx.shape == (len(impacts), 0)
    np.testing.assert_allclose(dr.ghu["e"], impacts)
    irf = m.irf("e", horizon=4)
    np.testing.assert_allclose(irf.iloc[0], impacts)
    np.testing.assert_array_equal(irf.iloc[1:], 0.)


@pytest.mark.parametrize("loaded", [True, False])
def test_ordered_zero_state_theoretical_moments_and_irf(loaded):
    source = JUMP + "steady; check; stoch_simul(order=1, periods=0, irf=3, ar=2) y;"
    model = load_mod(source, command_mode="ordered") if loaded else read_mod(source)
    result = model.execute_mod_commands(ordered=True)
    assert result.commands_executed == ("steady", "check", "stoch_simul")
    assert result.invocations[1].result.eigenvalues == pytest.approx([2.])
    s = result.stoch_simul
    assert s.simulated_moments is None
    assert s.irfs["y_e"].to_list() == pytest.approx([.6, 0., 0., 0.])
    t = s.theoretical_moments
    assert t.covariance.loc["y", "y"] == pytest.approx(.36)
    assert t.moments.loc["y", "Std.Dev."] == pytest.approx(.6)
    np.testing.assert_array_equal(t.autocorr.loc["y"], [0., 0.])
    np.testing.assert_allclose(t.fevd["e"], 100.)


def test_mixed_jump_static_system_with_multiple_shocks():
    # Conditional expectations of all future innovations vanish. Thus
    # x_t=e_t+u_t and p_t=2*e_t-u_t, even though x is forward-looking.
    model = read_mod("""
        var x p; varexo e u;
        model; x = .75*x(+1) + e + u; p = 2*x - 3*u; end;
        steady_state_model; x=0; p=0; end;
        shocks; var e; stderr .5; var u; stderr .25; end;
    """).solve()
    np.testing.assert_allclose(model.solution.L, [[1., 1.], [2., -1.]])
    np.testing.assert_allclose(model.theoretical_moments().covariance,
                               [[.3125, .4375], [.4375, 1.0625]])


def test_static_model_can_also_have_no_shocks():
    m = load_mod("var y; model; y=2; end; initval; y=1; end;")
    assert m.solution.N.shape == (0, 0)
    assert m.solution.L.shape == (1, 0)
    with pytest.warns(ZeroVarianceWarning):
        report = m.stoch_simul(order=1, periods=0, irf=4)
    assert report.irfs == {}
    assert report.theoretical_moments.moments.loc["y", "Mean"] == pytest.approx(2.)
    assert report.theoretical_moments.covariance.loc["y", "y"] == 0.


def test_no_lag_indeterminacy_fails_closed():
    source = JUMP.replace(".5*y(+1)", "2*y(+1)")
    with pytest.raises(BlanchardKahnError, match="indeterminacy"):
        load_mod(source)
    flagged = load_mod(source, strict=False)
    assert flagged.solution.eu == (1, 0)
    with pytest.raises(ModelError, match="indeterminacy"):
        flagged.stoch_simul(order=1, periods=0)
    with pytest.raises(ModelError, match="unit circle"):
        load_mod(source, qz_criterium=.4)


@pytest.mark.parametrize("strict", [False, True])
def test_singular_static_system_is_never_an_empty_policy(strict):
    duplicate = STATIC.replace("y=.5*x;", "2*y=2*x;")
    with pytest.raises(SingularPencilError):
        load_mod(duplicate, steady_state={"x": 0., "y": 0.}, strict=strict)


@pytest.mark.parametrize("order", [2, 3])
def test_higher_orders_are_explicitly_unsupported(order):
    with pytest.raises(DynareFeatureError, match="first-order"):
        load_mod(JUMP, order=order)
    with pytest.raises(DynareFeatureError, match="order=1"):
        load_mod(STATIC).stoch_simul(order=order, periods=0)


@pytest.mark.parametrize("rhs", [".7*y(-1)", "1e-12*y(-1)", "y(-1)^2"])
def test_empty_explicit_state_list_cannot_discard_a_lag(rhs):
    with pytest.raises(ModelError, match="lagged inputs"):
        load_mod(JUMP.replace(".5*y(+1)", rhs), states=[])


def test_tiny_lag_is_not_misclassified_as_zero_state():
    m = build_dynare(JUMP.replace(".5*y(+1)", "1e-12*y(-1)"))
    assert m.states == ("y",)
    assert m.solution.G[0, 0] == pytest.approx(1e-12, rel=1e-6, abs=1e-17)

"""Closed-form checks of ordered mixed stationary / nominal unit-root models."""
import numpy as np
import pytest

from puremacro.dsge import allow_structural_singularity, read_mod
from puremacro.dsge._mod_execution import ModExecutionError


pytestmark = [
    pytest.mark.filterwarnings("ignore:klein_solve:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:Model is structurally singular"),
    pytest.mark.filterwarnings("ignore:forecast-error variance is zero"),
]

LEVEL = """
var p y w z;
varexo em ey;
model(linear);
  p = p(-1) + y + em;
  y = .5*y(-1) + ey;
  w = p + y;
  z = w - p;
end;
"""
COMMAND = "stoch_simul(order=1,irf=6,ar=3) y p z w;"


def _run(source):
    with pytest.warns(RuntimeWarning, match="Unit root"):
        return read_mod(source).execute_mod_commands()


def test_nominal_levels_retain_irfs_and_finite_fevds_only(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Analytical moments must not use random numbers")

    monkeypatch.setattr(np.random, "default_rng", forbidden)
    source = LEVEL + "shocks; var em=4; var ey=1; end;" + COMMAND
    run = _run(source)
    result = run.invocations[0].selected_result
    assert result.simulated_moments is None
    assert result.variable_names == ("y", "p", "z", "w")
    decay = .5**np.arange(6)
    np.testing.assert_allclose(result.irfs["y_ey"], decay)
    np.testing.assert_allclose(result.irfs["p_ey"], np.cumsum(decay))
    np.testing.assert_allclose(result.irfs["p_em"], 2.)
    assert len(run.stoch_simul.irfs["p_em"]) == 7

    t = result.theoretical_moments
    # z = w - p is stationary, although both inputs load on the unit root.
    np.testing.assert_allclose(t.covariance.loc[["y", "z"], ["y", "z"]], 4/3)
    np.testing.assert_allclose(t.autocorr.loc["z"], [.5, .25, .125])
    np.testing.assert_allclose(t.autocorr_matrix(2).loc["z", "y"], .25)
    np.testing.assert_allclose(t.fevd.loc[("y", "Infinity"), :], [0, 100], atol=1e-12)
    np.testing.assert_allclose(t.fevd.loc[("p", 1), :], [80, 20])
    assert t.fevd.loc[("p", "Infinity"), :].isna().all()
    assert t.moments.loc[["p", "w"]].isna().all().all()
    assert t.autocorr.loc[["p", "w"]].isna().all().all()
    for table in [t.covariance, t.correlation, *t.autocorr_matrices]:
        assert table.loc[["p", "w"]].isna().all().all()
        assert table[["p", "w"]].isna().all().all()


@pytest.mark.parametrize("extra", ["", "var dy;"])
def test_no_stable_state_block(extra):
    difference = "dy=p-p(-1);" if extra else ""
    run = _run(f"""
        var p; {extra} varexo e; model(linear); p=p(-1)+e; {difference} end;
        shocks; var e=4; end; stoch_simul(order=1,irf=3,ar=0);
    """)
    result = run.stoch_simul
    t = result.theoretical_moments
    assert t.autocorr.empty
    assert t.covariance["p"].isna().all()
    np.testing.assert_allclose(result.irfs["p_e"], 2.)
    if extra:
        assert t.moments.loc["dy", "Variance"] == pytest.approx(4.)
        assert t.fevd.loc[("dy", "Infinity"), "e"] == pytest.approx(100.)
    else:
        assert t.moments.isna().all().all()


def test_overwrite_preserves_each_experiment_and_inactive_innovations():
    run = _run(LEVEL + "steady; shocks; var em=4; var ey=0; end;" + COMMAND +
               "shocks(overwrite); var em=0; var ey=1; end;" + COMMAND)
    money, real = [i.selected_result for i in run.invocations[1:]]
    assert run.commands_executed == ("steady", "stoch_simul", "stoch_simul")
    assert money.theoretical_moments.moments.loc["y", "Variance"] == 0.
    assert np.isnan(money.theoretical_moments.correlation.loc["y", "y"])
    assert money.theoretical_moments.fevd.loc["y"].isna().all().all()
    np.testing.assert_allclose(money.irfs["y_ey"], 0.)
    np.testing.assert_allclose(real.irfs["p_em"], 0.)
    np.testing.assert_allclose(real.irfs["y_ey"], .5**np.arange(6))
    assert real.theoretical_moments.moments.loc["y", "Variance"] == pytest.approx(4/3)


def test_small_correlated_shocks_retain_variances_and_shares():
    run = _run(LEVEL + """
        shocks; var em=4e-20; var ey=1e-20; corr em,ey=.5; end;
        stoch_simul(order=1,irf=0,ar=2);
    """)
    result = run.stoch_simul
    assert not result.irfs
    t = result.theoretical_moments
    np.testing.assert_allclose(t.covariance.loc["y", "z"], 4e-20/3, atol=0.)
    np.testing.assert_allclose(t.autocorr.loc["z"], [.5, .25])
    np.testing.assert_allclose(t.fevd.loc[("y", "Infinity"), :], [25., 75.])


def test_strict_standalone_and_explicit_singularity_policy_preserved():
    spec = read_mod(LEVEL + COMMAND)
    solved = spec.solve(steady_state=dict.fromkeys(spec.variables, 0.))
    with pytest.raises(ValueError, match="non-stationary"):
        solved.theoretical_moments()
    with pytest.raises(ValueError, match="non-stationary"):
        solved.stoch_simul(order=1)
    with allow_structural_singularity(False), pytest.raises(ModExecutionError, match="singular"):
        spec.execute_mod_commands()


def test_drift_is_not_a_valid_normalization():
    spec = read_mod(LEVEL.replace("+ y + em", "+ y + 1 + em") + COMMAND)
    with pytest.raises(ModExecutionError, match="does not solve|did not converge"):
        spec.execute_mod_commands()


def test_explosive_root_admitted_by_qz_is_still_refused():
    spec = read_mod(LEVEL.replace("p(-1)", "1.000000005*p(-1)") + COMMAND)
    with pytest.raises(ModExecutionError, match="Explosive|Blanchard"):
        spec.execute_mod_commands()


def test_already_solved_model_uses_the_same_ordered_path():
    spec = read_mod(LEVEL + COMMAND)
    solved = spec.solve(steady_state=dict.fromkeys(spec.variables, 0.))
    with pytest.warns(RuntimeWarning, match="Unit root"):
        run = solved.execute_mod_commands(ordered=True)
    result = run.invocations[0].selected_result
    np.testing.assert_allclose(result.irfs["p_em"], 1.)
    assert np.isnan(result.theoretical_moments.moments.loc["p", "Mean"])
    np.testing.assert_allclose(result.theoretical_moments.covariance.loc["y", "z"], 4/3)

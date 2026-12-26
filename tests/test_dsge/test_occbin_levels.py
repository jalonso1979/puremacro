"""Dynare nonlinear sources, level cutoffs and shared expansion point."""
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import read_occbin_mod
from puremacro.dsge.build import ModelError


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = files("puremacro.dsge").joinpath("_references")
GROWTH = PACKAGE.joinpath("irreversible_growth.mod")
SOURCE = GROWTH.read_text(encoding="utf8")
FIXTURE = json.loads((ROOT / "tests/fixtures/dynare_irf/occbin_growth.json").read_text())


@pytest.mark.parametrize(("key", "settings", "duration"), [
    ("default", {}, 2),
    ("replacement", {"REPLACEMENT": 1}, 11),
    ("dated", {"REPLACEMENT": 1, "LATER": 1}, 2),
])
def test_irreversible_growth_all_dates_in_levels(key, settings, duration, monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected host execution"))
    assert sha256(GROWTH.read_bytes()).hexdigest() == FIXTURE["source_sha256"]
    oracle = FIXTURE[key]
    m = pm.load(GROWTH, defines=settings)
    assert m.kind == "occbin" and not m.spec.linear
    result = m.run()
    assert result.converged and result.max_residual < 1.e-12
    assert list(result.path.columns) == oracle["variables"]
    for path, field in ((result.path, "piecewise"), (result.linear_path, "linear"),
                        (result.steady_state, "steady")):
        np.testing.assert_allclose(path, oracle[field], atol=1.e-11, rtol=0)
    assert result.binding_periods == duration
    assert result.regimes == [1]*duration + [0]*(60-duration)
    k = (.33 / (1/.99 - 1 + .025))**(1/.67)
    assert result.steady_state.k == pytest.approx(k)
    floor = m.spec.parameter_values["phi"] * .025 * k
    assert m.spec.constraint.threshold == pytest.approx(floor - 1.e-9)
    assert result.constraint.threshold == pytest.approx(m.spec.constraint.threshold)
    np.testing.assert_allclose(result.path.inv.loc[:duration], floor, atol=1.e-12, rtol=0)
    assert result.path.inv.loc[duration+1] > floor
    np.testing.assert_allclose((result.path.inv-floor)*result.path.mu, 0., atol=1.e-12, rtol=0)
    np.testing.assert_allclose(result.shadow_path.loc[:, result.path.columns], result.path)
    np.testing.assert_allclose(result.shadow_path.inv_shadow, result.path.inv)
    # Original production at impact is exp(-.35) * kbar^alpha. Its tangent
    # gives (1-.35) * kbar^alpha. Agreement on one does not imply the other.
    assert result.path.y.loc[1] == pytest.approx(.65*k**.33)
    assert result.max_nonlinear_residual == pytest.approx((np.exp(-.35)-.65)*k**.33)


def test_recalibration_updates_expansion_point_bounds_and_expected_levels():
    a = read_occbin_mod(GROWTH, defines={"REPLACEMENT": 1}, params={"alpha": .30})
    b = read_occbin_mod(GROWTH, defines={"REPLACEMENT": 1, "LATER": 1}, params={"alpha": .30})
    first, later = a.run(), b.run()
    assert first.converged and later.converged
    k = (.30 / (1/.99 - 1 + .025))**(1/.70)
    assert later.steady_state.k == pytest.approx(k)
    assert b.constraint.threshold == pytest.approx(.80*.025*k - 1.e-9)
    np.testing.assert_allclose(later.expected_next.loc[:2], first.expected_next.loc[:2], atol=1.e-13)
    np.testing.assert_allclose(later.expected_next.loc[2], first.path.loc[3], atol=1.e-13)
    assert later.path.z.loc[3] == pytest.approx(later.expected_next.z.loc[2] + .25)
    # The lead in the linearized Euler equation must be a conditional
    # expectation in levels, including the final return to the reference rule.
    ybar, cbar = later.steady_state.y, later.steady_state.c
    y, future = later.path, later.expected_next
    lhs = (future.c-y.c)/cbar**2 - y.mu + .99*.975*future.mu
    rhs = .99*.30*(future.y-ybar-ybar/k*(y.k-k))/(k*cbar)
    np.testing.assert_allclose(lhs, rhs, atol=1.e-12, rtol=0)


def test_initval_starts_a_numerical_solve_only_at_run(monkeypatch):
    prefix, _, rest = SOURCE.partition("steady_state_model;")
    text = prefix + "initval; k=28; y=3; inv=.7; c=2.3; end;" + rest.partition("end;")[2]
    with monkeypatch.context() as patch:
        patch.setattr("puremacro.dsge.model.NonlinearModel.steady",
                      lambda *a, **kw: pytest.fail("premature steady-state solve"))
        spec = read_occbin_mod(text, defines={"REPLACEMENT": 1})
    with pytest.raises(ModelError, match="numerical steady"):
        _ = spec.constraint
    result = spec.run()
    assert result.converged
    np.testing.assert_allclose(result.path, FIXTURE["replacement"]["piecewise"], rtol=0, atol=1.e-10)


def test_linear_model_with_nonzero_intercept_uses_levels():
    shifted = """
    var x r d; varexo shock;
    model(linear);
    x=1+.5*x(-1)+shock;
    d=3+x;
    [name='policy',relax='F'] r=d;
    [name='policy',bind='F'] r=4;
    end;
    steady_state_model; x=2; d=5; r=5; end;
    occbin_constraints; name 'F'; bind r<4-1e-9; relax d>4+1e-9; end;
    shocks(surprise); var shock; periods 1; values -3; end;
    steady; occbin_setup; occbin_solver(simul_periods=10);
    """
    result = read_occbin_mod(shifted).run()
    assert result.converged and result.max_residual < 1.e-12
    assert result.binding_periods == 2
    np.testing.assert_allclose(result.path.r, np.maximum(4., result.path.d))
    np.testing.assert_allclose(result.linear_path.r, result.path.d)
    np.testing.assert_allclose(result.shadow_path.r_shadow, result.path.d)


def test_log_cutoff_metadata_ordinary_shocks_optional_exit_rule_and_graph():
    # Distinct investment price thresholds hit the same log variable. In
    # the IRR state a multiplier must decide release. For COST it is enough
    # to evaluate the complement of the stated activation test.
    source = """
    var z $z$ (long_name='Technology') investment log_i fee mu;
    varexo e $e$ (long_name='News');
    parameters phi $p$ (long_name='Ratio'); phi=.9;
    model;
        z=.5*z(-1)+e;
        log_i=log(investment);
        investment=2*exp(z)+mu;
        [name='fee',relax='COST'] fee=0;
        [name='fee',bind='COST'] fee=2-investment;
        [name='limit',relax='IRR'] mu=0;
        [name='limit',bind='IRR,COST'] log_i=log(phi*steady_state(investment));
        [name='limit',bind='IRR',relax='COST'] log_i=log(phi*steady_state(investment));
    end;
    occbin_constraints;
        name 'IRR'; bind log_i-log(steady_state(investment))<log(phi); relax mu<0;
        name 'COST'; bind log_i-log(steady_state(investment))<-.01;
    end;
    steady_state_model;
        z=0; investment=2; log_i=log(investment); fee=0; mu=0;
    end;
    shocks; var e; stderr .015; end;
    steady;
    shocks(surprise); var e; periods 1,4; values (-.15),(.1); end;
    occbin_setup;
    occbin_solver(simul_periods=10,simul_check_ahead_periods=12);
    occbin_graph log_i e fee investment;
    """
    spec = read_occbin_mod(source)
    assert spec.check_ahead == 12
    assert spec.graph_variables == ("log_i", "e", "fee", "investment")
    result = spec.run()
    assert result.converged and result.regimes[:4] == [3, 2, 2, 0]
    assert result.path.investment.iloc[0] == pytest.approx(2*(1+np.log(.9)))
    assert result.path.log_i.iloc[0] == pytest.approx(np.log(.9*2))
    frame = result.graph_frame()
    assert frame.shape == (10, 7)
    np.testing.assert_allclose(frame.e_shock, [-.15, 0, 0, .1, 0, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(frame.investment_piecewise, result.path.investment)
    np.testing.assert_allclose(frame.log_i_linear, result.linear_path.log_i)
    assert result.reference_model._shock_covariance(None)[0, 0] == pytest.approx(.015**2)


def test_check_ahead_goes_beyond_reported_dates():
    spec = read_occbin_mod(SOURCE.replace("simul_periods=60", "simul_periods=1,simul_check_ahead_periods=60"))
    result = spec.run()
    assert result.converged and result.regimes == [1]
    np.testing.assert_allclose(result.path.iloc[0], FIXTURE["default"]["piecewise"][0], atol=1.e-11)
    np.testing.assert_allclose(result.expected_next.iloc[0], FIXTURE["default"]["piecewise"][1], atol=1.e-11)


@pytest.mark.parametrize(("before", "after", "match"), [
    ("z=0;", "z=.2;", "relaxed OccBin"),
    ("z=0;", "z=unknown;", "previous assignments"),
    ("mu=0;\nend;\n\noccbin_constraints", "end;\n\noccbin_constraints", "assign all"),
    ("model;", "model(linear);", "linear OccBin"),
    ("delta*k;", "delta*k; beta=.8;", "target"),
    ("simul_periods=60", "simul_periods=60,simul_check_ahead_periods=0", "positive integer"),
    ("simul_periods=60", "simul_periods=60,simul_check_ahead_periods=999999", "memory"),
    ("phi*STEADY_STATE(inv)-1e-9", "phi*STEADY_STATE(inv(-1))", "current endogenous"),
    ("bind inv <", "bind inv-log(inv) <", "scalar offset"),
    ("bind inv <", "bind inv(-1) <", "current variable"),
    ("shocks(surprise)", "shocks; var missing; stderr .01; end; shocks(surprise)", "Unknown"),
    ("shocks(surprise)", "shocks; var eps; stderr .01; var eps; stderr .02; end; shocks(surprise)", "duplicated"),
    ("simul_periods=60);", "simul_periods=60); occbin_graph oops;", "graph variable"),
    ("simul_periods=60);", "simul_periods=60); occbin_graph c c;", "graph variable"),
])
def test_unsupported_source_stops_during_read(before, after, match):
    assert before in SOURCE
    with pytest.raises(ModelError, match=match):
        read_occbin_mod(SOURCE.replace(before, after))


def test_omitted_relax_uses_realized_trigger_after_a_slope_change():
    source = """
    var x; varexo e;
    model;
    [name='response',relax='COST'] x=.5*x(-1)+e;
    [name='response',bind='COST'] x=.25*x(-1)+e;
    end;
    occbin_constraints; name 'COST'; bind x<-.05; end;
    shocks(surprise); var e; periods 1; values -.3; end;
    steady; occbin_setup; occbin_solver(simul_periods=8);
    """
    result = read_occbin_mod(source).run()
    assert result.converged
    assert result.regimes[:3] == [1, 1, 0]
    np.testing.assert_allclose(result.path.x.iloc[:3], [-.3, -.075, -.0375], atol=1.e-12)

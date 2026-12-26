"""Analytical cases for the unsolved, source-ordered diagnostic commands."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from puremacro.dsge import EigenvalueTable, ModelDiagnosticsResult, read_mod
from puremacro.dsge._static_commands import evaluate_diagnostic
from puremacro.dsge.build import ModelError, SteadyStateError
from puremacro.dsge.model import NonlinearModel


def _check(text, **opts):
    spec = read_mod(text)
    point = dict.fromkeys(spec.variables + spec.shocks, 0.0)
    result = evaluate_diagnostic("check", spec, point, opts)
    assert isinstance(result, EigenvalueTable)
    return result


def test_residuals_preserve_source_order_and_active_levels():
    m = read_mod("""
        var y x; varexo e;
        model;
          [name='first'] y = .5*y(-1) + e;
          [name='second'] x = y(+1) + 2*e;
        end;
        initval; y=10; x=20; end;
    """)
    values = {"x": 1., "y": 4., "e": 1.5}
    r = evaluate_diagnostic("resid", m, values, {})
    pd.testing.assert_series_equal(
        r, pd.Series([.5, -6.], index=["first", "second"], name="residual"))
    with pytest.raises(SteadyStateError, match="second"):
        evaluate_diagnostic("check", m, values, {})
    d = evaluate_diagnostic("model_diagnostics", m, values, {})
    assert isinstance(d, ModelDiagnosticsResult)
    assert not d.passed
    assert d.findings[0].details["worst_equation"] == "second"
    assert values == {"x": 1., "y": 4., "e": 1.5}


def test_active_derivatives_after_recalibration_without_policy_solve(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("diagnostic attempted a steady-state or policy solve")

    monkeypatch.setattr(NonlinearModel, "solve", forbidden)
    monkeypatch.setattr(NonlinearModel, "steady", forbidden)
    m = read_mod("var y; varexo e; parameters p; p=.5; model; y=p*e*y(-1)^2; end;")
    m = replace(m, parameter_values={"p": 2.}, _compiled=None)
    # Both 0 and 2 are solutions. At y=2, e=.25 the derivative is 2.
    r = evaluate_diagnostic("check", m, {"y": 2., "e": .25}, {})
    assert r.eigenvalues == pytest.approx([2.])
    assert r.n_forward == 0 and r.n_explosive == 1
    assert not r.is_determinate
    assert r.loadings[0]["y"] == pytest.approx(1.)


@pytest.mark.parametrize("form", [
    "model; k=.6*k(-1); end;",
    "predetermined_variables k; model; k(+1)=.6*k; end;",
])
def test_backward_only_has_no_artificial_infinite_roots(form):
    result = _check("var k; " + form)
    assert result.is_determinate
    assert result.n_forward == result.n_explosive == 0
    assert result.eigenvalues == pytest.approx([.6])


def test_static_elimination_does_not_drop_lag_in_other_equation():
    # c has no dated occurrences. The lag of k only appears in c's equation.
    result = _check("""
        var v c k;
        model;
          c = 2*k(-1);
          1e-12*k = 2.5e-13*c;
          v = .5*v(+1) + k;
        end;
    """)
    assert result.eigenvalues == pytest.approx([.5, 2.])
    assert result.is_determinate
    assert result.n_forward == result.n_explosive == 1


def test_static_column_units_do_not_change_the_check():
    r = _check("var x y; model; 1e-20*y=.5*x(-1); x=1e-20*y; end;")
    assert r.is_determinate
    assert r.eigenvalues == pytest.approx([.5])


def test_mixed_timing_and_jump_variable():
    # The current k ties a lag and an expected lead. Its polynomial is
    # lambda^2 - 4*lambda + 1. The jump-only p contributes a third root.
    r = _check("var k p; model; k=.25*k(-1)+.25*k(+1); p=.5*p(+1)+k; end;")
    assert r.n_forward == r.n_explosive == 2
    assert r.is_determinate
    assert r.eigenvalues == pytest.approx([2 - np.sqrt(3), 2., 2 + np.sqrt(3)])


def test_forward_only_indeterminacy_is_reported():
    r = _check("var y; model; y=2*y(+1); end;")
    assert r.n_forward == 1 and r.n_explosive == 0 and not r.is_determinate
    assert "indeterminacy" in r.bk_status
    assert r.loadings[0] == {"y": 1.0}
    assert _check("var y; model; y=.5*y(+1); end;").is_determinate


def test_matching_counts_can_fail_bk_rank():
    # The stable mode is entirely on the jump variable, leaving no stable
    # path for a nonzero inherited x. Counting roots alone would pass.
    r = _check("var x p; model; x=1.2*x(-1); p=2*p(+1); end;")
    assert r.n_forward == r.n_explosive == 1
    assert not r.is_determinate
    assert "rank condition" in r.bk_status


def test_qz_threshold_does_not_certify_explosive_paths():
    r = _check("var y; model; y=1.1*y(-1); end;", qz_criterium=1.2)
    assert r.qz_criterium == 1.2 and r.n_explosive == 0
    assert not r.is_determinate
    assert "unit circle" in r.bk_status


def test_unit_roots_and_structural_incidence_without_random_draws(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("source diagnostics should not use random draws")

    monkeypatch.setattr(np.random, "default_rng", forbidden)
    m = read_mod("var y; model; [name='walk'] y=y(-1); end;")
    r = evaluate_diagnostic("check", m, {"y": 3.}, {})
    assert not r.is_determinate and r.is_unit_root.tolist() == [True]
    d = evaluate_diagnostic("model_diagnostics", m, {"y": 3.}, {})
    assert d.incidence_matrix.tolist() == [[True]]
    assert d.unit_roots == (0,) and d.is_pencil_regular
    assert d.static_rank == 0 and not d.passed
    assert d.equation_names == ("walk",)
    assert d.eval_points == 1


def test_static_rank_moves_steady_state_reference():
    m = read_mod("var x; model; x=.5*x(-1)+.5*STEADY_STATE(x); end;")
    r = evaluate_diagnostic("check", m, {"x": 4.}, {})
    assert r.eigenvalues == pytest.approx([.5])
    d = evaluate_diagnostic("model_diagnostics", m, {"x": 4.}, {})
    assert d.static_rank == 0 and not d.passed


def test_nonsingular_static_only_has_no_roots():
    r = _check("var x y; model; x=y; y=.5*x; end;")
    assert len(r.eigenvalues) == 0 and r.is_determinate
    assert r.variables == ("x", "y")


@pytest.mark.parametrize("model", [
    "var x y; model; x=y; 2*x=2*y; end;",
    # QR eliminating y leaves a zero equation. Roundoff in the projection
    # must not be interpreted as an AR(1) law with a stable root at .5.
    "var x y; model; x=.5*x(-1)+y; 2*x=x(-1)+2*y; end;",
    "var x y; model; x=.5*x(-1)+y(-1); 2*x=x(-1)+2*y(-1); end;",
])
def test_singular_systems(model):
    m = read_mod(model)
    r = evaluate_diagnostic("check", m, {"x": 0., "y": 0.}, {})
    assert not r.is_determinate and "Singular" in r.bk_status
    assert not r.eigenvalues.size  # coincident zeros are not infinite roots
    d = evaluate_diagnostic("model_diagnostics", m, {"x": 0., "y": 0.}, {})
    assert not d.passed and not d.is_pencil_regular
    assert d.collinear_equations and d.collinear_variables


def test_piecewise_guard_uses_active_exogenous_point():
    m = read_mod("var x; varexo e; model; x=.5*x(-1)+abs(e-1); end;")
    r = evaluate_diagnostic("check", m, {"x": 2., "e": 2.}, {})
    assert r.eigenvalues == pytest.approx([.5])
    with pytest.raises(ModelError, match="Cannot certify order 1 perturbation"):
        evaluate_diagnostic("check", m, {"x": 0., "e": 1.}, {})


def test_diagnostics_observable_count_and_exogenous_levels():
    m = read_mod("""
        var x p; varexo e; varobs x p;
        model; x=.5*x(-1)+e; p=.5*p(+1)+x; end;
    """)
    result = evaluate_diagnostic("model_diagnostics", m, {"x": 2., "p": 4., "e": 1.}, {})
    assert result.passed and result.static_rank == 2
    assert result.stochastic_singularity
    assert result.incidence_matrix.tolist() == [[True, False], [True, True]]


@pytest.mark.parametrize("value", [True, 0, -1., "1", np.inf, np.nan])
def test_reject_invalid_threshold(value):
    with pytest.raises(ValueError, match="qz_criterium"):
        _check("var x; model; x=.5*x(-1); end;", qz_criterium=value)


def test_no_unsupported_options_or_nonfinite_levels():
    m = read_mod("var x; model; x=.5*x(-1); end;")
    with pytest.raises(ValueError, match="Unsupported"):
        evaluate_diagnostic("resid", m, {"x": 1.}, {"qz_criterium": 1.2})
    with pytest.raises(ValueError, match="finite"):
        evaluate_diagnostic("check", m, {"x": np.nan}, {})


@pytest.mark.parametrize(("file", "states", "forward"), [
    ("dynare_live/rbc.mod", 2, 2),
    ("nk_policy.mod", 1, 2),
    ("sw07_pfeifer.mod", 15, 12),
])
def test_stable_modes_match_policy_transition(file, states, forward):
    """Check the reduced system against the existing stacked policy solver."""
    folder = Path(__file__).resolve().parents[2] / "puremacro/dsge/_references"
    spec = read_mod(folder / file)
    steady = spec.steady()
    point = {**dict.fromkeys(spec.shocks, 0.), **steady}
    result = evaluate_diagnostic("check", spec, point, {})
    assert result.is_determinate
    assert result.n_forward == result.n_explosive == forward
    assert result.n_stable == states
    solved = spec.solve(steady_state=steady)
    modes = np.sort(np.abs(np.linalg.eigvals(solved.solution.G)))
    np.testing.assert_allclose(result.modulus[:states], modes, atol=1e-8, rtol=1e-8)

"""Verified Dynare levels and implicit comparative statics through pm.load."""
from pathlib import Path

import numpy as np
import pytest

import puremacro as pm
from puremacro.core import EquilibriumLinearization
from puremacro.dsge.build import SteadyStateError


PACKAGE = Path(pm.__file__).parent
GROWTH = PACKAGE / "dsge/_references/tagged_growth.mod"
CALIBRATED = """
var y; varexo e;
parameters rho target intercept;
rho=.5; target=2;
model;
  y=intercept+rho*y(-1)+e;
end;
steady_state_model;
  y=target^2;
  intercept=(1-rho)*y;
end;
"""


def test_tagged_growth_matches_closed_form_and_separate_solves(monkeypatch):
    alpha, beta = .33, .97
    model = pm.load(GROWTH, params={"beta": beta})

    def forbidden(*args, **kwargs):
        pytest.fail("static analysis should never run a command or solve a policy")

    monkeypatch.setattr(type(model.spec), "execute_mod_commands", forbidden)
    monkeypatch.setattr(type(model.spec), "solve", forbidden)
    k = (alpha * beta) ** (1 / (1 - alpha))
    y = k**alpha
    assert model.steady_state() == pytest.approx({"k": k, "y": y, "c": y - k, "a": 0.})
    lin = model.linearize_steady_state(parameters=["beta", "alpha"], step=2e-6)
    assert isinstance(lin, EquilibriumLinearization)
    assert lin.state_derivative_source == lin.parameter_derivative_source == "central_residual_differences"
    assert lin.system.equation_names[1] == "steady saving"
    np.testing.assert_allclose(lin.state_jacobian[1], [-alpha * beta, 0., 1., 0.], atol=1e-10)
    result = lin.sensitivity()
    assert result.valid
    frame = result.to_frame()
    assert list(frame.columns) == ["beta", "alpha"]
    assert frame.loc["k", "beta"] == pytest.approx(k / (beta * (1 - alpha)), rel=1e-8)
    for name, point in [("alpha", alpha), ("beta", beta)]:
        h = 1e-5
        solves = [pm.load(GROWTH, params={"beta": beta, name: point + d}).steady_state()
                  for d in (h, -h)]
        finite_diff = [(solves[0][v] - solves[1][v]) / (2 * h) for v in frame.index]
        np.testing.assert_allclose(frame[name], finite_diff, rtol=1e-7, atol=1e-9)
    assert dict(model.params) == {"beta": beta}


def test_recalibrated_output_and_detached_equations(tmp_path):
    source = tmp_path / "calibration.mod"
    source.write_text(CALIBRATED)
    model = pm.load(source, params={"target": 3.})
    before = dict(model.spec.parameter_values)
    assert model.steady_state(exo_values={"e": .1}) == pytest.approx({"y": 9.2})
    names = ["rho", "target"]
    lin = model.linearize_steady_state(parameters=names, guess={"y": 8.}, tol=1e-11)
    assert model.spec.parameter_values == before
    assert lin.state[0] == pytest.approx(9.)
    np.testing.assert_allclose(lin.sensitivity().jacobian, [[0., 6.]], atol=1e-8)
    with pytest.raises(ValueError, match="steady_state_model.*intercept"):
        model.linearize_steady_state(parameters=["intercept"])

    names.clear()
    model.spec.parameter_values["rho"] = .75
    # Previously returned equations must be usable at both the base and a
    # changed parameter vector, independently of the mutated live calibration.
    np.testing.assert_allclose(lin.system.evaluate([10.], [.5, 3.]), [.5])
    np.testing.assert_allclose(lin.system.evaluate([10.], [.5, 4.]), [-3.])
    with pytest.raises(ValueError, match="calibration changed"):
        model.steady_state()
    with pytest.raises(ValueError, match="calibration changed"):
        model.linearize_steady_state(parameters=["rho"])
    model.spec.parameter_values.update(before)
    source.write_text(CALIBRATED.replace("rho=.5", "rho=.4"))
    with pytest.raises(ValueError, match="changed since load"):
        model.linearize_steady_state(parameters=["target"])
    with pytest.raises(ValueError, match="changed since load"):
        model.steady_state()


@pytest.mark.parametrize("parameters", [[], "alpha", ["alpha", "alpha"], ["typo"], [""]])
def test_requires_explicit_calibration_inputs(parameters):
    with pytest.raises(ValueError, match="parameter"):
        pm.load(GROWTH).linearize_steady_state(parameters=parameters)


def test_singular_root_and_unverified_steady_state(tmp_path):
    path = tmp_path / "fold.mod"
    path.write_text("var x; parameters a; a=0; model; x^2=a; end; initval; x=0; end;")
    model = pm.load(path)
    assert model.steady_state() == {"x": 0.}
    sensitivity = model.linearize_steady_state(parameters=["a"]).sensitivity()
    assert "singular" in sensitivity.reasons
    assert np.isnan(sensitivity.jacobian).all()
    with pytest.raises(ValueError, match="load"):
        model.steady_state(params={"a": 2.})
    with pytest.raises(SteadyStateError, match="no verified equilibrium"):
        pm.load(path, params={"a": -1.}).linearize_steady_state(parameters=["a"])


def test_only_square_dynare_systems(tmp_path):
    path = tmp_path / "planner.mod"
    path.write_text("""
        var x i; varexo e; parameters b; b=.95;
        model; x=.4*x(-1)+.2*x(+1)+i+e; end;
        shocks; var e=.04; end;
        planner_objective -(x^2+2*i^2)/2;
        ramsey_model(instruments=(i), planner_discount=b);
        stoch_simul(order=1,irf=12);
    """)
    ramsey = pm.load(path)
    with pytest.raises(ValueError, match="square Dynare"):
        ramsey.steady_state()
    with pytest.raises(ValueError, match="square Dynare"):
        ramsey.linearize_steady_state(parameters=["b"])
    dp = pm.load(PACKAGE / "dp/_examples/training.mod")
    with pytest.raises(ValueError, match="square Dynare"):
        dp.linearize_steady_state(parameters=["b"])


def test_unknown_static_inputs_are_not_ignored():
    model = pm.load(GROWTH)
    with pytest.raises(ValueError, match="exo_values"):
        model.steady_state(exo_values={"other_shock": .1})
    with pytest.raises(ValueError, match="guess"):
        model.linearize_steady_state(parameters=["beta"], guess={"capital": .2})

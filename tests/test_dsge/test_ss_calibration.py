"""Steady-state calibration reaches the equation, shock and re-solve paths."""

import numpy as np
import pytest

from puremacro.dsge import ModelError, load_mod, parse_mod, read_mod
from puremacro.dsge.dynare import _resolve_parsed_dag_model

# The mean is a calibration target. The block computes the intercept from
# the model's persistence and sets volatility to 10% of the intercept.
SOURCE = """
var y;
varexo e;
parameters rho target intercept scale;
rho=.5; target=2;
model;
  # adjustment=1-rho;
  # amount=intercept/10;
  # volatility=amount;
  y=intercept+rho*y(-1)+e;
end;
steady_state_model;
  y=target;
  helper=adjustment*y;
  intercept=helper;
  scale=volatility;
end;
initval; y=amount; end;
shocks; var e; stderr scale; end;
"""


def test_calibrated_parameters_are_outputs_not_helpers_or_frozen_defaults():
    source = SOURCE.replace("rho=.5;", "rho=.5; intercept=.1; scale=9;")
    parsed = parse_mod(source)
    dag = parsed["_dag"]
    assert dag.calibrated_parameters == ("intercept", "scale")
    assert parsed["params"] == {"rho": .5, "target": 2, "intercept": 1, "scale": .1}
    assert parsed["steady_state"] == {"y": 2}
    assert parsed["guess"] == {"y": .1}
    np.testing.assert_allclose(parsed["shock_cov"], [[.01]])
    params, levels = dag.evaluate_calibration({**parsed["params"], "target": 4})
    assert levels == {"y": 4}
    assert params == {"rho": .5, "target": 4, "intercept": 2, "scale": .2}
    assert dag.evaluate_locals({"target": 4})["volatility"] == pytest.approx(.2)
    assert dag.evaluate_initval({"target": 4}) == {"y": .2}
    assert dag.parameter_values["intercept"] == 1
    assert load_mod(source).steady_state["y"] == pytest.approx(2)


def test_recalibration_updates_levels_guesses_boundaries_and_covariance_without_mutation():
    source = SOURCE + "histval; y(0)=intercept; end; endval; y=scale; end;"
    base = read_mod(source)
    spec = base.recalibrate({"target": 4}).recalibrate({"rho": .25})
    assert spec.calibrated_parameters == ("intercept", "scale")
    assert spec.parameter_values == {"target": 4, "rho": .25, "intercept": 3, "scale": .3}
    assert spec.guess == {"y": .3}
    assert spec.histval_values == {"y": 3}
    assert spec.endval_values == {"y": .3}
    assert spec.steady_state == {"y": 4}
    np.testing.assert_allclose(spec.shock_cov, [[.09]])
    np.testing.assert_allclose(spec.residuals([4], [4], [4], [0]), [0])
    assert base.steady_state == {"y": 2}
    assert base.parameter_values["intercept"] == 1
    np.testing.assert_allclose(base.shock_cov, [[.01]])
    assert spec.source_hashes == base.source_hashes


@pytest.mark.parametrize("method", ["legacy", "ordered", "read", "resolve", "dag"])
def test_direct_and_repeated_solves_agree_with_closed_form(method):
    params = {"target": 4, "rho": .25}
    if method == "resolve":
        original = load_mod(SOURCE)
        assert original.steady(params)["y"] == pytest.approx(4)
        m = original.solve(params={"target": 4}).solve(params={"rho": .25})
        assert original.steady_state["y"] == pytest.approx(2)
    elif method == "read":
        m = read_mod(SOURCE).solve(params=params)
    elif method == "dag":
        m = _resolve_parsed_dag_model(parse_mod(SOURCE)["_dag"], params)
    else:
        m = load_mod(SOURCE, command_mode=method, params=params)
    assert m.calibrated_parameters == ("intercept", "scale")
    assert m._params == {"target": 4, "rho": .25, "intercept": 3, "scale": .3}
    assert m.steady_state_info is None
    assert m.steady_state["y"] == pytest.approx(4)
    np.testing.assert_allclose(m.solution.G, [[.25]])
    np.testing.assert_allclose(m._shock_cov, [[.09]])
    assert m.theoretical_moments().covariance.loc["y", "y"] == pytest.approx(.09 / (1 - .25**2))


@pytest.mark.parametrize("order", [2, 3])
def test_recalibrated_perturbations_inherit_declared_covariance(order):
    solved = load_mod(SOURCE, params={"target": 4}, order=order)
    np.testing.assert_allclose(solved.shock_cov, [[.04]])
    np.testing.assert_allclose(solved.first_order._shock_cov, [[.04]])
    assert solved.first_order.steady_state["y"] == pytest.approx(4)
    assert solved.first_order.solve(params={"target": 2})._params["scale"] == pytest.approx(.1)


def test_explicit_covariance_wins_and_ordinary_load_mod_keeps_fixed_covariance():
    cov = np.array([[.125]])
    for m in (load_mod(SOURCE, shock_cov=cov), read_mod(SOURCE).solve(shock_cov=cov)):
        changed = m.solve(params={"target": 4})
        np.testing.assert_allclose(changed._shock_cov, cov)
        assert changed._params["scale"] == pytest.approx(.2)
    fixed = "var y; varexo e; parameters s; s=.1; model; y=.5*y(-1)+e; end; shocks; var e; stderr s; end;"
    np.testing.assert_allclose(load_mod(fixed, params={"s": .2})._shock_cov, [[.01]])
    np.testing.assert_allclose(read_mod(fixed).recalibrate({"s": .2}).shock_cov, [[.04]])


def test_computed_outputs_cannot_be_overridden():
    spec, model = read_mod(SOURCE), load_mod(SOURCE)
    conflict = {"intercept": 7}
    for call in (lambda: read_mod(SOURCE, params=conflict), lambda: load_mod(SOURCE, params=conflict),
                 lambda: spec.recalibrate(conflict), lambda: spec.solve(params=conflict),
                 lambda: model.solve(params=conflict), lambda: model.steady(params=conflict)):
        with pytest.raises(ModelError, match="steady_state_model.*intercept"):
            call()
    with pytest.raises(ModelError, match="Unknown parameters"):
        spec.recalibrate({"typo": 4})
    with pytest.raises(ModelError, match="finite"):
        spec.recalibrate({"target": np.inf})


@pytest.mark.parametrize("expr", ["intercept+1", "scale*10", "inf", "nan", "1/0", "log(-1)"])
def test_invalid_calibrations_never_solve_at_old_defaults(expr):
    source = SOURCE.replace("rho=.5;", "rho=.5; intercept=.1; scale=.2;")
    source = source.replace("intercept=helper;", f"intercept={expr};")
    for loader in (parse_mod, read_mod, load_mod):
        with pytest.raises(ValueError, match="intercept|steady_state_model"):
            loader(source)


def test_invalid_recalibration_does_not_fall_back_to_old_values():
    source = SOURCE.replace("intercept=helper;", "intercept=helper/(3-target);")
    model = load_mod(source)
    for call in (model.steady, model.solve, read_mod(source).recalibrate):
        with pytest.raises(ModelError, match="intercept"):
            call(params={"target": 3})
    assert model._params["intercept"] == 1


def test_duplicate_parameter_and_dynamic_model_local_fail():
    with pytest.raises(ValueError, match="duplicate"):
        parse_mod(SOURCE.replace("scale=volatility;", "scale=volatility; scale=3;"))
    with pytest.raises(ModelError, match="model local"):
        parse_mod(SOURCE.replace("# amount=intercept/10;", "# amount=y/10;"))
    with pytest.raises(ValueError, match="cannot be dated"):
        parse_mod(SOURCE.replace("intercept=helper;", "intercept(-1)=helper;"))


def test_workbench_replay_preserves_inputs_and_updates_calibrated_loadings():
    from puremacro.dsge.workbench import DSGEWorkbench

    bench = DSGEWorkbench.from_mod(SOURCE.replace("+e;", "+intercept*e;"))
    assert bench.parameters == {"target": 2, "rho": .5}
    with pytest.raises(ModelError, match="intercept"):
        bench.set_parameters({"intercept": 5})
    run = bench.irf("e", horizon=2, size=1., params={"target": 4})
    assert run.status == "succeeded"
    np.testing.assert_allclose(run.table().y, [2, 1, .5])
    np.testing.assert_allclose(run.replay().table().y, [2, 1, .5])


def test_structural_derivatives_include_recalibrated_coefficients_levels_and_shocks():
    from puremacro.dsge._gradients import (
        build_state_space_sensitivities, compute_decision_rule_derivatives,
    )

    model = load_mod(SOURCE.replace("+e;", "+intercept*e;"))
    dghx, dghu = compute_decision_rule_derivatives(model, "target")
    np.testing.assert_allclose(dghx, [[0]], atol=1e-9)
    np.testing.assert_allclose(dghu, [[.5]], atol=1e-9)
    sensitivity = build_state_space_sensitivities(model, ["y"], ["target"])["target"]
    np.testing.assert_allclose(sensitivity.dd, [1], atol=1e-9)
    np.testing.assert_allclose(sensitivity.dQ, [[.01]], atol=1e-9)
    fixed = build_state_space_sensitivities(model, ["y"], ["target"], shock_cov=np.eye(1))
    np.testing.assert_allclose(fixed["target"].dQ, [[0]])
    with pytest.raises(ValueError, match="computed"):
        compute_decision_rule_derivatives(model, "intercept")


@pytest.mark.parametrize("command", ["resid", "model_info", "check", "model_diagnostics"])
def test_legacy_aggregation_must_not_ignore_diagnostic_commands(command):
    model = load_mod(SOURCE + command + ";")
    with pytest.raises(ValueError, match="ordered=True"):
        model.execute_mod_commands()


def test_repeated_solves_keep_the_source_and_replay_at_the_new_calibration():
    model = load_mod(SOURCE + "steady; check;", command_mode="ordered")
    changed = model.solve(params={"target": 4}).solve(qz_criterium=1.0001)
    assert changed.calibrated_parameters == ("intercept", "scale")
    steady, check = changed.execute_mod_commands(ordered=True).invocations
    assert steady.result["y"] == pytest.approx(4)
    state = check.effective_options["input_state"]
    assert state["parameters"]["intercept"] == pytest.approx(2)
    np.testing.assert_allclose(state["covariance"], [[.04]])
    with pytest.raises(ModelError, match="Unknown parameters"):
        changed.solve(params={"targt": 1})
    fixed = changed.solve(shock_cov=np.eye(1)).solve(params={"target": 3})
    np.testing.assert_allclose(fixed._shock_cov, [[1.]])

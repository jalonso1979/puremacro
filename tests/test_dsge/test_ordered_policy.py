"""First-order policy studies use conditional responses and analytical moments."""
from __future__ import annotations

import hashlib
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dsge import inspect_mod, load_mod
from puremacro.dsge._mod_execution import ModCompatibilityError, ModExecutionError
from puremacro.dsge.cli import run_cli

SOURCE = Path(str(files("puremacro.dsge").joinpath("_references/policy_rules.mod")))
REFERENCE = Path(__file__).resolve().parents[1] / "fixtures/dynare_irf/policy_rules.json"
OSR = inspect_mod(SOURCE, ordered=True)._expanded_source
RAMSEY = inspect_mod(SOURCE, ordered=True, defines={"RAMSEY": 1})._expanded_source


def _path(tmp_path, source):
    path = tmp_path / "study.mod"
    path.write_text(source, encoding="utf-8")
    return path


@pytest.mark.parametrize("switch,case", [(0, "osr"), (1, "ramsey")])
def test_live_program_vs_dynare_policy_fixture(switch, case):
    expected = json.loads(REFERENCE.read_text())
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == expected["sha256"]
    assert expected["order"] == 1 and expected["periods"] == 0
    target = expected["cases"][case]
    run = pm.dynare(SOURCE, defines={"RAMSEY": switch})
    selected = run.invocations[-1].selected_result
    assert selected.variable_names == ("pi", "x")
    assert set(selected.irfs) == {"pi_e", "x_e"}
    assert all(inv.status == "success" and inv.input_fingerprint for inv in run.invocations)
    for key in target.keys() & selected.irfs.keys():
        np.testing.assert_allclose(selected.irfs[key].iloc[:8], target[key], rtol=0,
                                   atol=1e-11 if switch else 2e-7)
    if not switch:
        assert run.commands_executed == ("osr",)
        assert run.osr.converged and run.osr.loss_opt < run.osr.loss_initial
        assert run.osr.optimal_params["feedback"] == pytest.approx(target["feedback"], abs=2e-6)
        np.testing.assert_allclose(run.osr.loss_opt, target["loss"], atol=1e-12, rtol=0)
        assert run.invocations[-1].effective_options["optimizer"] == "Nelder-Mead"
    else:
        assert run.commands_executed == ("ramsey_model", "stoch_simul")
        assert len(run.ramsey.multipliers) == 2
        assert run.invocations[0].effective_options["planner_discount"] == .99
        # The commitment target criterion follows from the multiplier FOCs.
        x = selected.irfs["x_e"]
        np.testing.assert_allclose(selected.irfs["pi_e"] + .25/.15*(x-x.shift(fill_value=0)),
                                   0, atol=1e-12)


@pytest.mark.parametrize("weight", [.1, .3, .6])
def test_simple_rule_matches_closed_form(weight):
    run = pm.dynare(SOURCE, params={"weight": weight})
    a = 1 - .99*.5
    f = .15/(weight*a)
    variance = .1**2/(1-.5**2)
    loss = variance*(1+weight*f*f)/(a+.15*f)**2
    assert run.osr.optimal_params["feedback"] == pytest.approx(f, rel=2e-6)
    assert run.osr.loss_opt == pytest.approx(loss, rel=1e-10)
    np.testing.assert_allclose(run.stoch_simul.irfs["pi_e"].iloc[0], .1/(a+.15*f), rtol=1e-6)


def test_bound_and_baseline_respect_overrides_without_mutating_rule(tmp_path):
    src = OSR.replace("parameters feedback;", "parameters feedback limit; limit=.7;")
    src = src.replace("optim_weights;", "steady; check; stoch_simul(order=1,irf=3) pi; optim_weights;")
    src = src.replace("osr(order", "osr_params_bounds; feedback, 0, limit; end; osr(opt_algo=1,order")
    model = pm.load(_path(tmp_path, src), params={"limit": .8})
    run = model.run()
    assert run.commands_executed == ("steady", "check", "stoch_simul", "osr")
    assert run.osr.optimal_params["feedback"] == pytest.approx(.8, abs=1e-6)
    assert run.invocations[-1].effective_options["optimizer"] == "SLSQP"
    assert model.spec.parameter_values["feedback"] == .25
    assert run.invocations[2].selected_result.variable_names == ("pi",)
    assert run.invocations[2].result.irfs["pi_e"].iloc[0] != run.stoch_simul.irfs["pi_e"].iloc[0]


def test_replay_and_loaded_models_preserve_overrides():
    m = load_mod(RAMSEY, params={"bet": .95}, command_mode="ordered")
    run = m.execute_mod_commands(ordered=True)
    assert run.ramsey.planner_discount == .95
    alternate = pm.load(SOURCE, defines={"RAMSEY": 1}, params={"bet": .95})
    np.testing.assert_allclose(run.stoch_simul.irfs["pi_e"], alternate.run().stoch_simul.irfs["pi_e"])
    assert alternate.solve().is_determinate
    with pytest.raises(ValueError, match="first-order"):
        alternate.solve(order=2)
    with pytest.raises(ValueError, match="covariance"):
        pm.dynare(SOURCE, sigma=.1)


@pytest.mark.parametrize("source,key,value", [
    (OSR, "osr_params feedback;", "osr_params absent;"),
    (OSR, "osr_params feedback;", "osr_params feedback feedback;"),
    (OSR, "osr_params feedback;", ""),
    (OSR, "pi 1;", "pi 1; pi 2;"),
    (OSR, "pi 1;", "pi, x .1;"),
    (OSR, "pi 1;", "pi pi;"),
    (OSR, "pi 1;", "pi feedback;"),
    (OSR, "osr(order=1", "osr(order=2"),
    (OSR, "osr(order=1", "osr(opt_algo=9,order=1"),
    (OSR, "osr(order=1", "osr_params_bounds; feedback, 0, 1; end; osr(order=1"),
    (OSR, "osr(order=1", "osr_params_bounds; weight, 0, 1; end; osr(opt_algo=1,order=1"),
    (OSR, "nograph) pi x;", "nograph) pi x; stoch_simul(order=1);"),
    (RAMSEY, "pi^2", "log(pi)"),
    (RAMSEY, "pi^2", "pi(+1)^2"),
    (RAMSEY, "pi^2", "pi^3"),
    (RAMSEY, "rho*u(-1)", "rho*u(-1)^2"),
    (RAMSEY, "planner_discount=bet", "planner_discount=missing"),
    (RAMSEY, "planner_discount=bet", "planner_discount=1.1"),
    (RAMSEY, "stoch_simul(order=1", "stoch_simul(order=2"),
    (RAMSEY, "planner_objective", "initval; x=1; end; planner_objective"),
])
def test_unsupported_policy_fails_before_solve(source, key, value):
    assert key in source
    edited = source.replace(key, value)
    report = inspect_mod(edited, ordered=True)
    assert report.exit_code and any(issue.location for issue in report.issues)
    with pytest.raises(ModCompatibilityError):
        load_mod(edited, command_mode="ordered")


def test_invalid_numerical_conditions_are_not_accepted(tmp_path):
    with pytest.raises(ValueError, match="concave"):
        pm.dynare(SOURCE, params={"weight": -1.}, defines={"RAMSEY": 1})
    with pytest.raises(ValueError, match="vanish at zero"):
        pm.dynare(_path(tmp_path, RAMSEY.replace("u = rho", "u = .7 + rho")))
    with pytest.raises(ModExecutionError, match="weights") as exc:
        pm.dynare(SOURCE, params={"weight": -1.})
    assert exc.value.results.invocations[-1].status == "failed"


@pytest.mark.parametrize("switch", [0, 1])
def test_policy_command_exports(switch, tmp_path):
    assert run_cli(["execute", str(SOURCE), f"-DRAMSEY={switch}",
                    "--outdir", str(tmp_path), "--quiet"]) == 0
    frame = pd.read_csv(tmp_path / "irfs.csv", index_col=0)
    assert list(frame) == ["pi_e", "x_e"]
    if switch:
        assert (tmp_path / "invocation_0_planner_foc.csv").is_file()
    else:
        assert (tmp_path / "invocation_0_osr_parameters.csv").is_file()
        assert (tmp_path / "invocation_0_osr_variances.csv").is_file()


def test_constrained_search_handles_small_innovations(tmp_path):
    src = OSR.replace("stderr .1", "stderr .00001")
    src = src.replace("osr(order", "osr_params_bounds; feedback, 0, 1.5; end; osr(opt_algo=1,order")
    run = pm.dynare(_path(tmp_path, src))
    assert run.osr.optimal_params["feedback"] == pytest.approx(.15/(.25*(1-.99*.5)), rel=1e-5)
    assert 0 < run.osr.loss_opt < 1e-9

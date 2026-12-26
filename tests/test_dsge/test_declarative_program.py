"""End-to-end DSGE programs. Official survey/series inputs are never fabricated."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dsge import (
    ModCompatibilityError, ModExecutionError, inspect_mod, load_mod, read_mod,
)
from puremacro.dsge.cli import run_cli
from puremacro.dsge.sw07_data import load_sw07_data

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
MODEL = ROOT / "puremacro/dsge/_references/nk_policy.mod"
BASE = """var y; varexo e; parameters rho level mu; rho=.5; level=2;
model; #scale=1-rho; #offset=level*scale; [name='Income'] y=mu+rho*y(-1)+e; end;
steady_state_model; mu=offset; y=level; end;
initval; y=scale; end;
"""


@pytest.mark.parametrize("loader", ["file", "linear", "read"])
def test_same_equations_as_dynare_72(loader):
    """Compare against the separate Dynare run, retaining complex pairs and levels."""
    ref = FIXTURES / "dynare_irf"
    irf = json.loads((ref / "nk_policy.json").read_text())
    control = json.loads((ref / "nk_policy_check.json").read_text())
    assert irf["source_sha256"] == control["source_sha256"] == sha256(MODEL.read_bytes()).hexdigest()
    assert irf["dynare_version"] == control["dynare_version"] == "7.2"
    if loader == "file":
        model = pm.load(MODEL)
        result = model.run()
        assert model.structure() == result.model_info
    elif loader == "linear":
        result = load_mod(MODEL, command_mode="ordered").execute_mod_commands(ordered=True)
    else:
        result = read_mod(MODEL).execute_mod_commands()
    assert result.commands_executed == (
        "model_info", "steady", "resid", "check", "model_diagnostics", "stoch_simul",
    )
    assert result.model_info.blocks == (("demand",), ("gap", "inflation", "rate"))
    assert result.steady.to_dict() == pytest.approx(irf["steady_state"])
    assert result.resid.index.tolist() == ["Demand", "IS", "Phillips", "Taylor rule"]
    assert result.resid.abs().max() < 1e-13
    assert result.model_diagnostics.static_rank == 4 and result.model_diagnostics.passed
    assert result.check.is_determinate and result.check.n_explosive == result.check.n_forward == 2
    expected = np.array(control["real"]) + 1j * np.array(control["imag"])
    # Order by imaginary component to allow for roundoff in real parts.
    actual = result.check.eigenvalues
    np.testing.assert_allclose(actual[actual.imag.argsort()], expected[expected.imag.argsort()],
                               rtol=0, atol=1e-12)
    for entry in result.invocations:
        assert entry.effective_options["input_state"]["parameters"] == pytest.approx(control["parameters"])
    assert result.stoch_simul.simulated_moments is None
    for variable, response in irf["irfs"].items():
        series = result.stoch_simul.irfs[variable + "_eps"]
        np.testing.assert_allclose(series.loc[0:7], response, rtol=0, atol=1e-13)


def test_parity_cli_with_ordered_checks(capsys):
    assert run_cli(["parity", str(MODEL), "--reference",
                    str(FIXTURES / "dynare_irf/nk_policy.json"), "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["max_abs_error"] < 1e-13


@pytest.mark.parametrize("solved", [True, False])
def test_levels_before_after_recalibration_and_option_lifetime(solved):
    source = BASE + """
    resid; steady(tolf=1e-9); resid(non_zero); check(qz_criterium=1.01);
    level=4;
    resid; steady; check; model_diagnostics;
    shocks; var e; stderr mu; end;
    stoch_simul(order=1,irf=2) y;
    """
    model = load_mod(source, command_mode="ordered") if solved else read_mod(source)
    out = model.execute_mod_commands(ordered=True)
    before, steady, after, roots, updated, _, _, _, _ = out.invocations
    assert before.result["Income"] == -.75 and steady.result["y"] == 2
    assert after.selected_result.empty and after.result["Income"] == 0
    assert updated.selected_result["Income"] == -1.75
    assert roots.result.qz_criterium == 1.01 and out.check.qz_criterium == 1.000001
    assert out.steady["y"] == 4 and out.resid["Income"] == -1.75
    assert out.stoch_simul.irfs["y_e"].iloc[0] == pytest.approx(2.)
    assert before.input_fingerprint != updated.input_fingerprint
    again = model.execute_mod_commands(ordered=True)
    assert again.invocations[0].input_fingerprint == before.input_fingerprint


def test_terminal_point_and_nonzero_exogenous_levels():
    result = read_mod(BASE + """
        steady; endval; e=1; end; resid; steady; check; resid;
    """).execute_mod_commands()
    assert result.invocations[1].result["Income"] == pytest.approx(-1)
    assert result.steady["y"] == pytest.approx(4)
    assert result.resid.abs().max() < 1e-10
    assert result.check.eigenvalues[0] == pytest.approx(.5)


@pytest.mark.parametrize("calibrated", [False, True])
def test_explicit_covariance_survives_checks_and_recalibration(calibrated):
    source = BASE if calibrated else BASE.replace("mu=offset; y=level;", "y=level;").replace(
        "level=2;", "level=2; mu=1;"
    )
    source += """
        steady; check; shocks; var e; stderr .1; end;
        stoch_simul(order=1,irf=2); rho=.3; steady; check; stoch_simul(order=1,irf=2);
    """
    model = load_mod(source, command_mode="ordered", shock_cov=np.array([[.04]]))
    out = model.execute_mod_commands(ordered=True)
    for item in (out.invocations[2], out.invocations[-1]):
        assert item.result.irfs["y_e"].iloc[0] == pytest.approx(.2)
        assert item.effective_options["input_state"]["covariance"] == [[.04]]


@pytest.mark.parametrize("tail,code", [
    ("check(qz_criterium=-1);", "UNSUPPORTED_OPTION_VALUE"),
    ("check(qz_criterium=1e999);", "UNSUPPORTED_OPTION_VALUE"),
    ("check(qz_criterium=rho);", "UNSUPPORTED_OPTION_VALUE"),
    ("resid(non_zero=2);", "UNSUPPORTED_OPTION_VALUE"),
    ("model_info(block_unknown);", "UNSUPPORTED_OPTION"),
    ("model_info(block_dynamic,block_static);", "CONFLICTING_OPTIONS"),
    ("model_diagnostics(verbose);", "UNSUPPORTED_OPTION"),
    ("steady y;", "UNSUPPORTED_VARIABLE_SELECTION"),
    ("resid y;", "UNSUPPORTED_VARIABLE_SELECTION"),
    ("mu=3;", "COMPUTED_PARAMETER_ASSIGNMENT"),
    ("shocks; var e; periods 1; values 1; end;", "ANTICIPATED_SHOCKS_UNSUPPORTED"),
])
def test_incompatible_tail_prevents_earlier_solve(tail, code, monkeypatch):
    source = BASE + "steady; " + tail
    report = inspect_mod(source, ordered=True)
    assert code in {i.code for i in report.issues}
    model = read_mod(source)
    monkeypatch.setattr(type(model), "steady", lambda *a, **kw: pytest.fail("unexpected solve"))
    with pytest.raises(ModCompatibilityError):
        model.execute_mod_commands()


def test_calibration_dependency_findings_and_contextual_words():
    assert inspect_mod(BASE, ordered=True).exit_code == 0
    bad = BASE.replace("mu=offset; y=level;", "y=mu; mu=offset;")
    assert "CALIBRATION_ORDER" in {i.code for i in inspect_mod(bad, ordered=True).issues}
    bad = BASE.replace("#scale=1-rho;", "#scale=y(-1);")
    assert "DYNAMIC_CALIBRATION_LOCAL" in {i.code for i in inspect_mod(bad, ordered=True).issues}
    names = """var resid; parameters check; check=.6;
        model; resid=check*resid(-1); end; steady; check; resid;"""
    result = read_mod(names).execute_mod_commands()
    assert result.commands_executed == ("steady", "check", "resid")
    assert result.check.eigenvalues[0] == pytest.approx(.6)
    assert "COMMAND_NOT_EXECUTED" in {i.code for i in inspect_mod(names).issues}


def test_paired_systems_require_a_separate_static_model():
    report = inspect_mod("var y; model; [static] y=2; [dynamic] y=y(-1); end; steady;", ordered=True)
    assert report.exit_code == 0
    assert read_mod("var y; model; [static] y=2; [dynamic] y=y(-1); end; steady;").steady() == {"y": 2}


def test_failed_policy_preserves_the_correct_diagnosis_and_exports(tmp_path):
    bad = tmp_path / "loose.mod"
    bad.write_text(MODEL.read_text().replace("phi = 1.5;", "phi = .75;"))
    with pytest.raises(ModExecutionError) as err:
        pm.load(bad).run()
    partial = err.value.results
    assert partial.invocations[-1].command == "stoch_simul"
    assert partial.invocations[-1].status == "failed"
    assert not partial.check.is_determinate and partial.check.n_explosive == 1
    assert "indeterminacy" in partial.check.bk_status
    assert run_cli(["execute", str(bad), "--outdir", str(tmp_path)]) == 3
    structure = json.loads((tmp_path / "invocation_0_model_info.json").read_text())
    assert structure["structural_rank"] == 4
    assert "indeterminacy" in (tmp_path / "invocation_3_check.txt").read_text()
    assert len(pd.read_csv(tmp_path / "invocation_3_check.csv")) == 3
    assert not (tmp_path / "irfs.csv").exists()


def test_cached_source_and_changed_files(tmp_path):
    child = tmp_path / "inner.mod"
    master = tmp_path / "study.mod"
    child.write_text(BASE + "model_info; steady; check;")
    master.write_text('@#include "inner.mod"\n')
    cached = load_mod(master, command_mode="ordered")
    loaded = pm.load(master)
    child.write_text("not the same program;")
    result = cached.execute_mod_commands(ordered=True)
    assert result.model_info.equations[0].source == str(child)
    for method in [loaded.structure, loaded.run]:
        with pytest.raises(ValueError, match="changed since load"):
            method()


def test_checks_before_terminal_estimation_use_observed_sample():
    text = (FIXTURES / "dynare_inflation_ml/inflation.mod").read_text().replace("mode_compute=8", "mode_compute=0")
    source = text.replace("varobs infl;", "steady; check; varobs infl;")
    data = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
    baseline = load_mod(text, command_mode="ordered").execute_mod_commands(ordered=True, data=data)
    for model in (read_mod(source), load_mod(source, command_mode="ordered")):
        result = model.execute_mod_commands(ordered=True, data=data)
        assert result.commands_executed == ("steady", "check", "estimation")
        assert result.estimation is result.invocations[-1].result
        pd.testing.assert_series_equal(result.estimation.log_scores, baseline.estimation.log_scores)
    with pytest.raises(ModCompatibilityError):
        read_mod(source + "resid;").execute_mod_commands(data=data)

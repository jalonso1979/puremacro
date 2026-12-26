"""Information timing, output commands and the Python-only .mod entry point."""
from __future__ import annotations

from importlib.resources import files
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.dsge import inspect_mod
from puremacro.dsge.cli import run_cli

ROOT = Path(str(files("puremacro.dsge").joinpath("_references")))
SOURCE = ROOT / "dividend_news.mod"
TEXT = SOURCE.read_text(encoding="utf-8")
SETUP = "perfect_foresight_with_expectation_errors_setup"
SOLVE = "perfect_foresight_with_expectation_errors_solver"


def source(tmp_path, text):
    p = tmp_path/"firm.mod"
    p.write_text(text, encoding="utf-8")
    return p


def no_host(*args, **kwargs):
    raise AssertionError("native model evaluation invoked an external process")


def test_no_host_and_unexpected_news(monkeypatch):
    monkeypatch.setattr(subprocess, "run", no_host)
    monkeypatch.setattr(subprocess, "Popen", no_host)
    baseline = pm.dynare(SOURCE, defines={"NO_REVISIONS": 1}).perfect_foresight
    study = pm.dynare(SOURCE.with_suffix(""))
    assert study.commands_executed == ("steady", "check", SETUP, SOLVE, "rplot")
    assert study.check.is_determinate
    solution = study.perfect_foresight
    assert tuple(solution.plans) == (1, 3, 6)
    pd.testing.assert_frame_equal(baseline.path, solution.plans[1])
    pd.testing.assert_frame_equal(solution.path.loc[:2], baseline.path.loc[:2])
    np.testing.assert_allclose(solution.forecast_errors.loc[[3, 6], "q"],
                               [.3*.9**2, 1-.4*.9**2], rtol=0, atol=1.e-10)
    np.testing.assert_allclose(solution.forecast_errors.drop([3, 6]), 0., atol=1.e-12)
    np.testing.assert_allclose(solution.terminal_levels.q, [10, 10, 11], atol=1.e-10)
    np.testing.assert_allclose(solution.path.k,
                               .6*solution.path.k.shift(fill_value=10.) + .4*solution.path.q,
                               atol=1e-12, rtol=0.)
    expected = solution.expected_next.q
    realized_d = np.array([1.]*4 + [1.5] + [1.1]*7)
    np.testing.assert_allclose(solution.path.q, realized_d + .9*expected, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(study.invocations[-1].result, solution.path)
    assert pm.dynare(ROOT / "two_floors.mod").converged


def test_cli_writes_all_conditional_paths(tmp_path):
    assert run_cli(["execute", str(SOURCE), "--outdir", str(tmp_path), "--quiet"]) == 0
    original = pm.dynare(SOURCE).perfect_foresight
    frame = pd.read_csv(tmp_path/"invocation_3_plans.csv", index_col=["learnt_in", "t"])
    for origin, plan in original.plans.items():
        np.testing.assert_allclose(frame.loc[origin], plan, atol=1.e-13)
    assert (tmp_path/"invocation_4_rplot.png").read_bytes().startswith(b"\x89PNG")
    errors = pd.read_csv(tmp_path/"invocation_3_forecast_errors.csv", index_col="t")
    np.testing.assert_allclose(errors, original.forecast_errors)


def test_relative_updates_read_previous_information_set(tmp_path):
    changed = TEXT.replace("shocks(learnt_in=3);",
        "endval(learnt_in=3); d=1.1; end;\nshocks(learnt_in=3);").replace(
        "d = 1.1;", "d *= 2;")
    solved = pm.dynare(source(tmp_path, changed)).perfect_foresight
    np.testing.assert_allclose(solved.terminal_levels.q, [10, 11, 22])
    assert solved.exogenous_plans[3].loc[5,"d"] == pytest.approx(1.5)
    assert solved.exogenous_plans[3].loc[8,"d"] == pytest.approx(1.1)


def test_overwrite_ranges_announcement_and_overrides(tmp_path):
    text = TEXT.replace("endval(learnt_in=6);", """
        shocks(learnt_in=3, overwrite);
            var d; periods 4:6, 8; multiply 2, (1+beta);
        end;
        endval(learnt_in=6);""")
    answer = pm.dynare(source(tmp_path,text), params={"beta":.8}).perfect_foresight
    np.testing.assert_allclose(answer.exogenous_plans[3].loc[4:6,"d"], [2,2.4,2])
    assert answer.exogenous_plans[3].loc[8,"d"] == pytest.approx(1.4*1.8)
    assert answer.terminal_levels.loc[6,"q"] == pytest.approx(5.5)


@pytest.mark.parametrize(("key","value"), [
    ("periods=12", "periods=500000000"), ("learnt_in=3","learnt_in=0"), ("learnt_in=3","learnt_in=1.5"),
    ("learnt_in=3","learnt_in=6"), ("periods 5;", "periods 13;"),
    ("add .3;", "values q;"), ("add .3;", "add;"),
    ("add .3;", "add (.3*undeclared);"), ("d = 1.1;", "k=7;"),
    ("rplot q k;", "rplot z;"), ("rplot q k;", "rplot q q;"),
    (SOLVE+";", "perfect_foresight_solver;"),
    (SETUP+"(periods=12);", ""),
    (SOLVE+";", "rho=.7; "+SOLVE+";"),
    ("periods=12", "periods=12,constant_simulation_length"),
    ("learnt_in=3", "learnt_in=1"),
])
def test_inspection_fails_before_any_partial_execution(tmp_path, key, value):
    assert key in TEXT
    path = source(tmp_path, TEXT.replace(key, value))
    assert inspect_mod(path, ordered=True).exit_code
    with pytest.raises((ValueError, RuntimeError)):
        pm.dynare(path)


def test_standalone_tex_output_and_workspace_calibration(tmp_path):
    path = source(tmp_path, """
        var y; varexo e;
        parameters a; a=.8; size=.15;
        model; y=(1-a)*y(-1)+e; end;
        shocks; var e; stderr size; end;
        write_latex_static_model;
        write_latex_dynamic_model;
        stoch_simul(order=1,irf=4,nograph);
    """)
    run = pm.dynare(path)
    static, dynamic, _ = run.invocations
    assert "t-1" in dynamic.result and "t-1" not in static.result
    assert r"\left(1 - {a}\right)" in dynamic.result
    np.testing.assert_allclose(run.stoch_simul.irfs["y_e"].iloc[:2], [.15,.03])
    assert run_cli(["execute",str(path),"--outdir",str(tmp_path),"--quiet"]) == 0
    assert (tmp_path/"invocation_1_write_latex_dynamic_model.tex").read_text() == dynamic.result


def test_date_one_preserves_previously_announced_dividends(tmp_path):
    text = TEXT.replace("learnt_in=6", "learnt_in=1").replace(
        "shocks(learnt_in=3)", "shocks(overwrite,learnt_in=3)")
    solution = pm.dynare(source(tmp_path, text)).perfect_foresight
    np.testing.assert_allclose(solution.exogenous_plans[1].loc[[1,5,8],"d"], [1.1,1.2,1.4])
    np.testing.assert_allclose(solution.exogenous_plans[3].loc[[5,8],"d"], [1.5,1.4])


def test_news_is_not_accepted_as_an_ordinary_program(tmp_path):
    path = source(tmp_path, TEXT.replace("_with_expectation_errors",""))
    assert "NEWS_REQUIRES_SETUP" in {x.code for x in inspect_mod(path,ordered=True).issues}
    with pytest.raises(ValueError, match="requires a .mod"):
        pm.dynare(tmp_path/"wrong.pm")


def test_untrusted_scripts_have_no_host_fallback(monkeypatch, tmp_path):
    path = source(tmp_path, TEXT + "\nverbatim; system('echo test'); end;")
    monkeypatch.setattr(subprocess, "Popen", no_host)
    with pytest.raises((ValueError, RuntimeError)):
        pm.dynare(path)


@pytest.mark.parametrize("bad", ["add log(.2,.3);", "multiply gamma(3);", "add (foo(.5));"])
def test_revision_arithmetic_is_inspected(tmp_path, bad):
    assert inspect_mod(source(tmp_path, TEXT.replace("add .3;", bad)), ordered=True).exit_code


def test_revisions_freeze_inputs_and_propagate_terminal_state(tmp_path):
    text = TEXT.replace("add .3;", "add (rho);").replace(SETUP, "rho=.2; steady; "+SETUP)
    study = pm.dynare(source(tmp_path, text+"\nsteady;"))
    solved = study.perfect_foresight
    assert solved.exogenous_plans[3].loc[5, "d"] == pytest.approx(1.8)
    assert study.endval["d"] == pytest.approx(1.1)
    assert study.invocations[-1].result["q"] == pytest.approx(11.)


def test_history_allowed_before_later_permanent_revision(tmp_path):
    text = TEXT.replace("shocks;", "histval; k(0)=2; end; shocks;")
    solution = pm.dynare(source(tmp_path, text)).perfect_foresight
    assert solution.path.loc[1,"k"] == pytest.approx(1.2 + .4*solution.path.loc[1,"q"])


def test_incomplete_or_contradictory_conditional_program(tmp_path):
    for text in [TEXT.split(SOLVE)[0], TEXT+SETUP+"(periods=12); "+SOLVE+";"]:
        assert inspect_mod(source(tmp_path, text), ordered=True).exit_code
    with pytest.raises((ValueError, RuntimeError), match="invalid steady_state_model"):
        pm.dynare(source(tmp_path, TEXT.replace("q = d/", "q = 1/")))

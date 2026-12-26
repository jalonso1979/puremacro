"""Public port diagnostics and first-order empirical minimum distance."""
from pathlib import Path
from importlib.resources import files
import json
import subprocess

import numpy as np
import pytest
import puremacro as pm
from puremacro.dsge import load_sw07_data, ModExecutionError
from puremacro.dsge.cli import run_cli

ROOT = Path(str(files("puremacro.dsge").joinpath("_references")))
MODEL = ROOT / "fiscal_responses.mod"
TEXT = MODEL.read_text(encoding="utf-8")


def test_inspection_distinguishes_missing_inputs_and_unsupported_files(tmp_path, monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError("inspection invoked an external process or solver")

    obs = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
    from puremacro.dsge.model import NonlinearModel
    from puremacro.dsge.occbin_mod import OccBinMod
    monkeypatch.setattr(NonlinearModel, "solve", forbidden)
    monkeypatch.setattr(OccBinMod, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    inspect = pm.dynare.inspect
    signal = ROOT/"price_signal"
    assert inspect(signal).compatibility()["status"] == "input required"
    assert "DATA_REQUIRED" in inspect(signal).suggestions()[0]
    ready = inspect(signal, data=obs)
    assert not ready.suggestions() and ready.compatibility()["status"] == "clear"
    assert json.loads(ready.to_json())["exit_code"] == 0
    occ = ROOT/"irreversible_growth.mod"
    assert inspect(occ).compatibility()["entry_point"] == "occbin"
    assert inspect(occ, defines={"LATER": 1}).declarations["surprises"] == 2
    assert inspect(occ, data=obs).exit_code == 1
    bad = tmp_path/"invalid.mod"
    bad.write_text(occ.read_text().replace("simul_periods=60", "simul_periods=0"))
    assert inspect(bad).compatibility()["status"] == "incomplete"
    assert "OCCBIN_INPUT" in inspect(bad).suggestions()[0]
    with pytest.raises(ValueError, match="requires a .mod"):
        inspect(tmp_path/"untitled.pm")
    bad.write_text('var y; model; y=.5*y(-1); end;\n@#include "cmd.inc"\n')
    (tmp_path/"cmd.inc").write_text("stoch_simul(order=1, notimplemented=1);")
    r = inspect(bad)
    assert r.compatibility()["status"] == "blocked"
    assert "cmd.inc:1" in r.suggestions()[0] and "notimplemented" in r.suggestions()[0]


def test_empirical_fit_and_independent_dynamic_recursion(tmp_path):
    assert pm.dynare.inspect(MODEL).exit_code == 0
    study = pm.dynare(MODEL)
    result = study.method_of_moments
    assert study.commands_executed == ("steady", "check", "method_of_moments")
    assert result.jacobian_rank == 4 and not result.active_bounds
    assert result.initial_objective > 200 and result.objective == pytest.approx(7.8121421, abs=2e-6)
    assert "47 targets" in result.summary()
    p = result.parameters
    # Dynare 7.2, tools/reference_validation/compare_dynare_matching.py
    np.testing.assert_allclose(p, [.96549656, .11119793, .13946289, .54920514], atol=2e-5, rtol=0)
    g, lag, y = 0., 0., 0.
    for t in range(1, 25):
        g, lag = (p.slow+p.fast)*g - p.fast*p.slow*lag + (t == 1), g
        y = p.carry*y + p.multiplier*g
        for row in result.targets[result.targets.period == t].itertuples():
            assert row.model == pytest.approx(g if row.variable == "spend" else y, abs=2e-8)
    assert result.targets.weighted_squared_error.sum() == pytest.approx(result.objective)
    assert run_cli(["execute", str(MODEL), "--outdir", str(tmp_path), "--quiet"]) == 0
    assert len((tmp_path/"invocation_2_targets.csv").read_text().splitlines()) == 48
    assert (tmp_path/"invocation_2_parameters.csv").is_file()


def test_period_ranges_and_default_weights(tmp_path):
    path = tmp_path/"small.mod"
    path.write_text("""
        var x; varexo e; parameters a; a=.7;
        model(linear); x=a*x(-1)+e; end;
        shocks; var e; stderr 1; end;
        varobs x;
        estimated_params; a, .6, .01, .99; end;
        matched_irfs;
            varexo e; var x; periods 2:3, 4; values .5, (.25); weights 2, 1;
            var x; varexo e; periods 5; values .125;
        end;
        method_of_moments(mom_method=IRF_MATCHING, order=1);
    """)
    r = pm.dynare(path).method_of_moments
    np.testing.assert_array_equal(r.targets.empirical, [.5, .5, .25, .125])
    np.testing.assert_array_equal(r.targets.weight, [2, 2, 1, 1])
    np.testing.assert_allclose(r.targets.model, r.parameters.a ** np.arange(1,5))


@pytest.mark.parametrize("a,b", [
    ("order=1", "order=1, var_list=spend"),
    ("order=1);", "order=1); shocks; var fiscal; stderr 2; end;"),
    ("order=1);", "order=1); initval; output=1; end;"),
    ("order=1", "order=2"), ("irf_matching, order", "GMM, order"),
    ("order=1", "order=1, mode_compute=6"), ("slow, .85, .55", "slow, .85, .85"),
    ("varobs spend output", "varobs output"), ("varexo fiscal; periods", "varexo miss; periods"),
    ("362.289483205605", "-1"), ("362.289483205605", "2, 1"),
    ("periods 2, 3", "periods 2, 2"), ("periods 2, 3", "periods 0, 3"),
    ("periods 2, 3", "periods 1:1000000000, 3"),
    ("method_of_moments(mom_method=irf_matching, order=1);", ""),
    ("matched_irfs;", "matched_irfs(overwrite);"), ("order=1);","order=1); check;"),
    ("0.208070478344545", "(some_function(12))"),
])
def test_bad_irf_requests_stop_before_solving(tmp_path, monkeypatch, a, b):
    from puremacro.dsge.model import NonlinearModel
    def forbidden(*args, **kw):
        pytest.fail("solved unsupported program")
    monkeypatch.setattr(NonlinearModel, "solve", forbidden)
    path = tmp_path/"invalid.mod"
    assert a in TEXT
    path.write_text(TEXT.replace(a, b))
    r = pm.dynare.inspect(path)
    assert r.exit_code and r.suggestions()
    with pytest.raises(ValueError):
        pm.dynare(path)


# Analytical identification checks. The empirical example is tested above.
AR = """
var x; varexo e; parameters a; a=.7;
model; x=a*x(-1)+e; end;
shocks; var e; stderr 1; end;
varobs x;
steady;
estimated_params; a, .6, .01, .99; end;
matched_irfs; var x; varexo e; periods 2; values .35; weights 1; end;
method_of_moments(mom_method=irf_matching, order=1); // final command
"""


@pytest.mark.parametrize("stderr,weight,estimate", [("a", "1", .5), ("1", "1e-20", .35)])
def test_irf_fixed_calibration_and_weight_rescaling(tmp_path, stderr, weight, estimate):
    path = tmp_path / "scale.mod"
    path.write_text(AR.replace("stderr 1", "stderr " + stderr).replace("weights 1", "weights " + weight))
    fit = pm.dynare(path).method_of_moments
    assert fit.parameters.a == pytest.approx(estimate)
    sd = .7 if stderr == "a" else 1.
    assert fit.initial_objective / float(weight) == pytest.approx((.6 * sd - .35)**2)


def test_irf_product_cannot_identify_two_parameters(tmp_path):
    path = tmp_path / "product.mod"
    path.write_text(AR.replace("parameters a;", "parameters a b; b=.6;")
                    .replace("x=a*x", "x=a*b*x").replace("a, .6, .01, .99;", "a,.3,.01,.8; b,.6,.01,.8;")
                    .replace("periods 2; values .35;", "periods 2,3,4; values .35,.1225,.042875;"))
    with pytest.raises(ModExecutionError, match="rank-deficient"):
        pm.dynare(path)


def test_irf_nonzero_reference_requires_recentering(tmp_path):
    path = tmp_path / "center.mod"
    path.write_text(AR.replace("+e;", "+e+e*x(-1);").replace("steady;", "initval; x=0; e=.1; end; steady;"))
    with pytest.raises(ModExecutionError, match="zero exogenous"):
        pm.dynare(path)

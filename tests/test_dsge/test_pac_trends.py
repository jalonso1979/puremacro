"""Checks for tagged PAC trend components using formulas and observed US series."""
from pathlib import Path
import os

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro.datasets import load_macro_quarterly
from puremacro.dsge import read_pac
from puremacro.dsge._mod_execution import ModCompatibilityError
from puremacro.dsge._pac import run_pac
from puremacro.dsge.inspection import inspect_mod


TREND = """
var z t x;
varexo e w u;
parameters a p k b m;
a=-.3; p=.4; k=.2; b=.8; m=.65;
trend_component_model(model_name=forecast, eqtags=['dx','permanent'], targets=['permanent']);
pac_model(model_name=invest, auxiliary_model_name=forecast, discount=b);
model;
  [name='permanent'] t = t(-1) + w;
  [name='dx'] diff(x) = a*(x(-1)-t(-1)) + p*diff(x(-1)) + u;
  [name='change'] diff(z) = m*(k*(x(-1)-z(-1)) + pac_expectation(invest)) + (1-m)*e;
end;
shocks; var e; stderr .1; var w=1; var u=.01; end;
pac.initialize('invest');
pac.update.expectation('invest');
"""
PURE = TREND.replace("m*(k*", "k*").replace("invest)) + (1-m)*e", "invest) + e")


def _h(k):
    # Δx_t = -.3(x_{t-1}-t_{t-1}) + .4 Δx_{t-1} + u_t.
    h = np.array([[1.1, .3, -.4, 0.], [0., 1., 0., 0.],
                  [1., 0., 0., 0.], [0., 1., 0., 0.]])
    # No PAC AR coefficients. Sum the discounted forecasts one by one.
    powers = np.array([np.linalg.matrix_power(h, j+1)[0] for j in range(400)])
    return h, k * ((.8*(1-k))**np.arange(400) @ powers)


def test_trend_forecasts_use_tag_order_and_transitions_use_declared_order():
    result = run_pac(TREND + "pac.print('invest','change');")
    assert result.commands_executed == ("pac.initialize", "pac.update.expectation", "pac.print")
    matrix, update, output = result.invocations
    sol = update.result
    assert list(matrix.result) == ["x(-1)", "t(-1)", "x(-2)", "t(-2)"]
    assert list(sol.transition.index) == ["z", "t", "x"]
    h, weights = _h(.2)
    np.testing.assert_allclose(matrix.result, h)
    np.testing.assert_allclose(sol.weights, weights[None])
    np.testing.assert_allclose(output.result[sol.weights.columns], sol.weights)
    assert not np.shares_memory(matrix.result.values, sol.companion.values)
    expected = [.87, .65*weights[1], .65*(.2+weights[0]), 0., .65*weights[3], .65*weights[2]]
    np.testing.assert_allclose(sol.transition.loc["z"], expected)
    np.testing.assert_allclose(sol.impact, np.diag([.35, 1., 1.]))
    np.testing.assert_allclose(sol.shock_covariance, np.diag([.01, 1., .01]))
    # The share affects aggregate adjustment rather than the forecast polynomial.
    pure = read_pac(TREND, params={"m": 1})
    pd.testing.assert_frame_equal(pure.weights, sol.weights)
    np.testing.assert_allclose(pure.impact.loc["z"], 0.)
    with pytest.raises(ValueError, match="share"):
        read_pac(TREND, params={"m": 1.01})


def test_trend_companion_in_changes_projects_back_to_levels():
    src = TREND.replace(" t = t(-1)", " diff(t) = diff(t(-1))").replace(
        "diff(x) = a*(x(-1)-t(-1)) + p*diff(x(-1))",
        "diff(diff(x)) = a*(diff(x(-1))-diff(t(-1))) + p*diff(diff(x(-1)))")
    sol = read_pac(src)
    h, weights = _h(.2)
    assert list(sol.weights) == ["diff(x)(-1)", "diff(t)(-1)", "diff(x)(-2)", "diff(t)(-2)"]
    np.testing.assert_allclose(sol.companion, h)
    np.testing.assert_allclose(sol.weights, weights[None])
    np.testing.assert_allclose(sol.transition.loc["x"], [0, .3, 2.1, 0, -.3, -1.5, 0, 0, .4])
    np.testing.assert_allclose(sol.transition.loc["t"], [0, 2, 0, 0, -1, 0, 0, 0, 0])
    w = .65*weights
    np.testing.assert_allclose(sol.transition.loc["z"],
        [.87, w[1], .13+w[0], 0, w[3]-w[1], w[2]-w[0], 0, -w[3], -w[2]])


def test_trend_observed_fit_uses_actual_presample_and_recomputes_weights():
    cmd = PURE + """
    start.k=.35;
    pac.estimate.nls('change',start,observations,1960Q1:2019Q4,'lsqnonlin');
    """
    us = load_macro_quarterly()
    x = np.log(us.real_gdp).diff()
    data = pd.DataFrame({"x": x, "t": x.rolling(8).mean(), "z": np.log(us.real_investment).diff()})
    info = inspect_mod(cmd, ordered=True)
    assert "2 presample quarters" in info.issues[0].reason
    with pytest.raises(ModCompatibilityError, match="DATA_SCHEMA"):
        run_pac(cmd, data=data.loc["1959Q4":])
    with pytest.raises(ModCompatibilityError, match="DATA_SCHEMA"):
        run_pac(cmd, data=data.drop(columns="t"))
    fit = run_pac(cmd, data=data).estimation
    k = fit.estimates["k"]
    _, w = _h(k)
    np.testing.assert_allclose(fit.solution.weights, w[None], atol=1e-13)
    y = data.z.diff() - k*(data.x-data.z).shift()
    for i, key in enumerate(("x", "t", "x", "t")):
        y -= w[i] * data[key].shift(1+i//2)
    np.testing.assert_allclose(fit.residuals, y.loc["1960Q1":"2019Q4"], atol=1e-13)
    assert fit.nobs == 240


def test_trend_growth_innovation_remains_in_transition_and_sample():
    src = PURE.replace("e w u;", "e w u g;").replace("discount=b", "discount=b, growth=g")
    sol = read_pac(src)
    neutral = 1 - .2/(1-(1-.2)*.8)
    assert sol.impact.loc["z", "g"] == pytest.approx(neutral)
    cmd = src + "start.k=.2; pac.estimate.nls('change',start,panel,1960Q1:2019Q4,'fmincon');"
    assert "observed g, t, x, z" in inspect_mod(cmd, ordered=True).issues[0].reason


@pytest.mark.parametrize("bad", [
    TREND.replace(", targets=['permanent']", ""),
    TREND.replace("targets=['permanent']", "targets=['unknown']"),
    TREND.replace("targets=['permanent']", "targets=['permanent','permanent']"),
    TREND.replace("targets=['permanent']", "targets=['dx']"),
    TREND.replace("t = t(-1)", "t = .95*t(-1)"),
    TREND.replace("a*(x(-1)-t(-1))", "a*(x(-1)-t)"),
    TREND.replace("a*(x(-1)-t(-1))", "a*(x(-1)-z(-1))"),
    TREND.replace("p*diff(x(-1))", "p*diff(x)"),
    TREND.replace("p*diff(x(-1))", "p*x(-2)"),
    TREND.replace("p*diff(x(-1))", "p*diff(diff(diff(x(-1))))"),
    TREND.replace("m)*e", "b)*e"),
    TREND.replace("m)*e", "m)*diff(z(-1))"),
    TREND.replace("m)*e", "m)*pac_expectation(invest)"),
    TREND.replace("m)*e", "m)*e + u"),
    TREND.replace("discount=b", "discount=b, growth=p"),
    TREND.replace("discount=b", "discount=b, kind=ll"),
    TREND.replace("k*(x(-1)", "k*(t(-1)"),
    TREND.replace("eqtags=['dx','permanent']", "eqtags=['dx','permanent','change']"),
    TREND.replace("trend_component_model", "var_model"),
])
def test_reject_invalid_trend_equations_and_unsupported_features(bad):
    with pytest.raises(ModCompatibilityError, match="PAC_INPUT"):
        read_pac(bad)


def test_diagnostic_identifies_the_original_row_in_an_included_file(tmp_path):
    child = tmp_path/"equations.inc"
    child.write_text(TREND.replace("t = t(-1)", "t = t(-2)"))
    main = tmp_path/"study.mod"
    main.write_text('@#include "equations.inc"\n')
    issue = pm.dynare.inspect(main).issues[0]
    assert issue.code == "PAC_INPUT" and "random walk" in issue.reason
    assert Path(issue.location.source).resolve() == child.resolve()
    assert issue.location.line == TREND.split("[name='permanent']")[0].count("\n")+1


def test_signed_change_regressor_preserves_the_sign():
    source = TREND.replace("+ p*diff(x(-1))", "- p*diff(x(-1))")
    alternative = read_pac(TREND, params={"p": -.4})
    np.testing.assert_allclose(read_pac(source).transition, alternative.transition)


def test_no_unused_parameter_imputation():
    sol = read_pac(PURE.replace("m=.65;", ""))
    assert "m" not in sol.parameters
    with pytest.raises(ValueError, match="calibration"):
        read_pac(TREND.replace("m=.65;", ""))


def test_trailing_host_program_never_runs_or_claims_full_execution(tmp_path, monkeypatch):
    import subprocess

    def fail(*args, **kwargs):
        pytest.fail("No external process or random series should run")

    monkeypatch.setattr(subprocess, "Popen", fail)
    monkeypatch.setattr(np.random, "default_rng", fail)
    p = tmp_path / "trend.mod"
    p.write_text(TREND + """
    history=dseries(zeros(10,M_.endo_nbr+M_.exo_nbr),2000Q1,vertcat(M_.endo_names,M_.exo_names));
    panel=simul_backward_model(history,500);
    """)
    st = pm.dynare.theoretical(p)
    assert st.route == "pac" and st.solution.inspection.issues[0].code == "PAC_SCRIPT"
    assert st.solution.inspection.issues[0].location.line == TREND.count("\n")+2
    with pytest.raises(ModCompatibilityError, match="PAC_SCRIPT"):
        pm.dynare(p)


@pytest.mark.parametrize("method", ["nls", "iterative_ols"])
def test_simulation_sized_mask_keeps_estimation_in_host_script(method, tmp_path):
    src = TREND + f"""
    history=dseries(zeros(6,M_.endo_nbr+M_.exo_nbr),1992Q1,vertcat(M_.endo_names,M_.exo_names));
    sample=simul_backward_model(history,80);
    start.k=.3;
    start.m=.6;
    obs=sample;
    obs.e=dseries(NaN(sample.nobs,1),1992Q1,'e');
    pac.estimate.{method}('change',start,obs,1994Q1:2008Q4);
    """
    path = tmp_path / "model.mod"
    path.write_text(src)
    sol = pm.dynare.theoretical(path).solution
    pd.testing.assert_frame_equal(sol.transition, read_pac(TREND).transition)
    assert [issue.code for issue in sol.inspection.issues] == ["PAC_SCRIPT"]
    assert sol.inspection.issues[0].location.line == TREND.count("\n")+2
    assert sol.inspection.compatibility()["commands"] == ["pac.initialize", "pac.update.expectation"]
    with pytest.raises(ModCompatibilityError, match="PAC_SCRIPT"):
        pm.dynare(path)

    # The observed-panel form still validates all starts, including the
    # unsupported share parameter, even when a later host expression exists.
    scalar = src.replace("NaN(sample.nobs,1),1992Q1,'e'", "NaN,1992Q1")
    with pytest.raises(ModCompatibilityError, match="PAC_INPUT.*starting parameter"):
        read_pac(scalar + "later = dseries(NaN(4,1),2000Q1);")


def test_command_line_exports_identify_the_structural_scope(tmp_path):
    import json

    from puremacro.dsge.cli import run_cli

    p = tmp_path/"study.mod"
    out = tmp_path/"run"
    p.write_text(TREND + "panel=simul_backward_model(initial,200);")
    args = ["execute", str(p), "--outdir", str(out), "--quiet"]
    assert run_cli(args) != 0
    assert run_cli(args + ["--theoretical"]) == 0
    summary = json.loads((out/"command_summary.json").read_text())
    assert summary["status"] == "structural" and summary["route"] == "pac"
    assert summary["omissions"]
    solution = read_pac(p)
    for name in ["weights", "transition", "companion", "impact", "shock_covariance"]:
        table = pd.read_csv(out/f"{name}.csv", index_col=0)
        assert table.columns.equals(getattr(solution, name).columns)
        np.testing.assert_allclose(table, getattr(solution, name), atol=1e-14)
    for name in ["intercept", "growth_corrections"]:
        series = pd.read_csv(out/f"{name}.csv", index_col=0).iloc[:, 0]
        expected = getattr(solution, name)
        assert series.name == expected.name and series.index.equals(expected.index)
        # A header-only CSV for a model without growth has no inferred numeric dtype.
        np.testing.assert_allclose(series.to_numpy(dtype=float), expected, atol=1e-14)


@pytest.mark.reference
def test_unchanged_dynare_trend_programs():
    folder = os.getenv("DYNARE_72_EXAMPLES")
    if not folder or not (Path(folder).parent/"tests"/"pac").is_dir():
        pytest.skip("Unpack Dynare 7.2 tests/pac beside its examples folder")
    from tools.reference_validation.compare_dynare_pac_trends import CASES, _no_ar_check
    root = Path(folder).parent/"tests"/"pac"
    for rel in CASES:
        src = root/rel
        study = pm.dynare.theoretical(src)
        assert study.solution.companion.shape == (12, 12)
        assert study.solution.inspection.issues[0].code == "PAC_SCRIPT"
        with pytest.raises(ModCompatibilityError, match="PAC_SCRIPT"):
            pm.dynare(src)
        if rel == "trend-component-31/example1.mod":
            _no_ar_check(study.solution)

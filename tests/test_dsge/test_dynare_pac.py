"""Native polynomial adjustment costs. No artificial observations or host runtime."""
import numpy as np
import pandas as pd
import pytest

from puremacro.datasets import load_macro_quarterly
from puremacro.dsge._mod_execution import ModCompatibilityError, ModExecutionError
from puremacro.dsge._pac import read_pac, run_pac
from puremacro.dsge.inspection import inspect_mod


SIMPLE = """
var x z;
varexo u e;
parameters k b r a;
k=.3; b=.95; r=.6; a=.2;
var_model(model_name=forecast, eqtags=['output']);
pac_model(model_name=invest, auxiliary_model_name=forecast, discount=b);
model;
 [name='output'] diff(x) = r*diff(x(-1)) + u;
 [name='adjustment'] diff(z) = k*(x(-1)-z(-1)) + a*diff(z(-1))
                              + pac_expectation(invest) + e;
end;
shocks; var u = .04; var e; stderr .3; corr e,u = -.5; end;
pac.initialize('invest');
pac.update.expectation('invest');
"""

COMPOSITE = """
var z x y v;
varexo u e w;
parameters k b a d p;
k=.25; b=.9; a=.4; d=-.15; p=.5;
var_model(eqtags=['dx','cycle'], model_name=aux);
pac_model(model_name=cost, discount=b, auxiliary_model_name=aux);
pac_target_info(cost);
 target v; auxname_target_nonstationary trend;
 component y; kind ll; auxname stationary;
 component x; growth diff(x(-1)); kind dd; auxname trend_growth;
end;
model;
 [name='cycle'] y = .3*y(-1) + .2*diff(x(-2)) + w;
 [name='dx'] diff(x) = -.1*y(-2) + .4*diff(x(-1)) + u;
 [name='identity'] v = .12 + p*y + .8*x;
 [name='adjustment'] diff(z) = k*(pac_target_nonstationary(cost)-z(-1))
      + a*diff(z(-1)) + d*diff(z(-2)) + pac_expectation(cost) + e;
end;
pac.initialize('cost');
pac.update.expectation('cost');
pac.print('cost', 'adjustment');
"""


def test_first_order_closed_forms_and_timing():
    # With a single error correction k and no AR lags, A(L)=1-(1-k)L.
    src = SIMPLE.replace("+ a*diff(z(-1))", "")
    k, beta, r = .3, .95, .6
    discounted = beta*(1-k)
    dd = k*r/(1-discounted*r)
    sol = read_pac(src)
    np.testing.assert_allclose(sol.weights, [[dd]])
    np.testing.assert_allclose(sol.transition.loc["z"], [k+dd, 1-k, -dd, 0.])
    np.testing.assert_allclose(sol.impact, np.eye(2))
    np.testing.assert_allclose(sol.shock_covariance, [[.04, -.03], [-.03, .09]])
    in_levels = src.replace("diff(x) = r*diff(x(-1))", "x = r*x(-1)")
    dl = read_pac(in_levels.replace("discount=b", "discount=b, kind=dl"))
    ll = read_pac(in_levels.replace("discount=b", "discount=b, kind=ll"))
    np.testing.assert_allclose(dl.weights, [[k*(r-1)/(1-discounted*r)]])
    np.testing.assert_allclose(ll.weights, [[dd*(1-discounted)]])


def test_mixed_target_matches_direct_discounted_sum():
    sol = read_pac(COMPOSITE)
    h = np.array([[.4, 0, 0, -.1], [0, .3, .2, 0], [1, 0, 0, 0], [0, 1, 0, 0]])
    np.testing.assert_allclose(sol.companion, h)
    # Independently expand 1/A(beta*L) by scalar recursion. Forward level
    # coefficients are q_j. Change coefficients sum all the remaining q_j.
    q = np.zeros(400)
    q[0] = 1.
    p = np.array([1, (.25-1-.4)*.9, (.4+.15)*.9**2, -.15*.9**3])
    for i in range(1, q.size):
        q[i] = -sum(p[j]*q[i-j] for j in range(1, min(i, 3)+1))
    tails = np.cumsum(q[::-1])[::-1]
    powers = np.array([np.linalg.matrix_power(h, i+1) for i in range(q.size)])
    scale = .25*p.sum()
    stationary = scale * (q @ powers[:, 1, :])
    change = scale * (tails @ powers[:, 0, :])
    growth = 1-.4+.15-scale*tails.sum()
    np.testing.assert_allclose(sol.weights, [stationary, change], atol=1.e-14)
    np.testing.assert_allclose(sol.growth_corrections, [growth])
    # Only the nonstationary part and the intercept enter error correction.
    assert sol.intercept["z"] == pytest.approx(.25*.12)
    total = .5*stationary + .8*change
    total[0] += .8*growth
    np.testing.assert_allclose(sol.transition.loc["z"],
        [1-.25+.4, .25*.8+total[0], total[1], 0,
         -.4-.15, total[2]-total[0], total[3], 0, .15, -total[2], 0, 0])
    np.testing.assert_allclose(sol.impact.loc["v"], [.8, 0, .5])


def test_intercept_and_growth_neutrality_at_unit_root():
    src = SIMPLE.replace("discount=b", "discount=b, growth=.025").replace(
        "r*diff(x(-1))", ".025*(1-r) + r*diff(x(-1))")
    sol = read_pac(src)
    np.testing.assert_allclose(sol.companion, [[1., 0.], [.01, .6]])
    # Constant growth and zero long-run gap give the same increment in z.
    np.testing.assert_allclose(sol.intercept + sol.transition @ np.array([1, 1, .975, .975]),
                               [1.025, 1.025])


def test_structural_var_and_overrides(tmp_path):
    frag = tmp_path / "model.inc"
    frag.write_text(COMPOSITE.replace("model_name=aux);", "model_name=aux, structural);", 1)
                    .replace(" + w;", " + .2*diff(x) + w;").replace(" + u;", " + .1*y + u;"))
    src = tmp_path / "study.mod"
    src.write_text('@#if ON == 1\n@#include "model.inc"\n@#endif\n')
    run = run_pac(src, defines={"ON": 1}, params={"k": .2})
    assert run.commands_executed == ("pac.initialize", "pac.update.expectation", "pac.print")
    first, second, third = run.invocations
    assert str(frag.resolve()) in second.result.inspection.source_hashes
    assert second.result.parameters["k"] == .2
    g = np.array([[1, -.1], [-.2, 1]])
    np.testing.assert_allclose(g @ first.result.to_numpy()[:2],
                               [[.4, 0, 0, -.1], [0, .3, .2, 0]], atol=1.e-15)
    pd.testing.assert_frame_equal(third.result[second.result.weights.columns], second.result.weights)
    assert third.result.loc["trend_growth", "growth"] == pytest.approx(
        second.result.growth_corrections["trend_growth"])
    first.result.iloc[0, 0] = 99.
    assert second.result.companion.iloc[0, 0] < 1.
    assert second.input_fingerprint != run_pac(src, defines={"ON": 1}).invocations[1].input_fingerprint


def test_preserve_script_diagnostic_and_do_not_run_host(tmp_path):
    marker = tmp_path / "should_never_exist"
    src = SIMPLE + f"initial = dseries(zeros(10, 4), 2000Q1);\n" \
        f"X=simul_backward_model(initial, 500);\nsystem('touch {marker}');"
    sol = read_pac(src)
    assert sol.inspection.issues[0].code == "PAC_SCRIPT"
    assert sol.inspection.issues[0].location.line == SIMPLE.count("\n") + 1
    assert "artificial observations" in sol.inspection.summary()
    with pytest.raises(ModCompatibilityError, match="PAC_SCRIPT"):
        run_pac(src)
    assert not marker.exists()


@pytest.mark.parametrize("bad", [
    SIMPLE.replace("eqtags=['output']", "eqtags=['missing']"),
    SIMPLE.replace("r*diff(x(-1))", "r*diff(x(+1))"),
    SIMPLE.replace("r*diff(x(-1))", "r*x(-1)"),
    SIMPLE.replace("r*diff(x(-1))", "diff(x(-1))^2"),
    SIMPLE.replace("pac_expectation(invest)", "pac_expectation(other)"),
    SIMPLE.replace("x(-1)-z(-1)", "x-z(-1)"),
    SIMPLE.replace("diff(z(-1))", "diff(z(-2))"),
    SIMPLE.replace("pac.initialize('invest');", ""),
    SIMPLE.replace("discount=b", "discount=b,kind=dl"),
    SIMPLE.replace("discount=b", "discount=b,discount=k"),
    SIMPLE.replace("model_name=invest, auxiliary_model_name=forecast", "model_name=invest"),
    COMPOSITE.replace("kind ll;", "kind dd;"),
    COMPOSITE.replace("component y;", "component x;"),
    COMPOSITE.replace(".12 + p*y + .8*x", "p*y + x(-1)"),
    COMPOSITE.replace("pac_target_nonstationary(cost)", "v(-1)"),
    COMPOSITE.replace("auxname stationary", "auxname x"),
])
def test_reject_invalid_structure(bad):
    report = inspect_mod(bad, ordered=True)
    assert report.exit_code and report.issues[0].code == "PAC_INPUT"
    with pytest.raises(ModCompatibilityError):
        read_pac(bad)


def test_compatibility_and_failure_snapshots(monkeypatch):
    from puremacro.dsge._ast import Param

    with monkeypatch.context() as m:
        m.setattr(Param, "eval", lambda *args: pytest.fail("inspection must not calibrate"))
        assert inspect_mod(SIMPLE, ordered=True).exit_code == 0
    with pytest.raises(ModExecutionError, match="discount") as info:
        run_pac(SIMPLE, params={"b": 1.0})
    assert info.value.results.commands_executed == ("pac.initialize",)
    assert info.value.results.invocations[-1].status == "failed"
    with pytest.raises(ValueError, match="converge"):
        read_pac(SIMPLE, params={"r": 8.})
    with pytest.raises(ValueError, match="Unknown"):
        read_pac(SIMPLE, params={"wrong": 1.})
    with pytest.raises(ValueError, match="shock"):
        read_pac(SIMPLE.replace(".3; corr", "-.3; corr"))


def _us():
    observed = load_macro_quarterly()
    return pd.DataFrame({"x": .15*observed.real_gdp, "z": observed.real_investment})


LOG = SIMPLE.replace("diff(x)", "diff(log(x))").replace("x(-1)", "log(x(-1))").replace(
    "diff(z)", "diff(log(z))").replace("z(-1)", "log(z(-1))")


def test_observed_nls_direct_residuals_and_sample():
    data = _us()
    sol = read_pac(LOG)
    initial = {"k": .1, "a": .3}
    result = sol.fit(data, initial=initial, first="1960Q1", last="2019Q4")
    assert result.nobs == 240 and result.evaluations > 1
    k, a = result.estimates
    # Direct scalar formula for dd with one autoregressive lag.
    beta, r = .95, .6
    h = k*r*(1-a*beta**2*r)/(1 + (k-1-a)*beta*r + a*beta**2*r**2)
    x, z = np.log(data.x), np.log(data.z)
    actual = z.diff() - k*(x-z).shift() - a*z.diff().shift() - h*x.diff().shift()
    np.testing.assert_allclose(result.residuals, actual.loc["1960Q1":"2019Q4"], atol=1.e-13)
    assert result.ssr == pytest.approx(float((result.residuals**2).sum()))
    assert result.standard_errors.gt(0).all()
    assert result.solution.parameters["k"] == k and sol.parameters["k"] == .3
    assert result.solution.weights.iloc[0, 0] == pytest.approx(h)


def test_observed_nls_data_checks():
    data = _us()
    sol = read_pac(LOG)
    for invalid in [data.drop(columns="z"), data.iloc[::-1], data.drop(data.index[10]),
                    data.assign(e=data.x), data.assign(x=-data.x), data.assign(z=np.nan)]:
        with pytest.raises(ValueError):
            sol.fit(invalid, initial={"k": .1})
    with pytest.raises(ValueError, match="presample"):
        sol.fit(data, initial={"k": .1}, first=data.index[0])
    with pytest.raises(ValueError, match="PAC parameters"):
        sol.fit(data, initial={"b": .8})


def test_terminal_estimation_on_supplied_observations():
    src = LOG + """
    clear guesses
    guesses.k=.1;
    guesses.a=.3;
    pac.estimate.nls('adjustment', guesses, panel, 1960Q1:1960Q1+239, 'fmincon');
    """
    assert inspect_mod(src, ordered=True).issues[0].code == "DATA_REQUIRED"
    data = _us()
    report = inspect_mod(src, ordered=True, data=data)
    assert report.exit_code == 0, report.summary()
    assert "least_squares" in report.statements[-1].effective_options["optimizer"]
    run = run_pac(src, data=data)
    assert run.commands_executed[-1] == "pac.estimate.nls"
    assert run.estimation.nobs == 240
    direct = read_pac(src).fit(data, initial={"k": .1, "a": .3}, first="1960Q1", last="2019Q4")
    pd.testing.assert_series_equal(run.estimation.residuals, direct.residuals)
    with pytest.raises(ModCompatibilityError, match="DATA_SCHEMA"):
        run_pac(src, data=data.iloc[50:])
    with pytest.raises(ModCompatibilityError, match="PAC_INPUT"):
        run_pac(src.replace("guesses.a=.3", "guesses.a=foreign()"), data=data)


def test_pac_rejects_reports_and_trailing_host_code():
    report = inspect_mod(SIMPLE + "send_irfs_to_workspace; system('bad');", ordered=True)
    assert report.exit_code and "report" in report.issues[0].reason


# These source statements are inspected and replaced only when an observed
# panel is explicitly supplied. Neither the constructor nor the generator runs.
OBSERVED = LOG + """
history=dseries(zeros(10,M_.endo_nbr+M_.exo_nbr),1955Q1,vertcat(M_.endo_names,M_.exo_names));
sourceData=simul_backward_model(history,5000);
clear guesses
guesses.k=.1;
guesses.a=.3;
sample=sourceData;
sample.e=dseries(NaN,1955Q1);
pac.estimate.nls('adjustment',guesses,sample,1960Q1:1960Q1+239,'fmincon');
"""


def test_declared_sample_substitution_and_hac_on_us_observations(monkeypatch):
    import subprocess

    def no_generation(*args, **kwargs):
        pytest.fail("No process or simulation is needed")

    data = _us()
    # An existing field is hidden in the estimation copy by the dseries assignment.
    data["e"] = load_macro_quarterly().fed_funds
    before = data.copy()
    monkeypatch.setattr(subprocess, "Popen", no_generation)
    monkeypatch.setattr(np.random, "default_rng", no_generation)
    terminal = read_pac(OBSERVED).inspection
    assert terminal.coverage == "complete" and terminal.exit_code == 1
    assert terminal.issues[0].code == "DATA_REQUIRED"
    assert "1959Q3" in terminal.suggestions()[0] and "240 quarters" in terminal.suggestions()[0]
    with pytest.raises(ModCompatibilityError, match="DATA_REQUIRED"):
        run_pac(OBSERVED)
    report = inspect_mod(OBSERVED, ordered=True, data=data)
    assert report.exit_code == 0
    replaced = [s for s in report.statements if s.category == "data source"]
    assert [s.name for s in replaced] == ["history", "simul_backward_model"]
    assert all(s.effective_options["executed"] is False for s in replaced)
    assert replaced[-1].options["periods"] == 5000
    assert "sourceData" in report.data_check
    run = run_pac(OBSERVED, data=data)
    assert run.commands_executed == ("pac.initialize", "pac.update.expectation", "pac.estimate.nls")
    command = run.invocations[-1]
    assert command.effective_options["masked_innovation"] == "e"
    assert command.effective_options["simulated"] is False
    assert command.explicit_options["dataset"] == "sample"
    fit = run.estimation
    direct = read_pac(LOG).fit(_us(), initial={"k": .1, "a": .3}, first="1960Q1", last="2019Q4")
    pd.testing.assert_series_equal(fit.residuals, direct.residuals)
    pd.testing.assert_frame_equal(data, before)
    k, a = fit.estimates
    x, z = np.log(data.x), np.log(data.z)
    growth = z.diff().loc[fit.residuals.index]
    np.testing.assert_allclose(fit.lhs, growth)
    np.testing.assert_allclose(fit.fitted + fit.residuals, growth)
    assert fit.s2 == pytest.approx(fit.ssr/240)
    assert fit.r_squared == pytest.approx(1-fit.residuals.var()/growth.var())
    # Differentiate the scalar forecast coefficient in closed form, then
    # compute the HAC sandwich with an explicit Bartlett weight matrix.
    beta, r = .95, .6
    num = k*r*(1-a*beta**2*r)
    den = 1+(k-1-a)*beta*r+a*beta**2*r**2
    hk = (num/k*den-num*beta*r)/den**2
    ha = (-k*r**2*beta**2*den-num*(-beta*r+beta**2*r**2))/den**2
    jac = pd.DataFrame({"k": (x-z)+hk*x.diff(), "a": z.diff()+ha*x.diff()})
    j = -jac.shift().loc[fit.residuals.index].to_numpy()
    t = np.arange(240)
    assert fit.bandwidth == 4
    weights = np.maximum(1-np.abs(t[:, None]-t[None, :])/5, 0.)
    scores = j * fit.residuals.to_numpy()[:, None]
    bread = np.linalg.inv(j.T @ j)
    expected = bread @ scores.T @ weights @ scores @ bread
    np.testing.assert_allclose(fit.covariance, expected, rtol=1.e-7)
    np.testing.assert_allclose(fit.standard_errors, np.sqrt(np.diag(expected)), rtol=1.e-7)
    np.testing.assert_allclose(fit.student, fit.estimates/fit.standard_errors)
    np.testing.assert_allclose(fit.homoskedastic_standard_errors**2,
                               np.diag(bread)*fit.ssr/238, rtol=1.e-7)


@pytest.mark.parametrize("before,after", [
    ("M_.endo_nbr", "M_.n"),
    ("vertcat", "foreign"),
    ("history,5000", "wrong,5000"),
    ("sourceData=simul", "history=simul"),
    ("sample=sourceData", "sample=otherData"),
    ("sample.e=", "sample.z="),
    ("sample.e=", "sourceData.e="),
    ("NaN,1955Q1", "0,1955Q1"),
    ("NaN,1955Q1", "NaN,1955Q2"),
    ("guesses,sample", "guesses,sourceData"),
    ("1960Q1:", "1960 Q1:"),
    ("clear guesses\n", "clear guesses "),
    ("sample=sourceData;", "sample=sourceData; sample.x=log(sample.x);"),
])
def test_unsupported_data_transformations_are_not_silently_dropped(before, after):
    with pytest.raises(ModCompatibilityError, match="PAC_INPUT"):
        run_pac(OBSERVED.replace(before, after), data=_us())


def test_cli_quarterly_panel_preserves_declared_dates_and_covariance(tmp_path):
    import json
    from puremacro.dsge.cli import run_cli

    source, obs, out = tmp_path/"panel.mod", tmp_path/"us.csv", tmp_path/"results"
    source.write_text(OBSERVED)
    data = _us()
    data.to_csv(obs)
    args = ["execute", str(source), "--data", str(obs), "--quiet", "--outdir", str(out)]
    assert run_cli(args) == 0
    info = json.loads((out/"command_summary.json").read_text())
    assert info["observations"] == 240
    assert info["hac_bandwidth"] == 4
    fit = run_pac(OBSERVED, data=data).estimation
    covariance = pd.read_csv(out / "covariance.csv", index_col=0)
    np.testing.assert_allclose(covariance, fit.covariance, rtol=1e-5, atol=1e-10)
    rows = pd.read_csv(out / "residuals.csv", index_col=0)
    assert [rows.index[0], rows.index[-1]] == ["1960Q1", "2019Q4"]
    data.drop(data.index[50]).to_csv(obs)
    assert run_cli(args) != 0
    data.reset_index(drop=True).to_csv(obs)
    assert run_cli(args) != 0


def test_observed_substitution_does_not_rebase_or_shorten_sample():
    data = _us()
    for bad in [data.iloc[30:], data.loc[:"2019Q3"], data.drop(data.index[40])]:
        with pytest.raises(ModCompatibilityError, match="DATA_SCHEMA") as info:
            run_pac(OBSERVED, data=bad)
        assert "1960Q1 through 2019Q4" in str(info.value)
    with pytest.raises(ModCompatibilityError, match="PAC_SCRIPT"):
        run_pac(OBSERVED + "foreign();", data=data)


@pytest.mark.reference
def test_original_dynare_pac_diagnostic_and_separate_observed_window():
    from pathlib import Path
    import os

    root = os.getenv("DYNARE_72_EXAMPLES")
    if not root:
        pytest.skip("Set DYNARE_72_EXAMPLES to the original Dynare 7.2 examples directory")
    path = Path(root) / "semistructural" / "pac_model.mod"
    report = read_pac(path).inspection
    assert report.coverage == "complete"
    assert report.compatibility()["commands"] == ["pac.initialize", "pac.update.expectation",
                                                   "pac.estimate.nls"]
    assert report.issues[0].code == "DATA_REQUIRED"
    assert report.issues[0].location.line == 101
    assert "4001 quarters from 2005Q1 through 3005Q1" in report.suggestions()[0]
    assert "3 presample quarters from 2004Q2" in report.suggestions()[0]
    panel = _us().assign(y=load_macro_quarterly().fed_funds)
    with pytest.raises(ModCompatibilityError, match="DATA_SCHEMA") as info:
        run_pac(path, data=panel)
    assert "3005Q1" in str(info.value)
    # A different, explicitly dated exercise. The source file is unchanged.
    short = path.read_text().replace("2005Q1+4000", "2019Q4")
    run = run_pac(short, data=panel)
    assert run.estimation.nobs == 60
    assert run.estimation.residuals.index[0] == pd.Period("2005Q1")
    assert run.estimation.residuals.index[-1] == pd.Period("2019Q4")
    check = read_pac(path).fit(panel, initial={"e_c_m": .9, "c_z_1": .5, "c_z_2": .2},
                               first="2005Q1", last="2019Q4")
    pd.testing.assert_series_equal(run.estimation.estimates, check.estimates)

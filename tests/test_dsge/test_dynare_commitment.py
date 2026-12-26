"""Theoretical Ramsey solutions. Never generate data or depend on a host runtime."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from puremacro.dsge._commitment import read_commitment


LINEAR = """
var x i;
varexo u;
parameters b a q;
b=.95; a=.4; q=.2;
model;
 [name='private'] x=a*x(-1)+q*x(+1)+i+u;
end;
shocks; var u = .04; end;
planner_objective -(x^2+2*i^2)/2;
ramsey_model(instruments=(i), planner_discount=b);
stoch_simul(order=1,irf=12,periods=500);
evaluate_planner_objective;
"""

STATIC = """
var x i;
varexo u;
parameters discount;
discount=.9;
model; x=exp(i)+u; end;
steady_state_model;
 x=exp(i);
end;
initval; i=0; end;
shocks; var u; stderr .2; end;
planner_objective log(x)-i^2/2;
ramsey_model(instruments=(i), planner_discount=discount, planner_discount_latex_name=$b$);
stoch_simul(order=1,irf=3) i;
"""


def test_lagged_and_expected_multipliers_discounted_correctly(monkeypatch):
    def no_generation(*args, **kwargs):
        raise AssertionError("unexpected process or simulation")

    monkeypatch.setattr(subprocess, "Popen", no_generation)
    monkeypatch.setattr(np.random, "default_rng", no_generation)
    solved = read_commitment(LINEAR)
    assert solved.instruments == ("i",)
    assert solved.requested_periods == 500
    assert list(solved.policy.columns) == ["x", "MULT_1"]
    assert solved.max_steady_residual < 1.e-12
    assert solved.max_policy_residual < 1.e-12
    x, i = solved.irfs["x_u"], solved.irfs["i_u"]
    mul = -2*i
    # Check the private constraint and both adjacent multiplier terms
    # independently, beginning from the steady state before impact.
    np.testing.assert_allclose(x[:-1] - .4*np.r_[0., x[:-2]] - .2*x[1:] - i[:-1],
                               np.r_[.2, np.zeros(10)], atol=1.e-14)
    np.testing.assert_allclose(-x[:-1] + mul[:-1] - .4*.95*mul[1:]
                               - .2/.95*np.r_[0., mul[:-2]], 0., atol=1.e-14)
    assert read_commitment(LINEAR, params={"a": .3}).irfs["i_u"][0] != pytest.approx(i[0])
    without_periods = read_commitment(LINEAR.replace("periods=500", "periods=0"))
    np.testing.assert_array_equal(without_periods.irfs["i_u"], i)


def test_private_curvature_and_endogenous_instrument():
    # The guess i=0 does not satisfy the optimum. Substitution gives max
    # i-i^2/2 at i=1. At the optimum the direct and indirect changes in x
    # cancel after u. Dropping the Hessian of exp(i) breaks this response.
    solved = read_commitment(STATIC)
    assert solved.steady["x"] == pytest.approx(np.e)
    assert solved.steady["i"] == pytest.approx(1.)
    assert solved.multipliers["MULT_1"] == pytest.approx(-1./np.e)
    assert solved.planner_objective == pytest.approx(.5)
    assert solved.steady_value == pytest.approx(5.)
    assert solved.zero_multiplier_value == solved.steady_value
    assert solved.impact.loc["x", "u"] == pytest.approx(0., abs=1.e-14)
    assert list(solved.irfs) == ["i_u"]
    np.testing.assert_allclose(solved.irfs["i_u"], [-.2/np.e, 0., 0.], atol=1.e-14)


def test_two_instruments_and_correlated_innovations():
    src = """
    var y z r i;
    varexo u v;
    model;
     y=i+u;
     z=r+v;
    end;
    shocks; var u=.04; var v=.09; corr u,v=.5; end;
    planner_objective -(y^2+z^2+r^2+i^2);
    ramsey_model(instruments=(i,r),planner_discount=.95);
    stoch_simul(order=1,irf=1,nograph) y z;
    """
    s = read_commitment(src)
    np.testing.assert_allclose(s.irfs["y_u"], [.1])
    np.testing.assert_allclose(s.irfs["z_u"], [.075])
    np.testing.assert_allclose(s.irfs["z_v"], [.15*np.sqrt(.75)])


def test_include_and_literal_sidecar_only(tmp_path):
    model = tmp_path / "objective.mod"
    model.write_text('@#include "declarations.inc"\n')
    include = tmp_path / "declarations.inc"
    include.write_text(STATIC.replace("steady_state_model;\n x=exp(i);\nend;", ""))
    file = tmp_path / "objective_steadystate.m"
    metadata = """function [ys,params,check] = objective_steadystate(ys,exo,M_,options_)
discount=NaN;
NumberOfParameters=M_.param_nbr;
for ii=1:NumberOfParameters
paramname=M_.param_names{ii};
eval([paramname ' = M_.params(' int2str(ii) ');']);
end
for ii=1:size(options_.instruments,1)
eval([options_.instruments{ii} ' = ys(strmatch(options_.instruments{ii},M_.endo_names,''exact'')) ;']);
end
check=0;
x=exp(i);
params=NaN(NumberOfParameters,1);
for iter=1:length(M_.params)
eval(['params(' num2str(iter) ') = ' M_.param_names{iter} ';'])
end
NumberOfEndogenousVariables=M_.orig_endo_nbr;
for ii=1:NumberOfEndogenousVariables
varname=M_.endo_names{ii};
eval(['ys(' int2str(ii) ') = ' varname ';']);
end
"""
    file.write_text(metadata)
    solution = read_commitment(model)
    assert solution.steady_value == pytest.approx(5.)
    assert solution.source_hashes == {str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (model, include, file)}
    marker = tmp_path / "forbidden"
    for bad in (metadata.replace("x=exp(i);", f"system('touch {marker}');"),
                metadata.replace("M_.endo_names", "M_.other_names", 1),
                metadata.replace("x=exp(i);", "x=eval(i);")):
        file.write_text(bad)
        with pytest.raises(ValueError):
            read_commitment(model)
    assert not marker.exists()


@pytest.mark.parametrize("bad", [
    LINEAR.replace("order=1", "order=2"),
    LINEAR.replace("order=1", "order=1, order=1"),
    LINEAR.replace("order=1", "order=1, hp_filter=1600"),
    LINEAR.replace("periods=500", "periods=-3"),
    LINEAR.replace("instruments=(i)", "instruments=(u)"),
    LINEAR.replace("instruments=(i)", "instruments=(i,x)"),
    LINEAR.replace("b=.95", "b=1"),
    LINEAR.replace("q*x(+1)", "q*x(+2)"),
    LINEAR.replace("x^2+2", "x(-1)^2+2"),
    LINEAR.replace("x^2+2", "max(x,1)+2"),
    LINEAR.replace("i+u", "i+u(-1)"),
    LINEAR.replace("q*x(+1)", "q*x(+1)*x(-1)"),
    LINEAR.replace("planner_objective", "unknown=1; planner_objective"),
    LINEAR.replace("var x", "var(log) x"),
    LINEAR.replace("var u = .04", "var u = 0"),
    STATIC.replace("x=exp(i);", "i=exp(i);"),
    STATIC.replace("i=0", "i(-1)=0"),
    STATIC + "external_call('x');",
    STATIC + "discount=.8;",
])
def test_unsupported_studies_fail_before_solution(bad):
    with pytest.raises(ValueError):
        read_commitment(bad)


@pytest.mark.reference
def test_dynare_72_original_files_against_frozen_zero_period_results():
    root = os.getenv("DYNARE_72_EXAMPLES")
    if not root:
        pytest.skip("Set DYNARE_72_EXAMPLES to the original Dynare 7.2 examples directory")
    base = Path(root) / "optimal_policy"
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "dynare_commitment.json"
    record = json.loads(fixture.read_text())
    reference = record["common_result"]
    for name, digest in record["sources"].items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == digest
    for name, digest in record["copies"].items():
        src = base / name
        assert hashlib.sha256(src.read_bytes().replace(b"periods=500", b"periods=0")).hexdigest() == digest
        result = read_commitment(src)
        assert result.requested_periods == 500
        assert result.max_steady_residual < 1.e-11
        assert result.max_policy_residual < 1.e-10
        observed = {**result.steady.to_dict(), **result.multipliers.to_dict()}
        assert observed.keys() == reference["steady"].keys()
        for key, value in reference["steady"].items():
            assert abs(observed[key]-value) < 1.e-11
        assert result.irfs.keys() == reference["irfs"].keys()
        for key, response in reference["irfs"].items():
            np.testing.assert_allclose(result.irfs[key], response, atol=1.e-12, rtol=0.)
        welfare = reference["welfare"]
        assert abs(result.steady_value - welfare["unconditional"]) < 1.e-11
        assert abs(result.steady_value - welfare["conditional"]["steady_initial_multiplier"]) < 1.e-11
        assert abs(result.zero_multiplier_value - welfare["conditional"]["zero_initial_multiplier"]) < 1.e-11


def test_commitment_inspection_and_ordered_commands(monkeypatch):
    from puremacro.dsge._ast import Param
    from puremacro.dsge._commitment import commitment_study, run_commitment
    from puremacro.dsge._commitment_parse import inspect_source, is_commitment
    from puremacro.dsge._mod_execution import ModCompatibilityError, ModExecutionError
    from puremacro.dsge._parser import Tokenizer

    def forbid(*args, **kwargs):
        pytest.fail("Inspection must not calibrate and this program must not generate data")

    monkeypatch.setattr(np.random, "default_rng", forbid)
    monkeypatch.setattr(subprocess, "Popen", forbid)
    program = LINEAR.replace("irf=12", "irf=300").replace("periods=500);", "periods=500) i;")
    with monkeypatch.context() as patch:
        patch.setattr(Param, "eval", forbid)
        report = inspect_source(program, None)
    assert is_commitment(Tokenizer(program).tokenize())
    assert not is_commitment(Tokenizer("stoch_simul(order=1);"+program).tokenize())
    assert report.coverage == "complete" and report.exit_code == 1
    assert report.issues[0].code == "COMMITMENT_SAMPLE"
    assert report.issues[0].location.line == 12
    assert json.loads(report.to_json())["entry_point"] == "commitment"
    with pytest.raises(ModCompatibilityError, match="COMMITMENT_SAMPLE"):
        run_commitment(report)
    theory = commitment_study(report)
    assert theory.route == "ramsey"
    assert len(theory.omissions) == 1 and "500 simulated periods" in theory.omissions[0]
    assert theory.requested_periods == 500 and list(theory.irfs) == ["i_u"]
    run = theory.results
    assert run.commands_executed == ("ramsey_model", "stoch_simul", "evaluate_planner_objective")
    policy, stoch, evaluation = run.invocations
    assert all(i.status == "success" for i in run.invocations)
    assert policy.explicit_options["planner_discount"] == "b"
    assert policy.effective_options["planner_discount"] == .95
    assert stoch.explicit_options["periods"] == 500
    assert stoch.effective_options["periods"] == 0 and stoch.requested_variables == ("i",)
    assert evaluation.result == {"unconditional": 0.,
        "conditional": {"steady_initial_multiplier": 0., "zero_initial_multiplier": 0.}}
    assert evaluation.source.line == 13
    assert stoch.result.simulated_moments is None
    assert list(stoch.selected_result.irfs) == ["i_u"]
    assert stoch.selected_result.variable_names == ("i",)
    assert stoch.selected_result.dr.state_variables == ("x", "MULT_1")
    assert stoch.selected_result.theoretical_moments.covariance.shape == (1, 1)
    # Check the Lyapunov covariance and lag-one correlations independently
    # using the sum of products of analytical impulse responses.
    irf = np.column_stack([stoch.result.irfs[k] for k in ("x_u", "i_u")])
    moments = run.stoch_simul.theoretical_moments
    cov = irf.T @ irf
    np.testing.assert_allclose(moments.covariance, cov, atol=1.e-14)
    sd = np.sqrt(np.diag(cov))
    np.testing.assert_allclose(moments.autocorr_matrix(1),
                               (irf[1:].T @ irf[:-1])/np.outer(sd, sd), atol=1.e-14)
    np.testing.assert_allclose(moments.fevd["u"], 100.)
    direct_report = inspect_source(program.replace("periods=500", "periods=0"), None)
    assert direct_report.exit_code == 0
    direct = run_commitment(direct_report)
    np.testing.assert_array_equal(direct.stoch_simul.irfs["i_u"], theory.irfs["i_u"])
    assert direct.ramsey.omissions == ()
    changed = run_commitment(direct_report, params={"b": .8})
    assert changed.invocations[0].input_fingerprint != direct.invocations[0].input_fingerprint
    with pytest.raises(ModExecutionError, match="planner_discount") as info:
        run_commitment(direct_report, params={"b": 1.})
    assert info.value.results.invocations[0].status == "failed"
    assert info.value.results.invocations[0].source.line == 11


def test_no_implicit_objective_or_impulses():
    from puremacro.dsge._commitment import run_commitment
    from puremacro.dsge._commitment_parse import inspect_source

    report = inspect_source(STATIC.replace("irf=3", "irf=0"), None)
    assert report.exit_code == 0
    run = run_commitment(report)
    assert run.commands_executed == ("ramsey_model", "stoch_simul")
    assert run.stoch_simul.irfs == {}
    assert run.stoch_simul.theoretical_moments.covariance.loc["i", "i"] == pytest.approx((.2/np.e)**2)
    with pytest.raises(ValueError, match="covariance"):
        run_commitment(report, sigma=1.)
    with pytest.raises(ValueError, match="estimate"):
        run_commitment(report, data=object())


@pytest.mark.parametrize("edit", [
    LINEAR + "evaluate_planner_objective;",
    LINEAR.replace("evaluate_planner_objective;", "evaluate_planner_objective(1);"),
    LINEAR + "other_command();",
    LINEAR.replace("var x i", "var x (metadata=foreign) i"),
    LINEAR.replace("var x i;", "var x i; var x;"),
    LINEAR.replace("periods=500", "periods=1.2"),
    LINEAR.replace("planner_discount=b", "planner_discount=foreign"),
    LINEAR.replace("var u = .04;", ""),
    LINEAR.replace("var u = .04;", "var u = foreign;"),
    LINEAR.replace("order=1", "order=2"),
    STATIC.replace("model;", "model(linear);"),
])
def test_unsupported_study_is_not_cleared_by_theoretical_mode(edit):
    from puremacro.dsge._commitment import commitment_study
    from puremacro.dsge._commitment_parse import inspect_source
    from puremacro.dsge._mod_execution import ModCompatibilityError

    report = inspect_source(edit, None)
    assert report.exit_code == 2
    issue = next(i for i in report.issues if i.code == "COMMITMENT_INPUT")
    assert issue.location is not None
    with pytest.raises(ModCompatibilityError, match="COMMITMENT_INPUT"):
        commitment_study(report)


@pytest.mark.reference
def test_original_commitment_invocations_and_omitted_export():
    from puremacro.dsge._commitment import commitment_study, run_commitment
    from puremacro.dsge._commitment_parse import inspect_source
    from puremacro.dsge._mod_execution import ModCompatibilityError

    root = os.getenv("DYNARE_72_EXAMPLES")
    if not root:
        pytest.skip("Set DYNARE_72_EXAMPLES to the original Dynare 7.2 examples directory")
    base = Path(root) / "optimal_policy"
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "dynare_commitment.json"
    expected = json.loads(fixture.read_text())["common_result"]["welfare"]
    for name, line in (("nk_ramsey_osr.mod", 224), ("nk_ramsey_steady_file.mod", 117)):
        src = base / name
        report = inspect_source(src, None)
        assert report.issues[0].location.line == line
        assert report.issues[0].location.source == str(src.resolve())
        with pytest.raises(ModCompatibilityError, match="COMMITMENT_SAMPLE"):
            run_commitment(report)
        theory = commitment_study(report)
        run = theory.results
        _, stoch, objective = run.invocations
        assert list(theory.irfs) == list(stoch.selected_result.irfs)
        assert stoch.requested_variables == ("pi_ann", "log_h", "R_ann", "log_C", "Z", "r_real")
        assert stoch.result.simulated_moments is None
        moments = stoch.selected_result.theoretical_moments
        assert moments.covariance.loc["Z", "Z"] == pytest.approx(1.e-4/(1-.9**2))
        for stabilized in ("pi_ann", "log_h"):
            assert moments.correlation.loc[stabilized].isna().all()
            assert moments.autocorr.loc[stabilized].isna().all()
            assert moments.fevd.loc[stabilized].isna().all().all()
        assert moments.autocorr_matrix(1).loc["Z", "Z"] == pytest.approx(.9)
        assert objective.result["unconditional"] == pytest.approx(expected["unconditional"], abs=1.e-11)
        assert objective.result["conditional"] == pytest.approx(expected["conditional"], abs=1.e-11)
        assert objective.source.line == line+1
        assert objective.result == theory.solution.planner_objective_value
    report = inspect_source(base/"nk_ramsey_osr.mod", {"Estimation_under_Ramsey": 1})
    assert report.exit_code == 2 and report.issues[-1].code == "COMMITMENT_TAIL"
    with pytest.raises(ModCompatibilityError, match="COMMITMENT_TAIL"):
        run_commitment(report)
    theory = commitment_study(report)
    assert "datatomfile" in theory.omissions[1] and ":228" in theory.omissions[1]
    assert theory.results.estimation is None

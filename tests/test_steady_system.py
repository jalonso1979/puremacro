"""Ordered calibration from a sibling system, without executing MATLAB."""
from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import pytest

from puremacro.dsge import ModelError, inspect_mod, read_mod
from puremacro.dsge._steady_file import _lines, _scalar
from puremacro.dsge._steady_system import consume_system

_SOURCE = """
var y z; varexo e;
parameters target weight intercept;
target=4; weight=1.5;
model; y=intercept+.5*y(-1)+e; z=weight*y; end;
shocks; var e; stderr .01; end;
steady;
"""
_ROUTINE = """function [ys,params,check]=example_steadystate(ys,exo,M_,options_)
params=M_.params;
check=0;
target=params(1);
weight=params(2);
if matlab_ver_less_than('9.1')
  options=optimset('TolFun',1e-10,'TolX',1e-10);
else
  options=optimoptions('fsolve','FunctionTolerance',1e-15,'OptimalityTolerance',1e-15);
end
[out,fval,exitflag]=fsolve(@(v)calibrate(v,target,weight),[1; 1.5],options);
if exitflag < 1
  check=1;
  return;
end
y=out(1);
z=out(2);
intercept=y/2;
params(3)=intercept;
ys(1)=y;
ys(2)=z;
end
"""
_HELPER = """function errors=calibrate(v,target,weight)
y=v(1);
z=v(2);
errors(1)=y^2-target;
errors(2)=z-weight*y;
end
"""


@pytest.fixture
def files(tmp_path):
    model, routine, helper = (tmp_path / name for name in
                              ("example.mod", "example_steadystate.m", "calibrate.m"))
    model.write_text(_SOURCE)
    routine.write_text(_ROUTINE)
    helper.write_bytes(_HELPER.replace("\n", "\r\n").encode())
    return model, routine, helper


def test_checked_system_preserves_sources_and_recalibrates(files):
    path, _, helper = files
    model = read_mod(path)
    assert model.source_hashes[str(helper.resolve())] == sha256(helper.read_bytes()).hexdigest()
    assert model.steady_state == pytest.approx({"y": 2., "z": 3.})
    assert model.parameter_values["intercept"] == pytest.approx(1.)
    helper.write_text("changed")
    changed = model.recalibrate({"target": 9., "weight": .5})
    assert changed.steady_state == pytest.approx({"y": 3., "z": 1.5})
    assert changed.parameter_values["intercept"] == pytest.approx(1.5)
    assert model.parameter_values["intercept"] == pytest.approx(1.)
    np.testing.assert_allclose(changed.static_residuals(changed.steady_state), 0., atol=1e-10)
    assert inspect_mod(path).coverage == "incomplete"
    with pytest.raises(ModelError, match="fsolve"):
        model.recalibrate({"target": -1})


def test_inspection_never_solves_and_attachment_reuses_snapshot(files, monkeypatch):
    from scipy import optimize
    from puremacro.dsge._steady_file import attach
    from puremacro.dsge.dynare import parse_mod

    def fail(*args, **kwargs):
        raise AssertionError("solver invoked at inspection")

    monkeypatch.setattr(optimize, "fsolve", fail)
    path, _, helper = files
    report = inspect_mod(path)
    assert report.coverage == "complete"
    helper.write_text("changed")
    dag = parse_mod(_SOURCE)["_dag"]
    attach(dag, report._steady_file)
    assert dag.steady_state_model["z"].parameters() == {"weight", "target"}


def test_even_successful_solver_status_requires_all_equations(files, monkeypatch):
    from scipy import optimize

    def wrong_second_coordinate(*args, **kwargs):
        return [2., 4.], {"fvec": [0., 0.]}, 1, "converged"

    monkeypatch.setattr(optimize, "fsolve", wrong_second_coordinate)
    with pytest.raises(ModelError, match="max residual 1"):
        read_mod(files[0])


def test_input_validation_and_no_ambient_symbols(files):
    _, routine, _ = files
    lines = list(_lines(_ROUTINE))[5:]
    defs = {}
    assert consume_system(lines, defs, _scalar, set(), routine, {})
    assert lines[0] == "intercept=y/2;"
    assert defs["z"].variables() == set()
    with pytest.raises(ValueError, match="nonfinite"):
        defs["y"].eval({}, {"target": 4., "weight": np.inf})


@pytest.mark.parametrize(("before", "after"), [
    ("'9.1'", "'9.1'); disp(1); if ('9.1'"),
    ("1e-10", "1e-3"),
    ("'OptimalityTolerance'", "'OutputFcn'"),
    ("@(v)", "@(w)"),
    ("calibrate(v,", "../calibrate(v,"),
    ("calibrate(v,", "calibrate(w,"),
    ("v,target,weight", "v,target,other"),
    ("v,target,weight", "v,target,target"),
    ("[1; 1.5]", "[1; 1e999]"),
    ("[1; 1.5]", "[1; exp(1)]"),
    ("[1; 1.5]", "[1; 1.5; 2; 3; 4]"),
    ("if exitflag < 1", "if exitflag < 0"),
    ("check=1;", "check=0;"),
    ("return;", "return; disp(1);"),
    ("z=out(2);", ""),
    ("z=out(2);", "z=out(1);"),
    ("z=out(2);", "target=out(2);"),
    ("z=out(2);", "check=out(2);"),
    ("out", "weight"),
])
def test_invalid_system_call_is_rejected(files, before, after):
    path, routine, _ = files
    routine.write_text(_ROUTINE.replace(before, after))
    assert inspect_mod(path).coverage == "incomplete"


@pytest.mark.parametrize(("before", "after"), [
    ("calibrate(", "other("),
    ("v,target,weight", "v,weight,target"),
    ("z=v(2);", "z=v(1);"),
    ("z=v(2);", "y=v(2);"),
    ("errors(2)", "errors(1)"),
    ("z-weight*y", "z-hidden_input*y"),
    ("z-weight*y", "z-weight*y; disp(1)"),
    ("z-weight*y", "system(1)"),
    ("z-weight*y", "target"),
    ("z-weight*y", "target-y"),
    ("end", "end\nfunction another()\nend"),
    ("end", "%{\nend\n%}"),
    pytest.param("end", "end\n%" + "x"*32768, id="oversized-helper"),
])
def test_untrusted_or_mismatched_helper_is_rejected(files, before, after):
    path, _, helper = files
    helper.write_text(_HELPER.replace(before, after))
    assert inspect_mod(path).coverage == "incomplete"


def test_missing_or_linked_helper_rejected(files):
    path, _, helper = files
    other = helper.rename(helper.with_name("other.m"))
    assert inspect_mod(path).coverage == "incomplete"
    helper.symlink_to(other)
    assert inspect_mod(path).coverage == "incomplete"


def test_pinned_hiring_cost_calibrations_against_analytical_reduction():
    folder = os.getenv("DSGE_MOD_ROOT")
    if not folder:
        pytest.skip("Set DSGE_MOD_ROOT to the pinned DSGE_mod checkout")
    root = Path(folder) / "Gali_2010"
    for name, digest in (
        ("Gali_2010.mod", "f5696f0972de54a079489b816a22e3a7ae78e97f1ee599e280cc04d77126ab48"),
        ("Gali_2010_steadystate.m", "7648b2fd44524d2abc1f5a14168f3247af20a011210e027018527252342ed2fb"),
        ("Gali_2010_calib_target.mod", "fd30b7e3529fcc8675f6478894948571b3a699b75edb3f9c50ba724889a77dd2"),
        ("Gali_2010_calib_target_steadystate.m", "b0fc3d311c4b7787de0ad5026c8d49aefac3ee4fd049118c5e43d48aba34768e"),
        ("solve_calibration.m", "953734813600b7f5874c31d2d3e4c6c938572c4b3078fa7db12b2eafcaf25d73"),
    ):
        assert sha256((root / name).read_bytes()).hexdigest() == digest
    base = read_mod(root / "Gali_2010.mod")
    target = read_mod(root / "Gali_2010_calib_target.mod")
    for original in (base, target):
        result = original.execute_mod_commands()
        assert result.commands_executed == (
            "resid", "check", "write_latex_parameter_table", "write_latex_dynamic_model",
            "write_latex_definitions", "collect_latex_files", "stoch_simul",
        )
        assert result.stoch_simul.simulated_moments is None
        assert np.isfinite(result.stoch_simul.irfs["hatw_real_eps_nu"]).all()
    for model in (base, target, target.recalibrate({"hiring_cost_share": .02, "xi": .5})):
        p = model.parameter_values
        n, u, x, a, xi = (p[k] for k in ("N", "U", "x", "alfa", "xi"))
        delta = u*x/(n*(1-x))
        q = 1-p["betta"]*(1-delta)
        product = (1-a)*n**(-a)
        # Bargaining implies W=product-q*G. Eliminate the wage and use
        # either the hiring cost / wage target or the hiring cost / GDP ratio.
        if "hiring_cost_share" in p:
            cost = product/(q+1/p["hiring_cost_share"])
        else:
            cost = p["Theta"]*n**(1-a)/(delta*n)
        wage = product-q*cost
        mrs = product-q*cost/xi
        psi = x*(1-xi)*cost/((1-x)*xi*mrs)
        labor = n+psi*u
        consumption = n**(1-a)-delta*n*cost
        theta = p["theta_w"]
        expected = dict(
            delta=delta, F=n+u, psi=psi, L=labor, chi=mrs/(consumption*labor**p["varphi"]),
            Gamma=cost/x**p["gammma"], Theta=delta*n*cost/n**(1-a),
            Phi=q*cost/product, Upsilon=xi*mrs/wage,
            Xi=xi*wage*theta/(cost*(1-xi)*(1-theta)*(1-p["betta"]*theta*(1-delta))),
        )
        assert {k: p[k] for k in expected} == pytest.approx(expected, rel=1e-11, abs=1e-12)
        np.testing.assert_allclose(model.static_residuals(model.steady_state), 0., atol=1e-13)
        np.testing.assert_array_equal(model.solve().steady_state.values, np.zeros(22))

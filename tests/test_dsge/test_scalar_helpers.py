"""Native scalar control flow and steady-state root helpers from .m source."""
from hashlib import sha256
import os
import shutil

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import inspect_mod, load_mod, read_mod, run_dynare
from puremacro.dsge.build import ModelError

MODEL = """var y;
varexo e;
parameters ybar rho;
ybar=2; rho=.55;
external_function(name=feedback,nargs=2);
model;
    [name='output'] y=ybar+feedback(y(-1)-ybar,rho)+e;
end;
steady_state_model;
    y=positive_root(ybar^2);
end;
shocks; var e; stderr .01; end;
steady;
check;
stoch_simul(order=1,irf=8,nograph);
"""
FEEDBACK = """function response=feedback(gap,b)
    change=b*gap;
    if gap <= -0.5
        change=-0.5*b;
    elseif gap < 0.5
        change=curved(gap,b);
    else
        change=0.5*b;
    end
    response=change;
end
function q=curved(x,b)
    q=b*x+0.02*x.^2;
end
"""
ROOT = """function level=positive_root(a)
options=optimset('Display','Final','TolX',1e-10,'TolFun',1e-10);
level=fsolve(@(level)level^2-a,1,options);
"""


@pytest.fixture
def project(tmp_path):
    folder = tmp_path / "helpers"
    folder.mkdir()
    (folder / "feedback.m").write_text(FEEDBACK)
    (folder / "positive_root.m").write_text(ROOT)
    path = folder / "response_rule.mod"
    path.write_text(MODEL)
    return path


def test_steady_only_implicit_sibling_and_dynamic_piecewise_rule(project, monkeypatch):
    import scipy.optimize
    import subprocess

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected execution during read-only inspection")

    with monkeypatch.context() as m:
        m.setattr(scipy.optimize, "fsolve", forbidden)
        report = inspect_mod(project, ordered=True)
    assert report.exit_code == 0, report.summary()
    assert report.source_hashes == {
        str(p): sha256(p.read_bytes()).hexdigest() for p in project.parent.iterdir()
    }
    monkeypatch.setattr(subprocess, "run", forbidden)
    model = pm.load(project)
    run = model.run()
    assert run.steady.y == pytest.approx(2)
    np.testing.assert_allclose(run.stoch_simul.irfs["y_e"], .01*.55**np.arange(9), atol=1e-14)
    solution = model.solve(order=2)
    np.testing.assert_allclose(solution.decision_rules().ghxx, [[.04]], atol=1e-13)
    assert pm.load(project, params={"ybar": 3}).run().steady.y == pytest.approx(3)
    project.with_name("positive_root.m").write_text(ROOT+"\n")
    with pytest.raises(ValueError, match="changed"):
        model.run()


def test_reassigned_temporary_and_lazy_branch_at_each_input(project):
    rule = read_mod(project)
    for x, expected in [(-.5, -.275), (.5, .275), (.2, .1108), (-2., -.275), (2., .275)]:
        actual = rule.residuals(lead=[2], current=[2], lag=[x+2], shocks=[0])
        np.testing.assert_allclose(actual, [-expected], atol=1e-14)


@pytest.mark.parametrize("condition", ["x <= 0", "x < .1", "x == 0", "x ~= 1", "x >= 0", "x > -.1"])
def test_scalar_comparisons_in_steady_helper(project, condition):
    project.with_name("positive_root.m").write_text(f"""function level=positive_root(a)
    x=a-4;
    if {condition}
        level=sqrt(a);
    else
        level=1/0;
    end
end
""")
    assert pm.load(project).run().steady.y == pytest.approx(2)


def test_nested_guard_has_no_inactive_domain_errors_at_third_order(project):
    project.with_name("feedback.m").write_text("""function result=feedback(x,b)
    if x <= 1
        result=b*x;
    elseif log(x) > 1
        result=log(-b);
    else
        result=1/x;
    end
end
""")
    with np.errstate(invalid="raise", divide="raise"):
        dr = load_mod(project, order=3).decision_rules()
    np.testing.assert_allclose(dr.ghx, [[.55]])
    np.testing.assert_allclose(dr.ghxx, [[0.]])
    np.testing.assert_allclose(dr.ghxxx, [[0.]])


@pytest.mark.parametrize("branch", [
    "if x<0; q=-x; else; q=x; end", "q=max(x,0);", "q=min(0,x);", "q=abs(x);"
])
def test_switch_at_expansion_point_rejects_ambiguous_derivative(project, branch):
    project.with_name("feedback.m").write_text("function q=feedback(x,b)\n"+branch+"\nend\n")
    assert inspect_mod(project, ordered=True).exit_code == 0
    with pytest.raises(ModelError, match="Order 1 derivative"):
        load_mod(project)


def test_curvature_changes_across_a_switch(project):
    project.with_name("feedback.m").write_text("""function q=feedback(x,b)
    s=b*x;
    if x>0
        s=s+x^2;
    end
    q=s;
end
""")
    np.testing.assert_allclose(load_mod(project).decision_rules().ghx, [[.55]])
    with pytest.raises(ModelError, match="Order 2 derivative"):
        load_mod(project, order=2)


def test_binary_extrema_and_independent_powers(project):
    project.with_name("feedback.m").write_text("""function q=feedback(x,b)
    q=max(-1,min(1,b*x+x^2-x.^3));
end
""")
    dr = load_mod(project, order=3).decision_rules()
    np.testing.assert_allclose(dr.ghx, [[.55]])
    np.testing.assert_allclose(dr.ghxx, [[2.]])
    np.testing.assert_allclose(dr.ghxxx, [[-6.]])


@pytest.mark.parametrize("body", [
    "if x>0; q=x; end", "if x>0; q=x; else; q=oops(x); end",
    "if x>0; aux=x; end; q=aux;", "if x>0; q=x; elseif; q=0; end",
    "if x; q=x; else; q=1; end", "if x < b < 1; q=2; else; q=1; end",
    "if x>0; q=x; else; q=0; else; q=1; end",
    "if x==0; q=x; else; system('malformed'); end",
    "q=feedback(x,b);", "q=fsolve(@(z)z-x,1);",
    "end; q=x;", "q=x^-2^3;", "q=max(x,b,1);", "q=abs(x,b);",
    "q=_select_max(x,b,1,2);", "q=curved(x); end\nfunction s=curved(z)\ns=b*z;",
])
def test_invalid_branch_or_local_definition_fails_during_inspection(project, body):
    project.with_name("feedback.m").write_text("function q=feedback(x,b)\n"+body+"\nend\n")
    report = inspect_mod(project, ordered=True)
    assert report.exit_code and "external_function" in report.summary()
    with pytest.raises(ValueError):
        pm.load(project)


@pytest.mark.parametrize("bad", [
    ROOT.replace("TolFun", "Algorithm"), ROOT.replace("1e-10", "-1"),
    ROOT.replace("1,options", "1,other"), ROOT.replace("1,options", "[1,2],options"),
    ROOT.replace("@(level)", "@(a)"), ROOT.replace("level^2-a", "1"),
    ROOT.replace("level^2-a", "system(level)"), ROOT.replace("fsolve", "eval"),
    ROOT.replace("1,options", "1,options,options"),
])
def test_unknown_solver_or_option_is_rejected(project, bad):
    project.with_name("positive_root.m").write_text(bad)
    report = inspect_mod(project, ordered=True)
    assert report.exit_code and "positive_root.m" in report.summary()
    with pytest.raises(ValueError):
        pm.load(project)


def test_steady_only_root_rejects_nonconvergence_and_does_not_leak_into_model(project):
    project.with_name("positive_root.m").write_text(
        "function y=positive_root(x)\ny=fsolve(@(q)q^2+x,1);")
    assert inspect_mod(project, ordered=True).exit_code == 0
    with pytest.raises(ValueError, match="fsolve failed"):
        pm.load(project)
    project.write_text(MODEL.replace("ybar+feedback", "positive_root(ybar)+feedback"))
    assert "UNSUPPORTED_FUNCTION" in inspect_mod(project, ordered=True).summary()


def test_argument_node_is_checked_for_unknown_parameters(project):
    project.write_text(MODEL.replace("ybar^2", "unknown^2"))
    assert "UNDECLARED_SYMBOL" in inspect_mod(project, ordered=True).summary()


def test_reject_private_selector_in_model(project):
    project.write_text(MODEL.replace("feedback(y(-1)-ybar,rho)", "_select_max(y(-1)<0,.5,1,2)"))
    assert "UNSUPPORTED_FUNCTION" in inspect_mod(project, ordered=True).summary()


@pytest.mark.skipif(not os.environ.get("DYNARE_MATLAB") or not shutil.which("octave-cli"),
                    reason="Optional live check requires installed Dynare and Octave")
def test_actual_dynare_accepts_same_private_helper_and_root(project):
    official = run_dynare(project, trusted=True, project_root=project.parent)
    comparison = official.compare(pm.load(project))
    print(official.dynare_version, official.version, comparison.to_string())
    assert comparison["count"].to_list() == [1, 8]
    assert comparison.max_abs_error.max() < 1e-10

"""Guarded scalar solver sidecars never require MATLAB or the toolbox."""
import pytest

from puremacro.dsge import ModelError, inspect_mod, read_mod
from puremacro.dsge._steady_file import _lines, _scalar
from puremacro.dsge._steady_fsolve import consume_fsolve


_SINGLE = """options=optimset('display','off');
guess=1;
[y,fval,exitflag] = fsolve(@(v) v^2 ...
    -target, guess, options);
if exitflag < 1
    check=1;
    return;
end"""

_PAIRED = """guess=1;
if ~user_has_matlab_license('optimization_toolbox')
    [level,rc] = csolve(@(v) v^2-target,guess,[],1e-6,1000)
else
    solv_options = optimoptions('fsolve','Display','None');
    level = fsolve(@(v) v^2-target,...
                   guess,solv_options);
end
if level^2-target < 1e-5
    y=level;
else fprintf('Could not calibrate');
    y=NaN;
    check=1;
    return
end"""

_TARGET = """if ~user_has_matlab_license('optimization_toolbox')
    [y,exitflag] = csolve(@(y) y^2-target,1,[],1e-6,1000);
    if exitflag==0
        exitflag=1;
    else
        exitflag=-1;
    end
else
    options=optimoptions('fsolve','TolFun',10e-12,'TolX',10e-12,'MaxFunctionEvaluations',1000,'display','off');
    [y,fval,exitflag]=fsolve(@(y) y^2-target,1,options)
end
gap = y-1;
implied = (gap+1)^2
if abs(implied-target)>10e-5
    error('Wrong target')
end"""


def _program(tmp_path, body):
    mod = tmp_path / "target_model.mod"
    mod.write_text("""var y; varexo e;
parameters target intercept; target=4;
model; y=intercept+.5*y(-1)+e; end;
shocks; var e; stderr .01; end;
steady;""")
    (tmp_path / "target_model_steadystate.m").write_text(f"""\
function [ys,params,check]=target_model_steadystate(ys,exo,M_,options_)
params=M_.params;
check=0;
target=params(1);
{body}
intercept=y/2;
params(2)=intercept;
ys(1)=y;
end
""")
    return mod


@pytest.mark.parametrize("body", [_SINGLE, _PAIRED, _TARGET], ids=["single", "paired", "target"])
def test_named_solver_is_recomputed_and_only_calibrates_when_requested(tmp_path, body):
    mod = _program(tmp_path, body)
    assert inspect_mod(mod).coverage == "complete"
    model = read_mod(mod)
    assert model.steady_state["y"] == pytest.approx(2)
    assert model.recalibrate({"target": 9}).parameter_values["intercept"] == pytest.approx(1.5)
    # A least-squares minimum without a root is not an acceptable calibration.
    with pytest.raises(ModelError, match="fsolve failed"):
        read_mod(mod, params={"target": -1})


@pytest.mark.parametrize(("body", "before", "after"), [
    (_SINGLE, "options=optimset('display','off');", ""),
    (_SINGLE, "'display','off'", "'OutputFcn',@callback"),
    (_SINGLE, "if exitflag < 1", "if exitflag < 0"),
    (_SINGLE, "return;", "disp(1);"),
    (_SINGLE, "v^2", "1"),
    (_SINGLE, "v^2", "diff(v)"),
    (_SINGLE, "guess, options", "later, options"),
    (_SINGLE, "[y,fval", "[guess,fval"),
    (_SINGLE, "[y,fval", "[params,fval"),
    (_PAIRED, "v^2-target,guess", "v^2+target,guess"),
    (_PAIRED, "guess,solv_options", "2,solv_options"),
    (_PAIRED, "level = fsolve", "other = fsolve"),
    (_PAIRED, "else fprintf('Could not calibrate');", "else fprintf(user);"),
    (_PAIRED, "y=NaN;", "other=NaN;"),
    (_PAIRED, "check=1;", "check=0;"),
    (_PAIRED, "solv_options =", "solv_ options ="),
    (_PAIRED, "return\nend", ""),
    (_PAIRED, "1e-5", "1e999"),
    (_TARGET, "exitflag=-1;", "exitflag=0;"),
    (_TARGET, "implied-target", "target-target"),
    (_TARGET, "error('Wrong target')", "disp('Wrong target')"),
    (_TARGET, "gap = y-1;", "gap = y-1; system('whoami');"),
    (_TARGET, "if abs(implied-target)>10e-5", ""),
], ids=lambda value: "routine" if "\n" in value else None)
def test_unsupported_solver_control_flow_is_never_skipped(tmp_path, body, before, after):
    assert before in body
    path = _program(tmp_path, body.replace(before, after))
    assert inspect_mod(path).coverage == "incomplete"
    with pytest.raises(ModelError, match="target_model_steadystate.m"):
        read_mod(path)


@pytest.mark.parametrize("body", [
    _TARGET.replace("gap+1", "gap+2"),
    _PAIRED.replace("level^2-target <", "level^2+target <"),
], ids=["target", "paired"])
def test_successful_root_still_checks_the_calibration_guard(tmp_path, body):
    path = _program(tmp_path, body)
    assert inspect_mod(path).coverage == "complete"
    with pytest.raises(ModelError, match="check=1"):
        read_mod(path)


@pytest.mark.parametrize(("seed", "target"), [(float("inf"), 4), (1, float("nan"))])
def test_solver_inputs_must_be_finite(seed, target):
    lines = list(_lines(_SINGLE))[2:]
    defs = {}
    assert consume_fsolve(lines, defs, _scalar, options=True)
    assert not lines
    assert defs["y"].parameters() == {"guess", "target"}
    with pytest.raises(ValueError, match="nonfinite"):
        defs["y"].eval({}, {"guess": seed, "target": target})


def test_malformed_solver_pair_leaves_the_queue_and_bindings_intact():
    lines = list(_lines(_PAIRED))[1:-1]
    snapshot, defs = lines.copy(), {}
    with pytest.raises(ValueError):
        consume_fsolve(lines, defs, _scalar)
    assert lines == snapshot
    assert not defs


@pytest.mark.parametrize(("body", "symbol"), [
    (_PAIRED, "fprintf"), (_TARGET, "abs"), (_TARGET, "error")
], ids=["fprintf", "abs", "error"])
def test_solver_guards_reject_host_function_shadowing(tmp_path, body, symbol):
    path = _program(tmp_path, body)
    path.write_text(path.read_text().replace("parameters target intercept;",
                                             f"parameters target intercept {symbol};"))
    assert inspect_mod(path).coverage == "incomplete"


def test_nonfinite_residual_is_rejected_even_for_a_finite_seed(tmp_path):
    path = _program(tmp_path, _SINGLE.replace("v^2", "v*1e999"))
    with pytest.raises(ModelError, match="finite real residual"):
        read_mod(path)

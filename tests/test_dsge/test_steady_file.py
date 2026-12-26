"""A scalar external calibration, with no MATLAB interpreter or sample data."""
from hashlib import sha256

import pytest

from puremacro.dsge import ModelError, inspect_mod, load_mod, read_mod

_SOURCE = """
var y; varexo e;
parameters target intercept;
target=4;
model; y=intercept + .5*y(-1) + e; end;
shocks; var e; stderr .01; end;
steady;
"""

_ROUTINE = """function [ys, params, check] = example_steadystate(ys,exo,M_,options_)
NumberOfParameters = M_.param_nbr;
for ii=1:NumberOfParameters
    paramname=M_.param_names{ii};
    eval([paramname ' = M_.params(' int2str(ii) ');']);
end
check = 0;
options=optimset();
if target<=0
    params=M_.params;
    check=1;
    return;
end
try
    [value,fval,exitflag]=fzero(@(v)v^2...
        -target,1,options);
catch
    exitflag=0;
end
if exitflag<1
    params=M_.params;
    check=1;
    return;
end
y=value;
intercept=y/2;
params=NaN(NumberOfParameters,1);
for iter=1:length(M_.params)
    eval(['params(' num2str(iter) ') = ' M_.param_names{iter} ';'])
end
NumberOfEndogenousVariables=M_.orig_endo_nbr;
for ii=1:NumberOfEndogenousVariables
    varname=M_.endo_names{ii};
    eval(['ys(' int2str(ii) ') = ' varname ';']);
end
end
"""


@pytest.fixture
def pair(tmp_path):
    model = tmp_path / "example.mod"
    helper = tmp_path / "example_steadystate.m"
    model.write_text(_SOURCE)
    helper.write_bytes(_ROUTINE.replace("\n", "\r\n").encode())
    return model, helper


def test_scalar_root_and_calibration_survive_repeated_solves(pair):
    path, helper = pair
    model = read_mod(path)
    assert model.source_hashes[str(helper.resolve())] == sha256(helper.read_bytes()).hexdigest()
    assert model.calibrated_parameters == ("intercept",)
    assert model.steady_state["y"] == pytest.approx(2)
    changed = model.recalibrate({"target": 9})
    assert changed.parameter_values["intercept"] == pytest.approx(1.5)
    assert changed.steady_state["y"] == pytest.approx(3)
    assert model.parameter_values["intercept"] == pytest.approx(1)
    for mode in ("ordered", "legacy"):
        solved = load_mod(path, params={"target": 16}, command_mode=mode)
        assert solved.steady_state["y"] == pytest.approx(4)
        assert solved._ordered_inspection.source_hashes == model.source_hashes
        with pytest.raises(ModelError, match="Cannot override"):
            load_mod(path, params={"intercept": 5}, command_mode=mode)


def test_command_cannot_reassign_external_calibration(pair):
    path, _ = pair
    path.write_text(_SOURCE + "intercept=3;")
    report = inspect_mod(path, ordered=True)
    assert "COMPUTED_PARAMETER_ASSIGNMENT" in {issue.code for issue in report.issues}


def test_guards_and_solver_only_run_during_calibration(pair):
    path, helper = pair
    path.write_text(_SOURCE.replace("target=4;", "target=0;"))
    assert inspect_mod(path).coverage == "complete"
    with pytest.raises(ModelError, match="check=1"):
        read_mod(path)
    helper.write_text(_ROUTINE.replace("-target,1", "+target,1"))
    assert inspect_mod(path).coverage == "complete"
    with pytest.raises(ModelError, match="fzero"):
        read_mod(path, params={"target": 1})


@pytest.mark.parametrize(("before", "after"), [
    ("y=value;", "y=system('whoami');"),
    ("y=value;", "y=unknown(1);"),
    ("y=value;", "y=unknown;"),
    ("y=value;", "y=value; disp(value);"),
    ("y=value;", "y=value;\ny=1;"),
    ("' = M_.params('", "' = M_.params(1); disp( '"),
    ("if exitflag<1", "if exitflag<0"),
    ("M_.orig_endo_nbr", "M_.endo_nbr"),
    ("y=value;", "%{\ny=value;\n%}"),
    ("y=value;", ""),
])
def test_unsupported_sidecar_cannot_be_ignored(pair, before, after):
    path, helper = pair
    helper.write_text(_ROUTINE.replace(before, after))
    report = inspect_mod(path, ordered=True)
    assert report.coverage == "incomplete"
    assert "example_steadystate.m" in report.summary()
    with pytest.raises(ModelError, match="example_steadystate.m"):
        read_mod(path)
    with pytest.raises(ValueError, match="example_steadystate.m"):
        load_mod(path)


def test_refuse_symlinks_and_ambiguous_sources(pair, tmp_path):
    path, helper = pair
    path.write_text(_SOURCE + "steady_state_model; y=1; end;")
    assert inspect_mod(path).coverage == "incomplete"
    path.write_text(_SOURCE)
    other = helper.rename(tmp_path / "other.m")
    helper.symlink_to(other)
    with pytest.raises(ModelError, match="symbolic link"):
        read_mod(path)


_INDEXED = """function [ys, params, check] = example_steadystate(ys,exo,M_,options_)
params=M_.params;
check=0;
target=params(1);
y=fzero(@(candidate)candidate^2-target,1);
intercept=y/2;
params(2)=intercept;
ys(1)=y;
end
"""


def test_indexed_named_scalar_transfers(pair):
    path, helper = pair
    helper.write_text(_INDEXED)
    model = read_mod(path)
    assert model.parameter_values["intercept"] == pytest.approx(1)
    assert model.recalibrate({"target": 25}).steady_state["y"] == pytest.approx(5)


@pytest.mark.parametrize(("before", "after"), [
    ("target=params(1);", "target=params(2);"),
    ("target=params(1);", ""),
    ("params(2)=intercept;", ""),
    ("ys(1)=y;", "ys(2)=y;"),
    ("ys(1)=y;", "ys(1)=intercept;"),
    ("candidate^2", "candidate^2^3"),
])
def test_indexed_scalar_names_follow_declaration_order(pair, before, after):
    path, helper = pair
    helper.write_text(_INDEXED.replace(before, after))
    assert inspect_mod(path).coverage == "incomplete"


def test_sidecar_survives_structural_extraction_and_solved_replay(pair):
    import puremacro as pm

    path, helper = pair
    path.write_text(_SOURCE + "stoch_simul(order=1,irf=3);")
    solved = load_mod(path, command_mode="ordered", params={"target": 9})
    assert solved.execute_mod_commands(ordered=True).steady["y"] == pytest.approx(3)
    path.write_text(path.read_text() + "\nfigure('host study');\n")
    result = pm.dynare.theoretical(path, params={"target": 9})
    assert result.source_hashes[str(helper.resolve())] == sha256(helper.read_bytes()).hexdigest()
    assert result.solution.steady_state["y"] == pytest.approx(3)
    assert any("after stoch_simul" in s for s in result.omissions)
    helper.write_text(_ROUTINE.replace("y=value;", "y=unknown;"))
    with pytest.raises(ValueError, match="unknown"):
        pm.dynare.theoretical(path)

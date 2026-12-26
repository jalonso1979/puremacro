"""External steady-state diagnostics for models in deviations."""
from __future__ import annotations

import pytest

from puremacro.dsge import ModelError, inspect_mod, read_mod
from puremacro.dsge._steady_checks import consume_checks
from puremacro.dsge._steady_file import _lines, _scalar

_SOURCE = """
var y z; varexo e;
parameters slope target;
target=.2;
model; y=slope*y(-1)+e; z=y; end;
shocks; var e; stderr .01; end;
steady;
"""
_ROUTINE = r"""function [ys,params,check]=example_steadystate(ys,exo,M_,options_)
NumberOfParameters=M_.param_nbr;
for ii=1:NumberOfParameters
  paramname=M_.param_names{ii};
  eval([paramname ' = M_.params(' int2str(ii) ');']);
end
check=0;
slope=2*target;
fprintf('Implied slope = %4.3f\n',slope/target) % diagnostic
errors=NaN(2,1);
errors(1)=slope-2*target;
errors(2)=target-.2;
if max(abs(errors)>1e-6)
    check=1;
    return;
end
params=NaN(NumberOfParameters,1);
for iter=1:length(M_.params)
    eval(['params(' num2str(iter) ') = ' M_.param_names{iter} ';'])
end
NumberOfEndogenousVariables=M_.orig_endo_nbr;
for ii=1:NumberOfEndogenousVariables
    varname=M_.endo_names{ii};
    eval(['ys(' int2str(ii) ') =  0 ;']);
end
"""


def _pair(tmp_path, routine):
    path = tmp_path / "example.mod"
    path.write_text(_SOURCE)
    (tmp_path / "example_steadystate.m").write_text(routine)
    return path


def test_zero_centered_outputs_and_checked_diagnostic(tmp_path, capsys):
    path = _pair(tmp_path, _ROUTINE)
    model = read_mod(path)
    assert model.steady_state == {"y": 0., "z": 0.}
    assert model.parameter_values["slope"] == pytest.approx(.4)
    assert model.recalibrate({"target": .2000001}).parameter_values["slope"] == pytest.approx(.4000002)
    with pytest.raises(ModelError, match="residual 2 returned check=1"):
        model.recalibrate({"target": .199})
    with pytest.raises(ModelError, match="display"):
        model.recalibrate({"target": 0.})
    assert "Implied slope" not in capsys.readouterr().out


def test_commented_residuals_do_not_create_a_guard(tmp_path):
    start = _ROUTINE.index("errors=")
    stop = _ROUTINE.index("params=NaN")
    routine = _ROUTINE[:start] + "".join("% " + row for row in
                                        _ROUTINE[start:stop].splitlines(True)) + _ROUTINE[stop:]
    model = read_mod(_pair(tmp_path, routine), params={"target": .25})
    assert model.parameter_values["slope"] == pytest.approx(.5)


@pytest.mark.parametrize(("before", "after"), [
    ("fprintf('", "fprintf(2,'"),
    ("fprintf('", "fprintf=0;\nfprintf('"),
    ("%4.3f", "%s"),
    ("%4.3f", "%4.3f%f"),
    ("slope/target)", "slope/target); disp(1)"),
    ("slope/target)", "slope/target,2)"),
    ("slope/target)", "unknown_name)"),
    ("slope/target)", "system('echo 1'))"),
    ("errors", "target"),
    ("errors", "params"),
    ("errors", "slope"),
    ("errors", "z"),
    ("errors(1)", "errors(2)"),
    ("errors(2)", "other(2)"),
    ("NaN(2,1)", "NaN(65,1)"),
    ("NaN(2,1)", "NaN(2,2)"),
    ("target-.2;", "target-.2; check=1;"),
    ("target-.2;", "target-unknown;"),
    ("if max", "max=2;\nif max"),
    ("abs(errors)", "abs(other)"),
    ("1e-6", "1e999"),
    (">1e-6", "<1e-6"),
    ("check=1;", "check=0;"),
    ("return;", "return; disp(1);"),
    (" =  0 ;", " =  1 ;"),
    (" =  0 ;", " =  0 ; y=0;"),
    ("slope=2*target;", "y=2;\nslope=2*target;"),
])
def test_malformed_diagnostic_and_output_loops_rejected(tmp_path, before, after):
    path = _pair(tmp_path, _ROUTINE.replace(before, after))
    assert inspect_mod(path).coverage == "incomplete"


def test_check_boundary_is_strict_and_checks_finite_values():
    lines = list(_lines("""
    residual=NaN(1,1);
    residual(1)=gap;
    if max(abs(residual)>1e-4)
       check=1;
       return;
    end
    """))
    defs = {}
    assert consume_checks(lines, defs, _scalar, set())
    assert not lines
    node, = defs.values()
    assert node.parameters() == {"gap"}
    assert node.eval({}, {"gap": -1e-4}) == 0.0
    with pytest.raises(ValueError, match="residual 1"):
        node.eval({}, {"gap": float("nan")})

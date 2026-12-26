"""Bounded affine fixed points for external DSGE calibrations."""
from math import log

import pytest

from puremacro.dsge import ModelError, inspect_mod, read_mod
from puremacro.dsge._steady_file import _lines, _scalar
from puremacro.dsge._steady_linear import consume_linear


_BLOCK = r"""offset = [base; 2];
P = [slope .25
     0     .25];
means = (eye(2,2)-P) \ offset;
xbar = means(1);
ybar = means(2);"""


def test_external_affine_calibration_recomputes_at_each_parameter_vector(tmp_path):
    path = tmp_path / "wedge.mod"
    path.write_text("""
var x y; varexo u v;
parameters slope base xbar ybar;
slope=.5; base=1;
model;
    x=base+slope*x(-1)+.25*y(-1)+u;
    y=2+.25*y(-1)+v;
end;
steady;
""")
    helper = tmp_path / "wedge_steadystate.m"
    helper.write_text(f"""function [ys,params,check]=wedge_steadystate(ys,exo,M_,options_)
params=M_.params;
check=0;
slope=params(1);
base=params(2);
{_BLOCK}
x=xbar;
y=ybar;
params(3)=xbar;
params(4)=ybar;
ys(1)=x;
ys(2)=y;
end
""")
    assert inspect_mod(path).coverage == "complete"
    m = read_mod(path)
    assert m.calibrated_parameters == ("xbar", "ybar")
    assert m.steady_state == pytest.approx({"x": 10/3, "y": 8/3})
    changed = m.recalibrate({"slope": .75, "base": 2})
    assert changed.steady_state == pytest.approx({"x": 32/3, "y": 8/3})
    assert changed.parameter_values["xbar"] == pytest.approx(32/3)
    assert m.parameter_values["xbar"] == pytest.approx(10/3)
    with pytest.raises(ModelError, match="singular"):
        m.recalibrate({"slope": 1})
    helper.write_text(helper.read_text().replace("[base;", "[unknown;"))
    assert inspect_mod(path).coverage == "incomplete"


def test_four_dimensional_fixed_point_preserves_rows_and_named_exports():
    lines = list(_lines(r"""
        b = [b1;b2;b3;b4];
        A = [aa ab ac ad
             ba bb bc bd
             ca cb cc cd
             da db dc dd];
        mu=(eye(4,4)-A)\b;
        second=mu(2);
        first=mu(1);
        third=mu(3);
        last=mu(4);
        x=third;
    """))
    coeff = dict(aa=.25, ab=.25, ac=0, ad=0,
                 ba=0, bb=.5, bc=.25, bd=0,
                 ca=.25, cb=0, cc=.5, cd=.125,
                 da=-.125, db=0, dc=.25, dd=.5,
                 b1=.5, b2=.5, b3=1.5, b4=2.75)
    defs = {}
    assert consume_linear(lines, defs, _scalar)
    assert lines == ["x=third;"]
    assert defs["first"].parameters() == set(coeff)
    assert defs["first"].variables() == set()
    assert {k: v.eval({}, coeff) for k, v in defs.items()} == pytest.approx(
        {"first": 2, "second": 4, "third": 6, "last": 8}
    )


def test_numeric_constants_and_per_call_validation():
    lines = list(_lines(r"""
        c = [1
              -2e-2];
        A = [.5,0;0,p];
        m=(eye(2)-A)\c;
        a=m(1);
        b=m(2);
    """))
    defs = {}
    assert consume_linear(lines, defs, _scalar)
    node = defs["b"]
    assert node.eval({}, {"p": .5}) == pytest.approx(-.04)
    with pytest.raises(ValueError, match="nonfinite"):
        node.eval({}, {"p": float("nan")})
    with pytest.raises(ValueError, match="singular"):
        node.eval({}, {"p": 1})
    assert node.eval({}, {"p": 0}) == pytest.approx(-.02)


@pytest.mark.parametrize(("before", "after"), [
    ("base; 2", "base 2"),
    ("base; 2", "base; 1; 2; 3; 4; 5; 6; 7; 8"),
    ("base; 2", "base; 1e500"),
    ("base; 2", "base; log(2)"),
    ("base; 2", "base; state(1)"),
    ("base; 2", "base; ybar"),
    ("base; 2", "base; means"),
    ("slope .25", "slope-.25"),
    ("slope .25", "slope + .25"),
    ("slope .25", "slope 0 .25"),
    ("slope .25", "slope .25]; disp(1); A=[0"),
    ("eye(2,2)", "eye(2,3)"),
    ("eye(2,2)", "eye(3,3)"),
    ("-P", "-offset"),
    (r"\ offset", r"\ P"),
    (r"\ offset", "* offset"),
    ("means(1);", "means(1); disp(1);"),
    ("means(1)", "means(0)"),
    ("means(2)", "means(3)"),
    ("means(2)", "means(1)"),
    ("ybar = means(2);", ""),
    ("ybar", "xbar"),
    ("ybar", "params"),
    ("ybar", "P"),
])
def test_invalid_blocks_are_atomic(before, after):
    lines = list(_lines(_BLOCK.replace(before, after)))
    existing = {"known": _scalar("1")}
    original = lines.copy(), existing.copy()
    with pytest.raises(ValueError):
        consume_linear(lines, existing, _scalar)
    assert (lines, existing) == original


@pytest.mark.parametrize("symbol", ["eye", "offset", "P", "means"])
def test_detect_temporary_or_function_shadowing(symbol):
    lines = list(_lines(_BLOCK))
    with pytest.raises(ValueError, match="conflicting"):
        consume_linear(lines, {}, _scalar, reserved={symbol})
    with pytest.raises(ValueError, match="conflicting"):
        consume_linear(lines, {symbol: _scalar("0")}, _scalar)


def test_scalar_statement_is_not_consumed():
    lines = ["x=2;"]
    defs = {}
    assert not consume_linear(lines, defs, _scalar)
    assert lines == ["x=2;"] and not defs


@pytest.fixture
def log_model(tmp_path):
    path = tmp_path / "levels.mod"
    path.write_text("""
var x y; varexo u v;
parameters level;
level=2;
model;
    x=log(level)+.2*(x(-2)-log(level))+u;
    y=log(2*exp(x))+v;
end;
steady;
""")
    helper = tmp_path / "levels_steadystate.m"
    helper.write_text("""function [ys,params,check]=levels_steadystate(ys,exo,M_,options_)
params=M_.params;
check=0;
level=params(1);
x=level;
y=x+x;
x = log ( x );
y=log(y);
ys(1)=x;
ys(2)=y;
end
""")
    return path, helper


def test_terminal_logs_export_levels_after_accounting(log_model):
    path, _ = log_model
    model = read_mod(path)
    assert model.steady_state["x"] == pytest.approx(log(2))
    assert model.steady_state["y"] == pytest.approx(log(4))
    changed = model.recalibrate({"level": .25})
    assert changed.steady_state["x"] == pytest.approx(log(.25))
    assert changed.steady_state["y"] == pytest.approx(log(.5))
    assert changed.steady_state["AUX_LAG_x_1"] == pytest.approx(log(.25))
    with pytest.raises(ModelError, match="steady_state_model"):
        model.recalibrate({"level": -1})


@pytest.mark.parametrize(("before", "after"), [
    ("x=level;", ""),
    ("x=level;", "x=log(x);"),
    ("x = log ( x );", "x=log(y);"),
    ("x = log ( x );", "x=log(x);\nx=log(x);"),
    ("x = log ( x );", "x=log(x);\nafter=x;"),
    ("x = log ( x );", "helper=level;\nhelper=log(helper);"),
    ("x = log ( x );", "x=log(x); disp(1);"),
    ("x = log ( x );", "x=log(x)+1;"),
])
def test_log_conversions_must_be_final_and_unambiguous(log_model, before, after):
    path, helper = log_model
    helper.write_text(helper.read_text().replace(before, after))
    assert inspect_mod(path).coverage == "incomplete"
    with pytest.raises(ModelError, match="levels_steadystate.m"):
        read_mod(path)

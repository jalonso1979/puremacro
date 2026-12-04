"""Ordinary two-sided perturbations of parsed piecewise equations."""
import numpy as np
import pytest

from puremacro.dsge import load_mod, read_mod
from puremacro.dsge.build import ModelError
from puremacro.dsge.dynare import _resolve_parsed_dag_model


def source(term):
    return ("var x; varexo e; parameters a; a=.1; model; "
            "[name='capital law'] x=.4*x(-1)+a*" + term + "+e; "
            "end; initval; x=0; end;")


@pytest.mark.parametrize("term", ["abs(x(-1))", "max(x(-1),0)", "min(0,x(-1))", "sign(x(-1))"])
def test_first_order_switch_names_equation_and_state(term):
    assert not read_mod(source(term))._dag.is_linear
    with pytest.raises(ModelError, match=r"capital law.*x_\{t-1\}.*branch values"):
        load_mod(source(term), order=1)


def test_cubic_kink_depends_on_order_and_calibration():
    model = read_mod(source("abs(x(-1))^3"))
    first = model.solve(order=1)
    np.testing.assert_allclose(first.decision_rules().ghx, [[.4]])
    np.testing.assert_allclose(first.solve(order=2).decision_rules().ghxx, [[0.]])
    with pytest.raises(ModelError, match=r"Order 3 derivative.*-0\.6 and 0\.6"):
        first.solve(order=3)
    np.testing.assert_allclose(first.solve(order=3, params={"a": 0}).decision_rules().ghxxx, 0)
    with pytest.raises(ModelError, match="Order 3 derivative"):
        first.solve(order=3)


@pytest.mark.parametrize("term", ["abs(x(-1))^2", "abs(x(-1))*abs(x(-1))", "abs(x(-1)^2)"])
def test_smooth_compositions_keep_nonzero_curvature(term):
    dr = load_mod(source(term), order=3).decision_rules()
    np.testing.assert_allclose(dr.ghxx, [[.2]])
    np.testing.assert_allclose(dr.ghxxx, [[0.]])


def test_interior_and_fixed_reference_have_no_dynamic_switch():
    interior = source("abs(x(-1))").replace("x=.4", "x=.5+.4").replace("x=0;", "x=1;")
    np.testing.assert_allclose(load_mod(interior, order=2).decision_rules().ghx, [[.5]])
    fixed = load_mod(source("sign(STEADY_STATE(x))"), order=2)
    np.testing.assert_allclose(fixed.decision_rules().ghx, [[.4]])


def test_mixed_derivative_at_switch():
    model = read_mod("var x y; varexo e; model; "
                     "x=.4*x(-1)+x(-1)*abs(y(-1))+e; y=.3*y(-1)+e; "
                     "end; initval; x=0; y=0; end;")
    model.solve(order=1)
    with pytest.raises(ModelError, match=r"Order 2 derivative.*'x'.*'y'"):
        model.solve(order=2)


@pytest.mark.parametrize("term", [
    "min(.3*x(-1), 1+1e25*x(-1))",
    "max(.3*x(-1), -1+1e25*x(-1))",
])
def test_interior_minmax_selects_small_derivative_without_cancellation(term):
    text = "var x; varexo e; model; x=" + term + "+e; end; initval; x=0; end;"
    dr = load_mod(text, order=3).decision_rules()
    np.testing.assert_allclose(dr.ghx, [[.3]], atol=0, rtol=0)
    np.testing.assert_array_equal(dr.ghxx, [[0.]])
    np.testing.assert_array_equal(dr.ghxxx, [[0.]])


def test_sign_intersections_check_lower_dimensional_regimes():
    # All open quadrants have zero for the nonlinear term. On x(-1)=0 the
    # term equals sign(y(-1)), including arbitrarily close to the expansion.
    model = read_mod("var x y; varexo e; model; "
                     "x=.4*x(-1)+(1-sign(x(-1))^2)*sign(y(-1))+e; "
                     "y=.3*y(-1)+e; end; initval; x=0; y=0; end;")
    with pytest.raises(ModelError, match="Order 0 derivative"):
        model.solve(order=1)


@pytest.mark.parametrize("relation", ["<", "<=", ">", ">="])
def test_relational_kink_in_named_equation(relation):
    term = f"(x(-1)*(x(-1){relation}0))"
    with pytest.raises(ModelError, match=r"capital law.*Order 1 derivative.*-0\.5 and -0\.4"):
        load_mod(source(term))


@pytest.mark.parametrize("term", ["((x(-1)==0)-1)", "(x(-1)!=0)"])
def test_equality_uses_value_on_the_switching_surface(term):
    with pytest.raises(ModelError, match=r"capital law.*Order 0 derivative"):
        load_mod(source(term))


def test_relational_indicators_preserve_available_orders_and_interior():
    cubic = read_mod(source("(x(-1)^3*(x(-1)>=0))"))
    np.testing.assert_array_equal(cubic.solve(order=2).decision_rules().ghxx, [[0.]])
    with pytest.raises(ModelError, match="Order 3 derivative"):
        cubic.solve(order=3)
    smooth = load_mod(source("(x(-1)*(x(-1)>=0)+x(-1)*(x(-1)<0))"), order=3)
    np.testing.assert_allclose(smooth.decision_rules().ghx, [[.5]])
    np.testing.assert_array_equal(smooth.decision_rules().ghxxx, [[0.]])
    interior = load_mod(source("(x(-1)*(x(-1)>-1))"), order=2)
    np.testing.assert_allclose(interior.decision_rules().ghx, [[.5]])


@pytest.mark.parametrize(("relation", "slope"), [("==", .4), ("!=", .5)])
def test_product_with_point_indicator_uses_its_actual_smooth_extension(relation, slope):
    dr = load_mod(source(f"x(-1)*(x(-1){relation}0)"), order=3).decision_rules()
    np.testing.assert_allclose(dr.ghx, [[slope]])
    np.testing.assert_array_equal(dr.ghxx, [[0.]])
    np.testing.assert_array_equal(dr.ghxxx, [[0.]])


def test_parsed_dag_recalibration_checks_expansion_point():
    model = read_mod(source("abs(x(-1))"))
    with pytest.raises(ModelError, match="capital law.*Order 1 derivative"):
        _resolve_parsed_dag_model(model._dag, {})


def test_numerical_steady_state_cannot_choose_one_side_of_a_kink():
    from_guess = source("abs(x(-1))").replace("x=0; end;", "x=.9; end;")
    with pytest.raises(ModelError, match="capital law.*Order 1 derivative"):
        load_mod(from_guess)
    # The cubic kink still has first and second derivatives at this steady state.
    cubic = read_mod(from_guess.replace("abs(x(-1))", "abs(x(-1))^3"))
    np.testing.assert_allclose(cubic.solve(order=2).decision_rules().ghxx, [[0.]], atol=1e-14)
    with pytest.raises(ModelError, match="capital law.*Order 3 derivative"):
        cubic.solve(order=3)


def test_small_interior_steady_state_keeps_its_actual_branch():
    interior = source("abs(x(-1))").replace("x=.4", "x=.5e-10+.4")
    for guess in ("0", ".9", "1e-10"):
        model = load_mod(interior.replace("x=0; end;", f"x={guess}; end;"))
        np.testing.assert_allclose(model.decision_rules().ghx, [[.5]], atol=1e-14)


def test_inactive_minmax_derivative_has_no_evaluation_side_effects():
    text = "var x; varexo e; model; x=max(.3*x(-1),-1+sqrt(x(-1)^2))+e; end; initval; x=0; end;"
    with np.errstate(invalid="raise", divide="raise"):
        dr = load_mod(text, order=3).decision_rules()
    np.testing.assert_array_equal(dr.ghx, [[.3]])
    np.testing.assert_array_equal(dr.ghxx, [[0.]])
    np.testing.assert_array_equal(dr.ghxxx, [[0.]])


def test_explicit_unchecked_expansion_point_is_preserved():
    from puremacro.dsge import build_dynare, parse_mod

    parsed = parse_mod(source("abs(x(-1))"))
    model = build_dynare(parsed["equations"], variables=["x"], shocks=["e"],
                         params={"a": .1}, steady_state={"x": 1.}, check_steady_state=False)
    assert model.steady_state["x"] == 1.
    assert model.decision_rules().ghx.iloc[0, 0] == .5


def test_recalibration_cannot_accept_old_nearby_steady_state_as_interior():
    text = source("abs(x(-1))").replace("parameters a;", "parameters a c; c=.5e-10;")
    text = text.replace("x=.4", "x=c+.4").replace("x=0; end;", "x=1e-10; end;")
    model = load_mod(text)
    with pytest.raises(ModelError, match="capital law.*Order 1 derivative"):
        model.solve(params={"c": 0.})

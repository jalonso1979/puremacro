"""Independent analytical checks for nonlinear, multi-period expectations."""
import numpy as np
import pytest

from puremacro.dsge import load_mod
from puremacro.dsge._parser import parse_mod_to_dag


@pytest.mark.filterwarnings("ignore:forecast-error variance is zero for AUX_EXPECTED")
@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("k", [2, 3])
def test_joint_multiperiod_payoff_retains_conditional_variance(order, k):
    # The unconditional mean of E_t[x(t+k)^2] is Var(x), by the tower property.
    source = f"""
    var x q; varexo e;
    model; x=.5*x(-1)+e; q=x+x(+{k})^2; end;
    steady_state_model; x=0; q=0; end;
    shocks; var e; stderr .1; end;
    """
    model = load_mod(source, order=order)
    q = model.theoretical_moments().moments.loc["q", "Mean"]
    np.testing.assert_allclose(q, .1**2/(1-.5**2), atol=1e-12)


@pytest.mark.filterwarnings("ignore:forecast-error variance is zero for AUX_EXPECTED")
@pytest.mark.parametrize("order", [2, 3])
def test_joint_multiperiod_payoff_retains_conditional_covariance(order):
    # E[x(t+2)*y(t+2)] equals E[xy] for stationary correlated AR(1)s.
    source = """
    var x y q; varexo u v;
    model;
        x=.5*x(-1)+u;
        y=.2*y(-1)+v;
        q=x+x(+2)*y(+2);
    end;
    steady_state_model; x=0; y=0; q=0; end;
    shocks; var u; stderr .1; var v; stderr .2; corr u,v=-.6; end;
    """
    model = load_mod(source, order=order)
    q = model.theoretical_moments().moments.loc["q", "Mean"]
    np.testing.assert_allclose(q, -.6*.1*.2/(1-.5*.2), atol=1e-12)


def test_joint_payoff_steady_state_and_guess_track_recalibration():
    parsed = parse_mod_to_dag("""
    var x q; varexo e; parameters a; a=2;
    model; x=a; q=(x(+3)+e)^2; end;
    steady_state_model; x=a; q=a^2; end;
    initval; x=a; q=a^2; end;
    """)
    for evaluate in (parsed.evaluate_steady_state, parsed.evaluate_initval):
        levels = evaluate({"a": 3})
        assert levels["AUX_EXPECTED_1"] == 9
        assert levels["AUX_EXPECTED_2"] == 9

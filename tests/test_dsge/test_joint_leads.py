"""Independent analytical checks for nonlinear, multi-period expectations."""
import numpy as np
import pytest

from puremacro.dsge import load_mod, read_mod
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


DETERMINISTIC = {
    "setup": "perfect_foresight_setup(periods=20);",
    "solver": "perfect_foresight_setup(periods=20); perfect_foresight_solver;",
    "simul": "simul(periods=20);",
}


@pytest.mark.filterwarnings("ignore:forecast-error variance is zero for AUX_EXPECTED")
@pytest.mark.parametrize("command", DETERMINISTIC.values(), ids=DETERMINISTIC.keys())
@pytest.mark.parametrize("order", [2, 3])
def test_a_deterministic_command_does_not_change_the_stochastic_solution(command, order):
    # x is AR(1) with rho = .6 and s.d. .2; E[x(+2)^2] = Var(x) = .04/.64 and
    # E[exp(x(+2))] = 1 + Var(x)/2 to second order, whatever else the file runs.
    model_text = """
    var x q p; varexo e;
    model; x=.6*x(-1)+e; q=x(+2)^2; p=exp(x(+2)); end;
    initval; x=0; q=0; p=1; end;
    shocks; var e; stderr .2; end;
    """
    variance = .2**2 / (1 - .6**2)
    stochastic = f"stoch_simul(order={order}, irf=0);"
    for text in (model_text + command + stochastic, model_text + stochastic + command):
        solutions = [
            load_mod(text, order=order).theoretical_moments(),
            load_mod(text, order=1).stoch_simul(order=order, irf=0).theoretical_moments,
            read_mod(text).solve(order=order).theoretical_moments(),
            read_mod(text).execute_mod_commands().stoch_simul.theoretical_moments,
            load_mod(text, order=1).execute_mod_commands(ordered=True).stoch_simul.theoretical_moments,
        ]
        for moments in solutions:
            means = moments.moments["Mean"]
            np.testing.assert_allclose(means["q"], variance, atol=1e-12)
            np.testing.assert_allclose(means["p"], 1 + variance / 2, atol=1e-12)


def test_deterministic_paths_keep_dated_boundary_conditions():
    # q_t = x_t + x_{t+2}^2 along x_t = .5^(t-1) x_1. The value assigned to
    # x two dates past the horizon is a boundary condition on the lead of x.
    text = """
    var x q; varexo e;
    model; x=.5*x(-1)+e; q=x+x(+2)^2; end;
    initval; x=0; q=0; end;
    shocks; var e; stderr .1; var e; periods 1; values .3; end;
    simul(periods=6);
    stoch_simul(order=2, irf=0);
    """
    x = .3 * .5 ** np.arange(8)
    expected = np.column_stack([x[:6], x[:6] + np.r_[x[2:6], 0, 0]**2])
    shocks = np.r_[.3, np.zeros(5)].reshape(-1, 1)
    results = [
        read_mod(text).execute_mod_commands().perfect_foresight,
        load_mod(text, order=1).execute_mod_commands().perfect_foresight,
        load_mod(text, order=1).perfect_foresight(periods=6, shocks=shocks),
        read_mod(text).solve_perfect_foresight(periods=6, shocks=shocks),
    ]
    for result in results:
        np.testing.assert_allclose(result.path[["x", "q"]], expected, atol=1e-12)
        assert "AUX_LEAD_x_1" in result.path

    # Boundary arrays in the solved model's own variable order still work.
    model = load_mod(text, order=1)
    start = model.steady_state.copy()
    start["x"] = .4
    moved = model.perfect_foresight(periods=6, y_init=start.to_numpy(), y_end=model.steady_state.to_numpy())
    np.testing.assert_allclose(moved.path["x"], .4 * .5 ** np.arange(1, 7), atol=1e-12)

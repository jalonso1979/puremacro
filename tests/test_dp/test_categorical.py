"""Independent checks of controlled categorical transitions and timing."""

from importlib.resources import files
from itertools import product

import numpy as np
import pytest

from puremacro import dp

TRAIN = files("puremacro.dp").joinpath("_examples/training.mod").read_text()


@pytest.mark.parametrize("method", ["policy_iteration", "vfi"])
def test_training_vs_exact_continuous_maximum_and_independent_stationary_system(method):
    # Conditional on the discrete training choice, expected continuation
    # is affine in effort. The exact optimum follows from a scalar FOC.
    s = dp.solve_mod(TRAIN, method=method)
    V = np.zeros(3)
    dx = np.array([[-0.50, 0.47, 0.03], [0.0, -0.10, 0.10], [0.0, 0.0, 0.0]])
    base = np.array([[0.80, 0.16, 0.04], [0.10, 0.82, 0.08], [0.10, 0.06, 0.84]])
    train = np.array([[-0.10, -0.02, 0.12], [0.0, -0.20, 0.20], [0.0, 0.0, 0.0]])
    for _ in range(1000):
        effort = np.clip(0.94 * (dx @ V) / 1.2, 0, 1)
        d = (0.94 * (train @ V) > 0.19).astype(int)
        P = base + dx * effort[:, None] + train * d[:, None]
        new = np.array([0.5, 1, 1.6]) - 0.19 * d - 0.6 * effort**2 + 0.94 * (P @ V)
        if np.max(abs(new - V)) < 1.0e-13:
            break
        V = new
    np.testing.assert_allclose(s.V[:, 0], V, rtol=0, atol=2e-9)
    np.testing.assert_array_equal(s.policy("train")[:, 0], d)
    np.testing.assert_allclose(s.policy("search")[:, 0], effort, rtol=0, atol=1.0e-7)
    np.testing.assert_allclose(s.raw.transition.toarray(), P, atol=8e-8)
    mu = np.linalg.solve((P.T - np.eye(3)) + np.ones((3, 3)), np.ones(3))
    np.testing.assert_allclose(s.distribution[:, 0], mu, atol=1.0e-7)
    np.testing.assert_allclose(s.policy("grade(+1)^2")[:, 0], P @ [0, 1, 4], atol=1.0e-7)
    assert s.aggregates["mobility"] == pytest.approx(mu @ np.triu(P, 1).sum(1), abs=1.0e-7)
    assert s.raw.bellman_residual < 1.0e-10
    assert s.raw.value_error_bound is None
    assert "categorical" in dp.explain_mod(TRAIN)
    assert "search" in dp.explain_mod(TRAIN)
    panel = s.simulate(25000, periods=8, seed=66, record=["grade", "grade(+1)", "search", "train"])
    np.testing.assert_array_equal(panel["grade(+1)"][:, :-1], panel["grade"][:, 1:])
    np.testing.assert_allclose(panel["search"], effort[panel["grade"].astype(int)], atol=1.0e-7)
    assert np.mean(panel["grade"] == 0) == pytest.approx(mu[0], abs=0.005)


def test_arbitrary_levels_two_draws_and_joint_shocks():
    m = (
        dp.Model()
        .parameters(beta=0.86)
        .state("g", [2, 5, 9])
        .state("flag", [0, 1])
        .exogenous("z", dp.Markov([1, 2], [[0.8, 0.2], [0.4, 0.6]]))
        .discrete("d", [0, 1])
        .categorical("flag", [".1*z", "1-.1*z"])
        .categorical("g", [".2-.1*d", ".2", ".6+.1*d"])
        .reward("g*z - .5*d + flag")
    )
    s = m.solve(method="policy_iteration")
    P = np.zeros((12, 12))
    for i, (g, h, z) in enumerate(product([2, 5, 9], [0, 1], [1, 2])):
        d = s.policy("d")[i // 2, i % 2]
        law = np.kron([0.2 - 0.1 * d, 0.2, 0.6 + 0.1 * d], [0.1 * z, 1 - 0.1 * z])
        P[i] = np.kron(law, [[0.8, 0.2], [0.4, 0.6]][z - 1])
    np.testing.assert_allclose(s.raw.transition.toarray(), P, atol=1e-14)
    np.testing.assert_allclose(s.distribution.ravel() @ P, s.distribution.ravel(), atol=1e-13)
    np.testing.assert_allclose(s.policy("flag(+1)*g(+1)").ravel(), P @ s.policy("flag*g").ravel())
    np.testing.assert_allclose(
        s.V.ravel(), np.linalg.solve(np.eye(12) - 0.86 * P, s.policy("g*z-.5*d+flag").ravel())
    )


def test_savings_and_job_risk_with_finite_life_and_survival():
    # No assets initially. A positive continuation payoff induces saving.
    src = """
    parameters beta; beta=.9;
    state a=[0,1,2]; state grade=[0,1,2];
    horizon=2; survival=[.8,0];
    bellman; choose a(+1); p=.2*a(+1); maximize a*3 - a(+1) + grade; end;
    transitions; grade(+1) ~ categorical([.5-p,.3,.2+p]); end;
    """
    s = dp.solve_mod(src)
    np.testing.assert_allclose(s.policy("a(+1)")[:, 0, 0], [2, 0])
    assert s.V[0, 0, 0] == pytest.approx(-2 + 0.9 * 0.8 * (6 + 0.3 + 1.2))
    np.testing.assert_allclose(s.distribution[1, :, 0], [0] * 6 + [0.1, 0.3, 0.6])
    panel = s.simulate(30000, seed=75, record=["a", "grade", "a(+1)", "grade(+1)"])
    assert panel.alive[:, 1].mean() == pytest.approx(0.8, abs=0.01)
    np.testing.assert_array_equal(panel["grade(+1)"][:, 0], panel["grade"][:, 1])
    assert np.mean(panel["grade"][:, 1]) == pytest.approx(1.5, abs=0.015)


def test_fixed_discrete_choices_against_exhaustive_policy_search():
    m = (
        dp.Model()
        .state("x", [1, 2, 4])
        .parameters(beta=0.96)
        .discrete("d", [0, 1, 2])
        .reward("x-.2*d")
        .subject_to("d<=x")
        .categorical("x", [".5-.2*d", ".3", ".2+.2*d"])
    )
    values = []
    for acts in product(range(3), repeat=3):
        if acts[0] == 2:
            continue
        d = np.array(acts)
        P = np.column_stack([0.5 - 0.2 * d, np.full(3, 0.3), 0.2 + 0.2 * d])
        values.append(np.linalg.solve(np.eye(3) - 0.96 * P, [1, 2, 4] - 0.2 * d))
    for method in ("policy_iteration", "vfi"):
        s = m.solve(method=method, tol=1e-10)
        np.testing.assert_allclose(s.V[:, 0], np.max(values, axis=0), atol=3e-9, rtol=0)
        assert s.raw.value_error_bound == pytest.approx(s.raw.bellman_residual / 0.04)


@pytest.mark.parametrize(
    "old,new,reason",
    [
        ("p0, 1-p0-p2, p2", "p0,p2", "probability per"),
        ("p0, 1-p0-p2, p2", ".3,.4,.2", "summing"),
        ("p0, 1-p0-p2, p2", ".7,.4,-.1", "probabilities"),
        ("p0, 1-p0-p2, p2", "p0,,p2", "empty"),
        ("p0, 1-p0-p2, p2", "grade(+1),0,0", "future"),
        ("income - fee", "grade(+1) - fee", "future"),
        ("train <= (grade<2)", "search>0", "continuous bounds"),
        ("train <= (grade<2)", "grade(+1)>0", "future"),
        ("train <= (grade<2)", "grade>5", "feasible"),
        ("train, search", "search", "declared actions"),
        ("continuous search = [0,1]", "continuous search = [1,1]", "increasing"),
        ("beta=.94", "beta=1", "discount"),
        ("method=policy_iteration", "method=egm", "categorical"),
        ("method=policy_iteration", "method=vfi,backend=numba", "categorical"),
        ("grade(+1) ~", "grade(+1)=grade; grade(+1) ~", "duplicate transition"),
    ],
)
def test_reject_invalid_laws_and_mistiming(old, new, reason):
    assert TRAIN.count(old) == 1
    with pytest.raises(dp.ModelSpecError, match=reason):
        dp.solve_mod(TRAIN.replace(old, new))


def test_zero_probability_payoff_and_nested_call():
    src = """parameters beta; beta=.8; state s=[0,1,2];
    bellman; maximize s; end;
    transitions; s(+1) ~ categorical([1-.8-.2,min(1,.8),.2]); end;
    aggregates; avg=log(s(+1)); end;
    solve(method=policy_iteration);
    """
    s = dp.solve_mod(src)
    assert s.aggregates["avg"] == pytest.approx(0.2 * np.log(2.0))
    np.testing.assert_allclose(s.distribution.ravel(), [0, 0.8, 0.2])


def test_branch_optimization_checks_endpoints_and_a_moving_target():
    m = (
        dp.Model()
        .state("g", [2.0, 3.0, 5.0])
        .parameters(beta=0.91)
        .continuous("h", [-0.4, 0.8])
        .reward("-(h-(g-2.6))^2")
        .categorical("g", [0.25, 0.5, 0.25])
    )
    sol = m.solve(method="policy_iteration")
    np.testing.assert_allclose(sol.policy("h")[:, 0], [-0.4, 0.4, 0.8], atol=5e-8)
    np.testing.assert_allclose(sol.to_microframe().data["h"], [-0.4, 0.4, 0.8], atol=5e-8)
    with pytest.raises(RuntimeError, match="converge"):
        m.solve(howard=0, max_iter=1, tol=1e-14)


def test_discontinuous_market_does_not_receive_a_spurious_root():
    src = """parameters beta; beta=.95; state x=[0,1];
    discrete d=[0,1]; price tax=[0,1];
    bellman; choose d; maximize (.5-tax)*d; end;
    transitions; x(+1) ~ categorical([.5,.5]); end;
    aggregates; take=d; end; clear=take-.5;
    solve(method=policy_iteration);
    """
    with pytest.raises(RuntimeError, match="policy jump"):
        dp.solve_mod(src)
    result = dp.solve_mod(src.replace("take-.5", "tax-.75"))
    assert result.prices["tax"] == result.equilibrium.price == pytest.approx(0.75)
    assert result.equilibrium.residual == pytest.approx(0.0)


def test_simultaneous_irreversible_transition_and_categorical_law():
    src = """parameters beta; beta=.95;
    state s=[0,1,2]; state retired=[0,1];
    discrete retire=[0,1];
    bellman; choose retire; maximize s*(1-retire)+retire; end;
    constraints; retire>=retired; end;
    transitions; retired(+1)=retire; s(+1) ~ categorical([.1,.2,.7]); end;
    solve(method=policy_iteration);
    """
    sol = dp.solve_mod(src)
    np.testing.assert_array_equal(sol.policy("retired(+1)"), sol.policy("retire"))
    panel = sol.simulate(200, periods=8, seed=6)
    assert np.all(np.diff(panel["retired"], axis=1) >= 0)


def test_limit_on_cartesian_actions_before_allocation():
    m = (
        dp.Model()
        .parameters(beta=0.9)
        .state("a", np.arange(5000))
        .state("s", [0, 1])
        .categorical("s", [0.5, 0.5])
        .reward("s")
    )
    with pytest.raises(dp.ModelSpecError, match="too large"):
        m.solve()


def test_job_savings_against_exact_effort_at_every_possible_saving_level():
    source = files("puremacro.dp").joinpath("_examples/job_savings.mod").read_text()
    s = dp.solve_mod(source)
    a = np.linspace(0, 3, 21)
    v = np.zeros((len(a), 2))
    for t, wage in reversed(list(enumerate([1.1, 1.15, 1.2, 1.25, 1.2, 1.1]))):
        updated = np.empty_like(v)
        for job, income in enumerate([0.55, wage]):
            # Conditional on next assets, job finding is affine in effort.
            e = np.zeros_like(a) if job else np.clip(0.96 * 0.60 * (v[:, 1] - v[:, 0]) / 1.4, 0, 1)
            p = 0.93 if job else 0.15 + 0.60 * e
            cont = -0.7 * e**2 + 0.96 * ((1 - p) * v[:, 0] + p * v[:, 1])
            c = 1.02 * a[:, None] + income - a[None, :]
            u = np.full_like(c, -np.inf)
            np.log(c, where=c > 0, out=u)
            optimum = np.argmax(u + cont, axis=1)
            updated[:, job] = (u + cont)[np.arange(len(a)), optimum]
            np.testing.assert_allclose(s.policy("assets(+1)")[t, job::2, 0], a[optimum], atol=1e-12)
            np.testing.assert_allclose(s.policy("search")[t, job::2, 0], e[optimum], atol=1e-7)
        v = updated
        np.testing.assert_allclose(s.V[t, :, 0], v.ravel(), atol=1e-10, rtol=0)


def test_unreachable_terminal_payoff_does_not_erase_an_immediate_reward():
    def model():
        return (
            dp.Model()
            .state("s", [0, 1])
            .parameters(beta=0.95)
            .horizon(1, terminal=[[1e20], [0.0]])
            .categorical("s", [0.0, 1.0])
        )

    d = model().discrete("u", [0, 1]).reward("u").solve()
    np.testing.assert_array_equal(d.V, np.ones_like(d.V))
    np.testing.assert_allclose(d.policy("u"), 1)
    f = model().continuous("u", [0, 1]).reward("1-(u-.6)^2").solve()
    np.testing.assert_allclose(f.policy("u"), 0.6, atol=1e-7)


@pytest.mark.parametrize("method", ["vfi", "policy_iteration"])
def test_small_rewards_still_require_control_improvement(method):
    m = (
        dp.Model()
        .state("s", [0, 1])
        .parameters(beta=0.95, scale=1e-10)
        .continuous("u", [0.0, 1.0])
        .reward("scale*(s-.4*u*u)")
        .categorical("s", ["1-u", "u"])
    )
    s = m.solve(method=method)
    np.testing.assert_allclose(s.policy("u"), 1.0)


def test_expected_value_ignores_undefined_payoffs_on_unoccupied_states():
    s = (
        dp.Model()
        .state("s", [0, 1])
        .parameters(beta=0.95)
        .categorical("s", [0.0, 1.0])
        .reward("s")
        .aggregate(avg="log(s)")
        .solve(method="policy_iteration")
    )
    assert s.mean("log(s)") == s.aggregates["avg"] == 0


def test_limit_cumulative_sparse_storage_across_ages():
    m = (
        dp.Model()
        .state("s", [0, 1])
        .parameters(beta=0.95)
        .categorical("s", [0.5, 0.5])
        .exogenous("z", dp.Markov(np.arange(100), np.full((100, 100), 0.01)))
        .reward("s")
        .horizon(300)
    )
    with pytest.raises(ValueError, match="across ages"):
        m.solve()


@pytest.mark.parametrize("terminal", [10.0, 1e20])
def test_common_terminal_value_only_shifts_levels(terminal):
    m = (
        dp.Model()
        .state("s", [0, 1])
        .parameters(beta=0.95)
        .horizon(2, survival=[0.8, 0.7], terminal=[[terminal], [terminal]])
        .categorical("s", [0.0, 1.0])
        .continuous("u", [0, 1])
        .reward("1-(u-.6)^2")
    )
    s = m.solve()
    np.testing.assert_allclose(s.policy("u"), 0.6, atol=1e-7)
    last = 1 + 0.95 * 0.7 * terminal
    np.testing.assert_allclose(s.V[:, 0, 0], [1 + 0.95 * 0.8 * last, last])


def test_feasible_log_zero_is_an_error_even_with_another_valid_action():
    m = (
        dp.Model()
        .state("s", [0, 1])
        .parameters(beta=0.95)
        .categorical("s", [0.5, 0.5])
        .discrete("d", [0, 1])
        .reward("log(d)")
    )
    with pytest.raises(dp.ModelSpecError, match="rewards must be finite"):
        m.solve()
    np.testing.assert_allclose(m.subject_to("d>0").solve().policy("d"), 1)

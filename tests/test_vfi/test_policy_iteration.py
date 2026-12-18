"""Discrete Bellman residuals and sparse stationary policy evaluation."""
from itertools import product
import warnings

import numpy as np
import pytest

from puremacro.vfi import VFIProblem
from puremacro.vfi.distribution import joint_transition_matrix


def _tiny_problem(**options):
    # Asymmetric income persistence and state-dependent costs of investment
    # make both axes of the joint Markov transition matter.
    def reward(d, ap, a, z, *, xp):
        return (2.0 + z) * a - (1.0 + a) * ap + d * (0.3 - z)

    return VFIProblem(
        a_grid=np.arange(2.0), d_grid=np.arange(2.0), z_grid=np.arange(2.0),
        P_z=np.array([[0.85, 0.15], [0.60, 0.40]]),
        return_fn=reward, beta=0.965, options=options,
    )


def _enumerated_optimum(problem):
    # Independent dense systems for all 4^4 deterministic policies.
    all_values = []
    for controls in product(range(4), repeat=4):
        transition = np.zeros((4, 4))
        payoff = np.empty(4)
        for state, control in enumerate(controls):
            a, z = divmod(state, 2)
            d, ap = divmod(control, 2)
            transition[state, 2 * ap:2 * ap + 2] = problem.P_z[z]
            payoff[state] = problem.return_fn(d, ap, a, z, xp=np)
        all_values.append(np.linalg.solve(np.eye(4) - problem.beta * transition, payoff))
    return np.max(all_values, axis=0).reshape(2, 2)


@pytest.mark.parametrize("method", ["vfi", "policy_iteration"])
def test_value_residual_and_policy_against_exhaustive_oracle(method):
    problem = _tiny_problem(method=method, tol=0.03)
    sol = problem.solve()
    optimal = _enumerated_optimum(problem)
    best = np.empty_like(sol.V)
    q_policy = np.empty_like(sol.V)
    for a, z in product(range(2), repeat=2):
        choices = [
            problem.return_fn(d, ap, a, z, xp=np) + problem.beta * (problem.P_z[z] @ sol.V[ap])
            for d, ap in product(range(2), repeat=2)
        ]
        best[a, z] = max(choices)
        q_policy[a, z] = choices[2 * sol.policy_d[a, z] + sol.policy_aprime[a, z]]

    residual = np.max(np.abs(sol.V - best))
    assert sol.bellman_residual == pytest.approx(residual, abs=5e-13)
    assert sol.value_error_bound == pytest.approx(residual / (1 - problem.beta), abs=2e-11)
    assert np.max(abs(sol.V - optimal)) <= sol.value_error_bound + 2e-11
    np.testing.assert_allclose(q_policy, best, atol=1e-11, rtol=0)
    if method == "policy_iteration":
        assert 1 < sol.n_iter < 8
        np.testing.assert_allclose(sol.V, optimal, atol=1e-11, rtol=0)
    else:
        assert sol.bellman_residual != pytest.approx(sol.sup_norm)


def test_sparse_transition_matches_manual_distribution_and_has_sparse_storage():
    P = np.array([[0.1, 0.9], [1.0, 0.0]])
    policy = np.array([[2, 1], [1, 0], [0, 2]])
    matrix = joint_transition_matrix(policy, P, sparse=True)
    assert matrix.nnz == 3 * np.count_nonzero(P)
    expected = np.array([[0, 0, 0, 0, 0.1, 0.9],
                         [0, 0, 1, 0, 0, 0],
                         [0, 0, 0.1, 0.9, 0, 0],
                         [1, 0, 0, 0, 0, 0],
                         [0.1, 0.9, 0, 0, 0, 0],
                         [0, 0, 0, 0, 1, 0]])
    np.testing.assert_array_equal(matrix.toarray(), expected)
    np.testing.assert_array_equal(joint_transition_matrix(policy, P), expected)


def test_first_max_ties_discount_near_one_and_joint_grid():
    def reward(d, kp, hp, k, h, z, *, xp):
        return 0.001 + 0 * (d + kp + hp + k + h + z)

    problem = VFIProblem(
        a_grid=[np.arange(2), np.arange(3)], z_grid=np.arange(1),
        P_z=np.ones((1, 1)), beta=0.9999, d_grid=np.arange(2),
        return_fn=reward, options={"method": "policy_iteration", "max_iter": 2},
    )
    sol = problem.solve()
    assert sol.n_iter == 1
    assert sol.V.shape == (6, 1)
    np.testing.assert_allclose(sol.V, 10.0, atol=2e-11, rtol=0)
    np.testing.assert_array_equal(sol.policy_aprime, 0)
    np.testing.assert_array_equal(sol.policy_d, 0)


def test_policy_iteration_reports_iteration_budget_and_infeasible_state():
    with pytest.raises(RuntimeError, match="1 evaluations .*Bellman residual"):
        _tiny_problem(method="policy_iteration", max_iter=1).solve()
    problem = VFIProblem(
        a_grid=np.arange(2), z_grid=np.arange(1), P_z=np.ones((1, 1)), beta=0.9,
        return_fn=lambda ap, a, z, xp: xp.where(a == 0, -np.inf, ap),
        options={"method": "policy_iteration"},
    )
    with pytest.raises(RuntimeError, match="no feasible action"):
        problem.solve()


@pytest.mark.parametrize("failure", ["rank", "nonfinite", "inaccurate"])
def test_failed_policy_evaluation_cannot_report_convergence(monkeypatch, failure):
    import scipy.sparse.linalg as la

    def failed(lhs, rhs):
        if failure == "rank":
            warnings.warn("singular", la.MatrixRankWarning)
        return np.full_like(rhs, np.nan if failure == "nonfinite" else 1.0)

    monkeypatch.setattr(la, "spsolve", failed)
    with pytest.raises(RuntimeError, match="policy evaluation|residual"):
        _tiny_problem(method="policy_iteration", max_iter=4).solve()


def test_invalid_markov_probabilities_and_solver_controls():
    base = _tiny_problem()
    from dataclasses import replace
    with pytest.raises(ValueError, match="nonnegative"):
        replace(base, P_z=np.array([[1.1, -0.1], [0.5, 0.5]]))
    with pytest.raises(ValueError, match="must contract"):
        replace(base, beta=0.9999999, P_z=np.eye(2) * 1.0000005)
    for options in ({"tol": np.nan}, {"max_iter": 0}, {"method": "unknown"}):
        with pytest.raises(ValueError):
            replace(base, options=options).solve()
    with pytest.raises(ValueError, match="requires backend='numpy'"):
        _tiny_problem(method="policy_iteration").solve("numba")


def test_stationary_cycle_average_keeps_initial_recurrent_class_weights():
    from puremacro.vfi.distribution import push_distribution, stationary_distribution

    # A 2-cycle, a 3-cycle and a transient asset that enters the 3-cycle.
    policy = np.array([1, 0, 3, 4, 2, 4])[:, None]
    P = np.ones((1, 1))
    mu0 = np.array([0.4, 0, 0, 0, 0, 0.6])[:, None]
    mu = stationary_distribution(policy, P, mu0=mu0, max_iter=24)
    np.testing.assert_allclose(mu[:, 0], [0.2, 0.2, 0.2, 0.2, 0.2, 0], atol=1e-14)
    np.testing.assert_allclose(push_distribution(mu, policy, P), mu, atol=1e-14)
    with pytest.raises(RuntimeError, match="did not converge"):
        stationary_distribution(policy, P, mu0=mu0, max_iter=1)


def test_policy_improvement_below_tolerance_still_requires_evaluation():
    # A one-period gain of 9e-9 is worth almost 0.9 when repeated forever.
    from dataclasses import replace

    rewards = np.array([[1.9e-8, -100.0], [1.0, 0.0]])
    problem = VFIProblem(
        a_grid=np.arange(2.), z_grid=np.zeros(1), P_z=np.ones((1, 1)),
        return_fn=lambda ap, a, z, xp: rewards[ap.astype(int), a.astype(int)],
        beta=0.99999999, options={"method": "policy_iteration", "tol": 1e-8},
    )
    with pytest.raises(RuntimeError, match="policy.*chang"):
        replace(problem, options={**problem.options, "max_iter": 1}).solve()
    sol = problem.solve()
    np.testing.assert_array_equal(sol.policy_aprime[:, 0], [0, 1])
    exact = [rewards[0, 0] / (1 - problem.beta), 0.]
    np.testing.assert_allclose(sol.V[:, 0], exact, rtol=1e-12)
    assert sol.n_iter == 2


@pytest.mark.parametrize("beta", [0.999999999, 0.99999999999, np.nextafter(1., 0.)])
def test_constant_flow_near_unit_discount_and_centered_residual(beta):
    from puremacro.vfi.solve import _bellman_residual

    P = np.array([[.7, .3], [.7, .3]])
    problem = VFIProblem(
        a_grid=np.arange(2.), z_grid=np.arange(2.), P_z=P, beta=beta,
        return_fn=lambda ap, a, z, xp: 1. + 0. * (ap + a + z),
        options={"method": "policy_iteration", "max_iter": 2},
    )
    solution = problem.solve()
    exact = 1. / (1. - beta)
    np.testing.assert_allclose(solution.V, exact, rtol=2e-15, atol=0)
    assert np.max(np.abs(solution.V - exact)) <= solution.value_error_bound + np.spacing(exact)
    # At this scale the ordinary update can round back to the wrong value.
    wrong = np.full((2, 2), exact + 16.)
    residual = _bellman_residual(np.ones((1, 2, 2, 2)), wrong, P, beta)
    assert residual == pytest.approx(16. * (1. - beta), abs=2e-16)


def test_roundoff_in_indifferent_choices_does_not_cycle():
    # Every state earns 2 forever. The last state has two optimal actions,
    # and separate sparse evaluations can disagree on the last bit of V.
    reward = np.array([[[2., 1.], [2., 2.]], [[-1., 2.], [-1., 2.]]])
    problem = VFIProblem(
        a_grid=np.arange(2.), z_grid=np.arange(2.), P_z=np.array([[.7, .3]] * 2),
        return_fn=lambda ap, a, z, xp: reward[ap.astype(int), a.astype(int), z.astype(int)],
        beta=.95, options={"method": "policy_iteration", "max_iter": 3},
    )
    solution = problem.solve()
    np.testing.assert_allclose(solution.V, 40., atol=1e-12, rtol=0)
    np.testing.assert_array_equal(solution.policy_aprime, [[0, 1], [0, 0]])


def test_tiny_strict_improvements_survive_scaling_of_rewards():
    # A fixed absolute cutoff on policy improvement loses the entire gain.
    rewards = 1e-23 * np.array([[0., -1.], [-.1, 1.]])
    problem = VFIProblem(
        a_grid=np.arange(2.), z_grid=np.zeros(1), P_z=np.ones((1, 1)),
        return_fn=lambda ap, a, z, xp: rewards[ap.astype(int), a.astype(int)],
        beta=.9, options={"method": "policy_iteration"},
    )
    solution = problem.solve()
    np.testing.assert_array_equal(solution.policy_aprime[:, 0], [1, 1])
    np.testing.assert_allclose(solution.V[:, 0], [8.9e-23, 1e-22], atol=0, rtol=2e-14)


def test_indifferent_between_independent_absorbing_classes():
    # The first state may enter either absorbing class. The numerical
    # level of each class can differ by an ulp as the first action changes.
    rewards = np.array([[0., 0., 2.], [0., 2., -1.], [0., 1., 2.]])
    problem = VFIProblem(
        a_grid=np.arange(3.), z_grid=np.zeros(1), P_z=np.ones((1, 1)),
        return_fn=lambda ap, a, z, xp: rewards[ap.astype(int), a.astype(int)],
        beta=.999, options={"method": "policy_iteration", "max_iter": 6},
    )
    solution = problem.solve()
    np.testing.assert_allclose(solution.V[:, 0], [1998., 2000., 2000.], rtol=3e-15)
    assert solution.policy_aprime[0, 0] in (1, 2)
    np.testing.assert_array_equal(solution.policy_aprime[1:, 0], [1, 2])


def test_roundoff_tie_when_both_relative_action_values_are_zero():
    # States 0 and 2 are identical. The intervening state can visit either.
    reward = np.array([[-1., 0., -1.], [2., -1., 2.], [1., 0., 1.]])
    problem = VFIProblem(
        a_grid=np.arange(3.), z_grid=np.zeros(1), P_z=np.ones((1, 1)),
        return_fn=lambda ap, a, z, xp: reward[ap.astype(int), a.astype(int)],
        beta=.999, options={"method": "policy_iteration", "max_iter": 4},
    )
    solution = problem.solve()
    top = 2. / ((1. - problem.beta) * (1. + problem.beta))
    np.testing.assert_allclose(solution.V[:, 0], [top, problem.beta * top, top], rtol=3e-15)


def test_disconnected_classes_retain_small_levels_and_sparse_storage(monkeypatch):
    import scipy.sparse.linalg as la
    from scipy.sparse import issparse

    flows = np.tile([1., 0., 1.e-24], 20)
    native_solve = la.spsolve

    def check_sparse(matrix, rhs):
        assert issparse(matrix)
        assert matrix.nnz <= 4 * rhs.size
        return native_solve(matrix, rhs)

    monkeypatch.setattr(la, "spsolve", check_sparse)
    problem = VFIProblem(
        a_grid=np.arange(flows.size), z_grid=np.arange(2.), P_z=np.array([[.7, .3]] * 2),
        return_fn=lambda ap, a, z, xp: xp.where(ap == a, flows[a.astype(int)], -np.inf) + 0. * z,
        beta=.999999999, options={"method": "policy_iteration", "max_iter": 1},
    )
    solution = problem.solve()
    expected = np.repeat(flows[:, None] / (1. - problem.beta), 2, axis=1)
    np.testing.assert_allclose(solution.V, expected, rtol=3e-15, atol=0.)


def test_unrepresentable_shock_difference_fails_with_precision_error():
    # Values near 1.4e15 are separated by .25 in float64. The true
    # difference between the two shock values is exactly the flow gap .2.
    problem = VFIProblem(
        a_grid=np.arange(2.), z_grid=np.arange(2.), P_z=np.array([[.7, .3]] * 2),
        return_fn=lambda ap, a, z, xp: .1 + .2 * z + 0. * (ap + a),
        beta=np.nextafter(1., 0.), options={"method": "policy_iteration", "tol": 1e-8},
    )
    with pytest.raises(RuntimeError, match="precision"):
        problem.solve()

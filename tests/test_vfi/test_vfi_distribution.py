from __future__ import annotations

import numpy as np
import pytest

from puremacro.vfi.distribution import joint_transition_matrix, stationary_distribution


def _stationary_of(M):
    # left eigenvector (eigenvalue 1) of a row-stochastic matrix M, normalised
    w, V = np.linalg.eig(M.T)
    v = np.real(V[:, np.argmin(np.abs(w - 1.0))])
    return v / v.sum()


def test_sums_to_one_and_nonneg():
    rng = np.random.default_rng(0)
    n_a, n_z = 6, 3
    pol = rng.integers(0, n_a, size=(n_a, n_z))
    P = rng.random((n_z, n_z)); P = P / P.sum(1, keepdims=True)
    mu = stationary_distribution(pol, P)
    assert mu.shape == (n_a, n_z)
    np.testing.assert_allclose(mu.sum(), 1.0, atol=1e-10)
    assert np.all(mu >= -1e-15)


def test_absorbing_policy_known_dist():
    pol = np.array([[1], [1]])
    P = np.array([[1.0]])
    mu = stationary_distribution(pol, P)
    np.testing.assert_allclose(mu[:, 0], [0.0, 1.0], atol=1e-10)


def test_is_stationary_fixed_point():
    rng = np.random.default_rng(1)
    n_a, n_z = 5, 4
    pol = rng.integers(0, n_a, size=(n_a, n_z))
    P = rng.random((n_z, n_z)); P = P / P.sum(1, keepdims=True)
    mu = stationary_distribution(pol, P)
    mu_half = np.zeros((n_a, n_z))
    z_idx = np.broadcast_to(np.arange(n_z), (n_a, n_z))
    np.add.at(mu_half, (pol, z_idx), mu)
    mu_step = mu_half @ P
    np.testing.assert_allclose(mu_step, mu, atol=1e-9)


def test_matches_joint_eigenvector():
    rng = np.random.default_rng(2)
    n_a, n_z = 4, 3
    pol = rng.integers(0, n_a, size=(n_a, n_z))
    P = rng.random((n_z, n_z)); P = P / P.sum(1, keepdims=True)
    mu = stationary_distribution(pol, P)
    G = joint_transition_matrix(pol, P)
    np.testing.assert_allclose(G.sum(axis=1), np.ones(n_a * n_z), atol=1e-12)
    np.testing.assert_allclose(mu.reshape(-1), _stationary_of(G), atol=1e-8)


def test_z_marginal_matches_exogenous_stationary():
    rng = np.random.default_rng(3)
    n_a, n_z = 7, 4
    pol = rng.integers(0, n_a, size=(n_a, n_z))
    P = rng.random((n_z, n_z)); P = P / P.sum(1, keepdims=True)
    mu = stationary_distribution(pol, P)
    np.testing.assert_allclose(mu.sum(axis=0), _stationary_of(P), atol=1e-8)


def test_validation_errors():
    with pytest.raises(ValueError, match="rows must sum"):
        stationary_distribution(np.array([[0], [1]]), np.array([[0.5]]))
    with pytest.raises(ValueError, match="valid a-grid"):
        stationary_distribution(np.array([[5]]), np.array([[1.0]]))


def test_composition_with_solve():
    from puremacro.vfi import VFIProblem, tauchen

    z_grid, P = tauchen(n=4, rho=0.8, sigma=0.1)
    a_grid = np.linspace(1e-3, 30.0, 60)

    def rf(ap, a, z, r, w, xp=np):
        c = w * xp.exp(z) + (1.0 + r) * a - ap
        return xp.where(c > 0.0, xp.log(xp.maximum(c, 1e-12)), -1e10)

    prob = VFIProblem(a_grid=a_grid, z_grid=z_grid, P_z=P, return_fn=rf,
                      beta=0.95, params={"r": 0.03, "w": 1.0})
    sol = prob.solve("numpy")
    mu = prob.stationary_distribution(sol)
    assert mu.shape == (60, 4)
    np.testing.assert_allclose(mu.sum(), 1.0, atol=1e-10)
    assert np.all(mu >= -1e-15)
    np.testing.assert_allclose(mu.sum(axis=0), _stationary_of(P), atol=1e-6)


def test_push_distribution_one_step_matches_manual():
    rng = np.random.default_rng(11)
    n_a, n_z = 6, 3
    pol = rng.integers(0, n_a, size=(n_a, n_z))
    P = rng.random((n_z, n_z)); P = P / P.sum(1, keepdims=True)
    mu = rng.random((n_a, n_z)); mu = mu / mu.sum()
    from puremacro.vfi.distribution import push_distribution
    got = push_distribution(mu, pol, P)
    # manual Tan step
    mu_half = np.zeros((n_a, n_z))
    z_idx = np.broadcast_to(np.arange(n_z), (n_a, n_z))
    np.add.at(mu_half, (pol, z_idx), mu)
    expected = mu_half @ P
    np.testing.assert_allclose(got, expected, atol=1e-15)
    np.testing.assert_allclose(got.sum(), 1.0, atol=1e-12)  # mass conserved


def test_push_iterated_equals_stationary():
    from puremacro.vfi.distribution import push_distribution
    rng = np.random.default_rng(12)
    n_a, n_z = 5, 4
    pol = rng.integers(0, n_a, size=(n_a, n_z))
    P = rng.random((n_z, n_z)); P = P / P.sum(1, keepdims=True)
    mu = np.full((n_a, n_z), 1.0 / (n_a * n_z))
    for _ in range(20000):
        nxt = push_distribution(mu, pol, P)
        if np.max(np.abs(nxt - mu)) < 1e-14:
            mu = nxt
            break
        mu = nxt
    np.testing.assert_allclose(mu, stationary_distribution(pol, P), atol=1e-10)


def test_tiny_absorption_rate_eliminates_all_transient_mass():
    P = np.array([[1., 0.], [1e-25, 1.]])
    pol = np.zeros((1, 2), dtype=int)
    initial = [[0., 1.]]
    np.testing.assert_array_equal(stationary_distribution(pol, P, mu0=initial), [[1., 0.]])
    for budget in (1, 2, 24):
        with pytest.raises(RuntimeError, match="did not converge"):
            stationary_distribution(pol, P, mu0=initial, max_iter=budget)


def test_rare_recurrent_transitions_use_relative_exit_rates():
    P = np.array([[1., 1e-25], [3e-25, 1.]])
    mu = stationary_distribution(np.zeros((1, 2), dtype=int), P, mu0=[[1., 0.]])
    np.testing.assert_allclose(mu, [[.75, .25]], atol=1e-15)


def test_small_absorption_rates_in_a_transient_cycle_preserve_class_weights():
    # Starting from state 0, conditional exit to class 2 versus 3 has odds
    # epsilon : 3*epsilon to double precision, even when 1-epsilon rounds to 1.
    e = 1e-25
    P = np.array([[0., 1.-e, e, 0.], [1.-3*e, 0., 0., 3*e],
                  [0., 0., 1., 0.], [0., 0., 0., 1.]])
    mu = stationary_distribution(np.zeros((1, 4), dtype=int), P, mu0=[[.8, 0., .2, 0.]])
    np.testing.assert_allclose(mu, [[0., 0., .4, .6]], atol=3e-16)


def test_periodic_classes_with_coprime_periods_do_not_require_joint_cycle():
    periods = (7, 11, 13, 17, 19)
    policy = []
    expected = []
    total = sum(periods) + len(periods)
    for period in periods:
        offset = len(policy)
        policy.extend(offset + (j + 1) % period for j in range(period))
        policy.append(offset)  # one uniformly populated transient per class
        expected.extend([(period + 1) / total / period] * period + [0.])
    assert np.lcm.reduce(periods) > 100_000
    result = stationary_distribution(np.asarray(policy)[:, None], [[1.]])
    np.testing.assert_allclose(result[:, 0], expected, rtol=1e-14, atol=1e-15)


def test_sparse_recurrent_class_with_rare_bridges_matches_detailed_balance():
    # Two well-mixed arcs communicate via two weak links. Stationary weights
    # are known exactly from w_i P_ij = w_j P_ji; both arcs must get their share.
    size = 181
    states = np.arange(size)
    weights = np.linspace(1., 3., size)
    edge = np.full(size, .125)
    edge[[0, 92]] = 1e-25
    P = np.zeros((size, size))
    P[states, (states+1) % size] = edge / weights
    P[states, (states-1) % size] = np.roll(edge, 1) / weights
    P[states, states] = 1. - P.sum(axis=1)
    result = stationary_distribution(np.zeros((1, size), dtype=int), P)
    np.testing.assert_allclose(result[0], weights / weights.sum(), rtol=2e-13, atol=1e-15)


def test_explicit_forward_budget_counts_actual_transitions():
    policy = np.array([[1], [2], [3], [3]])
    initial = np.array([[1.], [0.], [0.], [0.]])
    with pytest.raises(RuntimeError, match="did not converge in 2 iterations"):
        stationary_distribution(policy, [[1.]], mu0=initial, max_iter=2)
    result = stationary_distribution(policy, [[1.]], mu0=initial, max_iter=3)
    np.testing.assert_array_equal(result[:, 0], [0., 0., 0., 1.])


def test_subnormal_recurrent_rates_preserve_the_rare_state():
    e = 1e-310
    P = np.array([[0., 1., 0.], [e, 0., 1.], [e, 1., 0.]])
    result = stationary_distribution(np.zeros((1, 3), dtype=int), P)
    np.testing.assert_allclose(result[0, 0] / e, 1., atol=1e-12)
    np.testing.assert_allclose(result[0, 1:], [.5, .5], atol=1e-12)

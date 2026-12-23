"""Ergodic second moments of Markov-switching solutions with regime intercepts.

With y_t = c(s_t) + T(s_t) y_{t-1} + R(s_t) eps_t the unconditional variance has
three parts: shocks, switching intercepts, and their propagation through y_{t-1}.
The references below never call the moment code under test: a closed form for the
scalar case and a direct recursion on E[y | s] and E[y y' | s] for the matrix case.
"""
from __future__ import annotations

import numpy as np
import pytest

from puremacro.dsge.markov_switching import solve_ms_dsge


def _scalar(c, rho, sigma, P):
    """y_t = c(s) + rho y_{t-1} + sigma e_t as a structural system with A = 0."""
    S = len(c)
    one = np.eye(1)
    return solve_ms_dsge(
        [0.0 * one] * S, [-one] * S, [rho * one] * S, [sigma * one] * S, P,
        K=[np.array([v]) for v in c],
    )


def _two_state_ar1_variance(delta, rho, sigma, P):
    """Var(y) when an AR(1) is driven by a two-state chain and white noise.

    The intercept takes two values delta apart, so it is a two-state Markov chain
    with variance delta^2 pi_1 pi_2 and autocorrelation lam^k, lam = p11 + p22 - 1
    (Hamilton 1994, Time Series Analysis, section 22.2). Passing a process with
    autocorrelation lam^k through 1/(1 - rho L) multiplies its variance by
    (1 + rho lam) / ((1 - rho^2)(1 - rho lam)); white noise gives sigma^2/(1 - rho^2).
    """
    p12, p21 = P[0][1], P[1][0]
    pi1, pi2 = p21 / (p12 + p21), p12 / (p12 + p21)
    lam = 1.0 - p12 - p21
    filtered = delta**2 * pi1 * pi2 * (1 + rho * lam) / ((1 - rho**2) * (1 - rho * lam))
    return filtered + sigma**2 / (1 - rho**2)


@pytest.mark.parametrize("c, rho, sigma, P", [
    ((0.0, 2.0), 0.8, 0.5, [[0.95, 0.05], [0.10, 0.90]]),
    ((0.0, 0.3), 0.5, 1.0, [[0.90, 0.10], [0.20, 0.80]]),
    ((-1.0, 1.0), 0.0, 1e-3, [[0.99, 0.01], [0.01, 0.99]]),
    ((3.0, 3.0), 0.9, 0.2, [[0.70, 0.30], [0.60, 0.40]]),  # common intercept: no extra variance
])
def test_scalar_variance_with_switching_intercept_matches_closed_form(c, rho, sigma, P):
    res = _scalar(c, rho, sigma, P)
    pi1 = P[1][0] / (P[0][1] + P[1][0])
    mean = (pi1 * c[0] + (1 - pi1) * c[1]) / (1 - rho)
    assert res.ergodic_mean.iloc[0] == pytest.approx(mean, rel=1e-12, abs=1e-14)
    expected = _two_state_ar1_variance(c[1] - c[0], rho, sigma, P)
    assert res.ergodic_cov.iloc[0, 0] == pytest.approx(expected, rel=1e-10)


def _brute_force_moments(c, T, R, Sigma, P, iterations=4000):
    """Iterate E[y_t | s_t] and E[y_t y_t' | s_t] to their fixed point."""
    P = np.asarray(P, dtype=float)
    S, n = len(c), len(c[0])
    pi = np.linalg.matrix_power(P, 4096)[0]
    back = (pi[:, None] * P / pi[None, :]).T  # back[j, i] = Pr(s_{t-1} = i | s_t = j)
    m = np.zeros((S, n))
    V = np.zeros((S, n, n))
    for _ in range(iterations):
        m_lag = back @ m
        V_lag = np.einsum("ji,iab->jab", back, V)
        m = np.array([c[j] + T[j] @ m_lag[j] for j in range(S)])
        V = np.array([
            np.outer(c[j], c[j]) + np.outer(c[j], T[j] @ m_lag[j]) + np.outer(T[j] @ m_lag[j], c[j])
            + T[j] @ V_lag[j] @ T[j].T + R[j] @ Sigma @ R[j].T
            for j in range(S)
        ])
    mean = pi @ m
    return mean, np.einsum("j,jab->ab", pi, V) - np.outer(mean, mean)


def test_matrix_covariance_with_switching_everything_matches_direct_recursion():
    # Three regimes with different dynamics, loadings and intercepts, correlated shocks.
    P = np.array([[0.85, 0.10, 0.05], [0.20, 0.70, 0.10], [0.05, 0.25, 0.70]])
    T = [np.array([[0.7, 0.1], [0.0, 0.5]]), np.array([[0.3, -0.2], [0.4, 0.6]]), np.array([[0.9, 0.0], [0.1, 0.2]])]
    R = [np.array([[1.0, 0.0], [0.3, 0.5]]), np.array([[0.2, 0.1], [0.0, 1.5]]), np.array([[0.5, 0.5], [0.1, 0.4]])]
    c = [np.array([0.5, -1.0]), np.array([-2.0, 0.3]), np.array([1.0, 1.0])]
    Sigma = np.array([[1.0, 0.4], [0.4, 0.5]])
    eye = np.eye(2)
    res = solve_ms_dsge([0 * eye] * 3, [-eye] * 3, T, R, P, K=c, shock_cov=Sigma)
    mean, cov = _brute_force_moments(c, T, R, Sigma, P)
    np.testing.assert_allclose(res.ergodic_mean.to_numpy(), mean, rtol=1e-9)
    np.testing.assert_allclose(res.ergodic_cov.to_numpy(), cov, rtol=1e-9)
    assert np.linalg.eigvalsh(res.ergodic_cov.to_numpy()).min() > 0


def test_summary_prints_the_standard_deviation_that_includes_the_intercepts():
    P = [[0.95, 0.05], [0.10, 0.90]]
    res = _scalar((0.0, 2.0), 0.8, 0.5, P)
    sd = np.sqrt(_two_state_ar1_variance(2.0, 0.8, 0.5, P))  # 3.695593
    row = next(line for line in res.summary().splitlines() if line.strip().startswith("y_1"))
    assert float(row.split()[-1]) == pytest.approx(sd, abs=5e-7)


@pytest.mark.slow
def test_simulated_variance_agrees_with_the_reported_one():
    P = [[0.95, 0.05], [0.10, 0.90]]
    res = _scalar((0.0, 2.0), 0.8, 0.5, P)
    sim, _ = res.simulate(periods=200_000, seed=7)
    # Long-run standard error of the sample variance is about 0.2 at this persistence.
    assert float(sim.iloc[500:, 0].var()) == pytest.approx(13.657407407407407, abs=0.8)

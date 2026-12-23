"""Uniqueness verdict of the Markov-switching solver.

References: the closed-form condition for scalar forward-looking models (Farmer,
Waggoner and Zha 2009, JET 144(5), 1849-1867), Blanchard-Kahn root counts when the
regimes are identical, and second solutions constructed and verified in the tests.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.linalg

from puremacro.dsge.klein import klein_solve
from puremacro.dsge.markov_switching import solve_ms_dsge


def _solve(*args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = solve_ms_dsge(*args, **kwargs)
    flagged = any("indeterminate" in str(w.message) for w in caught)
    assert flagged == (res.determinacy == "indeterminate")  # the warning and the field agree
    assert res.is_determinate == (res.determinacy == "determinate")
    return res


# ---------------------------------------------------------------------------
# One forward-looking variable: alpha(s) pi_t = E_t pi_{t+1} + e_t
# ---------------------------------------------------------------------------

def _largest_root_2x2(alpha, p11, p22):
    """Largest root of [p_ij / alpha_i^2], from the characteristic polynomial."""
    a, b = p11 / alpha[0] ** 2, (1 - p11) / alpha[0] ** 2
    c, d = (1 - p22) / alpha[1] ** 2, p22 / alpha[1] ** 2
    return 0.5 * (a + d + np.sqrt((a - d) ** 2 + 4 * b * c))


@pytest.mark.parametrize("alpha, p11, p22, unique", [
    ((1.5, 1.5), 0.90, 0.90, True),
    ((1.5, 0.95), 0.95, 0.80, True),   # a passive regime offset by an active one
    ((1.5, 0.5), 0.80, 0.95, False),
    ((0.8, 0.8), 0.90, 0.90, False),
    # rho([p_ij/alpha_i]) = 0.964 < 1, the condition of Davig and Leeper (2007) for a unique
    # bounded solution, does not give a unique mean-square-stable one.
    ((3.0, 0.85), 0.80, 0.80, False),
])
def test_fisher_economy_follows_the_closed_form_condition(alpha, p11, p22, unique):
    P = [[p11, 1 - p11], [1 - p22, p22]]
    one = np.eye(1)
    res = _solve([one, one], [-alpha[0] * one, -alpha[1] * one], [0 * one] * 2, [one] * 2, P)
    root = _largest_root_2x2(alpha, p11, p22)
    assert (root < 1) == unique
    assert res.spectral_radius_forward == pytest.approx(root, rel=1e-12)
    assert res.determinacy == ("determinate" if unique else "indeterminate")
    # The fundamental solution pi_t = e_t/alpha(s) has no dynamics, whatever its uniqueness.
    assert res.mean_square_stable and res.spectral_radius_mss == 0.0


# ---------------------------------------------------------------------------
# New Keynesian model with interest smoothing
# ---------------------------------------------------------------------------

def _nk(phi_pi, rho_i=0.8, sigma=1.0, beta=0.99, kappa=0.1, phi_x=0.1):
    A = np.array([[1.0, 1.0 / sigma, 0.0], [0.0, beta, 0.0], [0.0, 0.0, 0.0]])
    B = np.array([[-1.0, 0.0, -1.0 / sigma], [kappa, -1.0, 0.0],
                  [(1 - rho_i) * phi_x, (1 - rho_i) * phi_pi, -1.0]])
    C = np.zeros((3, 3))
    C[2, 2] = rho_i
    return A, B, C, np.eye(3)


GUIDE_P = np.array([[0.90, 0.10], [0.20, 0.80]])


def _regimes(*phi):
    return tuple(map(list, zip(*(_nk(p) for p in phi))))


def _static_nk(phi_pi, rho_u=0.5):
    """No endogenous lag: static rule and an AR(1) cost-push shock."""
    A, B, C, D = np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((4, 1))
    A[0, 0] = A[0, 1] = 1.0
    B[0, 0], B[0, 2] = -1.0, -1.0
    A[1, 1] = 0.99
    B[1, 0], B[1, 1], B[1, 3] = 0.1, -1.0, 1.0
    B[2, 0], B[2, 1], B[2, 2] = 0.1, phi_pi, -1.0
    B[3, 3], C[3, 3], D[3, 0] = -1.0, rho_u, 1.0
    return A, B, C, D


@pytest.mark.parametrize("builder", [_nk, _static_nk])
@pytest.mark.parametrize("phi", [0.6, 0.8, 0.9, 1.1, 1.5, 3.0])
def test_identical_regimes_reproduce_the_constant_parameter_solution_and_verdict(builder, phi):
    A, B, C, D = builder(phi)
    n = A.shape[0]
    # Blanchard-Kahn count on [A 0; 0 I] z' = [-B -C; I 0] z, z = (y, y(-1)): the model is
    # determinate when exactly n generalised eigenvalues are inside the unit circle.
    lead = np.block([[A, np.zeros((n, n))], [np.zeros((n, n)), np.eye(n)]])
    lag = np.block([[-B, -C], [np.eye(n), np.zeros((n, n))]])
    n_stable = int(np.sum(np.abs(scipy.linalg.eigvals(lag, lead)) < 1.0))
    res = _solve([A, A], [B, B], [C, C], [D, D], GUIDE_P)
    assert res.determinacy == ("determinate" if n_stable == n else "indeterminate")
    if n_stable == n:
        # State vector ordered (y(-1), y) for klein_solve: y_t = F y_{t-1}.
        kl_A = np.block([[np.zeros((n, n)), A], [np.eye(n), np.zeros((n, n))]])
        kl_B = np.block([[-C, -B], [np.zeros((n, n)), np.eye(n)]])
        sol = klein_solve(kl_A, kl_B, n_pre=n)
        assert tuple(sol.eu) == (1, 1)
        for regime in range(2):
            np.testing.assert_allclose(res.T[regime], sol.F, atol=1e-8)


def test_stable_solution_far_from_the_default_starting_points_is_found():
    # Constant-parameter roots of modulus 0.33, 0.61 | 1.71, 1.71: determinate, but Newton from zero
    # and from 0.05 does not converge.
    A = np.array([[-0.64, -0.61], [-2.23, -0.73]])
    B = np.array([[1.48, 1.83], [-2.36, -0.16]])
    C = np.array([[0.49, -1.56], [-0.52, 0.57]])
    lead = np.block([[A, np.zeros((2, 2))], [np.zeros((2, 2)), np.eye(2)]])
    lag = np.block([[-B, -C], [np.eye(2), np.zeros((2, 2))]])
    roots = np.sort_complex(scipy.linalg.eigvals(lag, lead))
    stable = roots[np.abs(roots) < 1.0]
    assert len(stable) == 2
    res = _solve([A, A], [B, B], [C, C], [np.eye(2)] * 2, GUIDE_P)
    assert res.converged and res.determinacy == "determinate"
    for regime in range(2):
        got = np.sort_complex(np.linalg.eigvals(res.T[regime]).astype(complex))
        np.testing.assert_allclose(got, stable, atol=1e-9)


def _residual_and_stability(A, B, C, P, T):
    """Structural residual and rho(M2) of candidate decision rules, computed from their definitions."""
    n = A[0].shape[0]
    residual = max(
        np.abs((A[i] @ (P[i, 0] * T[0] + P[i, 1] * T[1]) + B[i]) @ T[i] + C[i]).max() for i in range(2)
    )
    blocks = [[P[j, i] * np.kron(T[i], T[i]) for j in range(2)] for i in range(2)]
    return residual, np.abs(np.linalg.eigvals(np.block(blocks))).max(), n


def _other_stable_solutions(A, B, C, D, P, first, starts, seed=0):
    rng = np.random.default_rng(seed)
    found = []
    for _ in range(starts):
        guess = [first[i] + rng.normal(scale=2.0, size=first[i].shape) for i in range(2)]
        trial = _solve(A, B, C, D, P, initial_T=guess, max_iter=60)
        if not trial.converged:
            continue
        T = [np.asarray(trial.T[i]) for i in range(2)]
        residual, rho2, _ = _residual_and_stability(A, B, C, P, T)
        if residual < 1e-8 and rho2 < 1.0 and max(np.abs(T[i] - first[i]).max() for i in range(2)) > 1e-3:
            found.append(T)
    return found


def test_two_passive_regimes_are_indeterminate_and_a_second_stable_solution_exists():
    A, B, C, D = _regimes(0.8, 0.8 + 1e-3)
    with pytest.warns(RuntimeWarning, match=r"model is indeterminate.*one arbitrary choice"):
        res = solve_ms_dsge(A, B, C, D, GUIDE_P)
    assert res.mean_square_stable and res.determinacy == "indeterminate"
    assert res.spectral_radius_forward > 1.0
    first = [np.asarray(res.T[i]) for i in range(2)]
    assert _other_stable_solutions(A, B, C, D, GUIDE_P, first, starts=30)
    assert "INDETERMINATE" in res.summary()


def test_guide_model_is_determinate_and_no_other_stable_solution_is_found():
    A, B, C, D = _regimes(1.8, 0.8)
    res = _solve(A, B, C, D, GUIDE_P)
    assert res.determinacy == "determinate"
    first = [np.asarray(res.T[i]) for i in range(2)]
    assert not _other_stable_solutions(A, B, C, D, GUIDE_P, first, starts=30)
    assert "determinate, the only mean-square-stable solution" in res.summary()


def test_mss_line_reports_the_second_moment_operator_of_an_indeterminate_static_model():
    # Without lags the solution is driven by the AR(1) shock alone, so rho(M2) = 0.5^2 whatever the rule.
    A, B, C, D = map(list, zip(*(_static_nk(p) for p in (0.8, 0.8))))
    res = _solve(A, B, C, D, GUIDE_P)
    assert res.spectral_radius_mss == pytest.approx(0.25, rel=1e-10)
    assert res.mean_square_stable
    assert res.determinacy == "indeterminate"


def test_explosive_model_has_no_stable_solution():
    one = np.eye(1)
    # y_t = 1.2 y_{t-1} + e_t in both regimes, with no expectations: rho(M2) = 1.44 for the only solution.
    res = _solve([0 * one] * 2, [-one] * 2, [1.2 * one] * 2, [one] * 2, GUIDE_P)
    assert res.determinacy == "no stable solution"
    assert not res.mean_square_stable


def test_unit_root_and_failed_solves_are_not_verified():
    one = np.eye(1)
    unit = _solve([0 * one] * 2, [-one] * 2, [one] * 2, [one] * 2, GUIDE_P)
    assert unit.determinacy == "not verified"
    # E_t y_{t+1} + y_t + 5 y_{t-1} = 0 has complex roots only, so no real T exists.
    failed = _solve([one] * 2, [one] * 2, [5 * one] * 2, [one] * 2, GUIDE_P, max_iter=30)
    assert not failed.converged
    assert failed.determinacy == "not verified"
    assert np.isnan(failed.spectral_radius_forward)
    assert "uniqueness not verified" in failed.summary()

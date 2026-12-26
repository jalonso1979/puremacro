"""Hypothesis property-based conformance suite for 1D/2D DP lottery & Markov simplex operators (Q7).

Verifies probability simplex mass conservation (``< 1e-13``), non-negativity,
exact first-moment linear/bilinear interpolation on interior policies, operator
adjointness, and stationary fixed-point convergence across randomized non-uniform
asset grids and ergodic Markov transition matrices.
"""
from __future__ import annotations

import numpy as np
from hypothesis import given, settings, strategies as st

from puremacro.models._hank_kernels_accel import (
    lottery_1d_forward_kernel,
    lottery_1d_transpose_kernel,
    lottery_2d_forward_kernel,
    lottery_2d_transpose_kernel,
)
from puremacro.models.hank_sequence_space import (
    _lottery_2d,
    _stationary_distribution_2d_sparse,
)
from puremacro.vfi.continuous_distribution import (
    continuous_stationary_distribution,
    young_lottery_weights,
)
from puremacro.vfi.discretize import markov_stationary
from puremacro.vfi.distribution import (
    joint_transition_matrix,
    lottery_distribution,
    lottery_push,
    stationary_distribution,
)

_CI_SETTINGS = settings(max_examples=40, deadline=None, derandomize=True)


@st.composite
def _nonuniform_grid(draw: st.DrawFn, *, min_n: int = 5, max_n: int = 16) -> np.ndarray:
    """Generate a strictly increasing non-uniform 1D asset grid."""
    n = draw(st.integers(min_value=min_n, max_value=max_n))
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    rng = np.random.default_rng(seed)
    a_min = float(rng.uniform(-1.0, 2.0))
    gaps = rng.uniform(0.05, 2.5, size=n - 1)
    curvature = float(rng.uniform(0.7, 1.8))
    return np.concatenate([[a_min], a_min + np.cumsum(gaps**curvature)])


@st.composite
def _ergodic_markov(draw: st.DrawFn, *, min_z: int = 2, max_z: int = 5) -> np.ndarray:
    """Generate a strictly positive row-stochastic Markov transition matrix P_z."""
    n_z = draw(st.integers(min_value=min_z, max_value=max_z))
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.05, 2.0, size=(n_z, n_z)) + 0.5 * np.eye(n_z)
    return raw / raw.sum(axis=1, keepdims=True)


@given(
    a_grid=_nonuniform_grid(min_n=6, max_n=18),
    P_z=_ergodic_markov(min_z=2, max_z=4),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@_CI_SETTINGS
def test_1d_lottery_first_moment_adjoint_and_simplex_mass_conservation(
    a_grid: np.ndarray,
    P_z: np.ndarray,
    seed: int,
) -> None:
    """1D Young lottery preserves interior first moments, operator adjointness, and simplex mass < 1e-13."""
    rng = np.random.default_rng(seed)
    n_a = len(a_grid)
    n_z = P_z.shape[0]

    # Interior continuous policy choices + boundary excursions for clamping check
    ap_interior = rng.uniform(a_grid[0], a_grid[-1], size=(n_a, n_z))
    j_lo, w_lo, w_hi = young_lottery_weights(ap_interior, a_grid)

    assert np.all((w_lo >= 0.0) & (w_lo <= 1.0))
    assert np.all((w_hi >= 0.0) & (w_hi <= 1.0))
    np.testing.assert_allclose(w_lo + w_hi, 1.0, atol=1e-14, rtol=0.0)
    reconstructed = w_lo * a_grid[j_lo] + w_hi * a_grid[j_lo + 1]
    np.testing.assert_allclose(reconstructed, ap_interior, atol=1e-13, rtol=1e-13)

    # Arbitrary policy with boundary clamping
    span = a_grid[-1] - a_grid[0]
    ap_any = rng.uniform(a_grid[0] - 0.15 * span, a_grid[-1] + 0.15 * span, size=(n_a, n_z))
    mu0_raw = rng.uniform(0.0, 1.0, size=(n_a, n_z))
    mu0 = mu0_raw / mu0_raw.sum()

    pushed_vfi = lottery_push(mu0, ap_any, a_grid, P_z)
    pushed_hank = lottery_1d_forward_kernel(mu0, ap_any, a_grid, P_z)

    assert abs(float(pushed_vfi.sum()) - 1.0) < 1e-13
    assert float(pushed_vfi.min()) >= -1e-15
    np.testing.assert_allclose(pushed_vfi, pushed_hank, atol=1e-13, rtol=1e-13)

    # Forward / transpose inner-product adjoint identity <V, T(D)> = <T*(V), D>
    V_test = rng.normal(size=(n_a, n_z))
    lhs = float(np.sum(V_test * lottery_1d_forward_kernel(mu0, ap_any, a_grid, P_z)))
    rhs = float(np.sum(lottery_1d_transpose_kernel(V_test, ap_any, a_grid, P_z) * mu0))
    np.testing.assert_allclose(lhs, rhs, atol=1e-12, rtol=1e-12)

    # Invariant stationary lottery distribution mass conservation & stationarity
    mu_star = lottery_distribution(ap_interior, a_grid, P_z, tol=1e-13)
    assert abs(float(mu_star.sum()) - 1.0) < 1e-13
    assert float(mu_star.min()) >= -1e-15
    assert float(np.sum(np.abs(lottery_push(mu_star, ap_interior, a_grid, P_z) - mu_star))) < 1e-11

    cont_star = continuous_stationary_distribution(ap_interior, a_grid, P_z, tol=1e-13)
    assert abs(float(cont_star.pdf.sum()) - 1.0) < 1e-13


@given(
    a_grid=_nonuniform_grid(min_n=4, max_n=9),
    b_grid=_nonuniform_grid(min_n=4, max_n=9),
    P_z=_ergodic_markov(min_z=2, max_z=3),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@_CI_SETTINGS
def test_2d_bilinear_lottery_mass_conservation_adjoint_and_stationary_simplex(
    a_grid: np.ndarray,
    b_grid: np.ndarray,
    P_z: np.ndarray,
    seed: int,
) -> None:
    """2D liquid x illiquid bilinear lottery conserves simplex mass < 1e-13 and matches transpose adjoint."""
    rng = np.random.default_rng(seed)
    n_s = P_z.shape[0]
    n_a = len(a_grid)
    n_b = len(b_grid)

    a_pol = rng.uniform(a_grid[0], a_grid[-1], size=(n_a, n_b, n_s))
    b_pol = rng.uniform(b_grid[0], b_grid[-1], size=(n_a, n_b, n_s))

    ia_lo, ia_hi, wa_lo, wa_hi, ib_lo, ib_hi, wb_lo, wb_hi = _lottery_2d(a_pol, b_pol, a_grid, b_grid)
    w_4corners = (wa_lo * wb_lo) + (wa_lo * wb_hi) + (wa_hi * wb_lo) + (wa_hi * wb_hi)
    np.testing.assert_allclose(w_4corners, 1.0, atol=1e-14, rtol=0.0)

    # Interior bilinear expectation reproduces both (a_pol, b_pol) exactly
    a_expect = (
        (wa_lo * wb_lo + wa_lo * wb_hi) * a_grid[ia_lo]
        + (wa_hi * wb_lo + wa_hi * wb_hi) * a_grid[ia_hi]
    )
    b_expect = (
        (wa_lo * wb_lo + wa_hi * wb_lo) * b_grid[ib_lo]
        + (wa_lo * wb_hi + wa_hi * wb_hi) * b_grid[ib_hi]
    )
    np.testing.assert_allclose(a_expect, a_pol, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(b_expect, b_pol, atol=1e-13, rtol=1e-13)

    D0_raw = rng.uniform(0.0, 1.0, size=(n_a, n_b, n_s))
    D0 = D0_raw / D0_raw.sum()
    D1 = lottery_2d_forward_kernel(D0, a_pol, b_pol, a_grid, b_grid, P_z)
    assert abs(float(D1.sum()) - 1.0) < 1e-13
    assert float(D1.min()) >= -1e-15

    # Exact 2D operator adjointness <V, T(D)> = <T*(V), D>
    V = rng.normal(size=(n_a, n_b, n_s))
    lhs = float(np.sum(V * D1))
    rhs = float(np.sum(lottery_2d_transpose_kernel(V, a_pol, b_pol, a_grid, b_grid, P_z) * D0))
    np.testing.assert_allclose(lhs, rhs, atol=1e-12, rtol=1e-12)

    # Stationary 2D sparse eigenvalue/linear-solve simplex distribution
    D_ss = _stationary_distribution_2d_sparse(a_pol, b_pol, a_grid, b_grid, P_z).reshape(
        (n_a, n_b, n_s)
    )
    assert abs(float(D_ss.sum()) - 1.0) < 1e-13
    assert float(D_ss.min()) >= -1e-14
    D_ss_next = lottery_2d_forward_kernel(D_ss, a_pol, b_pol, a_grid, b_grid, P_z)
    assert float(np.sum(np.abs(D_ss_next - D_ss))) < 1e-10


@given(
    n_a=st.integers(min_value=4, max_value=14),
    P_z=_ergodic_markov(min_z=2, max_z=5),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@_CI_SETTINGS
def test_discrete_markov_joint_transition_and_marginal_consistency(
    n_a: int,
    P_z: np.ndarray,
    seed: int,
) -> None:
    """Discrete VFI joint transition matrix is row-stochastic and stationary asset-sum matches pi_z."""
    rng = np.random.default_rng(seed)
    n_z = P_z.shape[0]
    policy_idx = rng.integers(0, n_a, size=(n_a, n_z))

    Q_dense = joint_transition_matrix(policy_idx, P_z, sparse=False)
    Q_sparse = joint_transition_matrix(policy_idx, P_z, sparse=True)
    np.testing.assert_allclose(Q_dense.sum(axis=1), 1.0, atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(Q_sparse.toarray(), Q_dense, atol=1e-15, rtol=0.0)

    mu_ss = stationary_distribution(policy_idx, P_z, tol=1e-13)
    pi_z = markov_stationary(P_z)
    assert abs(float(mu_ss.sum()) - 1.0) < 1e-13
    assert float(mu_ss.min()) >= -1e-15
    np.testing.assert_allclose(mu_ss.sum(axis=0), pi_z, atol=1e-11, rtol=1e-11)

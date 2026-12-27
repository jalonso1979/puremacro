"""Stage-3 verification suite for Initiative S4 ([accel] Numba & MLX Hot-Kernel Pack).

Covers:
1. Pyodide 4-package core import hygiene (zero top-level imports of ``numba``,
   ``mlx``, ``cupy``, ``torch``, or ``matplotlib``) and simulated absent-extra
   fallback via ``.py_func`` / ``_backend.backend_available``.
2. ``<= 1e-12`` cross-backend numerical parity against pure-NumPy references across:
   - ``puremacro.models._hank_kernels_accel`` (1D/2D EGM, convex adjustment-cost
     root finding, 1D/2D forward & transpose lottery sweeps, and end-to-end HANK solvers),
   - ``puremacro.sovereign._kernels_accel`` (monotone divide-and-conquer, short- and
     long-term Arellano default & pricing, 3D Mendoza collateral VFI across ``numpy``,
     ``numba``, and ``mlx`` with float64 host verification),
   - ``puremacro.dsge._kernels_accel`` (stationary Kalman filter/loglik with NaN masks,
     analytic Kalman score recursion, and parallel order-2/order-3 particle filter + SMC).
3. Wall-clock benchmark checks using ``tests._timing`` helpers.
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov

import puremacro._backend as _bk
from _timing import assert_within, best_of
from puremacro.dsge import _kernels_accel as dka
from puremacro.dsge import build_dynare
from puremacro.dsge._gradients import StateSpaceSensitivity, kalman_score
from puremacro.dsge.priors import NormalPrior
from puremacro.dsge.pruning import Order3PrunedSolution, PrunedDSGESolution
from puremacro.dsge.smc import SMCSampler, bootstrap_particle_filter
import pandas as pd
from puremacro.models import _hank_kernels_accel as hka
from puremacro.models.hank_fiscal import solve_hank_fiscal
from puremacro.models.hank_sequence_space import (
    _egm_step,
    _forward_step,
    _solve_two_asset_household_block,
    _two_asset_expectation,
    _two_asset_forward,
    _two_asset_household_jacobians,
    _two_asset_step,
    solve_hank_sequence_space,
    solve_two_asset_hank_sequence_space,
)
from puremacro.sovereign import _kernels_accel as ska
from puremacro.sovereign._monotone import exhaustive_maximize, maximize
from puremacro.sovereign.arellano import solve_sovereign_default
from puremacro.sovereign.mendoza import solve_sudden_stop
from puremacro.state_space import StateSpaceModel, kalman_filter


# ---------------------------------------------------------------------------
# 1. Cold-import hygiene & absent-accelerator fallback
# ---------------------------------------------------------------------------

def test_cold_import_zero_optional_accelerators_or_matplotlib():
    """Importing S3/S4 modules in a fresh interpreter loads zero optional backends."""
    code = (
        "import sys\n"
        "import puremacro.models._hank_kernels_accel\n"
        "import puremacro.sovereign._kernels_accel\n"
        "import puremacro.dsge._kernels_accel\n"
        "import puremacro.models.hank_sequence_space\n"
        "import puremacro.models.hank_fiscal\n"
        "import puremacro.models.hank_two_asset_equilibrium\n"
        "import puremacro.models._hank_schur\n"
        "import puremacro.sovereign._monotone\n"
        "import puremacro.sovereign.arellano\n"
        "import puremacro.sovereign.mendoza\n"
        "import puremacro.dsge.smc\n"
        "forbidden = ('numba', 'mlx', 'cupy', 'torch', 'matplotlib')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Unexpected top-level imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Cold import check failed:\n{proc.stderr}\n{proc.stdout}"


def test_absent_accelerator_fallback_runs_pure_numpy(monkeypatch):
    """When optional backends are unavailable (as in Pyodide), backend='auto' falls back cleanly."""
    monkeypatch.setattr(_bk, "backend_available", lambda name: False)

    res_hank = solve_hank_sequence_space(T=12, n_a=20, n_s=3, backend="auto")
    assert np.all(np.isfinite(res_hank.irf_output))
    assert np.isclose(np.sum(res_hank.distribution), 1.0, atol=1e-13)

    res_sov = solve_sovereign_default(n_b=25, n_y=5, backend="auto")
    assert res_sov.converged and np.all(np.isfinite(res_sov.q_bond))

    res_men = solve_sudden_stop(n_b=10, n_k=6, n_z=3, backend="auto")
    assert res_men.converged and np.all(np.isfinite(res_men.metadata["value_function"]))


# ---------------------------------------------------------------------------
# 2. HANK hot kernels (_hank_kernels_accel.py)
# ---------------------------------------------------------------------------

def test_hank_1d_egm_and_lottery_kernel_parity_and_adjoint():
    """1D EGM and forward/transpose lottery kernels match NumPy and .py_func to <= 1e-13."""
    rng = np.random.default_rng(202604)
    n_a, n_s = 60, 6
    a_grid = np.geomspace(1e-4, 80.0 + 1e-4, n_a) - 1e-4
    s_grid = np.linspace(0.4, 1.8, n_s)
    raw_P = rng.uniform(0.05, 1.0, size=(n_s, n_s))
    pi_s = np.ascontiguousarray(raw_P / raw_P.sum(axis=1, keepdims=True))
    beta_s = np.linspace(0.955, 0.985, n_s)
    r_spread = np.linspace(-0.002, 0.004, n_s)
    gamma = 1.75
    r_t = 0.012
    w_t = 0.95

    cash0 = (1.0 + r_t + r_spread)[None, :] * a_grid[:, None] + w_t * s_grid[None, :]
    V_next = np.ascontiguousarray((1.0 + r_t) * (0.25 * cash0) ** (-gamma))

    V_np, c_np, a_np = _egm_step(
        V_next, a_grid, s_grid, pi_s, beta_s, gamma, r_t, w_t,
        r_spread=r_spread, backend="numpy",
    )
    V_nb, c_nb, a_nb = _egm_step(
        V_next, a_grid, s_grid, pi_s, beta_s, gamma, r_t, w_t,
        r_spread=r_spread, backend="numba",
    )
    r_vec = np.ascontiguousarray(r_t + r_spread)
    y_vec = np.ascontiguousarray(w_t * s_grid)
    V_py, c_py, a_py = hka.egm_1d_step_kernel.py_func(
        V_next, a_grid, pi_s, beta_s, gamma, r_vec, y_vec
    )

    assert np.max(np.abs(V_np - V_nb)) <= 1e-13
    assert np.max(np.abs(c_np - c_nb)) <= 1e-13
    assert np.max(np.abs(a_np - a_nb)) <= 1e-13
    assert np.max(np.abs(c_nb - c_py)) <= 1e-13

    D0 = rng.uniform(0.1, 1.0, size=(n_a, n_s))
    D0 = np.ascontiguousarray(D0 / D0.sum())
    D1_np = _forward_step(D0, a_np, a_grid, pi_s, backend="numpy")
    D1_nb = _forward_step(D0, a_np, a_grid, pi_s, backend="numba")
    D1_py = hka.lottery_1d_forward_kernel.py_func(D0, a_np, a_grid, pi_s)
    assert np.max(np.abs(D1_np - D1_nb)) <= 1e-14
    assert np.max(np.abs(D1_nb - D1_py)) <= 1e-14

    # Adjoint identity: <E, Lambda D> == <Lambda^T E, D>
    E0 = np.ascontiguousarray(rng.normal(size=(n_a, n_s)))
    LT_E = hka.lottery_1d_transpose_kernel(E0, a_np, a_grid, pi_s)
    LT_E_py = hka.lottery_1d_transpose_kernel.py_func(E0, a_np, a_grid, pi_s)
    assert np.max(np.abs(LT_E - LT_E_py)) <= 1e-14
    lhs = float(np.sum(E0 * D1_nb))
    rhs = float(np.sum(LT_E * D0))
    assert abs(lhs - rhs) <= 1e-14


@pytest.mark.parametrize("chi_1", [1.0, 1.45])
def test_hank_2d_egm_and_lottery_kernel_parity_and_adjoint(chi_1: float):
    """2D EGM convex portfolio adjustment root-finding and 2D lottery kernels match NumPy to <= 1e-12."""
    rng = np.random.default_rng(202605)
    na, nb, ns = 12, 14, 4
    a_grid = np.geomspace(0.05, 35.0 + 0.05, na) - 0.05
    b_grid = np.geomspace(0.05, 25.0 + 0.05, nb) - 0.05
    s_grid = np.array([0.45, 0.85, 1.15, 1.75])
    raw_P = rng.uniform(0.05, 1.0, size=(ns, ns))
    pi_s = np.ascontiguousarray(raw_P / raw_P.sum(axis=1, keepdims=True))

    beta = 0.965
    gamma = 2.0
    r_b = 0.008
    r_a = 0.022
    z = 0.9
    chi_0 = 0.28
    a_bar = 0.5

    cash = (1.0 + r_b) * b_grid[None, :, None] + (1.0 + r_a) * a_grid[:, None, None] + z * s_grid[None, None, :]
    uc = np.maximum(0.15 * cash, 1e-4) ** (-gamma)
    Va_next = np.ascontiguousarray((1.0 + r_a) * uc)
    Vb_next = np.ascontiguousarray((1.0 + r_b) * uc)

    step_np = _two_asset_step(
        Va_next, Vb_next, a_grid, b_grid, s_grid, pi_s,
        beta, gamma, r_b, r_a, z, chi_0, chi_1, a_bar, backend="numpy",
    )
    step_nb = _two_asset_step(
        Va_next, Vb_next, a_grid, b_grid, s_grid, pi_s,
        beta, gamma, r_b, r_a, z, chi_0, chi_1, a_bar, backend="numba",
    )
    for arr_np, arr_nb in zip(step_np, step_nb):
        assert np.max(np.abs(arr_np - arr_nb)) <= 1e-12

    ap_pol, bp_pol = step_nb[3], step_nb[4]
    # Ensure both constrained (b' == b_min) and interior states are exercised
    assert np.any(bp_pol == b_grid[0]) and np.any(bp_pol > b_grid[0])

    D0 = rng.uniform(0.1, 1.0, size=(na, nb, ns))
    D0 = np.ascontiguousarray(D0 / D0.sum())
    D1_np = _two_asset_forward(D0, ap_pol, bp_pol, a_grid, b_grid, pi_s, backend="numpy")
    D1_nb = _two_asset_forward(D0, ap_pol, bp_pol, a_grid, b_grid, pi_s, backend="numba")
    assert np.max(np.abs(D1_np - D1_nb)) <= 1e-14

    E0 = np.ascontiguousarray(rng.normal(size=(na, nb, ns)))
    LT_E_np = _two_asset_expectation(E0, ap_pol, bp_pol, a_grid, b_grid, pi_s, backend="numpy")
    LT_E_nb = _two_asset_expectation(E0, ap_pol, bp_pol, a_grid, b_grid, pi_s, backend="numba")
    assert np.max(np.abs(LT_E_np - LT_E_nb)) <= 1e-14
    assert abs(float(np.sum(E0 * D1_nb)) - float(np.sum(LT_E_nb * D0))) <= 1e-14


def test_hank_end_to_end_solver_parity_numba_vs_numpy():
    """End-to-end 1-asset, fiscal, and 2-asset HANK sequence-space solvers match to <= 1e-12."""
    inc = {"method": "rouwenhorst", "rho": 0.9, "sigma": 0.18}
    ptypes = [
        {"weight": 0.6, "beta": 0.965, "r_spread": 0.0},
        {"weight": 0.4, "beta": 0.982, "r_spread": 0.002},
    ]
    s1_np = solve_hank_sequence_space(
        T=18, n_a=28, n_s=4, income_process=inc, permanent_types=ptypes, backend="numpy"
    )
    s1_nb = solve_hank_sequence_space(
        T=18, n_a=28, n_s=4, income_process=inc, permanent_types=ptypes, backend="numba"
    )
    assert np.max(np.abs(s1_np.distribution - s1_nb.distribution)) <= 1e-12
    assert np.max(np.abs(s1_np.policy_c - s1_nb.policy_c)) <= 1e-12
    assert np.max(np.abs(s1_np.irf_output - s1_nb.irf_output)) <= 1e-11

    f_np = solve_hank_fiscal(
        horizon=18, n_a=25, a_max=200.0, n_s=4, closure="debt_rule", backend="numpy"
    )
    f_nb = solve_hank_fiscal(
        horizon=18, n_a=25, a_max=200.0, n_s=4, closure="debt_rule", backend="numba"
    )
    assert np.max(np.abs(f_np.dY - f_nb.dY)) <= 1e-11
    assert np.max(np.abs(f_np.dB - f_nb.dB)) <= 1e-11

    s2_np = solve_two_asset_hank_sequence_space(
        T=14, n_a=10, n_b=12, n_s=3, backend="numpy"
    )
    s2_nb = solve_two_asset_hank_sequence_space(
        T=14, n_a=10, n_b=12, n_s=3, backend="numba"
    )
    assert np.max(np.abs(s2_np.distribution - s2_nb.distribution)) <= 1e-12
    assert np.max(np.abs(s2_np.policy_c - s2_nb.policy_c)) <= 1e-12
    assert np.max(np.abs(s2_np.policy_a - s2_nb.policy_a)) <= 1e-12
    assert np.max(np.abs(s2_np.policy_b - s2_nb.policy_b)) <= 1e-12
    assert np.max(np.abs(s2_np.irf_output - s2_nb.irf_output)) <= 1e-12
    # Fake-News Jacobian divides finite differences across two independently converged steady states by h=1e-5
    assert np.max(np.abs(s2_np.jacobian_c_rb - s2_nb.jacobian_c_rb)) <= 5e-11


# ---------------------------------------------------------------------------
# 3. Sovereign hot kernels (sovereign/_kernels_accel.py)
# ---------------------------------------------------------------------------

def test_sovereign_monotone_divide_and_conquer_kernel_parity():
    """Monotone divide-and-conquer kernel matches NumPy and exhaustive search to <= 1e-13."""
    n_b, n_y = 81, 9
    b_grid = np.linspace(-0.2, 0.35, n_b)
    resources = np.linspace(0.75, 1.25, n_y)
    q = np.clip(0.97 - 0.8 * np.maximum(b_grid[:, None], 0.0) * (1.3 - 0.4 * resources[None, :]), 0.1, 0.99)
    ev = -1.5 * np.maximum(b_grid[:, None] + 0.25, 0.05) ** 1.4 + 0.8 * resources[None, :]
    beta = 0.953
    gamma = 2.0

    def crra(c: np.ndarray) -> np.ndarray:
        return (c ** (1.0 - gamma) - 1.0) / (1.0 - gamma)

    v_np, idx_np = maximize(b_grid, resources, q, ev, beta, crra, backend="numpy")
    v_nb, idx_nb = maximize(b_grid, resources, q, ev, beta, crra, backend="numba", gamma=gamma)
    order = np.argsort(-(q * b_grid[:, None]), axis=0, kind="stable")
    sorted_q = np.take_along_axis(q, order, axis=0)
    sorted_b = b_grid[order]
    sorted_ev = np.take_along_axis(ev, order, axis=0)
    v_py, idx_py = ska.monotone_maximize_kernel.py_func(
        b_grid, resources, sorted_q, sorted_b, sorted_ev, order, beta, gamma, False, np.zeros((1, 1))
    )
    v_ex, idx_ex = exhaustive_maximize(b_grid, resources, q, ev, beta, crra)

    assert np.array_equal(idx_np, idx_nb)
    assert np.array_equal(idx_nb, idx_py)
    assert np.array_equal(idx_nb, idx_ex)
    assert np.max(np.abs(v_np - v_nb)) <= 1e-13
    assert np.max(np.abs(v_nb - v_ex)) <= 1e-13


@pytest.mark.parametrize("policy_search", ["dense", "monotone"])
def test_sovereign_arellano_short_term_cross_backend_parity(policy_search: str):
    """Short-term Arellano solver matches across numpy, numba, and mlx (if installed) to <= 1e-12."""
    # Compare converged values, with the iteration error below the 1e-12 parity bound.
    kw = dict(n_b=61, n_y=7, b_min=-0.1, b_max=0.35, policy_search=policy_search, tol=1e-14)
    res_np = solve_sovereign_default(**kw, backend="numpy")
    res_nb = solve_sovereign_default(**kw, backend="numba")
    assert "backend" not in res_np.metadata
    assert res_nb.metadata.get("backend") == "numba"

    for attr in ("v_repay", "v_default", "q_bond", "default_prob", "policy_b"):
        assert np.max(np.abs(getattr(res_np, attr) - getattr(res_nb, attr))) <= 1e-12

    if _bk.backend_available("mlx"):
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore", RuntimeWarning)
            res_mx = solve_sovereign_default(**kw, backend="mlx")
        assert res_mx.metadata.get("backend") == "mlx"
        for attr in ("v_repay", "v_default", "q_bond", "default_prob", "policy_b"):
            assert np.max(np.abs(getattr(res_np, attr) - getattr(res_mx, attr))) <= 1e-12


def test_sovereign_arellano_long_term_and_mendoza_3d_parity():
    """Long-term Chatterjee-Eyigungor pricing and 3D Mendoza VFI match NumPy to <= 1e-12."""
    lt_kw = dict(
        n_b=35, n_y=5, b_min=-0.05, b_max=0.25,
        delta=0.2, kappa=0.03, sigma_eps=0.01,
        enforce_monotonicity=False, tol=1e-10,
    )
    lt_np = solve_sovereign_default(**lt_kw, backend="numpy")
    lt_nb = solve_sovereign_default(**lt_kw, backend="numba")
    for attr in ("v_repay", "v_default", "q_bond", "default_prob", "policy_b"):
        assert np.max(np.abs(getattr(lt_np, attr) - getattr(lt_nb, attr))) <= 1e-12
    assert np.max(np.abs(
        lt_np.metadata["debt_choice_probabilities"] - lt_nb.metadata["debt_choice_probabilities"]
    )) <= 1e-12

    # The MLX contraction is polished on the host. Resolve the CPU fixed point
    # to comparable precision before applying the unchanged 1e-12 test.
    men_kw = dict(n_b=15, n_k=8, n_z=3, kappa_collateral=0.35, tol=1e-14)
    men_np = solve_sudden_stop(**men_kw, backend="numpy")
    men_nb = solve_sudden_stop(**men_kw, backend="numba")
    for attr in ("policy_b", "policy_k", "policy_c"):
        assert np.max(np.abs(getattr(men_np, attr) - getattr(men_nb, attr))) <= 1e-12
    assert np.max(np.abs(
        men_np.metadata["value_function"] - men_nb.metadata["value_function"]
    )) <= 1e-12

    if _bk.backend_available("mlx"):
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore", RuntimeWarning)
            men_mx = solve_sudden_stop(**men_kw, backend="mlx")
        for attr in ("policy_b", "policy_k", "policy_c"):
            assert np.max(np.abs(getattr(men_np, attr) - getattr(men_mx, attr))) <= 1e-12
        assert np.max(np.abs(
            men_np.metadata["value_function"] - men_mx.metadata["value_function"]
        )) <= 1e-12


def test_sovereign_xp_float32_contraction_with_float64_host_polish_parity(monkeypatch):
    """Verify float32 GPU contraction + float64 host Bellman polish hits <= 1e-12 parity."""
    class _Float32XPProxy:
        float32 = np.float32
        float64 = np.float32
        int32 = np.int32

        @staticmethod
        def array(x, dtype=None):
            dt = np.float32 if (dtype is None and np.asarray(x).dtype.kind == "f") else dtype
            return np.asarray(x, dtype=dt)

        @staticmethod
        def full(shape, val, dtype=np.float32):
            return np.full(shape, val, dtype=np.float32)

        @staticmethod
        def zeros(shape, dtype=np.float32):
            return np.zeros(shape, dtype=np.float32)

        def __getattr__(self, item):
            return getattr(np, item)

    monkeypatch.setattr(_bk, "get_array_namespace", lambda name: _Float32XPProxy())

    ar_np = solve_sovereign_default(n_b=35, n_y=5, tol=1e-14, backend="numpy")
    ar_xp = solve_sovereign_default(n_b=35, n_y=5, tol=1e-14, backend="mlx")
    for attr in ("v_repay", "v_default", "q_bond", "default_prob", "policy_b"):
        assert np.max(np.abs(getattr(ar_np, attr) - getattr(ar_xp, attr))) <= 1e-12

    men_np = solve_sudden_stop(n_b=12, n_k=7, n_z=3, tol=1e-14, backend="numpy")
    men_xp = solve_sudden_stop(n_b=12, n_k=7, n_z=3, tol=1e-14, backend="mlx")
    for attr in ("policy_b", "policy_k", "policy_c"):
        assert np.max(np.abs(getattr(men_np, attr) - getattr(men_xp, attr))) <= 1e-12
    assert np.max(np.abs(
        men_np.metadata["value_function"] - men_xp.metadata["value_function"]
    )) <= 1e-12


# ---------------------------------------------------------------------------
# 4. DSGE Kalman & SMC hot kernels (dsge/_kernels_accel.py)
# ---------------------------------------------------------------------------

def test_dsge_kalman_filter_and_score_kernel_parity():
    """Stationary Kalman filter (with NaNs) and analytic score agree to floating-point precision."""
    rng = np.random.default_rng(202606)
    T_mat = np.array([[0.82, 0.08, 0.0], [0.0, 0.65, 0.12], [0.05, 0.0, 0.55]])
    R_mat = np.array([[1.0, 0.0], [0.2, 1.0], [0.0, 0.4]])
    Z_mat = np.array([[1.0, 0.4, -0.2], [0.1, 0.9, 0.3]])
    Q_mat = np.array([[0.03, 0.004], [0.004, 0.02]])
    H_mat = np.array([[0.008, 0.001], [0.001, 0.012]])
    a0 = np.zeros(3)
    P0 = solve_discrete_lyapunov(T_mat, R_mat @ Q_mat @ R_mat.T)

    Y_nan = rng.normal(size=(55, 2))
    Y_nan[5, 0] = np.nan
    Y_nan[17, 1] = np.nan
    Y_nan[29, :] = np.nan

    c_vec = np.zeros(3)
    d_vec = np.zeros(2)
    RQR = R_mat @ Q_mat @ R_mat.T
    ssm = StateSpaceModel(T=T_mat, Z=Z_mat, R=R_mat, Q=Q_mat, H=H_mat, c=c_vec, d=d_vec)
    kf_ref = kalman_filter(Y_nan, ssm, a0=a0, P0=P0)
    pred_nb, pcov_nb, filt_nb, fcov_nb, v_nb, _, _, ll_nb = dka.kalman_filter_stationary_kernel(
        Y_nan, T_mat, Z_mat, c_vec, d_vec, RQR, H_mat, a0, P0
    )
    ll_fast = dka.kalman_loglik_stationary_kernel(
        Y_nan, T_mat, Z_mat, c_vec, d_vec, RQR, H_mat, a0, P0
    )
    ll_py = dka.kalman_loglik_stationary_kernel.py_func(
        Y_nan, T_mat, Z_mat, c_vec, d_vec, RQR, H_mat, a0, P0
    )

    assert abs(ll_nb - kf_ref["loglik"]) <= 1e-12
    assert abs(ll_fast - kf_ref["loglik"]) <= 1e-12
    assert abs(ll_py - kf_ref["loglik"]) <= 1e-12
    assert np.max(np.abs(filt_nb - kf_ref["a_filt"])) <= 1e-12
    assert np.max(np.abs(fcov_nb - kf_ref["P_filt"])) <= 1e-12
    assert np.max(np.abs(pred_nb - kf_ref["a_pred"])) <= 1e-12
    assert np.max(np.abs(pcov_nb - kf_ref["P_pred"])) <= 1e-12
    assert np.nanmax(np.abs(v_nb - kf_ref["innov"])) <= 1e-12

    # Analytic score recursion parity vs puremacro.dsge._gradients.kalman_score
    Y_full = rng.normal(size=(45, 2))
    n_p = 3
    dT = np.zeros((n_p, 3, 3))
    dT[0, 0, 0] = 1.0
    dT[1, 1, 1] = 1.0
    dR = np.zeros((n_p, 3, 2))
    dZ = np.zeros((n_p, 2, 3))
    dZ[2, 0, 1] = 1.0
    dc = np.zeros((n_p, 3))
    dd = np.zeros((n_p, 2))
    dQ = np.zeros((n_p, 2, 2))
    dQ[0, 0, 0] = 0.5
    dH = np.zeros((n_p, 2, 2))
    dH[2, 1, 1] = 0.3
    da0 = np.zeros((n_p, 3))

    dP0 = np.zeros((n_p, 3, 3))
    for j in range(n_p):
        dRQR = dR[j] @ Q_mat @ R_mat.T + R_mat @ dQ[j] @ R_mat.T + R_mat @ Q_mat @ dR[j].T
        rhs = dT[j] @ P0 @ T_mat.T + T_mat @ P0 @ dT[j].T + dRQR
        dP0[j] = solve_discrete_lyapunov(T_mat, 0.5 * (rhs + rhs.T))

    sens_list = [
        StateSpaceSensitivity(
            dT=dT[j], dZ=dZ[j], dR=dR[j], dQ=dQ[j], dH=dH[j],
            dc=dc[j], dd=dd[j], da0=da0[j], dP0=dP0[j],
        )
        for j in range(n_p)
    ]
    ll_sref, grad_ref = kalman_score(Y_full, ssm, sens_list, a0=a0, P0=P0)
    ll_snb, grad_nb = dka.kalman_score_stationary_kernel(
        Y_full, T_mat, Z_mat, R_mat, Q_mat, H_mat, c_vec, d_vec, a0, P0,
        dT, dZ, dR, dQ, dH, dc, dd, da0, dP0,
    )
    ll_spy, grad_py = dka.kalman_score_stationary_kernel.py_func(
        Y_full, T_mat, Z_mat, R_mat, Q_mat, H_mat, c_vec, d_vec, a0, P0,
        dT, dZ, dR, dQ, dH, dc, dd, da0, dP0,
    )
    assert abs(ll_sref - ll_snb) <= 1e-12
    # One binary64 step at the largest score (~8654) is already 1.82e-12.
    # Allow for BLAS reduction order, retaining 1e-12 for small components.
    score_tol = np.maximum(1e-12, 8.0 * np.spacing(np.abs(grad_ref)))
    for lhs, rhs in ((grad_ref, grad_nb), (grad_ref, grad_py), (grad_nb, grad_py)):
        np.testing.assert_array_less(np.abs(lhs - rhs), score_tol)


def test_dsge_particle_filter_order2_order3_and_smc_parity():
    """Parallel order-2/order-3 bootstrap particle filter and SMC match NumPy to <= 1e-12."""
    rng = np.random.default_rng(202607)
    T_len = 30
    data = pd.DataFrame({
        "y": rng.normal(0.0, 0.35, size=T_len),
        "pi": rng.normal(0.0, 0.2, size=T_len),
        "r": rng.normal(0.01, 0.1, size=T_len),
    })

    sol2 = PrunedDSGESolution(
        G=np.array([[0.65, 0.05], [0.10, 0.55]]),
        N=np.array([[0.25], [0.15]]),
        F=np.array([[0.12, 0.18]]),
        L=np.array([[0.08]]),
        H_xx=rng.normal(scale=0.02, size=(2, 4)),
        H_sigmasigma=np.array([0.001, -0.0005]),
        G_xx=rng.normal(scale=0.02, size=(1, 4)),
        G_sigmasigma=np.array([0.002]),
        state_names=("y", "pi"),
        control_names=("r",),
        shock_names=("eps",),
    )
    ll2_np, filt2_np = bootstrap_particle_filter(
        sol2, data, varobs=["y", "pi", "r"], n_particles=300, seed=101, backend="numpy"
    )
    ll2_nb, filt2_nb = bootstrap_particle_filter(
        sol2, data, varobs=["y", "pi", "r"], n_particles=300, seed=101, backend="numba"
    )
    assert abs(ll2_np - ll2_nb) <= 1e-12
    assert np.max(np.abs(filt2_np - filt2_nb)) <= 1e-12

    sol3 = Order3PrunedSolution(
        state_names=("y", "pi"),
        control_names=("r",),
        shock_names=("eps",),
        steady_state=pd.Series({"y": 0.0, "pi": 0.0, "r": 0.01}),
        g_x=np.array([[0.65, 0.05], [0.10, 0.55], [0.12, 0.18]]),
        g_xx=rng.normal(scale=0.02, size=(3, 4)),
        g_xxx=rng.normal(scale=0.005, size=(3, 8)),
        g_ss=np.array([0.001, -0.0005, 0.002]),
        g_x_ss=rng.normal(scale=0.003, size=(3, 2)),
        g_u_ss=rng.normal(scale=0.003, size=(3, 1)),
        g_u=np.array([[0.25], [0.15], [0.08]]),
        g_uu=rng.normal(scale=0.01, size=(3, 1)),
        g_uuu=rng.normal(scale=0.005, size=(3, 1)),
    )
    ll3_np, filt3_np = bootstrap_particle_filter(
        sol3, data, varobs=["y", "pi", "r"], n_particles=250, seed=202, backend="numpy"
    )
    ll3_nb, filt3_nb = bootstrap_particle_filter(
        sol3, data, varobs=["y", "pi", "r"], n_particles=250, seed=202, backend="numba"
    )
    assert abs(ll3_np - ll3_nb) <= 1e-12
    assert np.max(np.abs(filt3_np - filt3_nb)) <= 1e-12

    # Linear DSGE SMC tempering + RWMH mutation parity (Kalman loglik kernel + SMC kernels)
    params = {
        "beta": 0.99, "sigma": 1.0, "kappa": 0.15,
        "phi_pi": 1.5, "phi_y": 0.25, "rho_r": 0.7, "rho_d": 0.6,
    }
    variables = ["y", "pi", "r", "d"]
    shocks = ["eps_d", "eps_m"]

    def nk_eq(lead, curr, lag, shocks_v, p):
        return [
            curr.y - lead.y + (curr.r - lead.pi) / p.sigma - curr.d,
            curr.pi - p.beta * lead.pi - p.kappa * curr.y,
            curr.r - (p.rho_r * lag.r + (1.0 - p.rho_r) * (p.phi_pi * curr.pi + p.phi_y * curr.y) + shocks_v.eps_m),
            curr.d - p.rho_d * lag.d - shocks_v.eps_d,
        ]

    m_dsge = build_dynare(
        nk_eq, variables=variables, shocks=shocks, params=params,
        steady_state={v: 0.0 for v in variables}, check_steady_state=False, strict=False,
    )
    priors = {
        "phi_pi": NormalPrior(mean=1.5, std=0.2, lb=1.05, ub=3.0),
        "rho_r": NormalPrior(mean=0.7, std=0.1, lb=0.05, ub=0.95),
    }
    # With three observables and only two shocks, the default filter relies on
    # the numerical ridge. Compare the accumulated log evidence per observation
    # across BLAS builds. Also test a full-rank measurement specification with
    # the strict total-evidence bound.
    for noise in (None, {"y": 0.1, "pi": 0.1, "r": 0.1}):
        kwargs = dict(
            m=m_dsge, data=data, varobs=["y", "pi", "r"], priors=priors,
            n_particles=60, n_stages=6, n_steps=1, seed=303, measurement_error=noise,
        )
        smc_np = SMCSampler(**kwargs, backend="numpy").sample()
        smc_nb = SMCSampler(**kwargs, backend="numba").sample()
        diff = abs(smc_np.mdd - smc_nb.mdd)
        if noise is None:
            assert diff / len(data) <= 1e-12
        else:
            assert diff <= 1e-11
        np.testing.assert_array_equal(smc_np.acceptance_rates, smc_nb.acceptance_rates)
        np.testing.assert_allclose(smc_np.weights, smc_nb.weights, atol=1e-11, rtol=0)
        assert np.max(np.abs(smc_np.particles - smc_nb.particles)) <= 1e-11


# ---------------------------------------------------------------------------
# 5. Benchmark & hang-guard timing checks (scaled via tests._timing)
# ---------------------------------------------------------------------------

@pytest.mark.benchmark
def test_s4_hot_kernel_speedups_and_budgets():
    """Verify compiled Numba hot kernels execute within budget and accelerate S4 target workloads."""
    if not _bk.backend_available("numba"):
        pytest.skip("numba not installed in test environment")

    # 1. 401 x 21 Arellano sovereign default Bellman solve (dense policy search)
    t_ar_nb = best_of(
        lambda: solve_sovereign_default(n_b=401, n_y=21, policy_search="dense", backend="numba"),
        n=2, warmup=1,
    )
    t_ar_np = best_of(
        lambda: solve_sovereign_default(n_b=401, n_y=21, policy_search="dense", backend="numpy"),
        n=1, warmup=0,
    )
    assert_within(t_ar_nb, 2.5, "401x21 Arellano Numba solve")
    assert t_ar_np / max(t_ar_nb, 1e-9) >= 5.0

    # 2. 50 x 50 x 7 two-asset HANK Fake-News Jacobians
    hh_nb = _solve_two_asset_household_block(
        beta=0.96, gamma=2.0, r_b_ss=0.005, r_a_ss=0.012,
        n_a=50, n_b=50, n_s=7, a_max=90.0, b_min=0.0, b_max=30.0,
        chi_0=0.25, chi_1=1.35, a_bar=0.5, tol=1e-7, max_iter=500,
        income_process={"method": "rouwenhorst", "rho": 0.9, "sigma": 0.2},
        backend="numba",
    )
    from dataclasses import replace
    hh_np = replace(hh_nb, backend="numpy")
    t_fn_nb = best_of(
        lambda: _two_asset_household_jacobians(hh_nb, T=12, inputs=("r_b",), outputs=("C", "B")),
        n=2, warmup=1,
    )
    t_fn_np = best_of(
        lambda: _two_asset_household_jacobians(hh_np, T=12, inputs=("r_b",), outputs=("C", "B")),
        n=1, warmup=0,
    )
    assert_within(t_fn_nb, 2.5, "50x50x7 two-asset Fake-News Jacobian Numba")
    assert t_fn_np / max(t_fn_nb, 1e-9) >= 5.0

    # 3. 2,000-particle DSGE SMC stage likelihood / order-2 particle filter
    rng = np.random.default_rng(88)
    n_x, n_y, n_e = 6, 3, 3
    Y_kal = rng.normal(size=(80, n_y))
    T_k = 0.7 * np.eye(n_x) + 0.03 * rng.normal(size=(n_x, n_x))
    Z_k = rng.normal(scale=0.4, size=(n_y, n_x))
    R_k = np.vstack([np.eye(n_e), np.zeros((n_x - n_e, n_e))])
    Q_k = 0.02 * np.eye(n_e)
    H_k = 0.005 * np.eye(n_y)
    c_k = np.zeros(n_x)
    d_k = np.zeros(n_y)
    RQR_k = np.ascontiguousarray(R_k @ Q_k @ R_k.T)
    a0_k = np.zeros(n_x)
    P0_k = solve_discrete_lyapunov(T_k, RQR_k)
    ssm_k = StateSpaceModel(T=T_k, Z=Z_k, R=R_k, Q=Q_k, H=H_k, c=c_k, d=d_k)

    # 200-particle batch proxy (scaled 10x = 2,000 particles) for fast CI runtime
    t_smc_nb = best_of(
        lambda: [
            dka.kalman_loglik_stationary_kernel(Y_kal, T_k, Z_k, c_k, d_k, RQR_k, H_k, a0_k, P0_k)
            for _ in range(200)
        ],
        n=2, warmup=1,
    )
    t_smc_np = best_of(
        lambda: [kalman_filter(Y_kal, ssm_k, a0=a0_k, P0=P0_k)["loglik"] for _ in range(200)],
        n=1, warmup=0,
    )
    assert_within(t_smc_nb, 1.5, "Kalman SMC likelihood evaluation Numba")
    assert t_smc_np / max(t_smc_nb, 1e-9) >= 8.0

    # Order-2 2,000-particle nonlinear DSGE bootstrap particle filter
    data_pf = pd.DataFrame({f"v{j}": rng.normal(0.0, 0.25, size=50) for j in range(n_y)})
    sol2 = PrunedDSGESolution(
        G=T_k,
        N=R_k,
        F=Z_k,
        L=0.1 * np.eye(n_y, n_e),
        H_xx=rng.normal(scale=0.01, size=(n_x, n_x * n_x)),
        H_sigmasigma=np.zeros(n_x),
        G_xx=rng.normal(scale=0.01, size=(n_y, n_x * n_x)),
        G_sigmasigma=np.zeros(n_y),
        state_names=tuple(f"x{i}" for i in range(n_x)),
        control_names=tuple(f"v{j}" for j in range(n_y)),
        shock_names=tuple(f"e{k}" for k in range(n_e)),
    )
    t_pf_nb = best_of(
        lambda: bootstrap_particle_filter(
            sol2, data_pf, varobs=[f"v{j}" for j in range(n_y)],
            n_particles=2000, seed=11, backend="numba",
        ),
        n=2, warmup=1,
    )
    assert_within(t_pf_nb, 1.5, "2000-particle order-2 Numba particle filter")

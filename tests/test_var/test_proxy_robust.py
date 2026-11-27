"""Tests for weak-IV-robust Proxy-SVAR Anderson-Rubin confidence sets."""
from __future__ import annotations

import dataclasses

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from puremacro.inference.weak_iv import (
    _bartlett_lrv,
    anderson_rubin_test,
    olea_pflueger_f,
)
from puremacro.lp.iv import _compute_anderson_rubin_ci
from puremacro.var.estimate import estimate_var
from puremacro.var.identify.proxy_robust import (
    ProxyARSetResult,
    _solve_ar_quadratic,
    proxy_svar_ar_set,
)


def _simulate_proxy_var(
    *,
    T: int = 250,
    p: int = 1,
    strength: float = 1.0,
    seed: int = 0,
    B: np.ndarray | None = None,
    A_list: list[np.ndarray] | None = None,
    burn: int = 50,
    heteroskedastic: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
    """Generate a stationary SVAR(p) with an external instrument z_t."""
    rng = np.random.default_rng(seed)
    if B is None:
        B_true = np.array([[1.0, 2.0], [0.8, -2.0]], dtype=float)
    else:
        B_true = np.asarray(B, dtype=float)
    n = B_true.shape[0]
    if A_list is None:
        if p == 1:
            A_true = [np.array([[0.75, 0.10], [-0.10, 0.75]], dtype=float)]
        elif p == 2:
            A_true = [
                np.array([[0.55, 0.08], [-0.06, 0.55]], dtype=float),
                np.array([[0.15, -0.04], [0.03, 0.15]], dtype=float),
            ]
        else:
            raise ValueError("Provide A_list explicitly for p > 2")
    else:
        A_true = [np.asarray(a, dtype=float) for a in A_list]

    total = T + burn
    eps = rng.standard_normal((total, n))
    if heteroskedastic:
        # Conditional volatility modulation independent of sign
        scale = 0.6 + 0.8 * (np.arange(total) % 4 == 0)
        eps = eps * scale[:, None]
    nu = rng.standard_normal(total)
    z = strength * eps[:, 0] + nu
    u = eps @ B_true.T

    Y = np.zeros((total, n), dtype=float)
    for t in range(p, total):
        y_t = u[t].copy()
        for lag_idx, A_l in enumerate(A_true):
            y_t += A_l @ Y[t - 1 - lag_idx]
        Y[t] = y_t

    return Y[burn:], z[burn:], A_true, B_true


def _true_unit_irfs(
    A_list: list[np.ndarray],
    B: np.ndarray,
    horizon: int,
    *,
    target_var: int,
    normalize_var: int,
) -> np.ndarray:
    """Compute exact population unit-effect IRFs lambda_{k, h} for shock 0."""
    n = B.shape[0]
    p = len(A_list)
    C = [np.eye(n, dtype=float)]
    for h in range(1, horizon + 1):
        ch = np.zeros((n, n), dtype=float)
        for j in range(1, min(h, p) + 1):
            ch += C[h - j] @ A_list[j - 1]
        C.append(ch)
    b_unit = B[:, 0] / B[normalize_var, 0]
    return np.array([float((C[h] @ b_unit)[target_var]) for h in range(horizon + 1)])


def _independent_brute_force_ar(
    Y: np.ndarray,
    z: np.ndarray,
    p: int,
    h: int,
    target_var: int,
    normalize_var: int,
    bw: int,
    lam_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent brute-force AR statistic using numerical finite-difference Jacobians."""
    T, n = Y.shape
    T_eff = T - p
    # Independent OLS VAR with constant
    X_cols = [np.ones(T_eff)] + [Y[p - l - 1 : T - l - 1] for l in range(p)]
    X = np.column_stack(X_cols)
    Yd = Y[p:]
    B_ols = np.linalg.lstsq(X, Yd, rcond=None)[0]
    resid = Yd - X @ B_ols
    A_mat = B_ols[1:].T  # (n, n*p)
    vecA = A_mat.ravel(order="F")

    X_lag = X[:, 1:]
    Xc = X_lag - X_lag.mean(axis=0, keepdims=True)
    Q_inv = np.linalg.inv(Xc.T @ Xc)
    psi_A = np.zeros((T_eff, n * n * p))
    for t in range(T_eff):
        psi_A[t] = np.kron(Q_inv @ Xc[t], resid[t])

    z_eff = z[p:] if len(z) == T else z
    zc = z_eff - z_eff.mean()
    uc = resid - resid.mean(axis=0, keepdims=True)
    Gamma = (uc.T @ zc) / T_eff
    pi = Gamma / (float(zc @ zc) / T_eff)
    v = uc - np.outer(zc, pi)
    psi_G = (zc[:, None] * v) / T_eff
    psi = np.hstack([psi_A, psi_G])

    # Independent Bartlett kernel sum
    V = psi.T @ psi
    for ell in range(1, bw + 1):
        w = 1.0 - ell / (bw + 1.0)
        G_ell = psi[ell:].T @ psi[:-ell]
        V = V + w * (G_ell + G_ell.T)

    def eval_moment_num(vA: np.ndarray, gam: np.ndarray) -> float:
        Am = vA.reshape((n, n * p), order="F")
        Al = [Am[:, j * n : (j + 1) * n] for j in range(p)]
        C = [np.eye(n)]
        for hh in range(1, h + 1):
            ch = np.zeros((n, n))
            for j in range(1, min(hh, p) + 1):
                ch += C[hh - j] @ Al[j - 1]
            C.append(ch)
        return float((C[h] @ gam)[target_var])

    # Central finite-difference gradient wrt vec(A) and Gamma
    eps = 1e-7
    grad_A = np.zeros(n * n * p)
    for i in range(n * n * p):
        vp = vecA.copy(); vp[i] += eps
        vm = vecA.copy(); vm[i] -= eps
        grad_A[i] = (eval_moment_num(vp, Gamma) - eval_moment_num(vm, Gamma)) / (2.0 * eps)

    grad_G_num = np.zeros(n)
    for j in range(n):
        gp = Gamma.copy(); gp[j] += eps
        gm = Gamma.copy(); gm[j] -= eps
        grad_G_num[j] = (eval_moment_num(vecA, gp) - eval_moment_num(vecA, gm)) / (2.0 * eps)

    d1 = eval_moment_num(vecA, Gamma)
    d0 = float(Gamma[normalize_var])
    q1 = np.concatenate([grad_A, grad_G_num])
    q0 = np.zeros(n * n * p + n)
    q0[n * n * p + normalize_var] = 1.0

    stats = np.empty_like(lam_grid)
    for idx, lam in enumerate(lam_grid):
        m = d1 - lam * d0
        q = q1 - lam * q0
        var_m = float(q @ V @ q)
        stats[idx] = (m * m) / var_m if var_m > 0.0 else (0.0 if m == 0.0 else np.inf)
    return stats, V


# ---------------------------------------------------------------------------
# 1. Closed form vs independent brute-force grid inversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strength,bw", [(1.4, 0), (1.4, 3), (0.12, 2), (0.0, 2)])
def test_closed_form_matches_brute_force_grid_inversion(strength: float, bw: int):
    Y, z, _, _ = _simulate_proxy_var(T=220, p=2, strength=strength, seed=101 + bw)
    res = proxy_svar_ar_set(
        Y, z, p=2, horizon=6, target_var=1, normalize_var=0,
        level=0.95, hac="newey_west", bandwidth=bw,
    )
    crit = float(chi2.ppf(0.95, df=1))

    for h in [0, 2, 5]:
        lam_grid = np.linspace(-6.0, 6.0, 801)
        bf_stats, V_bf = _independent_brute_force_ar(
            Y, z, p=2, h=h, target_var=1, normalize_var=0, bw=bw, lam_grid=lam_grid,
        )
        if h == 0:
            np.testing.assert_allclose(res.vcov, V_bf, rtol=1e-11, atol=1e-12)

        ar_direct = res.ar_stat(h, lam_grid)
        np.testing.assert_allclose(ar_direct, bf_stats, rtol=1e-8, atol=1e-8)

        # Grid membership agreement away from exact root crossings
        margin = np.abs(bf_stats - crit) > 1e-6
        bf_accept = bf_stats[margin] <= crit
        closed_accept = res.contains(h, lam_grid[margin])
        assert np.array_equal(closed_accept, bf_accept)

        # Every finite quadratic endpoint must sit right on the chi2 critical boundary
        st = res.set_type[h]
        if st in ("bounded", "union_of_rays"):
            for ep in res.endpoints[h]:
                if np.isfinite(ep):
                    assert res.ar_stat(h, ep) == pytest.approx(crit, rel=1e-9, abs=1e-9)
        if st == "bounded":
            assert bf_stats[0] > crit and bf_stats[-1] > crit
            assert np.isfinite(res.ar_lower[h]) and np.isfinite(res.ar_upper[h])
            assert res.ar_lower[h] <= res.ar_upper[h]
        elif st == "union_of_rays":
            assert np.isneginf(res.ar_lower[h]) and np.isposinf(res.ar_upper[h])
            r_lo, r_hi = res.endpoints[h]
            assert r_lo < r_hi
            mid = 0.5 * (r_lo + r_hi)
            assert not res.contains(h, mid)
            assert bf_stats[np.argmin(np.abs(lam_grid - mid))] > crit or abs(mid) > 6.0
        elif st == "real_line":
            assert np.all(bf_stats <= crit)
            assert np.isneginf(res.ar_lower[h]) and np.isposinf(res.ar_upper[h])


def test_quadratic_solver_degenerate_and_empty_branches():
    # Upward parabola strictly above 0 => empty
    st, lo, hi, ep, ivs = _solve_ar_quadratic(2.0, 0.0, 5.0)
    assert st == "empty"
    assert np.isnan(lo) and np.isnan(hi)
    assert np.isnan(ep[0]) and np.isnan(ep[1])
    assert ivs == ()

    # Downward parabola strictly below 0 => real_line
    st, lo, hi, ep, ivs = _solve_ar_quadratic(-2.0, 1.0, -3.0)
    assert st == "real_line"
    assert np.isneginf(lo) and np.isposinf(hi)
    assert ivs == ((-np.inf, np.inf),)

    # Knife-edge a == 0, b != 0 => single ray classified as union_of_rays
    st, lo, hi, ep, ivs = _solve_ar_quadratic(0.0, 2.0, -4.0)
    assert st == "union_of_rays"
    assert ep == (-np.inf, 2.0)
    assert ivs == ((-np.inf, 2.0),)

    st, lo, hi, ep, ivs = _solve_ar_quadratic(0.0, -2.0, 4.0)
    assert st == "union_of_rays"
    assert ep == (2.0, np.inf)
    assert ivs == ((2.0, np.inf),)

    # Knife-edge a == 0, b == 0
    assert _solve_ar_quadratic(0.0, 0.0, -1.0)[0] == "real_line"
    assert _solve_ar_quadratic(0.0, 0.0, 1.0)[0] == "empty"


# ---------------------------------------------------------------------------
# 2. Exact equivalence at h=0 with lp/iv.py and weak_iv.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "strength,bw,level,nan_prefix",
    [
        (1.3, 0, 0.95, 0),
        (1.3, 4, 0.90, 0),
        (1.3, None, 0.95, 35),
        (0.08, 0, 0.95, 0),
        (0.08, 3, 0.90, 20),
    ],
)
def test_h0_matches_just_identified_iv_ar_set(
    strength: float,
    bw: int | None,
    level: float,
    nan_prefix: int,
):
    rng = np.random.default_rng(404)
    B3 = np.array([[1.0, 0.4, 0.2], [0.7, 1.0, -0.3], [-0.5, 0.2, 1.0]])
    A3 = [0.4 * np.eye(3) + 0.05 * rng.standard_normal((3, 3))]
    Y, z, _, _ = _simulate_proxy_var(T=220, p=1, strength=strength, seed=405, B=B3, A_list=A3)
    if nan_prefix > 0:
        z = z.copy()
        z[:nan_prefix] = np.nan

    res = proxy_svar_ar_set(
        Y, z, p=1, horizon=4, target_var=2, normalize_var=1,
        level=level, hac="newey_west", bandwidth=bw,
    )
    _, _, _, resid, _ = estimate_var(Y, p=1)
    z_eff = z[1:]
    valid = np.isfinite(z_eff)
    u_y = resid[valid, 2]
    u_x = resid[valid, 1]
    z_v = z_eff[valid]
    W_mat = np.column_stack([np.ones(len(z_v)), z_v])

    ar_lo_lp, ar_hi_lp, kind_lp = _compute_anderson_rubin_ci(
        u_y, u_x, W_mat, lags=res.bandwidth, alpha=1.0 - level,
    )
    f_op = olea_pflueger_f(u_x, z_v, lags=res.bandwidth)
    assert res.first_stage_F == pytest.approx(f_op, rel=1e-12, abs=1e-12)

    if kind_lp == "bounded":
        assert res.set_type[0] == "bounded"
        assert res.ar_lower[0] == pytest.approx(ar_lo_lp, rel=1e-12, abs=1e-12)
        assert res.ar_upper[0] == pytest.approx(ar_hi_lp, rel=1e-12, abs=1e-12)
        assert anderson_rubin_test(res.ar_lower[0], u_y, u_x, z_v, lags=res.bandwidth).p_value == pytest.approx(
            1.0 - level, abs=1e-10
        )
        assert anderson_rubin_test(res.ar_upper[0], u_y, u_x, z_v, lags=res.bandwidth).p_value == pytest.approx(
            1.0 - level, abs=1e-10
        )
    elif kind_lp == "unbounded_rays":
        assert res.set_type[0] == "union_of_rays"
        # lp/iv returns (r_right, r_left) with r_right > r_left
        r_left_lp, r_right_lp = ar_hi_lp, ar_lo_lp
        assert res.endpoints[0, 0] == pytest.approx(r_left_lp, rel=1e-12, abs=1e-12)
        assert res.endpoints[0, 1] == pytest.approx(r_right_lp, rel=1e-12, abs=1e-12)
        assert anderson_rubin_test(res.endpoints[0, 0], u_y, u_x, z_v, lags=res.bandwidth).p_value == pytest.approx(
            1.0 - level, abs=1e-10
        )
    elif kind_lp == "all_real":
        assert res.set_type[0] == "real_line"
    else:
        assert res.set_type[0] == "empty"


def test_h0_normalization_variable_self_response():
    # Strong instrument: unit impact of normalize_var on itself is identically 1.0
    Y_s, z_s, _, _ = _simulate_proxy_var(T=200, p=1, strength=1.5, seed=11)
    res_s = proxy_svar_ar_set(Y_s, z_s, p=1, horizon=4, target_var=0, normalize_var=0)
    assert res_s.point[0] == pytest.approx(1.0)
    assert res_s.se[0] == pytest.approx(0.0)
    assert res_s.set_type[0] == "bounded"
    assert res_s.ar_lower[0] == pytest.approx(1.0)
    assert res_s.ar_upper[0] == pytest.approx(1.0)

    # Irrelevant instrument: cannot reject Gamma_0 == 0 => normalization is undefined => real_line at h=0
    Y_w, z_w, _, _ = _simulate_proxy_var(T=200, p=1, strength=0.0, seed=12)
    res_w = proxy_svar_ar_set(Y_w, z_w, p=1, horizon=4, target_var=0, normalize_var=0)
    if res_w.first_stage_F <= float(chi2.ppf(0.95, df=1)):
        assert res_w.set_type[0] == "real_line"


# ---------------------------------------------------------------------------
# 3. Strong instrument: AR set matches delta-method CI within 5% relative width
# ---------------------------------------------------------------------------


@pytest.mark.pyodide_smoke
def test_strong_instrument_ar_matches_delta_method_width():
    B_strong = np.array([[1.0, 0.5], [0.8, -0.5]], dtype=float)
    Y, z, _, _ = _simulate_proxy_var(T=400, p=2, strength=2.0, seed=77, B=B_strong)
    res = proxy_svar_ar_set(
        Y, z, p=2, horizon=10, target_var=1, normalize_var=0, level=0.95,
    )
    assert res.first_stage_F > 200.0
    assert res.is_bounded
    assert res.status == "bounded"

    dm_width = res.dm_upper - res.dm_lower
    ar_width = res.ar_upper - res.ar_lower
    rel_width_diff = np.abs(ar_width - dm_width) / dm_width
    assert np.all(rel_width_diff < 0.05), f"max relative width diff {rel_width_diff.max():.4f} >= 0.05"


# ---------------------------------------------------------------------------
# 4. Irrelevant instrument: unbounded at least 90% of the time
# ---------------------------------------------------------------------------


def test_irrelevant_instrument_mostly_unbounded():
    reps = 100
    unb_h0 = 0
    unb_h2 = 0
    for r in range(reps):
        Y, z, _, _ = _simulate_proxy_var(T=180, p=1, strength=0.0, seed=9000 + r)
        res = proxy_svar_ar_set(
            Y, z, p=1, horizon=2, target_var=1, normalize_var=0,
            level=0.95, hac="newey_west",
        )
        if res.set_type[0] in ("union_of_rays", "real_line"):
            unb_h0 += 1
        if res.set_type[2] in ("union_of_rays", "real_line"):
            unb_h2 += 1

    assert unb_h0 / reps >= 0.90, f"h=0 unbounded rate {unb_h0/reps:.3f} < 0.90"
    assert unb_h2 / reps >= 0.90, f"h=2 unbounded rate {unb_h2/reps:.3f} < 0.90"


# ---------------------------------------------------------------------------
# 5. Monte Carlo coverage: fast 100 reps + slow 400 reps x {strong, weak}
# ---------------------------------------------------------------------------


def _run_mc_coverage(*, reps: int, strength: float, seed_base: int) -> dict[str, float]:
    T = 250
    p = 1
    horizon = 2
    B_true = np.array([[1.0, 2.0], [0.8, -2.0]], dtype=float)
    A_true = [np.array([[0.75, 0.10], [-0.10, 0.75]], dtype=float)]
    true_irf = _true_unit_irfs(A_true, B_true, horizon, target_var=1, normalize_var=0)

    ar_cov = {0: 0, 2: 0}
    dm_cov = {0: 0, 2: 0}
    f_vals: list[float] = []

    for r in range(reps):
        Y, z, _, _ = _simulate_proxy_var(
            T=T, p=p, strength=strength, seed=seed_base + r, B=B_true, A_list=A_true,
        )
        res = proxy_svar_ar_set(
            Y, z, p=p, horizon=horizon, target_var=1, normalize_var=0,
            level=0.95, hac="newey_west",
        )
        f_vals.append(res.first_stage_F)
        for h in (0, 2):
            if res.contains(h, true_irf[h]):
                ar_cov[h] += 1
            if res.dm_lower[h] <= true_irf[h] <= res.dm_upper[h]:
                dm_cov[h] += 1

    return {
        "ar_h0": ar_cov[0] / reps,
        "ar_h2": ar_cov[2] / reps,
        "dm_h0": dm_cov[0] / reps,
        "dm_h2": dm_cov[2] / reps,
        "median_F": float(np.median(f_vals)),
    }


def test_monte_carlo_coverage_fast_100_reps():
    """Fast 100-rep check: AR coverage in [0.92, 0.98] under both strong and weak IV."""
    strong = _run_mc_coverage(reps=100, strength=1.5, seed_base=11000)
    weak = _run_mc_coverage(reps=100, strength=0.10, seed_base=12000)

    assert strong["median_F"] > 40.0
    assert weak["median_F"] < 10.0

    for h_key in ("ar_h0", "ar_h2"):
        assert 0.92 <= strong[h_key] <= 0.98, f"strong {h_key}={strong[h_key]:.3f}"
        assert 0.92 <= weak[h_key] <= 0.98, f"weak {h_key}={weak[h_key]:.3f}"

    # Under weak IV with strong endogeneity, delta-method CIs visibly undercover
    assert weak["dm_h0"] < 0.88, f"expected weak-IV DM undercoverage, got {weak['dm_h0']:.3f}"
    assert weak["dm_h2"] < 0.88, f"expected weak-IV DM undercoverage, got {weak['dm_h2']:.3f}"


@pytest.mark.slow
@pytest.mark.parametrize("regime,strength,seed_base", [
    ("strong", 1.5, 21000),
    ("weak", 0.10, 22000),
])
def test_monte_carlo_coverage_slow_400_reps(regime: str, strength: float, seed_base: int):
    """400-rep Monte Carlo coverage across strong and weak instruments."""
    stats = _run_mc_coverage(reps=400, strength=strength, seed_base=seed_base)
    assert 0.92 <= stats["ar_h0"] <= 0.98, f"{regime} AR h=0 coverage={stats['ar_h0']:.3f}"
    assert 0.92 <= stats["ar_h2"] <= 0.98, f"{regime} AR h=2 coverage={stats['ar_h2']:.3f}"
    if regime == "weak":
        # Delta-method CIs suffer severe undercoverage (~0.76-0.80 vs nominal 0.95)
        assert stats["dm_h0"] < 0.85, f"weak DM h=0 coverage={stats['dm_h0']:.3f}"
        assert stats["dm_h2"] < 0.85, f"weak DM h=2 coverage={stats['dm_h2']:.3f}"


# ---------------------------------------------------------------------------
# Result contract, DataFrame input, HAC variants, and fail-closed validation
# ---------------------------------------------------------------------------


def test_result_contract_exports_and_immutability():
    Y, z, _, _ = _simulate_proxy_var(T=180, p=2, strength=1.5, seed=55, heteroskedastic=True)
    df = pd.DataFrame(Y, columns=["rate", "output"])
    res = proxy_svar_ar_set(
        df, pd.Series(z[2:]), p=2, horizon=8, target_var=1, normalize_var=0,
        level=0.90, hac="ehw",
    )
    assert isinstance(res, ProxyARSetResult)
    assert res.var_names == ("rate", "output")
    assert res.hac == "ehw"
    assert res.bandwidth == 0
    assert res.n_obs == 178
    assert res.n_proxy_obs == 178

    with pytest.raises(dataclasses.FrozenInstanceError):
        res.level = 0.95  # type: ignore[misc]
    with pytest.raises(ValueError):
        res.point[0] = 999.0

    frame = res.to_frame()
    assert len(frame) == 9
    expected_cols = {
        "h", "point", "se", "dm_lower", "dm_upper",
        "ar_lower", "ar_upper", "endpoint_lo", "endpoint_hi",
        "set_type", "a", "b", "c",
    }
    assert expected_cols <= set(frame.columns)

    summary = res.summary()
    assert "Proxy-SVAR Anderson-Rubin" in summary
    assert "output" in summary and "rate" in summary
    assert "|" in res.to_markdown(digits=3)
    assert "\\begin{tabular}" in res.to_latex(digits=3)
    assert "#table(" in res.to_typst(digits=3)

    # Plotting works across bounded and unbounded regimes without mutating state
    fig = res.plot(title="Bounded AR test")
    assert fig is not None
    plt.close(fig)

    res_unb = proxy_svar_ar_set(df, z * 0.0 + np.random.default_rng(3).standard_normal(len(z)), p=2, horizon=4, target_var=1)
    fig_unb = res_unb.plot()
    assert fig_unb is not None
    plt.close(fig_unb)


def test_fail_closed_input_validation():
    Y, z, _, _ = _simulate_proxy_var(T=80, p=1, strength=1.0, seed=1)

    with pytest.raises(ValueError, match="p must be"):
        proxy_svar_ar_set(Y, z, p=0)
    with pytest.raises(ValueError, match="p must be"):
        proxy_svar_ar_set(Y, z, p=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="horizon must be"):
        proxy_svar_ar_set(Y, z, p=1, horizon=-1)
    with pytest.raises(ValueError, match="level must"):
        proxy_svar_ar_set(Y, z, p=1, level=1.0)
    with pytest.raises(ValueError, match="level must"):
        proxy_svar_ar_set(Y, z, p=1, level=0.0)
    with pytest.raises(ValueError, match="Unsupported hac"):
        proxy_svar_ar_set(Y, z, p=1, hac="dk")
    with pytest.raises(ValueError, match="bandwidth"):
        proxy_svar_ar_set(Y, z, p=1, hac="ehw", bandwidth=2)
    with pytest.raises(ValueError, match="bandwidth"):
        proxy_svar_ar_set(Y, z, p=1, bandwidth=-1)
    with pytest.raises(ValueError, match="bandwidth"):
        proxy_svar_ar_set(Y, z, p=1, bandwidth=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bandwidth"):
        proxy_svar_ar_set(Y, z, p=1, bandwidth=79)
    with pytest.raises(ValueError, match="target_var"):
        proxy_svar_ar_set(Y, z, p=1, target_var=2)
    with pytest.raises(ValueError, match="normalize_var"):
        proxy_svar_ar_set(Y, z, p=1, normalize_var=-1)
    with pytest.raises(ValueError, match="z length"):
        proxy_svar_ar_set(Y, z[:-3], p=1)
    with pytest.raises(ValueError, match="zero variance"):
        proxy_svar_ar_set(Y, np.ones_like(z), p=1)
    with pytest.raises(ValueError, match="non-finite"):
        Y_bad = Y.copy()
        Y_bad[5, 0] = np.nan
        proxy_svar_ar_set(Y_bad, z, p=1)
    with pytest.raises(ValueError, match="\\+/-inf"):
        z_bad = z.copy()
        z_bad[5] = np.inf
        proxy_svar_ar_set(Y, z_bad, p=1)
    with pytest.raises(ValueError, match="too short"):
        proxy_svar_ar_set(Y[:4], z[:4], p=2)
    with pytest.raises(ValueError, match="2-D"):
        proxy_svar_ar_set(Y[:, 0], z, p=1)

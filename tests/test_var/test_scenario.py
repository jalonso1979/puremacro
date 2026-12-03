"""Tests for puremacro.var.scenario (Waggoner-Zha 1999 & APR 2021)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from puremacro.var import LinearPathCondition
from puremacro.var._results import VarEstimateResult
from puremacro.var.estimate import estimate_var
from puremacro.var.irf import irf as compute_var_irf
from puremacro.var.scenario import (
    ConditionalForecastResult,
    conditional_forecast,
    structural_scenario,
    var_forecast,
)


def _make_var_system(seed: int = 1234, *, with_names: bool = True):
    """Construct a stationary 3-variable VAR(2) and simulate data for testing."""
    rng = np.random.default_rng(seed)
    n, p, T = 3, 2, 240
    A1 = np.array([
        [0.50, 0.12, -0.05],
        [0.08, 0.45, 0.04],
        [0.10, 0.15, 0.55],
    ])
    A2 = np.array([
        [-0.12, 0.03, 0.02],
        [0.02, -0.10, -0.03],
        [-0.04, 0.05, 0.10],
    ])
    c = np.array([0.4, -0.2, 0.7])
    Sigma = np.array([
        [0.80, 0.25, -0.15],
        [0.25, 0.60, 0.20],
        [-0.15, 0.20, 0.90],
    ])
    L = np.linalg.cholesky(Sigma)
    Y = np.zeros((T, n))
    for t in range(p, T):
        Y[t] = c + A1 @ Y[t - 1] + A2 @ Y[t - 2] + L @ rng.standard_normal(n)

    names = ("gdp", "cpi", "rate") if with_names else ()
    if with_names:
        df = pd.DataFrame(Y, columns=list(names))
        res = estimate_var(df, p=p)
        return res, df
    res = estimate_var(Y, p=p)
    return res, Y


def _dense_gaussian_oracle(
    res: VarEstimateResult,
    history: np.ndarray | pd.DataFrame,
    horizon: int,
    cond_list: list[tuple[int, int, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent dense joint-Gaussian Schur-complement conditioning oracle.

    Builds the VAR linear operator L_var * (y - mu) = u directly from A_list
    without MA recursion, forms Sigma_y = L_var^{-1} (I_H kron Sigma) L_var^{-T},
    and computes exact Gaussian conditional mean and covariance via Schur
    complement.
    """
    A_list = res.A_list
    c = res.c
    Sigma = res.Sigma
    p = len(A_list)
    n = c.shape[0]
    hist_arr = np.asarray(history, dtype=float)

    # Unconditional path via direct forward loop
    buf = [hist_arr[-p + i].copy() for i in range(p)]
    mu = np.zeros((horizon, n), dtype=float)
    for h in range(horizon):
        y_h = c.copy()
        for lag in range(1, p + 1):
            y_h += A_list[lag - 1] @ buf[-lag]
        mu[h] = y_h
        buf.append(y_h)
    mu_flat = mu.ravel()

    # Block lower-triangular VAR operator L_var: L_var (y - mu) = u
    L_var = np.eye(horizon * n, dtype=float)
    for h in range(horizon):
        for lag in range(1, min(h, p) + 1):
            L_var[h * n : (h + 1) * n, (h - lag) * n : (h - lag + 1) * n] = -A_list[lag - 1]
    G = np.linalg.inv(L_var)
    Sigma_u = np.kron(np.eye(horizon, dtype=float), Sigma)
    Sigma_y = G @ Sigma_u @ G.T

    k = len(cond_list)
    S = np.zeros((k, horizon * n), dtype=float)
    f = np.zeros(k, dtype=float)
    for idx, (var_idx, h_int, val) in enumerate(cond_list):
        S[idx, (h_int - 1) * n + var_idx] = 1.0
        f[idx] = val

    Sy_St = Sigma_y @ S.T
    S_Sy_St = S @ Sy_St
    K_gain = Sy_St @ np.linalg.inv(S_Sy_St)
    mu_cond = mu_flat + K_gain @ (f - S @ mu_flat)
    cov_cond = Sigma_y - K_gain @ Sy_St.T
    return mu, mu_cond.reshape(horizon, n), 0.5 * (cov_cond + cov_cond.T)


def test_var_forecast_matches_independent_recursive_loop():
    """Requirement 8: var_forecast matches an independent recursive loop."""
    res, df = _make_var_system(seed=7, with_names=True)
    H = 8
    fc = var_forecast(res, df, horizon=H)
    assert isinstance(fc, pd.DataFrame)
    assert fc.shape == (H, 3)
    assert list(fc.columns) == ["gdp", "cpi", "rate"]
    assert list(fc.index) == list(range(1, H + 1))

    # Independent recursive loop using only raw arrays
    Y = df.to_numpy(dtype=float)
    y_m1, y_m2 = Y[-1].copy(), Y[-2].copy()
    loop_rows = []
    for _ in range(H):
        y_next = res.c + res.A_list[0] @ y_m1 + res.A_list[1] @ y_m2
        loop_rows.append(y_next)
        y_m2, y_m1 = y_m1, y_next
    expected = np.vstack(loop_rows)

    assert np.max(np.abs(fc.to_numpy() - expected)) < 1e-12

    # Truncated history (exact p rows) gives identical forecast
    fc_short = var_forecast(res, df.iloc[-2:], horizon=H)
    assert np.max(np.abs(fc_short.to_numpy() - expected)) < 1e-12

    # Reordered DataFrame columns align by name
    fc_reordered = var_forecast(res, df[["rate", "gdp", "cpi"]], horizon=H)
    assert np.max(np.abs(fc_reordered.to_numpy() - expected)) < 1e-12


def test_dense_schur_complement_oracle_matches_mean_and_covariance():
    """Requirement 1: Dense joint-Gaussian Schur-complement conditioning oracle."""
    res, df = _make_var_system(seed=11, with_names=True)
    H = 6
    conds = {
        ("gdp", 1): 1.25,
        ("cpi", 2): -0.40,
        ("rate", 4): 2.10,
        ("gdp", 5): 0.85,
    }
    cond_list = [(0, 1, 1.25), (1, 2, -0.40), (2, 4, 2.10), (0, 5, 0.85)]

    out = conditional_forecast(res, df, H, conds, bands=(0.68, 0.90))
    mu_oracle, cond_oracle, cov_oracle = _dense_gaussian_oracle(res, df, H, cond_list)

    assert out.status == "exact"
    assert np.max(np.abs(out.unconditional.to_numpy() - mu_oracle)) < 1e-12
    assert np.max(np.abs(out.conditional.to_numpy() - cond_oracle)) < 1e-10
    assert np.max(np.abs(out.conditional_cov - cov_oracle)) < 1e-10

    # Verify band widths against oracle diagonal standard deviations
    # (clamp O(eps_mach) subtraction noise in Sigma_y - K S Sigma_y before sqrt,
    # since sqrt(1.11e-16) = 1.05e-8 on exact-zero conditioned coordinates).
    diag_oracle = np.diag(cov_oracle).copy()
    oracle_floor = 64.0 * np.finfo(float).eps * np.maximum(np.sum(cov_oracle**2, axis=1) ** 0.5, 1.0)
    diag_oracle = np.where(diag_oracle <= oracle_floor, 0.0, diag_oracle)
    sd_oracle = np.sqrt(diag_oracle).reshape(H, 3)
    assert out.bands is not None
    z68 = float(norm.ppf(0.5 * (1.0 + 0.68)))
    z90 = float(norm.ppf(0.5 * (1.0 + 0.90)))
    assert np.max(np.abs(out.bands["upper_68"].to_numpy() - (cond_oracle + z68 * sd_oracle))) < 1e-10
    assert np.max(np.abs(out.bands["lower_90"].to_numpy() - (cond_oracle - z90 * sd_oracle))) < 1e-10


def test_conditioning_on_unconditional_gives_zero_shocks_and_minimal_modesty():
    """Requirement 2: Conditioning on unconditional values yields eps* = 0, KL = 0, q = 0.5."""
    res, df = _make_var_system(seed=21, with_names=True)
    H = 5
    unc = var_forecast(res, df, H)
    conds = {
        ("gdp", 1): float(unc.loc[1, "gdp"]),
        ("cpi", 3): float(unc.loc[3, "cpi"]),
        ("rate", 5): float(unc.loc[5, "rate"]),
    }

    out = conditional_forecast(res, df, H, conds)
    assert out.status == "exact"
    assert out.condition_residual < 1e-12
    assert np.max(np.abs(out.implied_shocks.to_numpy())) < 1e-12
    assert np.max(np.abs(out.conditional.to_numpy() - unc.to_numpy())) < 1e-12
    assert out.modesty["kl_divergence"] == pytest.approx(0.0, abs=1e-24)
    assert out.modesty["q"] == pytest.approx(0.5, abs=1e-12)
    assert out.modesty["shock_l2_norm"] == pytest.approx(0.0, abs=1e-12)
    assert out.modesty["max_abs_shock"] == pytest.approx(0.0, abs=1e-12)


def test_conditions_met_and_forward_simulation_reproduces_path():
    """Requirement 3: Conditions met to 1e-10 and forward recursion matches."""
    res, df = _make_var_system(seed=33, with_names=True)
    H = 6
    conds = {("gdp", 2): 1.5, ("rate", 3): -0.75, ("cpi", 6): 0.35}
    out = conditional_forecast(res, df, H, conds)

    assert out.status == "exact"
    assert out.condition_residual < 1e-10
    for (v, h), target in conds.items():
        assert abs(out.conditional.loc[h, v] - target) < 1e-10
        assert out.conditional_sd.loc[h, v] < 1e-12

    # Independent forward simulation using implied shocks and B0
    Y_tail = df.to_numpy(dtype=float)[-2:]
    y_m1, y_m2 = Y_tail[-1].copy(), Y_tail[-2].copy()
    eps = out.implied_shocks.to_numpy()
    sim = np.zeros((H, 3), dtype=float)
    for h in range(H):
        u_h = out.B0 @ eps[h]
        y_next = res.c + res.A_list[0] @ y_m1 + res.A_list[1] @ y_m2 + u_h
        sim[h] = y_next
        y_m2, y_m1 = y_m1, y_next
    assert np.max(np.abs(sim - out.conditional.to_numpy())) < 1e-10


def test_linearity_in_condition_deviation():
    """Requirement 4: Linear response of shocks and path deviations to condition deviations."""
    res, df = _make_var_system(seed=44, with_names=True)
    H = 5
    unc = var_forecast(res, df, H)

    keys = [("gdp", 1), ("cpi", 3), ("rate", 5)]
    delta1 = np.array([0.8, -0.5, 1.2])
    delta2 = np.array([-0.3, 0.9, 0.4])
    alpha, beta = 1.7, -0.6

    c1 = {k: float(unc.loc[k[1], k[0]]) + float(d) for k, d in zip(keys, delta1)}
    c2 = {k: float(unc.loc[k[1], k[0]]) + float(d) for k, d in zip(keys, delta2)}
    c_comb = {
        k: float(unc.loc[k[1], k[0]]) + alpha * float(d1) + beta * float(d2)
        for k, d1, d2 in zip(keys, delta1, delta2)
    }

    r1 = conditional_forecast(res, df, H, c1)
    r2 = conditional_forecast(res, df, H, c2)
    rc = conditional_forecast(res, df, H, c_comb)

    eps_lin = alpha * r1.implied_shocks.to_numpy() + beta * r2.implied_shocks.to_numpy()
    dev1 = r1.conditional.to_numpy() - unc.to_numpy()
    dev2 = r2.conditional.to_numpy() - unc.to_numpy()
    dev_c = rc.conditional.to_numpy() - unc.to_numpy()

    assert np.max(np.abs(rc.implied_shocks.to_numpy() - eps_lin)) < 1e-12
    assert np.max(np.abs(dev_c - (alpha * dev1 + beta * dev2))) < 1e-12
    assert np.max(np.abs(rc.conditional_cov - r1.conditional_cov)) < 1e-12


def test_invariance_to_orthogonal_rotation_when_all_shocks_free():
    """Requirement 5: With all shocks free, invariance to B0 -> B0 Q for random Q."""
    res, df = _make_var_system(seed=55, with_names=True)
    H = 5
    conds = {("gdp", 1): 1.1, ("cpi", 2): 0.4, ("rate", 4): -0.9}
    B0_chol = np.linalg.cholesky(res.Sigma)

    rng = np.random.default_rng(999)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    B0_rot = B0_chol @ Q

    r0 = conditional_forecast(res, df, H, conds, B0=B0_chol, free_shocks=None)
    rQ = conditional_forecast(res, df, H, conds, B0=B0_rot, free_shocks=None)

    assert np.max(np.abs(r0.conditional.to_numpy() - rQ.conditional.to_numpy())) < 1e-10
    assert np.max(np.abs(r0.conditional_cov - rQ.conditional_cov)) < 1e-10
    assert r0.bands is not None and rQ.bands is not None
    assert np.max(np.abs(r0.bands["lower"].to_numpy() - rQ.bands["lower"].to_numpy())) < 1e-10
    assert np.max(np.abs(r0.bands["upper"].to_numpy() - rQ.bands["upper"].to_numpy())) < 1e-10
    assert r0.modesty["kl_divergence"] == pytest.approx(rQ.modesty["kl_divergence"], rel=0.0, abs=1e-10)
    assert r0.modesty["q"] == pytest.approx(rQ.modesty["q"], rel=0.0, abs=1e-10)
    # Implied shocks transform orthogonally: eps_Q = eps_0 @ Q
    assert np.max(np.abs(rQ.implied_shocks.to_numpy() - r0.implied_shocks.to_numpy() @ Q)) < 1e-10


def test_variable_permutation_equivariance():
    """Requirement 6: Variable-permutation equivariance (both B0=None and explicit B0)."""
    res, df = _make_var_system(seed=66, with_names=True)
    H = 5
    perm = [2, 0, 1]
    P = np.eye(3)[perm]

    perm_names = tuple(res.names[i] for i in perm)
    res_perm = VarEstimateResult(
        A_list=[P @ A @ P.T for A in res.A_list],
        c=P @ res.c,
        Sigma=P @ res.Sigma @ P.T,
        resid=res.resid @ P.T,
        X=res.X,  # unused by scenario
        names=perm_names,
    )
    df_perm = df[list(perm_names)]
    conds = {("gdp", 1): 1.2, ("rate", 3): -0.6, ("cpi", 5): 0.3}

    # Case A: B0=None (Cholesky of P Sigma P' differs from P chol(Sigma) P', yet
    # all-shocks-free conditional mean, covariance, and modesty remain invariant)
    out = conditional_forecast(res, df, H, conds, B0=None)
    out_p = conditional_forecast(res_perm, df_perm, H, conds, B0=None)

    assert np.max(np.abs(out_p.unconditional[list(res.names)].to_numpy() - out.unconditional.to_numpy())) < 1e-10
    assert np.max(np.abs(out_p.conditional[list(res.names)].to_numpy() - out.conditional.to_numpy())) < 1e-10
    assert out_p.modesty["kl_divergence"] == pytest.approx(out.modesty["kl_divergence"], abs=1e-10)
    assert out_p.modesty["q"] == pytest.approx(out.modesty["q"], abs=1e-10)

    # Permute stacked covariance blocks via (I_H kron P)
    KP = np.kron(np.eye(H), P)
    assert np.max(np.abs(out_p.conditional_cov - KP @ out.conditional_cov @ KP.T)) < 1e-10

    # Case B: Structural scenario with explicit B0 and free_shocks permuted identically
    B0 = np.linalg.cholesky(res.Sigma)
    B0_p = P @ B0 @ P.T
    scen = structural_scenario(res, df, H, conds, B0=B0, free_shocks=("gdp", "rate"))
    scen_p = structural_scenario(res_perm, df_perm, H, conds, B0=B0_p, free_shocks=("gdp", "rate"))

    assert np.max(np.abs(scen_p.conditional[list(res.names)].to_numpy() - scen.conditional.to_numpy())) < 1e-10
    assert np.max(np.abs(scen_p.implied_shocks[list(res.names)].to_numpy() - scen.implied_shocks.to_numpy())) < 1e-10
    assert np.max(np.abs(scen_p.conditional_cov - KP @ scen.conditional_cov @ KP.T)) < 1e-10


def test_contradictory_and_duplicate_conditions_status():
    """Requirement 7: Contradictory or duplicate conditions return infeasible / rank_deficient."""
    res, df = _make_var_system(seed=77, with_names=True)
    H = 4

    # 1. Contradictory conditions (name vs integer index alias for same variable & horizon)
    contra = {("gdp", 1): 1.5, (0, 1): 2.5}
    out_contra = conditional_forecast(res, df, H, contra)
    assert out_contra.status == "infeasible"
    assert out_contra.condition_residual > 0.1
    assert np.isnan(out_contra.conditional.to_numpy()).all()
    assert np.isnan(out_contra.implied_shocks.to_numpy()).all()
    assert out_contra.bands is None
    assert np.isnan(out_contra.modesty["kl_divergence"])

    # 2. Duplicate identical conditions (rank-deficient but consistent)
    dup = {("gdp", 1): 1.5, (0, 1): 1.5}
    out_dup = conditional_forecast(res, df, H, dup)
    assert out_dup.status == "rank_deficient"
    assert out_dup.rank == 1
    assert out_dup.n_conditions == 2
    assert out_dup.condition_residual < 1e-10
    assert abs(out_dup.conditional.loc[1, "gdp"] - 1.5) < 1e-10

    # Exact single condition should match the duplicate-consistent solution
    out_single = conditional_forecast(res, df, H, {("gdp", 1): 1.5})
    assert out_single.status == "exact"
    assert np.max(np.abs(out_dup.conditional.to_numpy() - out_single.conditional.to_numpy())) < 1e-10
    assert np.max(np.abs(out_dup.conditional_cov - out_single.conditional_cov)) < 1e-10

    # 3. Structural scenario with 1 free shock and 2 non-collinear targets at h=1 -> infeasible
    B0 = np.linalg.cholesky(res.Sigma)
    scen_over = structural_scenario(
        res,
        df,
        H,
        {("gdp", 1): 1.0, ("cpi", 1): -5.0},
        B0=B0,
        free_shocks=[0],
    )
    assert scen_over.status == "infeasible"
    assert scen_over.condition_residual > 0.1
    assert np.isnan(scen_over.conditional.to_numpy()).all()

    # 4. The mean is reachable, but stochastic non-driving shocks break the targets.
    unc = var_forecast(res, df, H)
    step_vec = 1.5 * B0[:, 0]
    scen_collinear = structural_scenario(
        res,
        df,
        H,
        {
            ("gdp", 1): float(unc.loc[1, "gdp"] + step_vec[0]),
            ("cpi", 1): float(unc.loc[1, "cpi"] + step_vec[1]),
        },
        B0=B0,
        free_shocks=[0],
    )
    assert scen_collinear.status == "infeasible"
    assert scen_collinear.non_driving_residual > 0.1
    assert scen_collinear.condition_residual < 1e-10

    # 5. Zero-impact direction: Cholesky B0[0, 1] = 0 so shock 1 cannot move gdp at h=1
    scen_zero_infeas = structural_scenario(
        res,
        df,
        H,
        {("gdp", 1): float(unc.loc[1, "gdp"] + 1.0)},
        B0=B0,
        free_shocks=[1],
    )
    assert scen_zero_infeas.status == "infeasible"
    assert scen_zero_infeas.condition_residual == pytest.approx(1.0, abs=1e-10)


def test_modesty_apr_binomial_kl_identity():
    """Verify APR (2021) q satisfies D_KL(Binomial(n*H, 0.5) || Binomial(n*H, q)) == KL."""
    res, df = _make_var_system(seed=88, with_names=True)
    H = 4
    out = conditional_forecast(res, df, H, {("gdp", 1): 2.0, ("rate", 3): -1.0})
    kl = out.modesty["kl_divergence"]
    q = out.modesty["q"]
    dim = out.modesty["dimension"]

    assert dim == 3 * H
    assert 0.5 < q < 1.0
    # Independent Binomial(dim, 0.5) || Binomial(dim, q) KL formula:
    # sum_{i=1..dim} [0.5 log(0.5/q) + 0.5 log(0.5/(1-q))] = -0.5 * dim * log(4 * q * (1-q))
    kl_from_binomial = -0.5 * dim * float(np.log(4.0 * q * (1.0 - q)))
    assert kl_from_binomial == pytest.approx(kl, rel=1e-12, abs=1e-12)
    assert np.isinf(out.modesty["hard_kl_divergence"])
    assert "Antolin-Diaz" in out.modesty["formula"]

    # Unconstrained forecast has finite hard_kl_divergence == 0.0 and q == 0.5
    unc_out = conditional_forecast(res, df, H, {})
    assert unc_out.modesty["kl_divergence"] == 0.0
    assert unc_out.modesty["hard_kl_divergence"] == 0.0
    assert unc_out.modesty["q"] == pytest.approx(0.5, abs=1e-15)


def test_structural_scenario_apr_nondriving_covariance_and_shock_paths():
    """Verify APR (2021) driving vs non-driving covariance via Monte Carlo and shock_paths."""
    res, df = _make_var_system(seed=101, with_names=True)
    H = 4
    B0 = np.linalg.cholesky(res.Sigma)
    conds = {("gdp", 1): 1.0, ("gdp", 2): 1.2, ("gdp", 3): 1.1, ("gdp", 4): 0.9}

    # APR mode: non-driving shocks keep N(0, I_N), driving shock (0) offsets them
    scen_apr = structural_scenario(
        res, df, H, conds, B0=B0, free_shocks=["gdp"], non_driving="unconditional"
    )
    assert scen_apr.status == "exact"
    assert scen_apr.condition_residual < 1e-10
    # Non-driving shock implied means are strictly zero
    assert np.max(np.abs(scen_apr.implied_shocks[["cpi", "rate"]].to_numpy())) == 0.0
    # Conditioned variable has 0 conditional SD while unconditioned variables retain uncertainty
    assert np.max(np.abs(scen_apr.conditional_sd["gdp"].to_numpy())) < 1e-12
    assert np.min(scen_apr.conditional_sd[["cpi", "rate"]].to_numpy()) > 0.1

    # Compare against independent Monte Carlo draw of APR structural scenario
    rng = np.random.default_rng(2025)
    n_draws = 15000
    n = 3
    # Build M directly via puremacro.var.irf
    irf_arr = compute_var_irf(res.A_list, B0, H - 1)
    M = np.zeros((H * n, H * n), dtype=float)
    for h in range(H):
        for s in range(h + 1):
            M[h * n : (h + 1) * n, s * n : (s + 1) * n] = irf_arr[h - s]
    S = np.zeros((H, H * n), dtype=float)
    for h in range(H):
        S[h, h * n + 0] = 1.0
    R = S @ M
    F_cols = [h * n + 0 for h in range(H)]
    N_cols = [h * n + j for h in range(H) for j in (1, 2)]
    R_F = R[:, F_cols]
    R_N = R[:, N_cols]
    mu_flat = scen_apr.unconditional.to_numpy().ravel()
    r = np.array([conds[("gdp", h)] for h in range(1, H + 1)]) - S @ mu_flat

    z_N = rng.standard_normal((n_draws, len(N_cols)))
    eps_F = np.linalg.solve(R_F, (r[:, None] - R_N @ z_N.T)).T
    eps_draws = np.zeros((n_draws, H * n), dtype=float)
    eps_draws[:, F_cols] = eps_F
    eps_draws[:, N_cols] = z_N
    y_draws = mu_flat[None, :] + eps_draws @ M.T

    # Every single draw satisfies hard conditions
    assert np.max(np.abs(y_draws[:, ::n] - np.array([conds[("gdp", h)] for h in range(1, H + 1)]))) < 1e-11
    mc_mean = y_draws.mean(axis=0).reshape(H, n)
    mc_cov = np.cov(y_draws, rowvar=False)
    assert np.max(np.abs(mc_mean - scen_apr.conditional.to_numpy())) < 0.04
    assert np.max(np.abs(mc_cov - scen_apr.conditional_cov)) < 0.08

    # Zero non-driving mode: collapses variance when |F| == k
    scen_zero = structural_scenario(
        res, df, H, conds, B0=B0, free_shocks=[0], non_driving="zero"
    )
    assert np.max(np.abs(scen_zero.conditional_cov)) < 1e-12

    # Pure shock_paths scenario reproduces impulse response added to unconditional
    scen_shock = structural_scenario(
        res,
        df,
        H,
        conditions={},
        B0=B0,
        free_shocks=[],
        shock_paths={("rate", 1): 2.0, ("rate", 2): -1.0},
        non_driving="zero",
    )
    assert scen_shock.status == "exact"
    expected_y = scen_shock.unconditional.to_numpy().copy()
    for h in range(H):
        expected_y[h] += 2.0 * irf_arr[h, :, 2]
        if h >= 1:
            expected_y[h] -= 1.0 * irf_arr[h - 1, :, 2]
    assert np.max(np.abs(scen_shock.conditional.to_numpy() - expected_y)) < 1e-12
    assert np.max(np.abs(scen_shock.conditional_cov)) < 1e-12

    # Combined shock_paths + observable condition
    scen_combo = structural_scenario(
        res,
        df,
        H,
        conditions={("gdp", 1): float(scen_shock.unconditional.loc[1, "gdp"] + B0[0, 0] + 0.5 * B0[0, 2])},
        B0=B0,
        free_shocks=[0],
        shock_paths={("rate", 1): 0.5},
    )
    assert scen_combo.status == "exact"
    assert scen_combo.implied_shocks.loc[1, "gdp"] == pytest.approx(1.0, abs=1e-10)
    assert scen_combo.implied_shocks.loc[1, "rate"] == pytest.approx(0.5, abs=1e-12)


def test_result_exports_summary_plot_and_fail_closed_validation():
    """Verify frozen dataclass contract, presentation methods, and fail-closed errors."""
    res, df = _make_var_system(seed=123, with_names=True)
    H = 4
    out = conditional_forecast(res, df, H, {("gdp", 1): 0.5, ("cpi", 2): -0.1})
    assert isinstance(out, ConditionalForecastResult)

    # Frozen dataclass
    with pytest.raises(Exception):
        out.status = "infeasible"  # type: ignore[misc]

    frame = out.to_frame()
    assert len(frame) == H * 3
    assert {"horizon", "variable", "unconditional", "conditional", "deviation", "sd", "lower_68", "upper_68"}.issubset(
        frame.columns
    )
    assert "|" in out.to_markdown()
    assert "\\begin{tabular}" in out.to_latex()
    assert "#table(" in out.to_typst()

    summ = out.summary()
    assert "Status" in summ
    assert "Modesty KL" in summ
    assert "exact" in summ

    fig = out.plot()
    assert fig is not None
    plt.close(fig)

    # Infeasible result also renders summary/frame/plot without crashing
    bad_out = conditional_forecast(res, df, H, {("gdp", 1): 1.0, (0, 1): 2.0})
    assert "infeasible" in bad_out.summary()
    assert len(bad_out.to_frame()) == H * 3
    fig_bad = bad_out.plot()
    plt.close(fig_bad)

    # Fail-closed validation checks
    with pytest.raises(ValueError, match="horizon"):
        var_forecast(res, df, 0)
    with pytest.raises(ValueError, match="horizon"):
        var_forecast(res, df, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least lag order"):
        var_forecast(res, df.iloc[-1:], 3)

    df_nan = df.copy()
    df_nan.iloc[-1, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        var_forecast(res, df_nan, 3)

    with pytest.raises(ValueError, match="unknown variable"):
        conditional_forecast(res, df, H, {("missing_var", 1): 1.0})
    with pytest.raises(ValueError, match="out of range"):
        conditional_forecast(res, df, H, {("gdp", 0): 1.0})
    with pytest.raises(ValueError, match="out of range"):
        conditional_forecast(res, df, H, {("gdp", H + 1): 1.0})
    with pytest.raises(ValueError, match="finite"):
        conditional_forecast(res, df, H, {("gdp", 1): np.nan})
    with pytest.raises(ValueError, match="free_shocks"):
        conditional_forecast(res, df, H, {}, free_shocks="gdp")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate"):
        conditional_forecast(res, df, H, {}, free_shocks=[0, "gdp"])
    with pytest.raises(ValueError, match="bands"):
        conditional_forecast(res, df, H, {}, bands=1.2)
    with pytest.raises(ValueError, match="B0"):
        conditional_forecast(res, df, H, {}, B0=np.eye(2))
    with pytest.raises(ValueError, match="non_driving"):
        conditional_forecast(res, df, H, {}, non_driving="invalid")


def test_unnamed_ndarray_var_and_shock_paths_formats():
    """Verify unnamed ndarray VARs and array/sequence shock_paths formats."""
    res_raw, Y_raw = _make_var_system(seed=321, with_names=False)
    H = 4
    out = conditional_forecast(res_raw, Y_raw, H, {(0, 1): 0.9, (2, 3): -0.4})
    assert out.status == "exact"
    assert out.var_names == ("y_0", "y_1", "y_2")
    assert abs(out.conditional.loc[1, "y_0"] - 0.9) < 1e-10
    assert abs(out.conditional.loc[3, "y_2"] - (-0.4)) < 1e-10

    B0 = np.linalg.cholesky(res_raw.Sigma)
    # Sequence mapping shock_paths with None/NaN unpinned slots
    s_seq = structural_scenario(
        res_raw,
        Y_raw,
        H,
        conditions={(0, 2): 1.2},
        B0=B0,
        free_shocks=[0, 1],
        shock_paths={2: [1.0, None, np.nan, 0.0]},
    )
    assert s_seq.status == "exact"
    assert s_seq.implied_shocks.loc[1, "y_2"] == pytest.approx(1.0)
    assert s_seq.implied_shocks.loc[4, "y_2"] == pytest.approx(0.0)

    # Full 2D array shock_paths with NaN for free entries
    arr_paths = np.full((H, 3), np.nan)
    arr_paths[0, 2] = 1.0
    arr_paths[3, 2] = 0.0
    s_arr = structural_scenario(
        res_raw,
        Y_raw,
        H,
        conditions={(0, 2): 1.2},
        B0=B0,
        free_shocks=[0, 1],
        shock_paths=arr_paths,
    )
    assert np.max(np.abs(s_arr.conditional.to_numpy() - s_seq.conditional.to_numpy())) < 1e-12
    assert np.max(np.abs(s_arr.conditional_cov - s_seq.conditional_cov)) < 1e-12


@pytest.mark.parametrize("multiplier", [1.0, -1e-18, 1e18])
def test_joint_average_spread_and_point_match_dense_oracle(multiplier):
    res, df = _make_var_system()
    H, n = 4, 3
    mu, _, cov = _dense_gaussian_oracle(res, df, H, [])
    # Output growth average, terminal real rate and first-quarter inflation.
    S = np.zeros((3, H * n))
    S[0, ::n] = 1 / H
    S[1, -2:] = [-1, 1]
    S[2, 1] = 1
    targets = np.array([1.0, 1.5, 0.25])
    gain = np.linalg.solve(S @ cov @ S.T, S @ cov).T
    expected_mean = mu.ravel() + gain @ (targets - S @ mu.ravel())
    expected_cov = cov - gain @ S @ cov

    average = LinearPathCondition({(0, h): multiplier / H for h in range(1, H + 1)}, multiplier)
    spread = LinearPathCondition({("rate", H): 1, ("cpi", H): -1}, targets[1])
    out = conditional_forecast(
        res, df, H, {("cpi", 1): targets[2]}, linear_conditions=[average, spread]
    )
    assert out.status == "exact"
    assert out.rank == out.n_conditions == 3
    assert out.linear_conditions[0].weights == {("gdp", h): multiplier / H for h in range(1, H + 1)}
    np.testing.assert_allclose(out.conditional.to_numpy().ravel(), expected_mean, atol=1e-12)
    np.testing.assert_allclose(out.conditional_cov, expected_cov, atol=1e-12)
    np.testing.assert_allclose(S @ out.conditional_cov, 0, atol=1e-12)
    assert "realized=" in out.summary()
    assert out.conditional_sd["gdp"].min() > 0.1


def test_linear_feasibility_with_pinned_and_random_non_driving_shocks():
    res, df = _make_var_system()
    H = 1
    mu = var_forecast(res, df, H).iloc[0]
    # Fix a spread solely exposed to shocks outside the available driving set.
    spread = LinearPathCondition({("rate", 1): 1, ("cpi", 1): -1}, mu["rate"] - mu["cpi"])
    kwargs = dict(B0=np.eye(3), free_shocks=["gdp"], linear_conditions=[spread])
    random = structural_scenario(res, df, H, **kwargs)
    assert random.status == "infeasible"
    assert random.condition_residual == pytest.approx(0)
    assert random.non_driving_residual == pytest.approx(1)
    assert random.conditional.isna().all().all()
    assert np.isnan(random.conditional_cov).all()

    zero = structural_scenario(res, df, H, non_driving="zero", **kwargs)
    assert zero.status == "rank_deficient"
    assert zero.non_driving_residual == 0

    pinned = structural_scenario(
        res, df, H, B0=np.eye(3), free_shocks=["cpi"], shock_paths={("rate", 1): 1.5},
        linear_conditions=[spread],
    )
    assert pinned.status == "exact"
    assert pinned.implied_shocks.loc[1, "cpi"] == pytest.approx(1.5)
    assert pinned.implied_shocks.loc[1, "rate"] == pytest.approx(1.5)
    assert pinned.conditional_sd.loc[1, "gdp"] == pytest.approx(1.0)


def test_scaled_redundant_and_contradictory_linear_conditions():
    res, df = _make_var_system()
    spread = LinearPathCondition({("rate", 1): 1, ("cpi", 1): -1}, 1.5)
    alias = {(2, 1): -1e-15, (1, 1): 1e-15}
    for target, expected in [(-1.5e-15, "rank_deficient"), (-2e-15, "infeasible")]:
        conditions = [spread, LinearPathCondition(alias, target)]
        result = conditional_forecast(res, df, 1, linear_conditions=conditions)
        assert result.rank == 1
        assert result.status == expected


@pytest.mark.parametrize(("weights", "target", "message"), [
    ({}, 1, "nonzero"),
    ({("rate", 1): 0}, 1, "nonzero"),
    ({("rate", 1): 1, (2, 1): 1}, 1, "duplicate"),
    ({("rate", 1): np.nan}, 1, "finite"),
    ({("rate", 1): np.complex128(1 + 2j)}, 1, "real scalar"),
    ({("rate", 1): 1}, np.array([2.0]), "real scalar"),
    ({("missing", 1): 1}, 1, "unknown variable"),
    ({("gdp", 3): 1}, 1, "out of range"),
    ({("gdp", 1): True}, 1, "bool"),
    ({("gdp", 1): 1}, np.inf, "finite"),
    ({("gdp", 1): 1}, False, "bool"),
])
def test_invalid_linear_conditions_fail_closed(weights, target, message):
    res, df = _make_var_system()
    with pytest.raises(ValueError, match=message):
        conditional_forecast(res, df, 2, linear_conditions=[LinearPathCondition(weights, target)])


def test_small_units_keep_uncertainty_on_unpinned_dates():
    res, df = _make_var_system()
    # Think of the same forecast in units a billion times smaller.
    scale = 1e-9
    tiny = VarEstimateResult(
        A_list=res.A_list, c=res.c * scale, Sigma=res.Sigma * scale**2,
        resid=res.resid * scale, X=res.X, names=res.names,
    )
    weights = {("rate", 1): 0.5, ("rate", 2): 0.5}
    standard = conditional_forecast(
        res, df, 3, linear_conditions=[LinearPathCondition(weights, 1.0)]
    )
    scaled = conditional_forecast(
        tiny, df * scale, 3, linear_conditions=[LinearPathCondition(weights, scale)]
    )
    assert scaled.status == "exact"
    np.testing.assert_allclose(scaled.conditional_sd / scale, standard.conditional_sd, atol=1e-12)
    np.testing.assert_allclose(scaled.conditional_cov / scale**2, standard.conditional_cov, atol=1e-12)


def test_weighted_target_with_random_non_driving_shocks_analytic_distribution():
    # I.i.d. structural shocks u,v. The spread x - y = t, with B0 = I,
    # requires u = t + v in deviations from baseline. APR leaves Var(v) = 1.
    res, df = _make_var_system()
    mu = var_forecast(res, df, 1).iloc[0]
    spread = LinearPathCondition({("gdp", 1): 1, ("cpi", 1): -1}, mu["gdp"] - mu["cpi"] + 2)
    options = dict(B0=np.eye(3), free_shocks=["gdp"])
    for rows, status in [([spread], "exact"), ([spread, spread], "rank_deficient")]:
        out = structural_scenario(res, df, 1, linear_conditions=rows, **options)
        assert out.status == status
        np.testing.assert_allclose(out.implied_shocks.iloc[0], [2, 0, 0], atol=1e-12)
        np.testing.assert_allclose(out.conditional_cov, [[1, 1, 0], [1, 1, 0], [0, 0, 1]], atol=1e-12)
        assert out.non_driving_residual < 1e-12


def test_weighted_cancellation_cannot_create_a_driving_shock_direction():
    res, df = _make_var_system()
    a, b = 0.6732655185893089, 0.3428080423874833
    B0 = np.array([[a, 0, 0], [b, 1, 0], [0, 0, 1]])
    mu = var_forecast(res, df, 1).iloc[0]
    # The first innovation moves x and y in proportions a and b.
    # The loading of b*x - a*y on the first innovation is identically zero.
    condition = LinearPathCondition({("gdp", 1): b, ("cpi", 1): -a}, b * mu["gdp"] - a * mu["cpi"] + 1)
    out = structural_scenario(
        res, df, 1, B0=B0, free_shocks=[0], non_driving="zero", linear_conditions=[condition]
    )
    assert out.status == "infeasible"
    assert out.rank == 0
    assert out.condition_residual == pytest.approx(1)


@pytest.mark.parametrize("gdp_units", [1.0, 1e12])
def test_independent_targets_in_dollars_and_yield_units(gdp_units):
    # GDP in trillions or dollars, and two yields in decimal units.
    B0 = np.array([[gdp_units, 0., 0.], [0., 0.01, 0.02], [0., 0., 0.01]])
    res = VarEstimateResult(
        A_list=[], c=np.zeros(3), Sigma=B0 @ B0.T, resid=np.zeros((2, 3)),
        X=np.ones((2, 1)), names=("gdp", "long", "short"),
    )
    out = structural_scenario(
        res, np.zeros((1, 3)), 1, {("gdp", 1): gdp_units}, B0=B0,
        free_shocks=["gdp", "long"],
        linear_conditions=[LinearPathCondition({("long", 1): 1, ("short", 1): -1}, 0.02)],
    )
    assert out.status == "exact"
    assert out.rank == 2
    np.testing.assert_allclose(out.implied_shocks.iloc[0], [1, 2, 0])
    np.testing.assert_allclose(out.conditional.iloc[0], [gdp_units, 0.02, 0])
    # The non-driving shock still moves the two yields together by one percent.
    yield_exposure = np.array([0, 0.01, 0.01])
    np.testing.assert_allclose(out.conditional_cov, np.outer(yield_exposure, yield_exposure), atol=1e-16)


def test_forecast_band_ignores_variance_of_a_pinned_shock():
    # Once the second shock is pinned, the first observable is exactly N(0, 1).
    B0 = np.array([[1., 1e16], [0., 1.]])
    res = VarEstimateResult(
        A_list=[], c=np.zeros(2), Sigma=B0 @ B0.T, resid=np.zeros((2, 2)), X=np.ones((2, 1)),
    )
    out = structural_scenario(
        res, np.zeros((1, 2)), 1, B0=B0, free_shocks=[0], shock_paths={(1, 1): 0}, bands=0.9,
    )
    assert out.conditional_cov[0, 0] == 1
    assert out.conditional_sd.iloc[0, 0] == 1
    assert out.bands["lower"].iloc[0, 0] == pytest.approx(norm.ppf(0.05))
    assert out.bands["upper"].iloc[0, 0] == pytest.approx(norm.ppf(0.95))


@pytest.mark.parametrize("coefficient", [1e154, 2e154])
def test_forecast_covariance_at_float_limits(coefficient):
    # The second-horizon variance for a scalar AR(1) is 1 + coefficient**2.
    res = VarEstimateResult(
        A_list=[np.array([[coefficient]])], c=np.zeros(1), Sigma=np.ones((1, 1)),
        resid=np.zeros((2, 1)), X=np.ones((2, 2)),
    )
    with np.errstate(over="ignore"):
        if coefficient == 2e154:
            with pytest.raises(ValueError, match="finite numerical range"):
                conditional_forecast(res, np.zeros((1, 1)), 2)
        else:
            out = conditional_forecast(res, np.zeros((1, 1)), 2)
            assert out.conditional_cov[-1, -1] == pytest.approx(1e308)
            assert out.conditional_sd.iloc[-1, 0] == pytest.approx(1e154)


@pytest.mark.parametrize("rotate", [False, True])
def test_independent_shock_cannot_make_contradictory_targets_feasible(rotate):
    # Keeping y at one requires a huge shock to a nearly fixed variable.
    # Even after rotating the shocks, it cannot resolve x=1 and x=2.
    impact = np.diag([1.0, 1e-15])
    if rotate:
        impact = impact @ np.array([[0.6, 0.8], [-0.8, 0.6]])
    res = VarEstimateResult(
        A_list=[], c=np.zeros(2), Sigma=impact @ impact.T,
        resid=np.zeros((2, 2)), X=np.ones((2, 1)), names=("x", "y"),
    )

    def run(duplicate):
        return structural_scenario(
            res, np.zeros((1, 2)), 1, {("x", 1): 1, ("y", 1): 1},
            B0=impact, free_shocks=[0, 1],
            linear_conditions=[LinearPathCondition({("x", 1): 1}, duplicate)],
        )

    out = run(2.0)
    assert out.status == "infeasible"
    assert out.condition_residual >= 0.5
    assert out.conditional.isna().all().all()
    if not rotate:
        good = run(1.0)
        assert good.status == "rank_deficient"
        np.testing.assert_allclose(good.conditional.iloc[0], [1, 1], atol=1e-14)
    else:
        # An exactly consistent system can be beyond the precision of float64
        # shock reconstruction. The solver must not return a different target.
        try:
            good = run(1.0)
        except ValueError as error:
            assert "numerical precision" in str(error)
        else:
            np.testing.assert_allclose(good.conditional.iloc[0], [1, 1], atol=1e-10)


def test_independent_shock_cannot_hide_infeasible_non_driving_support():
    # Keeping the third variable fixed requires a large second driving shock.
    # The non-driving shock moves just one of the first two observables,
    # while the first driving shock moves them together.
    impact = np.array([[1., 0., 0.], [1., 0., 1.], [0., 1e-15, 1.]])
    res = VarEstimateResult(
        A_list=[], c=np.zeros(3), Sigma=impact @ impact.T,
        resid=np.zeros((3, 3)), X=np.ones((3, 1)),
    )
    out = structural_scenario(
        res, np.zeros((1, 3)), 1, {(j, 1): 0.0 for j in range(3)},
        B0=impact, free_shocks=[0, 1],
    )
    assert out.status == "infeasible"
    assert out.condition_residual == 0
    assert out.non_driving_residual == pytest.approx(0.5)
    assert np.isnan(out.conditional_cov).all()


def test_full_rank_weighted_path_has_no_residual_driving_uncertainty():
    # The two restrictions determine x=y=0 for every draw, even if x and y
    # usually have large innovations in their reporting units.
    impact = np.eye(2) * 1e15
    res = VarEstimateResult(
        A_list=[], c=np.zeros(2), Sigma=impact @ impact.T,
        resid=np.zeros((2, 2)), X=np.ones((2, 1)), names=("x", "y"),
    )
    out = conditional_forecast(res, np.zeros((1, 2)), 1, linear_conditions=[
        LinearPathCondition({("x", 1): 1, ("y", 1): 3}, 0),
        LinearPathCondition({("x", 1): 2, ("y", 1): -1}, 0),
    ])
    assert out.status == "exact"
    np.testing.assert_array_equal(out.conditional_cov, np.zeros((2, 2)))
    np.testing.assert_array_equal(out.conditional_sd.iloc[0], [0, 0])


@pytest.mark.parametrize(("third_target", "status"), [(4.0, "rank_deficient"), (5.0, "infeasible")])
def test_consistency_of_distinct_weighted_rows_with_large_unrelated_shock(third_target, status):
    # x+z=2 and x-z=0 imply 3x+z=4. This relation holds in observable
    # coordinates regardless of the shock required to fix a third variable.
    impact = np.diag([1., 1., 1e-15])
    res = VarEstimateResult(
        A_list=[], c=np.zeros(3), Sigma=impact @ impact.T,
        resid=np.zeros((2, 3)), X=np.ones((2, 1)), names=("x", "z", "y"),
    )
    out = structural_scenario(
        res, np.zeros((1, 3)), 1, {("y", 1): 1}, B0=impact, free_shocks=[0, 1, 2],
        linear_conditions=[
            LinearPathCondition({("x", 1): 1, ("z", 1): 1}, 2),
            LinearPathCondition({("x", 1): 1, ("z", 1): -1}, 0),
            LinearPathCondition({("x", 1): 3, ("z", 1): 1}, third_target),
        ],
    )
    assert out.status == status
    if status == "rank_deficient":
        np.testing.assert_allclose(out.conditional.iloc[0], [1, 1, 1], atol=1e-12)

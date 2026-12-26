"""Stage 2 Partition 2 tests: exact Schur-Sylvester diffuse DSGE likelihoods,
analytical diffuse Kalman scores, and RWMH / NUTS / SMC Bayesian estimation
with Laplace boundary-pole and 2-sigma guards.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import scipy.linalg
from scipy.stats import multivariate_normal

from puremacro.dsge import build_dynare, estimate_dsge, estimate_dsge_bayesian, load_mod
from puremacro.dsge._gradients import (
    _decouple_diffuse_sensitivities,
    build_state_space_sensitivities,
    kalman_score,
    log_posterior_and_gradient,
)
from puremacro.dsge._ordered_unit_roots import (
    _build_diffuse_dsge_ssm,
    _period_loglikes,
    _run_diffuse_dsge_filter,
)
from puremacro.dsge.observation import make_state_space_from_varobs
from puremacro.dsge.priors import BetaPrior, GammaPrior, InvGammaPrior, NormalPrior, UniformPrior
from puremacro.mcmc import multichain_ess
from puremacro.state_space import StateSpaceModel, kalman_filter, kalman_smoother


def _five_point_fd(fn, x0: np.ndarray, h_rel: float = 1e-5) -> np.ndarray:
    """5-point central finite-difference gradient O(h^4)."""
    x0 = np.asarray(x0, dtype=float)
    grad = np.zeros_like(x0)
    for j in range(len(x0)):
        step = h_rel * max(1.0, abs(float(x0[j])))
        e = np.zeros_like(x0)
        e[j] = step
        fp2 = float(fn(x0 + 2.0 * e))
        fp1 = float(fn(x0 + e))
        fm1 = float(fn(x0 - e))
        fm2 = float(fn(x0 - 2.0 * e))
        grad[j] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * step)
    return grad


@pytest.mark.parametrize("root", [1.0, -1.0])
def test_schur_roundoff_split_keeps_jordan_chain_but_not_distinct_roots(root):
    # The coupled pair is similar to a Jordan block perturbed at machine
    # precision. The same diagonal without coupling has two resolved roots.
    shift = 1.5e-8
    T = np.diag([root + shift, root - shift, 0.7])
    for coupling, n_diffuse in [(0.35, 2), (0.0, 1)]:
        T[0, 1] = coupling
        ssm = StateSpaceModel(T=T.copy(), Z=np.eye(3), Q=np.eye(3), H=np.eye(3), R=np.eye(3))
        _, states, basis = _build_diffuse_dsge_ssm(ssm)
        assert len(states) == n_diffuse
        assert np.linalg.cond(basis) < 2.0


def test_schur_diffuse_dsge_loglike_matches_exact_state_space_oracle():
    """Verify Schur-Sylvester decoupling on a cointegrated 2-unit-root model in rotated coordinates."""
    rng = np.random.default_rng(20261225)

    # Construct a 4-state system whose 2 unit roots (random walk + coupled trend)
    # and 2 stationary cyclical roots live in rotated, non-orthogonal coordinates,
    # with nonzero coupling T_12 in Schur form so Sylvester decoupling X != 0 is active.
    T_11_true = np.array([[1.0, 0.35], [0.0, 1.0]])  # integrated / cointegrated block (2 unit roots)
    T_22_true = np.array([[0.72, -0.18], [0.25, 0.55]])  # stationary block
    T_block = scipy.linalg.block_diag(T_11_true, T_22_true)

    # Invertible non-orthogonal mixing basis W (simulating rotated money-output-price coordinates)
    W = np.array([
        [1.0, -0.6, 0.4, 0.2],
        [0.5, 1.1, -0.3, 0.5],
        [-0.4, 0.3, 1.2, -0.2],
        [0.3, 0.7, 0.1, 0.9],
    ])
    W_inv = np.linalg.inv(W)

    R_dec = np.array([
        [0.8, 0.1, 0.0],
        [0.0, 0.6, 0.1],
        [0.2, -0.1, 0.5],
        [-0.1, 0.3, 0.4],
    ])
    Q = np.array([
        [0.04, 0.008, 0.0],
        [0.008, 0.025, -0.004],
        [0.0, -0.004, 0.03],
    ])
    Z_dec = np.array([
        [1.0, 0.5, 0.8, -0.2],
        [-0.7, 1.2, 0.3, 0.9],
        [0.4, -0.9, -0.5, 1.1],
    ])
    H = np.diag([0.0025, 0.0016, 0.0036])
    c_dec = np.array([0.0, 0.0, 0.02, -0.01])
    d_vec = np.array([0.5, -0.2, 0.1])

    # Rotate into coupled physical coordinates where NO coordinate axis is purely unit-root or stationary
    T_phys = W @ T_block @ W_inv
    Z_phys = Z_dec @ W_inv
    R_phys = W @ R_dec
    c_phys = W @ c_dec
    ssm_phys = StateSpaceModel(T=T_phys, Z=Z_phys, Q=Q, H=H, R=R_phys, c=c_phys, d=d_vec)

    # Simulate 60 observations
    T_obs = 60
    alpha = np.array([2.5, -1.8, 0.1, -0.05])
    y = np.empty((T_obs, 3), dtype=float)
    L_Q = np.linalg.cholesky(Q)
    L_H = np.linalg.cholesky(H)
    for t in range(T_obs):
        y[t] = Z_dec @ alpha + d_vec + L_H @ rng.standard_normal(3)
        alpha = T_block @ alpha + c_dec + R_dec @ (L_Q @ rng.standard_normal(3))

    # Ground-truth analytical oracle in decoupled coordinates:
    # Note that Koopman-Durbin log-likelihood depends on the normalization of P_{inf,0}:
    # _build_diffuse_dsge_ssm uses unit orthonormal projector Q_{s,1} Q_{s,1}' onto the right
    # unit-root subspace W[:, :2]. Orthonormalize W[:, :2] = Q_u1 R_u1 so P_{inf,0} matches!
    Q_u1, R_u1 = np.linalg.qr(W[:, :2], mode="reduced")
    W_norm = np.column_stack([Q_u1, W[:, 2:]])
    W_norm_inv = np.linalg.inv(W_norm)
    T_oracle = W_norm_inv @ T_phys @ W_norm
    Z_oracle = Z_phys @ W_norm
    R_oracle = W_norm_inv @ R_phys
    c_oracle = W_norm_inv @ c_phys
    P22_oracle = scipy.linalg.solve_discrete_lyapunov(
        T_oracle[2:, 2:], R_oracle[2:, :] @ Q @ R_oracle[2:, :].T
    )
    P0_oracle = np.zeros((4, 4))
    P0_oracle[2:, 2:] = 0.5 * (P22_oracle + P22_oracle.T)
    a0_oracle = np.zeros(4)
    a0_oracle[2:] = np.linalg.solve(np.eye(2) - T_oracle[2:, 2:], c_oracle[2:])
    ssm_oracle = StateSpaceModel(
        T=T_oracle, Z=Z_oracle, Q=Q, H=H, R=R_oracle, c=c_oracle, d=d_vec
    )

    kf_oracle = kalman_filter(y, ssm_oracle, a0=a0_oracle, P0=P0_oracle, diffuse_states=[0, 1])
    ks_oracle = kalman_smoother(y, ssm_oracle, a0=a0_oracle, P0=P0_oracle, diffuse_states=[0, 1])
    a_filt_phys_oracle = kf_oracle["a_filt"] @ W_norm.T
    a_smooth_phys_oracle = ks_oracle["a_smooth"] @ W_norm.T

    # Run our automatic Schur-Sylvester diffuse DSGE filter & smoother on ssm_phys
    res_diff = _run_diffuse_dsge_filter(y, ssm_phys, lik_init=3, smooth=True)
    assert res_diff["diffuse_states"] == [0, 1]
    assert abs(res_diff["loglik"] - kf_oracle["loglik"]) < 1e-11
    assert abs(float(res_diff["period_loglik"].sum()) - res_diff["loglik"]) < 1e-12
    np.testing.assert_allclose(res_diff["a_filt"], a_filt_phys_oracle, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(res_diff["a_smooth"], a_smooth_phys_oracle, atol=1e-11, rtol=1e-11)

    # Verify poorly-scaled system: exact Koopman-Durbin vs 1e6 * I kappa approximation
    # When stationary states have std ~ 1e-5 and unit-root states have scale ~ 1e2,
    # P0 = 1e6 * I destroys stationary prior precision AND adds log(1e6) constants!
    T_bad = np.array([[1.0, 0.0], [0.0, 0.8]])
    Z_bad = np.array([[1e-2, 1.0], [0.0, 1.0]])
    R_bad = np.array([[1.0, 0.0], [0.0, 1e-5]])
    Q_bad = np.eye(2)
    H_bad = np.diag([1e-10, 1e-10])
    ssm_bad = StateSpaceModel(T=T_bad, Z=Z_bad, Q=Q_bad, H=H_bad, R=R_bad)
    y_bad = np.column_stack([
        0.01 * np.cumsum(rng.standard_normal(25)),
        1e-5 * rng.standard_normal(25),
    ])

    P0_bad_exact = np.array([[0.0, 0.0], [0.0, 1e-10 / (1.0 - 0.64)]])
    exact_bad = kalman_filter(y_bad, ssm_bad, a0=np.zeros(2), P0=P0_bad_exact, diffuse_states=[0])
    schur_bad = _run_diffuse_dsge_filter(y_bad, ssm_bad, lik_init="exact_diffuse")
    kappa_bad = kalman_filter(y_bad, ssm_bad, a0=np.zeros(2), P0=1e6 * np.eye(2))

    err_schur = abs(schur_bad["loglik"] - exact_bad["loglik"])
    err_kappa = abs(kappa_bad["loglik"] - exact_bad["loglik"])
    assert err_schur < 1e-12
    assert err_kappa > 1.0  # kappa=1e6 is off by dozens of log-likelihood points!
    assert err_kappa / max(err_schur, 1e-16) > 1e8

    # Also test cointegrated money-output DSGE .mod model via load_mod + estimate_dsge(lik_init=3, presample=4)
    mod_src = """
    var p m y dy dp;
    varexo e_m e_y;
    parameters rho_y gamma_m;
    rho_y = 0.6;
    gamma_m = 0.4;

    model(linear);
        y = rho_y * y(-1) + e_y;
        m = m(-1) + gamma_m * dy + e_m;
        p = m - y;
        dy = y - y(-1);
        dp = p - p(-1);
    end;

    shocks;
        var e_m; stderr 0.01;
        var e_y; stderr 0.015;
    end;
    varobs dy dp;
    """
    m_dsge = load_mod(mod_src, allow_singular=True)
    sim_df = m_dsge.simulate(70, seed=123)[["dy", "dp"]]
    priors = {
        "rho_y": BetaPrior(mean=0.55, std=0.15),
        "gamma_m": NormalPrior(mean=0.35, std=0.20),
    }

    def obs_eq(p_dict):
        from puremacro.dsge.dynare import _resolve_dynare_model
        m_p = _resolve_dynare_model(m_dsge, p_dict, strict=False, allow_singular=True)
        return make_state_space_from_varobs(m_p, ["dy", "dp"])

    post_res = estimate_dsge(
        sim_df,
        observation_eq=obs_eq,
        priors=priors,
        observed_vars=["dy", "dp"],
        initial_params={"rho_y": 0.58, "gamma_m": 0.38},
        n_draws=60,
        burn_in=20,
        n_chains=1,
        presample=4,
        lik_init=3,
        seed=7,
    )
    assert post_res.data_n_obs == 66
    assert np.isfinite(post_res.log_post_mode)


def test_analytical_diffuse_kalman_score_matches_5pt_fd():
    """Verify diffuse kalman_score and log_posterior_and_gradient against 5-point central FD."""
    rng = np.random.default_rng(90210)

    # 1. Direct state-space diffuse kalman_score test WITH correlated non-diagonal H,
    #    missing NaN observations, and presample=3!
    def make_ssm_from_theta(th: np.ndarray) -> StateSpaceModel:
        phi, alpha, sig1, sig2, rho_h = th
        T = np.array([
            [1.0, 0.0, 0.0],
            [0.3, 1.0, 0.0],
            [0.0, 0.0, phi],
        ])
        Z = np.array([
            [1.0, alpha, 0.7],
            [0.5, -0.4, 1.1],
        ])
        R = np.array([
            [1.0, 0.0],
            [0.2, 0.5],
            [0.0, 1.0],
        ])
        Q = np.array([[sig1 ** 2, 0.15 * sig1 * sig2], [0.15 * sig1 * sig2, sig2 ** 2]])
        me1, me2 = 0.08, 0.11
        H = np.array([[me1 ** 2, rho_h * me1 * me2], [rho_h * me1 * me2, me2 ** 2]])
        c = np.array([0.0, 0.0, 0.03 * (1.0 - phi)])
        d = np.array([0.1 * alpha, -0.05])
        return StateSpaceModel(T=T, Z=Z, Q=Q, H=H, R=R, c=c, d=d)

    th0 = np.array([0.65, 0.85, 0.12, 0.09, 0.35])
    ssm0 = make_ssm_from_theta(th0)
    y_sim = np.cumsum(0.1 * rng.standard_normal((35, 2)), axis=0)
    y_sim[1, 1] = np.nan  # partial missing obs inside diffuse/early window
    y_sim[5, :] = np.nan  # completely missing period

    # Build numerical matrix derivatives (still testing analytical kalman_score & Schur projection!)
    eps_m = 1e-7
    sens_list = []
    from puremacro.dsge._gradients import StateSpaceSensitivity
    for j in range(len(th0)):
        ej = np.zeros_like(th0); ej[j] = eps_m
        sp = make_ssm_from_theta(th0 + ej)
        sm = make_ssm_from_theta(th0 - ej)
        p22_0 = ssm0.Q[1, 1] / (1.0 - th0[0] ** 2)
        dp22 = (sp.Q[1, 1] / (1.0 - (th0[0] + ej[0]) ** 2) - sm.Q[1, 1] / (1.0 - (th0[0] - ej[0]) ** 2)) / (2 * eps_m)
        dP0 = np.zeros((3, 3)); dP0[2, 2] = dp22
        da0 = np.zeros(3)
        sens_list.append(StateSpaceSensitivity(
            dT=(sp.T - sm.T) / (2 * eps_m),
            dZ=(sp.Z - sm.Z) / (2 * eps_m),
            dR=(sp.R - sm.R) / (2 * eps_m),
            dQ=(sp.Q - sm.Q) / (2 * eps_m),
            dH=(sp.H - sm.H) / (2 * eps_m),
            dc=(sp.c - sm.c) / (2 * eps_m),
            dd=(sp.d - sm.d) / (2 * eps_m),
            da0=da0,
            dP0=dP0,
        ))

    P0_0 = np.zeros((3, 3))
    P0_0[2, 2] = ssm0.Q[1, 1] / (1.0 - th0[0] ** 2)
    a0_0 = np.array([0.0, 0.0, 0.03])

    ll_an, grad_an = kalman_score(
        y_sim, ssm0, sens_list, a0=a0_0, P0=P0_0, presample=3, diffuse_states=[0, 1],
    )

    def eval_direct_ll(th_v: np.ndarray) -> float:
        s_v = make_ssm_from_theta(th_v)
        P0_v = np.zeros((3, 3))
        P0_v[2, 2] = s_v.Q[1, 1] / (1.0 - th_v[0] ** 2)
        a0_v = np.array([0.0, 0.0, 0.03])
        rec: list = []
        from puremacro.state_space import _kalman_filter
        out_v = _kalman_filter(y_sim, s_v, a0_v, P0_v, 1e6, [0, 1], rec)
        return float(_period_loglikes(out_v, y_sim, rec)[3:].sum())

    assert abs(ll_an - eval_direct_ll(th0)) < 1e-12
    grad_fd = _five_point_fd(eval_direct_ll, th0, h_rel=1e-5)
    np.testing.assert_allclose(grad_an, grad_fd, atol=1e-8, rtol=1e-7)

    # 2. Full DSGE nonlinear + unit-root + dependent param_assignments + loglinear=True
    #    + SE_*, ME_*, CORR_* test via log_posterior_and_gradient!
    nonlinear_unit_root_mod = """
    var P Y C;
    varexo e_p e_y;
    parameters r_ss beta rho alpha;
    r_ss = 2.0;
    beta = 1 / (1 + r_ss / 100);
    rho = 0.65;
    alpha = 0.35;

    model;
        P = P(-1) * exp(0.25 * (Y / ((1 / (1 - beta)) * alpha) - 1) + e_p);
        Y = ((1 / (1 - beta)) * alpha)^(1 - rho) * Y(-1)^rho * exp(e_y);
        C = beta * Y + 0.1 * P;
    end;

    steady_state_model;
        P = 1.0;
        Y = (1 / (1 - beta)) * alpha;
        C = beta * Y + 0.1;
    end;

    shocks;
        var e_p; stderr 0.015;
        var e_y; stderr 0.020;
    end;
    varobs P C;
    """
    m_nl = load_mod(nonlinear_unit_root_mod)
    # Generate positive level observations around steady state
    T_n = 45
    y_levels = np.empty((T_n, 2), dtype=float)
    p_lvl = 1.0
    y_ss = float(m_nl.steady_state["Y"])
    y_lvl = y_ss
    for t in range(T_n):
        ep = 0.015 * rng.standard_normal()
        ey = 0.020 * rng.standard_normal()
        y_lvl = (y_ss ** (1.0 - 0.65)) * (y_lvl ** 0.65) * math.exp(ey)
        p_lvl = p_lvl * math.exp(0.25 * (y_lvl / y_ss - 1.0) + ep)
        c_lvl = float(m_nl._params["beta"]) * y_lvl + 0.1 * p_lvl
        y_levels[t, 0] = p_lvl * math.exp(0.005 * rng.standard_normal())
        y_levels[t, 1] = c_lvl * math.exp(0.006 * rng.standard_normal())
    y_logged = np.log(y_levels)

    names = ["r_ss", "rho", "alpha", "SE_e_p", "SE_e_y", "CORR_e_p_e_y", "ME_P", "ME_C"]
    priors = {
        "r_ss": GammaPrior(mean=2.0, std=0.5),
        "rho": BetaPrior(mean=0.60, std=0.12),
        "alpha": BetaPrior(mean=0.35, std=0.08),
        "SE_e_p": InvGammaPrior(mean=0.015, std=0.02),
        "SE_e_y": InvGammaPrior(mean=0.020, std=0.02),
        "CORR_e_p_e_y": NormalPrior(mean=0.0, std=0.25, lb=-0.95, ub=0.95),
        "ME_P": InvGammaPrior(mean=0.005, std=0.01),
        "ME_C": InvGammaPrior(mean=0.006, std=0.01),
    }
    vec0 = np.array([2.15, 0.62, 0.36, 0.016, 0.021, 0.22, 0.0055, 0.0065])

    lp_an, grad_post_an = log_posterior_and_gradient(
        vec0,
        names,
        m_nl,
        y_logged,
        ["P", "C"],
        priors,
        presample=4,
        lik_init="exact_diffuse",
        loglinear=True,
    )
    assert math.isfinite(lp_an)

    def eval_post_only(v_in: np.ndarray) -> float:
        val, _ = log_posterior_and_gradient(
            v_in,
            names,
            m_nl,
            y_logged,
            ["P", "C"],
            priors,
            presample=4,
            lik_init="exact_diffuse",
            loglinear=True,
        )
        return float(val)

    grad_post_fd = _five_point_fd(eval_post_only, vec0, h_rel=1e-5)
    max_abs = float(np.max(np.abs(grad_post_an - grad_post_fd)))
    rel_err = float(np.max(np.abs(grad_post_an - grad_post_fd) / np.maximum(1.0, np.abs(grad_post_fd))))
    assert max_abs < 1e-7, f"max_abs={max_abs}, an={grad_post_an}, fd={grad_post_fd}"
    assert rel_err < 1e-6, f"rel_err={rel_err}, an={grad_post_an}, fd={grad_post_fd}"


def test_bayesian_samplers_rwmh_nuts_smc_and_laplace_boundary_guard():
    """Verify RWMH, analytical NUTS, tempered SMC MDD, and Laplace boundary-pole/2-sigma guard."""
    # 1. NK / Phillips-curve DSGE model across RWMH, NUTS (analytic), and SMC
    nk_mod = """
    var x pi;
    varexo e_x e_pi;
    parameters rho_x kappa_pi;
    rho_x = 0.65;
    kappa_pi = 0.35;

    model(linear);
        x = rho_x * x(-1) + e_x;
        pi = 0.99 * pi(+1) + kappa_pi * x + e_pi;
    end;

    shocks;
        var e_x; stderr 0.25;
        var e_pi; stderr 0.15;
    end;
    varobs x pi;
    """
    m_nk = load_mod(nk_mod)
    df_nk = m_nk.simulate(120, seed=4242)[["x", "pi"]]

    nk_priors = {
        "rho_x": BetaPrior(mean=0.60, std=0.12),
        "kappa_pi": GammaPrior(mean=0.35, std=0.10),
    }

    res_rwmh = estimate_dsge_bayesian(
        model=m_nk,
        data=df_nk,
        varobs=["x", "pi"],
        priors=nk_priors,
        sampler="rwmh",
        grad_mode="analytic",
        n_draws=800,
        n_burn=250,
        n_chains=2,
        seed=101,
    )
    res_nuts = estimate_dsge_bayesian(
        model=m_nk,
        data=df_nk,
        varobs=["x", "pi"],
        priors=nk_priors,
        sampler="nuts",
        grad_mode="analytic",
        n_draws=400,
        n_burn=75,
        n_chains=2,
        nuts_target_accept=0.72,
        nuts_max_tree_depth=5,
        seed=101,
    )
    res_smc = estimate_dsge_bayesian(
        model=m_nk,
        data=df_nk,
        varobs=["x", "pi"],
        priors=nk_priors,
        sampler="smc",
        grad_mode="analytic",
        n_draws=400,
        n_chains=2,
        smc_particles=450,
        smc_stages=16,
        seed=101,
    )

    # Interior well-identified posterior should have valid finite Laplace MDD
    assert res_nuts.laplace_mdd is not None and math.isfinite(res_nuts.laplace_mdd)
    assert res_nuts.solver_diagnostics is not None
    assert res_nuts.solver_diagnostics.overall_status == "PASS"

    # Posterior means across RWMH, NUTS, and SMC agree within 0.15 posterior SD
    post_sd = np.maximum(
        res_nuts.posterior_summary["std"].to_numpy(),
        res_rwmh.posterior_summary["std"].to_numpy(),
    )
    mean_rwmh = res_rwmh.posterior_summary["mean"].to_numpy()
    mean_nuts = res_nuts.posterior_summary["mean"].to_numpy()
    mean_smc = res_smc.posterior_summary["mean"].to_numpy()

    assert np.all(np.abs(mean_rwmh - mean_nuts) <= 0.15 * post_sd + 1e-3)
    assert np.all(np.abs(mean_smc - mean_nuts) <= 0.15 * post_sd + 1e-3)

    # Constrained support check on NUTS bijector draws
    assert np.all((res_nuts.chains[:, :, 0] > 0.0) & (res_nuts.chains[:, :, 0] < 1.0))
    assert np.all(res_nuts.chains[:, :, 1] > 0.0)

    # NUTS effective sample size > 200 on 400 post-warmup draws
    for idx in range(len(nk_priors)):
        ess_val = float(multichain_ess(res_nuts.chains[:, :, idx]))
        assert ess_val > 200.0, f"Expected NUTS ESS > 200 on 400 draws, got {ess_val:.1f}"

    # 2. Exact analytical Gaussian marginal likelihood benchmark for SMC MDD & Laplace MDD
    rng = np.random.default_rng(77)
    n_obs_g = 80
    sigma_eps = 0.4
    mu_true = 1.2
    y_gauss = mu_true + sigma_eps * rng.standard_normal(n_obs_g)
    mu0, tau0 = 0.8, 0.5
    # y ~ N(mu0 * 1, sigma_eps^2 I + tau0^2 1 1')
    exact_log_mdd = float(
        multivariate_normal.logpdf(
            y_gauss,
            mean=np.full(n_obs_g, mu0),
            cov=(sigma_eps ** 2) * np.eye(n_obs_g) + (tau0 ** 2) * np.ones((n_obs_g, n_obs_g)),
        )
    )

    def gauss_ll(th: np.ndarray) -> float:
        resid = y_gauss - float(th[0])
        return float(-0.5 * n_obs_g * math.log(2.0 * math.pi * sigma_eps ** 2) - 0.5 * np.sum(resid ** 2) / (sigma_eps ** 2))

    res_gauss_smc = estimate_dsge_bayesian(
        gauss_ll,
        {"mu": NormalPrior(mean=mu0, std=tau0)},
        sampler="smc",
        smc_particles=1200,
        smc_stages=25,
        n_draws=300,
        n_chains=2,
        seed=55,
    )
    assert res_gauss_smc.laplace_mdd == pytest.approx(exact_log_mdd, abs=1e-4)
    assert res_gauss_smc.marginal_data_density is not None
    assert abs(res_gauss_smc.marginal_data_density - exact_log_mdd) < 0.3

    # 3. Boundary-pole BetaPrior(alpha=0.8, beta=2.0) and Arcsine Beta(0.5, 0.5) guard
    a_pole, b_pole = 0.8, 2.0
    mean_pole = a_pole / (a_pole + b_pole)
    std_pole = math.sqrt(a_pole * b_pole / (((a_pole + b_pole) ** 2) * (a_pole + b_pole + 1.0)))

    res_pole = estimate_dsge_bayesian(
        lambda th: -0.5 * ((float(th[0]) - 0.25) / 0.1) ** 2,
        {"rho": BetaPrior(mean=mean_pole, std=std_pole, lb=0.0, ub=1.0)},
        n_draws=100,
        n_burn=50,
        n_chains=1,
        seed=11,
    )
    assert res_pole.laplace_mdd is None
    assert "LAPLACE_MDD_WITHHELD_BOUNDARY" in res_pole.diagnostics
    assert res_pole.solver_diagnostics is not None
    assert res_pole.solver_diagnostics.evidence["code"] == "LAPLACE_MDD_WITHHELD_BOUNDARY"
    assert res_pole.solver_diagnostics.overall_status == "UNSUPPORTED_REGIME"

    # Also test 2-sigma boundary truncation on an interior-pole-free UniformPrior
    res_trunc = estimate_dsge_bayesian(
        lambda th: -0.5 * ((float(th[0]) - 0.98) / 0.05) ** 2,
        {"rho": UniformPrior(lb=0.0, ub=1.0)},
        n_draws=100,
        n_burn=50,
        n_chains=1,
        seed=12,
    )
    assert res_trunc.laplace_mdd is None
    assert "LAPLACE_MDD_WITHHELD_BOUNDARY" in res_trunc.diagnostics

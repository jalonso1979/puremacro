"""Validation cases for the ``dynare`` subsystem (pure-Python ``pm.dynare`` and
``pm.load`` ``.mod`` frontend, 1st/2nd/3rd-order perturbation, Schur-Sylvester
diffuse unit-root Kalman filtering, multi-constraint OccBin, and PAC weights).

Every check runs entirely in pure Python on the 4-package Pyodide core with zero
external MATLAB/Octave/Dynare binaries and zero heavy optional dependencies:

* ANALYTICAL — ``pm.load`` and ``pm.dynare`` at ``order=3`` (``Dynare3rdDR``)
  reproduce every 1st-, 2nd-, and 3rd-order Taylor derivative (and zero
  precautionary shift) of the Brock-Mirman closed-form nonlinear growth policy;
  multi-lead (``+2``) order-3 perturbation reproduces the exact analytical
  conditional moments of ``E_t[x_{t+2}^2 + gamma * x_{t+2}^3]``; the automatic
  Schur-Sylvester exact diffuse DSGE Kalman filter reproduces the analytical
  decoupled Koopman-Durbin likelihood on a rotated 2-unit-root system; and
  ``puremacro.dsge.pac.read_pac`` reproduces the Wiener-Kolmogorov closed-form
  level/difference discounting weights and neutral growth correction.
* INTERNAL — multi-constraint ``.mod`` OccBin (``read_occbin_mod`` across
  ``2^K`` regimes) matches ``solve_multiconstraint_occbin`` path-for-path and
  regime-for-regime.
"""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from ._model import Mechanism, Tol, ValidationCase

_BM_PARAMS = {"alpha": 0.35, "beta": 0.96, "rho": 0.80, "sigma_e": 0.02}
_ML_PARAMS = {"rho": 0.75, "gam": 0.40, "sigma_e": 0.10}
_PAC_PARAMS = {"k": 0.30, "b": 0.95, "a1": 0.20, "rho_x": 0.60, "rho_y": 0.45}


# ---------------------------------------------------------------------------
# 1. Pure-Python pm.load / pm.dynare order-3 Brock-Mirman closed-form Taylor rule
# ---------------------------------------------------------------------------
def _dynare_order3_brock_mirman() -> dict:
    import puremacro as pm

    p = _BM_PARAMS
    mod_src = f"""
    var y c k a;
    varexo eps;
    parameters alpha beta rho;
    alpha = {p['alpha']};
    beta  = {p['beta']};
    rho   = {p['rho']};

    model;
      1 / c = beta * (1 / c(+1)) * alpha * exp(a(+1)) * k^(alpha - 1);
      y = exp(a) * k(-1)^alpha;
      k = y - c;
      a = rho * a(-1) + eps;
    end;

    steady_state_model;
      a = 0;
      k = (alpha * beta)^(1 / (1 - alpha));
      y = k^alpha;
      c = y - k;
    end;

    shocks;
      var eps; stderr {p['sigma_e']};
    end;

    stoch_simul(order=3, pruning, irf=8, nograph);
    """
    with tempfile.TemporaryDirectory() as td:
        mod_path = Path(td) / "bm_order3.mod"
        mod_path.write_text(mod_src, encoding="utf-8")
        dm = pm.load(mod_path)
        sol3 = dm.solve(order=3)
        dr3 = sol3.decision_rules()
        cmd_res = pm.dynare(mod_path)

    states = list(dr3.state_variables)
    ik = states.index("k")
    ia = states.index("a")
    n_s = len(states)
    ghxx_k = dr3.ghxx.loc["k"].to_numpy(dtype=float).reshape(n_s, n_s)
    ghxxx_k = dr3.ghxxx.loc["k"].to_numpy(dtype=float).reshape(n_s, n_s, n_s)

    # Confirm pm.dynare ordered command execution produces identical steady state
    ys_diff = float(
        np.max(np.abs(cmd_res.stoch_simul.dr.ys.reindex(dr3.ys.index) - dr3.ys))
    )
    return {
        "ys_k": float(dr3.ys["k"]),
        "ys_c": float(dr3.ys["c"]),
        "pm_dynare_ys_diff": ys_diff,
        "ghx_kk": float(dr3.ghx.loc["k", "k"]),
        "ghx_ka": float(dr3.ghx.loc["k", "a"]),
        "ghu_ke": float(dr3.ghu.loc["k", "eps"]),
        "ghxx_kkk": float(ghxx_k[ik, ik]),
        "ghxx_kka": float(ghxx_k[ik, ia]),
        "ghuu_kee": float(dr3.ghuu.loc["k"].iloc[0]),
        "ghxxx_kkkk": float(ghxxx_k[ik, ik, ik]),
        "ghuuu_keee": float(dr3.ghuuu.loc["k"].iloc[0]),
        "ghs2_k": float(dr3.ghs2["k"]),
        "ghxss_k_norm": float(np.max(np.abs(dr3.ghxss.loc["k"].to_numpy(dtype=float)))),
        "ghuss_k_norm": float(np.max(np.abs(dr3.ghuss.loc["k"].to_numpy(dtype=float)))),
    }


def _ref_dynare_order3_brock_mirman() -> dict:
    """Exact derivatives of k(k_{-1}, a_{-1}, eps) = alpha*beta*exp(rho*a_{-1}+eps)*k_{-1}^alpha."""
    p = _BM_PARAMS
    alpha, beta, rho = p["alpha"], p["beta"], p["rho"]
    k_ss = (alpha * beta) ** (1.0 / (1.0 - alpha))
    c_ss = (1.0 - alpha * beta) * (k_ss ** alpha)
    return {
        "ys_k": k_ss,
        "ys_c": c_ss,
        "pm_dynare_ys_diff": 0.0,
        "ghx_kk": alpha,
        "ghx_ka": rho * k_ss,
        "ghu_ke": k_ss,
        "ghxx_kkk": alpha * (alpha - 1.0) / k_ss,
        "ghxx_kka": alpha * rho,
        "ghuu_kee": k_ss,
        "ghxxx_kkkk": alpha * (alpha - 1.0) * (alpha - 2.0) / (k_ss ** 2),
        "ghuuu_keee": k_ss,
        "ghs2_k": 0.0,
        "ghxss_k_norm": 0.0,
        "ghuss_k_norm": 0.0,
    }


# ---------------------------------------------------------------------------
# 2. Multi-lead (+2) order-3 perturbation E_t[x_{t+2}^2 + gam * x_{t+2}^3]
# ---------------------------------------------------------------------------
def _dynare_multilead_order3() -> dict:
    from puremacro.dsge import read_mod

    p = _ML_PARAMS
    mod_src = f"""
    var x y;
    varexo e;
    parameters rho gam;
    rho = {p['rho']};
    gam = {p['gam']};

    model;
      x = rho * x(-1) + e;
      y = x(+2)^2 + gam * x(+2)^3;
    end;

    steady_state_model;
      x = 0;
      y = 0;
    end;

    shocks;
      var e; stderr {p['sigma_e']};
    end;

    stoch_simul(order=3, pruning, irf=6, nograph);
    """
    dr = read_mod(mod_src).solve(order=3).decision_rules()
    return {
        "ghs2_y": float(dr.ghs2["y"]),
        "ghxx_y": float(dr.ghxx.loc["y"].iloc[0]),
        "ghuu_y": float(dr.ghuu.loc["y"].iloc[0]),
        "ghxxx_y": float(dr.ghxxx.loc["y"].iloc[0]),
        "ghuuu_y": float(dr.ghuuu.loc["y"].iloc[0]),
        "ghxss_y": float(dr.ghxss.loc["y"].iloc[0]),
        "ghuss_y": float(dr.ghuss.loc["y"].iloc[0]),
    }


def _ref_dynare_multilead_order3() -> dict:
    """Closed-form conditional moments of x_{t+2} = rho^2 x_t + rho e_{t+1} + e_{t+2}."""
    p = _ML_PARAMS
    rho, gam, s2 = p["rho"], p["gam"], p["sigma_e"] ** 2
    # Var_t(x_{t+2}) = (rho^2 + 1) * sigma_e^2
    v2 = (rho ** 2 + 1.0) * s2
    return {
        "ghs2_y": 2.0 * v2,
        "ghxx_y": 2.0 * (rho ** 6),
        "ghuu_y": 2.0 * (rho ** 4),
        "ghxxx_y": 6.0 * gam * (rho ** 9),
        "ghuuu_y": 6.0 * gam * (rho ** 6),
        "ghxss_y": 6.0 * gam * (rho ** 3) * v2,
        "ghuss_y": 6.0 * gam * (rho ** 2) * v2,
    }


# ---------------------------------------------------------------------------
# 3. Schur-Sylvester exact diffuse unit-root DSGE Kalman log-likelihood
# ---------------------------------------------------------------------------
def _schur_diffuse_rotated_fixture() -> dict:
    import scipy.linalg

    rng = np.random.default_rng(20261225)
    T_11 = np.array([[1.0, 0.35], [0.0, 1.0]])
    T_22 = np.array([[0.72, -0.18], [0.25, 0.55]])
    T_block = scipy.linalg.block_diag(T_11, T_22)

    W = np.array(
        [
            [1.0, -0.6, 0.4, 0.2],
            [0.5, 1.1, -0.3, 0.5],
            [-0.4, 0.3, 1.2, -0.2],
            [0.3, 0.7, 0.1, 0.9],
        ]
    )
    R_dec = np.array(
        [[0.8, 0.1, 0.0], [0.0, 0.6, 0.1], [0.2, -0.1, 0.5], [-0.1, 0.3, 0.4]]
    )
    Q = np.array([[0.04, 0.008, 0.0], [0.008, 0.025, -0.004], [0.0, -0.004, 0.03]])
    Z_dec = np.array([[1.0, 0.5, 0.8, -0.2], [-0.7, 1.2, 0.3, 0.9], [0.4, -0.9, -0.5, 1.1]])
    H = np.diag([0.0025, 0.0016, 0.0036])
    c_dec = np.array([0.0, 0.0, 0.02, -0.01])
    d_vec = np.array([0.5, -0.2, 0.1])

    T_obs = 48
    alpha = np.array([2.5, -1.8, 0.1, -0.05])
    y = np.empty((T_obs, 3), dtype=float)
    L_Q = np.linalg.cholesky(Q)
    L_H = np.linalg.cholesky(H)
    for t in range(T_obs):
        y[t] = Z_dec @ alpha + d_vec + L_H @ rng.standard_normal(3)
        alpha = T_block @ alpha + c_dec + R_dec @ (L_Q @ rng.standard_normal(3))

    return {
        "T_block": T_block,
        "W": W,
        "R_dec": R_dec,
        "Q": Q,
        "Z_dec": Z_dec,
        "H": H,
        "c_dec": c_dec,
        "d_vec": d_vec,
        "y": y,
    }


def _dynare_schur_diffuse_loglik() -> dict:
    from puremacro.dsge._ordered_unit_roots import _run_diffuse_dsge_filter
    from puremacro.state_space import StateSpaceModel

    d = _schur_diffuse_rotated_fixture()
    W = d["W"]
    W_inv = np.linalg.inv(W)
    ssm_phys = StateSpaceModel(
        T=W @ d["T_block"] @ W_inv,
        Z=d["Z_dec"] @ W_inv,
        Q=d["Q"],
        H=d["H"],
        R=W @ d["R_dec"],
        c=W @ d["c_dec"],
        d=d["d_vec"],
    )
    res = _run_diffuse_dsge_filter(d["y"], ssm_phys, lik_init=3, smooth=True)
    return {
        "n_diffuse": float(len(res["diffuse_states"])),
        "loglik": float(res["loglik"]),
        "a_filt_last": np.asarray(res["a_filt"][-1], dtype=float),
    }


def _ref_dynare_schur_diffuse_oracle() -> dict:
    import scipy.linalg

    from puremacro.state_space import StateSpaceModel, kalman_filter

    d = _schur_diffuse_rotated_fixture()
    W = d["W"]
    W_inv = np.linalg.inv(W)
    T_phys = W @ d["T_block"] @ W_inv
    Z_phys = d["Z_dec"] @ W_inv
    R_phys = W @ d["R_dec"]
    c_phys = W @ d["c_dec"]

    # Orthonormalize the unit-root right subspace so P_{inf,0} carries unit norm
    Q_u1, _ = np.linalg.qr(W[:, :2], mode="reduced")
    W_norm = np.column_stack([Q_u1, W[:, 2:]])
    W_norm_inv = np.linalg.inv(W_norm)

    T_or = W_norm_inv @ T_phys @ W_norm
    Z_or = Z_phys @ W_norm
    R_or = W_norm_inv @ R_phys
    c_or = W_norm_inv @ c_phys
    P22 = scipy.linalg.solve_discrete_lyapunov(
        T_or[2:, 2:], R_or[2:, :] @ d["Q"] @ R_or[2:, :].T
    )
    P0 = np.zeros((4, 4))
    P0[2:, 2:] = 0.5 * (P22 + P22.T)
    a0 = np.zeros(4)
    a0[2:] = np.linalg.solve(np.eye(2) - T_or[2:, 2:], c_or[2:])

    ssm_or = StateSpaceModel(T=T_or, Z=Z_or, Q=d["Q"], H=d["H"], R=R_or, c=c_or, d=d["d_vec"])
    kf = kalman_filter(d["y"], ssm_or, a0=a0, P0=P0, diffuse_states=[0, 1])
    a_filt_phys = kf["a_filt"] @ W_norm.T
    return {
        "n_diffuse": 2.0,
        "loglik": float(kf["loglik"]),
        "a_filt_last": np.asarray(a_filt_phys[-1], dtype=float),
    }


# ---------------------------------------------------------------------------
# 4. Multi-constraint .mod OccBin vs programmatic solve_multiconstraint_occbin
# ---------------------------------------------------------------------------
def _dynare_multiconstraint_occbin_parity() -> dict:
    from puremacro.dsge import load_mod, read_occbin_mod
    from puremacro.dsge.occbin import OccBinConstraint, solve_multiconstraint_occbin

    occ_mod = """
    var x pi r r_not g g_not d;
    varexo e_d;
    parameters beta kappa sigma phi_pi rho_d;
    beta = 0.99; kappa = 0.12; sigma = 0.50; phi_pi = 1.50; rho_d = 0.70;

    model(linear);
      d = rho_d * d(-1) + e_d;
      pi = beta * pi(+1) + kappa * x;
      x = x(+1) - sigma * (r - pi(+1)) + 0.3 * g + d;
      r_not = phi_pi * pi + 0.25 * x;
      g_not = -0.60 * x;
      [name='tr', relax='ZLB']  r = r_not;
      [name='tr', bind='ZLB']   r = -0.015;
      [name='fr', relax='FCAP'] g = g_not;
      [name='fr', bind='FCAP']  g = 0.012;
    end;

    occbin_constraints;
      name 'ZLB';  bind r < -0.015 - 1e-9; relax r_not > -0.015 + 1e-9;
      name 'FCAP'; bind g >  0.012 + 1e-9; relax g_not <  0.012 - 1e-9;
    end;

    shocks(surprise);
      var e_d; periods 1; values (-0.06);
    end;

    occbin_setup;
    occbin_solver(simul_periods=20);
    """
    mod_res = read_occbin_mod(occ_mod).run()

    base_mod = """
    var x pi r r_not g g_not d;
    varexo e_d;
    parameters beta kappa sigma phi_pi rho_d;
    beta = 0.99; kappa = 0.12; sigma = 0.50; phi_pi = 1.50; rho_d = 0.70;

    model(linear);
      d = rho_d * d(-1) + e_d;
      pi = beta * pi(+1) + kappa * x;
      x = x(+1) - sigma * (r - pi(+1)) + 0.3 * g + d;
      r_not = phi_pi * pi + 0.25 * x;
      g_not = -0.60 * x;
      r = r_not;
      g = g_not;
    end;

    shocks; var e_d; stderr 1.0; end;
    """
    m_unc = load_mod(base_mod)
    m_zlb = load_mod(base_mod.replace("r = r_not;", "r = -0.015;"), strict=False)
    m_fcap = load_mod(base_mod.replace("g = g_not;", "g = 0.012;"), strict=False)
    s_seq = np.zeros((20, 1))
    s_seq[0, 0] = -0.06
    py_res = solve_multiconstraint_occbin(
        m_unc,
        {"ZLB": m_zlb, "FCAP": m_fcap},
        s_seq,
        constraints={
            "ZLB": OccBinConstraint(
                "r",
                -0.015 - 1e-9,
                "<",
                relax_variable="r_not",
                relax_threshold=-0.015 + 1e-9,
                relax_operator=">",
            ),
            "FCAP": OccBinConstraint(
                "g",
                0.012 + 1e-9,
                ">",
                relax_variable="g_not",
                relax_threshold=0.012 - 1e-9,
                relax_operator="<",
            ),
        },
        horizon=20,
    )
    cols = list(mod_res.path.columns)
    path_diff = float(
        np.max(np.abs(mod_res.path.to_numpy(dtype=float) - py_res.path[cols].to_numpy(dtype=float)))
    )
    regime_diff = float(
        np.max(np.abs(np.asarray(mod_res.regimes, dtype=int) - np.asarray(py_res.regimes, dtype=int)))
    )
    return {
        "both_converged": float(bool(mod_res.converged and py_res.converged)),
        "hit_joint_regime_3": float(int(mod_res.regimes[0]) == 3),
        "regime_diff": regime_diff,
        "path_diff": path_diff,
    }


# ---------------------------------------------------------------------------
# 5. Pure-Python dsge.pac analytical discounting weights
# ---------------------------------------------------------------------------
def _dynare_pac_weights() -> dict:
    from puremacro.dsge.pac import read_pac

    p = _PAC_PARAMS
    pac_src = f"""
    var z x y v;
    varexo u e w;
    parameters k b a1 rho_x rho_y;
    k = {p['k']}; b = {p['b']}; a1 = {p['a1']}; rho_x = {p['rho_x']}; rho_y = {p['rho_y']};

    var_model(eqtags=['dx', 'cy'], model_name=aux_var);
    pac_model(model_name=pac_m, discount=b, auxiliary_model_name=aux_var);
    pac_target_info(pac_m);
      target v;
      auxname_target_nonstationary v_trend;
      component y; kind ll; auxname y_stat;
      component x; growth diff(x(-1)); kind dd; auxname x_growth;
    end;

    model;
      [name='cy'] y = rho_y * y(-1) + w;
      [name='dx'] diff(x) = rho_x * diff(x(-1)) + u;
      [name='id'] v = 0.5 * y + 1.0 * x;
      [name='dz'] diff(z) = k * (pac_target_nonstationary(pac_m) - z(-1))
                          + a1 * diff(z(-1)) + pac_expectation(pac_m) + e;
    end;

    shocks; var u; stderr 0.01; var e; stderr 0.01; var w; stderr 0.01; end;
    pac.initialize('pac_m');
    pac.update.expectation('pac_m');
    """
    sol = read_pac(pac_src)
    return {
        "w_ll": float(sol.weights.loc["y_stat", "y(-1)"]),
        "w_dd": float(sol.weights.loc["x_growth", "diff(x)(-1)"]),
        "growth_neutral": float(sol.growth_corrections["x_growth"]),
    }


def _ref_dynare_pac_weights() -> dict:
    """Closed-form Wiener-Kolmogorov PAC discounted forecast weights for AR(1) targets."""
    p = _PAC_PARAMS
    k, b, a1, rx, ry = p["k"], p["b"], p["a1"], p["rho_x"], p["rho_y"]
    # Characteristic polynomial P(z) = 1 + (k - a1 - 1)*b*z + a1*b^2*z^2
    p1 = (k - a1 - 1.0) * b
    p2 = a1 * (b ** 2)
    p_at_1 = 1.0 + p1 + p2
    P_ry = 1.0 + p1 * ry + p2 * (ry ** 2)
    P_rx = 1.0 + p1 * rx + p2 * (rx ** 2)
    return {
        "w_ll": k * p_at_1 * ry / P_ry,
        "w_dd": k * (1.0 - p2 * rx) * rx / P_rx,
        "growth_neutral": 1.0 - a1 - k * (1.0 - p2) / p_at_1,
    }


CASES: list[ValidationCase] = [
    ValidationCase(
        id="dynare.pm_load_and_dynare_order3_brock_mirman",
        subsystem="dynare",
        title="Pure-Python pm.load and pm.dynare order-3 perturbation match exact Brock-Mirman Taylor derivatives",
        title_es="La perturbación de orden 3 de pm.load y pm.dynare coincide con las derivadas exactas de Taylor de Brock-Mirman",
        mechanism=Mechanism.ANALYTICAL,
        compute=_dynare_order3_brock_mirman,
        reference=_ref_dynare_order3_brock_mirman,
        tol=Tol.EXACT,
        citation=(
            "Brock, W. A. and Mirman, L. J. (1972), JET 4, 479-513; Andreasen, M. M., "
            "Fernandez-Villaverde, J., and Rubio-Ramirez, J. F. (2018), 'The Pruned "
            "State-Space System for Non-Linear DSGE Models', REStud 85(1), 1-49: under "
            "log utility and full depreciation, k_t = alpha*beta*exp(a_t)*k_{t-1}^alpha "
            "holds globally with zero risk shift (ghs2 = ghxss = ghuss = 0) and exact "
            "1st/2nd/3rd-order derivatives."
        ),
    ),
    ValidationCase(
        id="dynare.order3_multilead_analytical_expectation",
        subsystem="dynare",
        title="Order-3 multi-lead (+2) Dynare3rdDR reproduces closed-form E_t[x_{t+2}^2 + gamma x_{t+2}^3] tensors",
        title_es="Dynare3rdDR de orden 3 con adelantos múltiples (+2) reproduce los tensores analíticos de E_t[x_{t+2}^2 + gamma x_{t+2}^3]",
        mechanism=Mechanism.ANALYTICAL,
        compute=_dynare_multilead_order3,
        reference=_ref_dynare_multilead_order3,
        tol=Tol.EXACT,
        citation=(
            "Kim, J., Kim, S., Schaumburg, E., and Sims, C. A. (2008), JEDC 32(11), "
            "3397-3414; Andreasen et al. (2018), REStud 85(1): 2-step-ahead auxiliary "
            "lead expansion propagates Var_t(x_{t+2}) = (rho^2 + 1) sigma_e^2 into "
            "both second-order risk (ghs2) and third-order state/shock-risk tensors "
            "(ghxss, ghuss)."
        ),
    ),
    ValidationCase(
        id="dynare.schur_diffuse_unit_root_kalman_loglik",
        subsystem="dynare",
        title="Schur-Sylvester exact diffuse DSGE Kalman log-likelihood matches decoupled Koopman-Durbin oracle",
        title_es="La log-verosimilitud difusa exacta de Schur-Sylvester coincide con el oráculo desacoplado de Koopman-Durbin",
        mechanism=Mechanism.ANALYTICAL,
        compute=_dynare_schur_diffuse_loglik,
        reference=_ref_dynare_schur_diffuse_oracle,
        tol=Tol.TIGHT,
        citation=(
            "Koopman, S. J. and Durbin, J. (2000), 'Fast Filtering and Smoothing for "
            "Multivariate State Space Models', J. Time Series Anal. 21(3), 281-296; "
            "Durbin, J. and Koopman, S. J. (2012), Time Series Analysis by State Space "
            "Methods, ch. 5: ordered real Schur + Sylvester block decoupling isolates "
            "unit-root subspaces in rotated DSGE coordinates without big-kappa bias."
        ),
    ),
    ValidationCase(
        id="dynare.multiconstraint_occbin_mod_vs_solver",
        subsystem="dynare",
        title="Multi-constraint .mod OccBin (2^K regimes) matches programmatic solve_multiconstraint_occbin",
        title_es="El OccBin .mod con múltiples restricciones (2^K regímenes) coincide con solve_multiconstraint_occbin",
        mechanism=Mechanism.INTERNAL,
        compute=_dynare_multiconstraint_occbin_parity,
        reference=lambda: {
            "both_converged": 1.0,
            "hit_joint_regime_3": 1.0,
            "regime_diff": 0.0,
            "path_diff": 0.0,
        },
        tol=Tol.EXACT,
        citation=(
            "Guerrieri, L. and Iacoviello, M. (2015), 'OccBin: A toolkit for solving "
            "dynamic models with occasionally binding constraints easily', JME 70, 22-38: "
            "compiled [bind=...]/[relax=...] .mod regime tables and programmatic "
            "solve_multiconstraint_occbin produce identical piecewise-linear trajectories "
            "and 2^K regime bitmasks."
        ),
    ),
    ValidationCase(
        id="dynare.pac_analytical_discounting_weights",
        subsystem="dynare",
        title="PAC companion expectation solver matches Wiener-Kolmogorov level and difference closed-form weights",
        title_es="El solucionador de expectativas PAC coincide con los pesos analíticos de Wiener-Kolmogorov en niveles y diferencias",
        mechanism=Mechanism.ANALYTICAL,
        compute=_dynare_pac_weights,
        reference=_ref_dynare_pac_weights,
        tol=Tol.EXACT,
        citation=(
            "Brayton, F., Davis, M., and Tulip, P. (2000), 'Polynomial Adjustment Costs "
            "in FRB/US', Federal Reserve Board FEDS Working Paper 2000-44: discounted "
            "infinite-horizon PAC expectation sums evaluate in closed form via the "
            "characteristic polynomial P(z) = A(beta z) without unit-root inversion."
        ),
    ),
]

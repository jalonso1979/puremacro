"""Validation cases for the ``hank`` subsystem (sequence-space 1- & 2-asset HANK,
Walrasian fiscal closures, and bounded Schur subspace determinacy).

Every check runs strictly on the 4-package Pyodide core (explicit
``backend="numpy"``) with zero frozen goldens or external reference packages:

* INTERNAL — multi-state 1-asset and 2-asset Fake-News sequence-space Jacobians
  (Auclert, Bardoczy, Rognlie & Straub 2021) must agree with direct centered
  finite-difference perturbations of the nonlinear MIT-shock household
  transition operators; financed multi-state fiscal closures must satisfy
  Walras's Law across goods, government-budget, and asset markets simultaneously.
* ANALYTICAL — ``audit_hank_subspace_determinacy`` must classify active vs.
  passive Taylor rules on 1- and 2-asset HANK equilibria per the Taylor
  principle and detect exact initial-condition Schur projection rank deficiency
  where naive Blanchard-Kahn eigenvalue counting would false-pass.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ._model import Mechanism, Tol, ValidationCase


# ---------------------------------------------------------------------------
# 1. Multi-state 1-asset Fake-News Jacobian vs nonlinear MIT transition
# ---------------------------------------------------------------------------
def _hank_1asset_fakenews_vs_mit() -> dict:
    from puremacro.models.hank_sequence_space import (
        _fake_news_inputs,
        _fake_news_recursion,
        _household_block_from_result,
        _household_transition,
        solve_hank_sequence_space,
    )

    T = 10
    ss = solve_hank_sequence_space(
        T=T,
        n_a=22,
        a_max=100.0,
        n_s=4,
        beta=0.975,
        r_ss=0.01,
        gamma=1.5,
        income_process={"method": "rouwenhorst", "rho": 0.90, "sigma": 0.18},
        backend="numpy",
    )
    hh = _household_block_from_result(ss)
    dc_w, dD1_w = _fake_news_inputs(hh, "w", T, h=1e-6)
    J_w, F_w, _ = _fake_news_recursion(
        T, hh.c_ss.ravel(), hh.Lambda, hh.D_ss.ravel(), dc_w, dD1_w
    )
    dc_r, dD1_r = _fake_news_inputs(hh, "r", T, h=1e-6)
    J_r, F_r, _ = _fake_news_recursion(
        T, hh.c_ss.ravel(), hh.Lambda, hh.D_ss.ravel(), dc_r, dD1_r
    )

    # ABRS (2021, Prop. 1) recursion identity J[t, s] - J[t-1, s-1] == F[t, s]
    rec_err_w = float(np.max(np.abs(J_w[1:, 1:] - (J_w[:-1, :-1] + F_w[1:, 1:]))))
    rec_err_r = float(np.max(np.abs(J_r[1:, 1:] - (J_r[:-1, :-1] + F_r[1:, 1:]))))

    rr_base = np.full(T + 1, hh.r_ss)
    w_base = np.full(T, hh.w_ss)
    eps = 1e-6
    max_w_diff = 0.0
    max_r_diff = 0.0
    for s_col in (0, 5):
        dw = np.zeros(T)
        dw[s_col] = eps
        col_w_fd = (
            _household_transition(hh, rr_base, w_base + dw)[0]
            - _household_transition(hh, rr_base, w_base - dw)[0]
        ) / (2.0 * eps)
        max_w_diff = max(max_w_diff, float(np.max(np.abs(J_w[:, s_col] - col_w_fd))))

        dr = np.zeros(T + 1)
        dr[s_col] = eps
        col_r_fd = (
            _household_transition(hh, rr_base + dr, w_base)[0]
            - _household_transition(hh, rr_base - dr, w_base)[0]
        ) / (2.0 * eps)
        max_r_diff = max(max_r_diff, float(np.max(np.abs(J_r[:, s_col] - col_r_fd))))

    return {
        "mass_sum": float(ss.distribution.sum()),
        "abrs_recursion_err": max(rec_err_w, rec_err_r),
        "max_jw_mit_diff": max_w_diff,
        "max_jr_mit_diff": max_r_diff,
    }


# ---------------------------------------------------------------------------
# 2. Multi-state 2-asset Fake-News Jacobian vs nonlinear 2D EGM transition
# ---------------------------------------------------------------------------
def _hank_2asset_fakenews_vs_mit() -> dict:
    from puremacro.models.hank_sequence_space import (
        _solve_two_asset_household_block,
        _two_asset_backward,
        _two_asset_forward,
        _two_asset_household_jacobians,
    )

    T = 6
    hh = _solve_two_asset_household_block(
        n_a=8,
        n_b=10,
        a_max=75.0,
        b_min=0.0,
        b_max=25.0,
        beta=0.960,
        gamma=1.5,
        r_b_ss=0.005,
        r_a_ss=0.012,
        w_ss=1.0,
        chi_0=0.45,
        chi_1=1.25,
        a_bar=0.5,
        tol=1e-10,
        n_s=3,
        income_process={"method": "rouwenhorst", "rho": 0.88, "sigma": 0.16},
        backend="numpy",
    )
    J = _two_asset_household_jacobians(
        hh, T=T, inputs=("r_b", "r_a", "z"), outputs=("C", "B", "A")
    )

    def _direct_paths(shock_name: str, delta_seq: np.ndarray) -> dict[str, np.ndarray]:
        Va = hh.Va_ss.copy()
        Vb = hh.Vb_ss.copy()
        c_list: list[np.ndarray] = [hh.c_ss] * T
        a_list: list[np.ndarray] = [hh.a_ss] * T
        b_list: list[np.ndarray] = [hh.b_ss] * T
        base = {"r_b": hh.r_b_ss, "r_a": hh.r_a_ss, "z": hh.w_ss}
        for t in range(T - 1, -1, -1):
            kw = {shock_name: base[shock_name] + float(delta_seq[t])}
            Va, Vb, c_t, a_t, b_t, _, _ = _two_asset_backward(hh, Va, Vb, **kw)
            c_list[t] = c_t
            a_list[t] = a_t
            b_list[t] = b_t
        D = hh.D_ss.copy()
        out = {k: np.empty(T) for k in ("C", "B", "A")}
        for t in range(T):
            out["C"][t] = float(np.sum(D * c_list[t]))
            out["B"][t] = float(np.sum(D * b_list[t]))
            out["A"][t] = float(np.sum(D * a_list[t]))
            D = _two_asset_forward(
                D, a_list[t], b_list[t], hh.a_grid, hh.b_grid, hh.pi_s, backend="numpy"
            )
        return out

    worst = 0.0
    for inp, eps in (("r_b", 1e-5), ("r_a", 1e-5), ("z", 1e-4)):
        for s_col in (0, 3):
            e_vec = np.zeros(T)
            e_vec[s_col] = eps
            p_up = _direct_paths(inp, e_vec)
            p_dn = _direct_paths(inp, -e_vec)
            for out_nm in ("C", "B", "A"):
                fd_col = (p_up[out_nm] - p_dn[out_nm]) / (2.0 * eps)
                worst = max(worst, float(np.max(np.abs(J[(out_nm, inp)][:, s_col] - fd_col))))

    return {
        "converged": float(hh.converged),
        "mass_sum": float(hh.D_ss.sum()),
        "max_2asset_j_mit_diff": worst,
    }


# ---------------------------------------------------------------------------
# 3. Financed fiscal HANK Walrasian goods, budget, and asset market clearing
# ---------------------------------------------------------------------------
def _hank_fiscal_walras_clearing() -> dict:
    from puremacro.models.hank_fiscal import solve_hank_fiscal

    inc = {"method": "rouwenhorst", "rho": 0.90, "sigma": 0.16}
    res_bb = solve_hank_fiscal(
        horizon=12,
        n_a=20,
        a_max=150.0,
        n_s=3,
        income_process=inc,
        closure="balanced_budget",
        backend="numpy",
    )
    res_dr = solve_hank_fiscal(
        horizon=12,
        n_a=20,
        a_max=150.0,
        n_s=3,
        income_process=inc,
        closure="debt_rule",
        backend="numpy",
    )
    return {
        "both_converged": float(bool(res_bb.converged and res_dr.converged)),
        "goods_residual": max(
            float(res_bb.goods_market_residual), float(res_dr.goods_market_residual)
        ),
        "gov_budget_residual": max(
            float(res_bb.gov_budget_residual), float(res_dr.gov_budget_residual)
        ),
        "asset_market_residual": max(
            float(res_bb.asset_market_residual), float(res_dr.asset_market_residual)
        ),
    }


# ---------------------------------------------------------------------------
# 4 & 5. Bounded Schur subspace determinacy & projection-rank trap
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _calibrated_two_asset_ss():
    from puremacro.models.hank_two_asset_equilibrium import calibrate_two_asset_equilibrium

    return calibrate_two_asset_equilibrium(n_a=9, n_b=9, backend="numpy")


@lru_cache(maxsize=1)
def _reduced_two_asset_policy():
    from puremacro.models.hank_reduction import solve_hank_reduced_policy

    return solve_hank_reduced_policy(
        _calibrated_two_asset_ss(), distribution_rank=5, marginal_rank=10
    )


def _hank_schur_taylor_determinacy() -> dict:
    from copy import deepcopy

    from puremacro.models import audit_hank_subspace_determinacy
    from puremacro.models.one_asset_hank import calibrate_one_asset_hank

    ss1 = calibrate_one_asset_hank(n_a=18, n_e=2, a_max=90.0)
    rec1 = audit_hank_subspace_determinacy(ss1, distribution_rank=5, marginal_rank=10)

    rec2 = audit_hank_subspace_determinacy(_reduced_two_asset_policy())

    ss2_passive = deepcopy(_calibrated_two_asset_ss())
    ss2_passive.calibration["phi"] = 0.80
    rec_ind = audit_hank_subspace_determinacy(ss2_passive, distribution_rank=5, marginal_rank=10)

    max_subspace_res = max(
        float(rec1.evidence["stable_subspace_residual"]),
        float(rec2.evidence["stable_subspace_residual"]),
        float(rec_ind.evidence["stable_subspace_residual"]),
    )
    return {
        "active_1a_pass": float(rec1.is_pass),
        "active_2a_pass": float(rec2.is_pass),
        "active_free_dirs": float(
            rec1.evidence["free_directions"] + rec2.evidence["free_directions"]
        ),
        "passive_2a_pass": float(rec_ind.is_pass),
        "passive_has_free_dir": float(rec_ind.evidence["free_directions"] >= 1),
        "subspace_residual": max_subspace_res,
    }


def _hank_schur_projection_rank_detection() -> dict:
    from scipy.linalg import block_diag

    from puremacro.models import audit_hank_subspace_determinacy
    from puremacro.models.hank_reduction import solve_hank_reduced_policy

    # (a) Blanchard-Kahn root-count trap: n_stable == n_predetermined == 2,
    #     but predetermined state #2 has unstable root 1.4 while control #3 has
    #     stable root 0.5 -> initial projection rank is 1, leaving 1 free direction.
    L0_trap = np.diag([0.6, 1.4, 0.5])
    L1_trap = np.eye(3)
    rec_trap = audit_hank_subspace_determinacy((L0_trap, L1_trap, 2, ("Y",)))

    # (b) Reduced 2-asset HANK pencil augmented with a 2D unanchored sunspot block
    #     coupled into aggregate controls -> detects exact 2 free stable directions.
    pol = _reduced_two_asset_policy()
    ns = len(pol.transition)
    L0_base = -pol._F0
    L1_base = pol._F1
    dim_base = L0_base.shape[0]
    S_block = np.array([[0.72, -0.15], [0.15, 0.72]])
    L0_aug = block_diag(L0_base, S_block)
    L1_aug = block_diag(L1_base, np.eye(2))
    L0_aug[dim_base - 2, dim_base:] = [0.25, -0.10]
    L0_aug[dim_base - 1, dim_base:] = [0.10, 0.30]
    rec_aug = audit_hank_subspace_determinacy(
        (L0_aug, L1_aug, ns, ("pi", "w", "Y", "q", "s1", "s2")), max_dim=1000
    )

    return {
        "trap_pass": float(rec_trap.is_pass),
        "trap_n_stable": float(rec_trap.evidence["n_stable"]),
        "trap_initial_rank": float(rec_trap.evidence["initial_rank"]),
        "trap_free_directions": float(rec_trap.evidence["free_directions"]),
        "aug_pass": float(rec_aug.is_pass),
        "aug_free_directions": float(rec_aug.evidence["free_directions"]),
    }


CASES: list[ValidationCase] = [
    ValidationCase(
        id="hank.fake_news_1asset_vs_mit_transition",
        subsystem="hank",
        title="Multi-state 1-asset Fake-News Jacobians match nonlinear MIT transition derivatives",
        title_es="Los jacobianos Fake-News de 1 activo y múltiples estados coinciden con las derivadas de transición MIT no lineal",
        mechanism=Mechanism.INTERNAL,
        compute=_hank_1asset_fakenews_vs_mit,
        reference=lambda: {
            "mass_sum": 1.0,
            "abrs_recursion_err": 0.0,
            "max_jw_mit_diff": 0.0,
            "max_jr_mit_diff": 0.0,
        },
        tol=Tol.NUMERIC,
        citation=(
            "Auclert, A., Bardoczy, B., Rognlie, M., and Straub, L. (2021), 'Using the "
            "Sequence-Space Jacobian to Solve and Estimate Heterogeneous-Agent Models', "
            "Econometrica 89(5), 2375-2408, Proposition 1: the Fake-News recursion "
            "J_{t,s} = J_{t-1,s-1} + F_{t,s} recovers the exact Frechet derivative of "
            "the nonlinear incomplete-markets household transition operator."
        ),
    ),
    ValidationCase(
        id="hank.fake_news_2asset_vs_mit_transition",
        subsystem="hank",
        title="Multi-state 2-asset Fake-News Jacobians match centered 2D EGM + lottery perturbations",
        title_es="Los jacobianos Fake-News de 2 activos coinciden con perturbaciones centradas 2D EGM y lotería",
        mechanism=Mechanism.INTERNAL,
        compute=_hank_2asset_fakenews_vs_mit,
        reference=lambda: {
            "converged": 1.0,
            "mass_sum": 1.0,
            "max_2asset_j_mit_diff": 0.0,
        },
        tol=Tol.NUMERIC,
        citation=(
            "Kaplan, G., Moll, B., and Violante, G. L. (2018), 'Monetary Policy According "
            "to HANK', AER 108(3), 697-743; Auclert et al. (2021), Econometrica 89(5): "
            "sequence-space Jacobians of liquid/illiquid portfolio policies (C, B, A) with "
            "respect to (r_b, r_a, z) match direct nonlinear 2D EGM transition perturbations."
        ),
    ),
    ValidationCase(
        id="hank.fiscal_walras_law_clearing",
        subsystem="hank",
        title="Multi-state financed fiscal HANK clears goods, government budget, and asset markets via Walras's Law",
        title_es="El modelo HANK fiscal financiado cumple la ley de Walras en bienes, presupuesto público y activos",
        mechanism=Mechanism.INTERNAL,
        compute=_hank_fiscal_walras_clearing,
        reference=lambda: {
            "both_converged": 1.0,
            "goods_residual": 0.0,
            "gov_budget_residual": 0.0,
            "asset_market_residual": 0.0,
        },
        tol=Tol.TIGHT,
        citation=(
            "Auclert, A., Rognlie, M., and Straub, L. (2024), 'The Intertemporal Keynesian "
            "Cross', JPE 132(12), 4068-4121: summing household budget constraints with the "
            "government flow budget gives (Y_t - C_t - G_t) = (A_t - B_t) - (1+r_t)(A_{t-1} - B_{t-1}), "
            "so balanced-budget and debt-rule closures clear goods and bond markets jointly."
        ),
    ),
    ValidationCase(
        id="hank.schur_determinacy_active_vs_passive_taylor",
        subsystem="hank",
        title="Schur subspace determinacy gate distinguishes active vs passive Taylor rules in 1- and 2-asset HANK",
        title_es="La auditoría de determinancia de Schur distingue reglas de Taylor activas y pasivas en HANK de 1 y 2 activos",
        mechanism=Mechanism.ANALYTICAL,
        compute=_hank_schur_taylor_determinacy,
        reference=lambda: {
            "active_1a_pass": 1.0,
            "active_2a_pass": 1.0,
            "active_free_dirs": 0.0,
            "passive_2a_pass": 0.0,
            "passive_has_free_dir": 1.0,
            "subspace_residual": 0.0,
        },
        tol=Tol.TIGHT,
        citation=(
            "Achdou, Y., Han, J., Lasry, J.-M., Lions, P.-L., and Moll, B. (2022), REStud "
            "89(1); Klein, P. (2000), JEDC 24, 1405-1423; Reiter, M. (2009), JEDC 33(3), "
            "649-665: local determinacy of reduced HANK equilibria holds under an active "
            "monetary rule (phi_pi > 1) and fails with free stable sunspot directions when "
            "phi_pi < 1."
        ),
    ),
    ValidationCase(
        id="hank.schur_determinacy_projection_rank_trap",
        subsystem="hank",
        title="Schur determinacy audit detects initial-state projection rank deficiency and exact sunspot dimension",
        title_es="La auditoría de Schur detecta deficiencia de rango en la proyección inicial y dimensión exacta de manchas solares",
        mechanism=Mechanism.ANALYTICAL,
        compute=_hank_schur_projection_rank_detection,
        reference=lambda: {
            "trap_pass": 0.0,
            "trap_n_stable": 2.0,
            "trap_initial_rank": 1.0,
            "trap_free_directions": 1.0,
            "aug_pass": 0.0,
            "aug_free_directions": 2.0,
        },
        tol=Tol.EXACT,
        citation=(
            "Sims, C. A. (2002), 'Solving Linear Rational Expectations Models', Comp. Econ. "
            "20, 1-20; Klein, P. (2000), JEDC 24, 1405-1423: uniqueness requires not merely "
            "n_stable == n_predetermined, but full rank of the stable generalized Schur "
            "subspace projected onto predetermined initial states."
        ),
    ),
]

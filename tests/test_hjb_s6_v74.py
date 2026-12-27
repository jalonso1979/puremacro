"""Initiative S6 (v7.4.0) Tests: Continuous-Time HJB MIT Transitions, Sparse Resolvent
Continuous-Time Fake-News Sequence-Space Jacobians (HetBlock Bridge), and
Two-Asset Kaplan-Moll-Violante Achdou HJB/KFE Engine + Declarative 2-State dp._hjb.
"""
from __future__ import annotations

from collections.abc import Mapping
import sys

import numpy as np
import pytest

from puremacro import dp
from puremacro.core.results import TabularResultProtocol
from puremacro.dp import ModelSpecError
from puremacro.dsge.ssj_dag import BlockDAG, HetBlock, SimpleBlock
from puremacro.models.hank_sequence_space import (
    _asset_grid,
    fake_news_algorithm,
    solve_hank_sequence_space,
)
from puremacro.solvers.diagnostics import SolverDiagnosticRecord
from puremacro.vfi import (
    HJBSequenceJacobianResult,
    HJBTransitionResult,
    TwoAssetHJBSolution,
    hjb_sequence_jacobian,
    solve_aiyagari_continuous_hjb,
    solve_hjb_achdou,
    solve_hjb_transition,
    solve_two_asset_hjb_achdou,
    solve_two_asset_kfe_achdou,
)


def test_s6_pyodide_import_hygiene_and_exports():
    """Verify new S6 HJB exports respect PEP 562 lazy loading and Pyodide 4-package core."""
    assert callable(solve_hjb_transition)
    assert callable(hjb_sequence_jacobian)
    assert callable(solve_two_asset_hjb_achdou)
    assert callable(solve_two_asset_kfe_achdou)
    assert hasattr(HetBlock, "from_hjb")
    for mod_name in ("numba", "torch", "jax"):
        assert mod_name not in sys.modules or sys.modules[mod_name] is not None


def test_hjb_transition_pe_aiyagari_and_huggett_mass_conservation_and_clearing():
    """Verify solve_hjb_transition achieves < 1e-10 mass conservation & GE market clearing at every t."""
    # 1. Stationary invariance & partial-equilibrium MIT shock
    ss = solve_hjb_achdou(r_rate=0.025, w_rate=1.0, rho_val=0.05, gamma_r=2.0, Na=70, tol=1e-10)
    tr_zero = solve_hjb_transition(ss, ss, T=30, dt=0.25, mode="partial_equilibrium")
    assert isinstance(tr_zero, HJBTransitionResult)
    assert isinstance(tr_zero, TabularResultProtocol)
    assert tr_zero.converged
    assert tr_zero.max_mass_residual < 1e-12
    assert ss.g_dist is not None
    np.testing.assert_allclose(tr_zero.V_path[0], ss.V, atol=1e-9)
    np.testing.assert_allclose(tr_zero.g_path[-1], ss.g_dist, atol=1e-8)

    # 2. General-equilibrium continuous-time Aiyagari MIT productivity shock Z_t
    ge_ss = solve_aiyagari_continuous_hjb(
        alpha=0.33, delta=0.05, rho_val=0.05, gamma_r=2.0, Na=60, a_max=28.0, tol_ge=1e-10, tol_hjb=1e-10
    )
    assert ge_ss.converged
    T_aiy = 60
    dt_aiy = 0.5
    Z_shock = 1.0 + 0.03 * np.exp(-0.15 * np.arange(T_aiy) * dt_aiy)

    tr_aiy = solve_hjb_transition(
        ge_ss,
        ge_ss,
        T=T_aiy,
        dt=dt_aiy,
        mode="aiyagari",
        alpha=0.33,
        delta=0.05,
        exogenous_paths={"Z": Z_shock},
        tol=1e-10,
    )
    assert tr_aiy.converged
    assert tr_aiy.max_mass_residual < 1e-10
    assert tr_aiy.max_market_residual < 1e-10
    assert np.all(tr_aiy.g_path >= 0.0)
    # Positive TFP MIT shock raises wage and output on impact
    assert tr_aiy.paths["Y"].iloc[0] > ge_ss.Y_star
    assert tr_aiy.paths["w"].iloc[0] > ge_ss.w_star
    diag_aiy = tr_aiy.diagnostics_record()
    assert isinstance(diag_aiy, SolverDiagnosticRecord)
    assert diag_aiy.overall_status == "PASS"

    # 3. General-equilibrium continuous-time Huggett bond-market clearing transition
    Az_hug = np.array([[-0.5, 0.5], [0.5, -0.5]])
    a_hug = np.linspace(-0.5, 6.0, 80)
    e_hug = np.array([0.7, 1.3])
    # Find stationary r* where B = 0.5 via dp.Model HJB first
    m_hug = dp.Model("huggett_ss")
    m_hug.parameters(rho=0.05, gamma=2.0, B_bar=0.5)
    m_hug.prices(r=(-0.02, 0.046))
    m_hug.exogenous("e", dp.Jump(e_hug, Az_hug))
    m_hug.state("a", a_hug)
    m_hug.control("c")
    m_hug.drift("a", "r*a + e - c")
    m_hug.reward("crra(c, gamma)")
    m_hug.aggregate(B="a")
    m_hug.clear("B - B_bar")
    sol_hug = m_hug.solve(xtol=1e-11, tol=1e-10)
    r_hug_ss = sol_hug.prices["r"]
    ss_hug = solve_hjb_achdou(
        r_rate=r_hug_ss, w_rate=1.0, rho_val=0.05, gamma_r=2.0, a_grid=a_hug, e_grid=e_hug, A_z=Az_hug, tol=1e-10
    )

    T_hug = 45
    dt_hug = 0.25
    # Temporary aggregate income / wage MIT shock in zero-excess-bond Huggett economy
    w_mit = 1.0 + 0.02 * np.exp(-0.25 * np.arange(T_hug) * dt_hug)
    tr_hug = solve_hjb_transition(
        ss_hug,
        ss_hug,
        T=T_hug,
        dt=dt_hug,
        mode="huggett",
        bond_supply=0.5,
        exogenous_paths={"w": w_mit},
        A_z=Az_hug,
        tol=1e-10,
    )
    assert tr_hug.converged
    assert tr_hug.max_mass_residual < 1e-10
    assert tr_hug.max_market_residual < 1e-10
    # Transitory high income increases desired saving => real interest rate falls on impact to clear fixed bond supply!
    assert tr_hug.paths["r"].iloc[0] < r_hug_ss
    assert tr_hug.diagnostics_record().overall_status == "PASS"


def test_hjb_sequence_jacobian_exact_tangent_and_discrete_fake_news_parity():
    """Verify sparse-resolvent hjb_sequence_jacobian matches nonlinear FD (< 1e-5)
    and discrete-time fake_news_algorithm IRFs (< 1e-3), and plugs into BlockDAG.
    """
    # 1. Exact derivative parity vs nonlinear solve_hjb_transition across (r, w, tau, transfer)
    Az = np.array([[-0.25, 0.25], [0.25, -0.25]])
    a_g = _asset_grid(100, 30.0)
    ss = solve_hjb_achdou(
        r_rate=0.02, w_rate=1.0, rho_val=0.045, gamma_r=1.5, a_grid=a_g, e_grid=np.array([0.6, 1.4]), A_z=Az, tol=1e-11
    )
    T = 24
    dt = 0.25
    ssj = hjb_sequence_jacobian(
        ss, T=T, dt=dt, inputs=("r", "w", "tau", "transfer"), outputs=("C", "A", "A_end", "S"), A_z=Az
    )
    assert isinstance(ssj, HJBSequenceJacobianResult)
    assert isinstance(ssj, Mapping)
    assert isinstance(ssj, TabularResultProtocol)
    assert ssj.diagnostics_record().overall_status == "PASS"
    # Beginning-of-step stock A is predetermined at t = 0
    np.testing.assert_allclose(ssj["A"]["w"][0, :], 0.0, atol=1e-14)
    np.testing.assert_allclose(ssj["A"]["r"][0, :], 0.0, atol=1e-14)

    for inp_name, base_val in (("w", 1.0), ("r", 0.02), ("transfer", 0.0)):
        dx = 1e-5 * (0.78 ** np.arange(T))
        up = solve_hjb_transition(
            ss, ss, T=T, dt=dt, mode="partial_equilibrium", exogenous_paths={inp_name: base_val + dx}, A_z=Az
        )
        dn = solve_hjb_transition(
            ss, ss, T=T, dt=dt, mode="partial_equilibrium", exogenous_paths={inp_name: base_val - dx}, A_z=Az
        )
        for out_col in ("C", "A", "A_end", "S"):
            fd_resp = 0.5 * (up.paths[out_col].to_numpy() - dn.paths[out_col].to_numpy())
            lin_resp = ssj[out_col][inp_name] @ dx
            rel_err = float(np.linalg.norm(fd_resp - lin_resp) / max(np.linalg.norm(fd_resp), 1e-12))
            assert rel_err < 1e-5, f"({out_col}, {inp_name}) rel_err {rel_err:.2e} exceeded 1e-5"

    # 2. < 1e-3 IRF parity with discrete-time fake_news_algorithm at matched quarterly calibration
    beta_q = 0.985
    r_q = 0.01
    rho_q = -float(np.log(beta_q))
    # Exact CTMC matrix logarithm of [[0.9, 0.1], [0.1, 0.9]] (second eigenvalue 0.8)
    lam_q = -0.5 * float(np.log(0.8))
    Az_q = np.array([[-lam_q, lam_q], [lam_q, -lam_q]])
    a_q = _asset_grid(200, 50.0)

    ss_disc = solve_hank_sequence_space(T=40, beta=beta_q, r_ss=r_q, gamma=1.0, n_a=200, a_max=50.0)
    fn_disc_w = fake_news_algorithm(40, ss_model=ss_disc, shock_input="w")

    ss_ct = solve_hjb_achdou(
        r_rate=r_q,
        w_rate=1.0 - r_q * ss_disc.government_debt,
        rho_val=rho_q,
        gamma_r=1.0,
        a_grid=a_q,
        e_grid=np.array([0.5, 1.5]),
        A_z=Az_q,
        tol=1e-11,
    )
    # A small change in V alone can hide a spurious flat segment on the
    # geometric grid. Check monotonicity and the discrete Bellman equation.
    assert ss_ct.converged
    assert np.all(np.diff(ss_ct.V, axis=0) > 0.0)
    v_ct = ss_ct.V.ravel(order="F")
    residual = rho_q * v_ct - np.log(ss_ct.c_policy).ravel(order="F") - ss_ct.A_generator @ v_ct
    np.testing.assert_allclose(residual, 0.0, atol=1e-8)
    J_ct = hjb_sequence_jacobian(ss_ct, T=40, dt=1.0, substeps=8, inputs=("w", "r"), outputs=("C", "A"), A_z=Az_q)
    shock_w = 0.01 * (0.7 ** np.arange(40))
    irf_disc = fn_disc_w.jacobian @ shock_w
    irf_ct = J_ct["C"]["w"] @ shock_w
    max_irf_diff = float(np.max(np.abs(irf_disc - irf_ct)))
    assert max_irf_diff < 1e-3, f"Discrete vs continuous Fake-News IRF diff {max_irf_diff:.3e} >= 1e-3"

    # 3. Direct HetBlock.from_hjb integration inside dsge.ssj_dag.BlockDAG (linear IRF + nonlinear transition)
    het_hjb = HetBlock.from_hjb(
        ss_ct,
        name="ct_hank_hh",
        inputs=("r", "w"),
        outputs=("C", "A"),
        dt=1.0,
        substeps=1,
        A_z=Az_q,
    )
    assert het_hjb.steady_state is not None
    C_ss = het_hjb.steady_state["C"]
    w_ss = het_hjb.steady_state["w"]

    # Simple NK / goods-market DAG around the continuous-time HJB household block:
    # Firms: w_t = w_ss * (Y_t / C_ss), monetary policy: r_t = r_q + phi_y * (Y_t - C_ss) + eps_m_t, clearing: C_t - Y_t = 0
    firm_policy = SimpleBlock(
        "firm_policy",
        inputs=("Y", "eps_m"),
        outputs=("w", "r"),
        fn=lambda v, p: {
            "w": p["w_ss"] * (v["Y"] / p["C_ss"]),
            "r": p["r_ss"] + p["phi_y"] * (v["Y"] - p["C_ss"]) + v["eps_m"],
        },
    )
    goods_mkt = SimpleBlock(
        "goods_mkt",
        inputs=("C", "Y"),
        outputs=("goods_res",),
        fn=lambda v, p: {"goods_res": v["C"] - v["Y"]},
    )
    dag = BlockDAG(
        blocks=[firm_policy, het_hjb, goods_mkt],
        unknowns=("Y",),
        exogenous=("eps_m",),
        targets=("goods_res",),
    )
    ss_dag = {"Y": C_ss, "C": C_ss, "A": het_hjb.steady_state["A"], "w": w_ss, "r": r_q, "eps_m": 0.0, "goods_res": 0.0}
    p_dag = {"C_ss": C_ss, "w_ss": w_ss, "r_ss": r_q, "phi_y": 0.25}

    eps_m = -0.002 * (0.65 ** np.arange(30))
    irf_dag = dag.impulse_responses(ss_dag, p_dag, {"eps_m": eps_m}, T=30)
    assert irf_dag.converged
    # Expansionary monetary rate cut raises output and consumption on impact
    assert irf_dag.paths["Y"].iloc[0] > 0.0
    assert irf_dag.paths["C"].iloc[0] > 0.0

    nl_dag = dag.solve_nonlinear_transition(ss_dag, p_dag, {"eps_m": eps_m}, T=30, tol=1e-10)
    assert nl_dag.converged
    assert nl_dag.residual_norm < 1e-10
    np.testing.assert_allclose(
        nl_dag.paths["C"].to_numpy() - C_ss,
        irf_dag.paths["C"].to_numpy(),
        rtol=5e-2,
        atol=1e-4,
    )


def test_two_asset_hjb_achdou_m_matrix_kfe_and_kmv_hand_to_mouth_properties():
    """Verify solve_two_asset_hjb_achdou M-matrix properties, 2D KFE conservation, and KMV HtM comparative statics."""
    Az = np.array([[-0.25, 0.25], [0.20, -0.20]])
    sol = solve_two_asset_hjb_achdou(
        r_b=0.01,
        r_a=0.045,
        w_rate=1.0,
        rho_val=0.055,
        gamma_r=2.0,
        Nb=28,
        Na=28,
        b_min=0.0,
        b_max=12.0,
        a_min=0.0,
        a_max=35.0,
        e_grid=np.array([0.35, 1.45]),
        A_z=Az,
        chi_0=0.015,
        chi_1=1.2,
        chi_2=2.0,
        a_bar=0.5,
        tol=1e-9,
    )
    assert isinstance(sol, TwoAssetHJBSolution)
    assert isinstance(sol, Mapping)
    assert isinstance(sol, TabularResultProtocol)
    assert sol.converged
    assert sol.n_iter <= 30
    assert sol.g_dist is not None and sol.mass_dist is not None and sol.A_generator is not None

    # 1. Sparse CSC M-matrix generator invariants:
    #    - Strictly non-negative off-diagonals
    #    - Zero row sums ||A @ 1||_inf < 1e-13
    #    - Adjoint KFE stationarity ||A^T pi||_inf < 1e-11
    A = sol.A_generator
    assert A.format == "csc"
    coo = A.tocoo()
    off_vals = coo.data[coo.row != coo.col]
    assert np.all(off_vals >= -1e-15), "Generator A violated M-matrix non-negative off-diagonal property!"
    row_sums = np.asarray(A @ np.ones(A.shape[0])).ravel()
    assert float(np.max(np.abs(row_sums))) < 1e-13

    pi_vec = sol.mass_dist.ravel(order="F")
    assert np.all(sol.g_dist >= 0.0)
    assert sol.mass_residual < 1e-12
    assert abs(float(np.sum(pi_vec)) - 1.0) < 1e-12
    assert float(np.max(np.abs(A.T @ pi_vec))) < 1e-11

    # Direct solve_two_asset_kfe_achdou agrees bit-identically
    g_dir, m_res = solve_two_asset_kfe_achdou(A, sol.b_grid, sol.a_grid, sol.e_grid, return_residual=True)
    assert m_res < 1e-12
    np.testing.assert_allclose(g_dir, sol.g_dist, atol=1e-14)

    # 2. Kaplan-Moll-Violante (2018) hand-to-mouth properties:
    #    Both poor-HtM (b ~ 0, a ~ 0) and wealthy-HtM (b ~ 0, a > 0) carry strictly positive mass!
    assert sol.htm_shares["poor_htm_share"] > 0.005
    assert sol.htm_shares["wealthy_htm_share"] > 0.01
    assert sol.htm_shares["mean_illiquid"] > sol.htm_shares["mean_liquid"]

    # Comparative statics (Kaplan-Moll-Violante 2018):
    # Raising the linear proportional kink cost chi_0 (from 0 to 0.30, holding chi_1 fixed)
    # strictly expands the zero-deposit inaction band {|d| < 1e-8} and dampens liquid-rich deposits.
    sol_no_kink = solve_two_asset_hjb_achdou(
        r_b=0.01,
        r_a=0.045,
        w_rate=1.0,
        rho_val=0.055,
        gamma_r=2.0,
        b_grid=sol.b_grid,
        a_grid=sol.a_grid,
        e_grid=sol.e_grid,
        A_z=Az,
        chi_0=0.0,
        chi_1=1.2,
        chi_2=2.0,
        a_bar=0.5,
        tol=1e-9,
    )
    sol_high_kink = solve_two_asset_hjb_achdou(
        r_b=0.01,
        r_a=0.045,
        w_rate=1.0,
        rho_val=0.055,
        gamma_r=2.0,
        b_grid=sol.b_grid,
        a_grid=sol.a_grid,
        e_grid=sol.e_grid,
        A_z=Az,
        chi_0=0.30,
        chi_1=1.2,
        chi_2=2.0,
        a_bar=0.5,
        tol=1e-9,
    )
    assert sol_no_kink.converged and sol_high_kink.converged
    assert sol_no_kink.mass_dist is not None and sol_high_kink.mass_dist is not None
    inaction_grid_low = float(np.mean(np.abs(sol_no_kink.d_policy) < 1e-8))
    inaction_grid_high = float(np.mean(np.abs(sol_high_kink.d_policy) < 1e-8))
    assert inaction_grid_high > inaction_grid_low
    inaction_mass_low = float(np.sum(sol_no_kink.mass_dist * (np.abs(sol_no_kink.d_policy) < 1e-8)))
    inaction_mass_high = float(np.sum(sol_high_kink.mass_dist * (np.abs(sol_high_kink.d_policy) < 1e-8)))
    assert inaction_mass_high > inaction_mass_low
    assert float(sol_high_kink.d_policy[-1, 0, 1]) < float(sol_no_kink.d_policy[-1, 0, 1])

    # Export Parity Quintet & diagnostics_record
    assert not sol.summary().empty
    assert len(sol.to_frame()) == 28 * 28 * 2
    assert "consumption_c" in sol.to_markdown()
    assert "wealthy_htm_share" in sol.summary().to_string()
    assert sol.diagnostics_record().overall_status == "PASS"


def test_declarative_dp_hjb_two_state_two_control_and_vector_ge():
    """Verify dp._hjb compiles 2-state/2-control drift models in either state order and solves 2-price HJB GE."""
    Az = np.array([[-0.2, 0.2], [0.2, -0.2]])
    b_g = np.linspace(0.0, 10.0, 22) ** 1.3
    a_g = np.linspace(0.0, 25.0, 20) ** 1.4

    ref = solve_two_asset_hjb_achdou(
        r_b=0.012,
        r_a=0.042,
        w_rate=1.0,
        rho_val=0.055,
        gamma_r=2.0,
        b_grid=b_g,
        a_grid=a_g,
        e_grid=np.array([0.4, 1.4]),
        A_z=Az,
        chi_0=0.01,
        chi_1=1.5,
        chi_2=2.0,
        a_bar=0.5,
        tol=1e-9,
    )

    def make_dp_2a(reverse_states: bool = False) -> dp.Model:
        m = dp.Model("kmv_declarative_hjb")
        m.parameters(rho=0.055, gamma=2.0, r_b=0.012, r_a=0.042, w=1.0, chi_0=0.01, chi_1=1.5, chi_2=2.0, a_bar=0.5)
        m.exogenous("e", dp.Jump([0.4, 1.4], Az))
        if reverse_states:
            m.state("a", a_g)
            m.state("b", b_g)
        else:
            m.state("b", b_g)
            m.state("a", a_g)
        m.control("c", "d")
        m.local("chi = chi_0*abs(d) + (chi_1/chi_2)*(a + a_bar)*(abs(d)/(a + a_bar))^chi_2")
        m.drift("b", "r_b*b + w*e - c - d - chi")
        m.drift("a", "r_a*a + d")
        m.reward("crra(c, gamma)")
        m.discount_rate("rho")
        m.aggregate(B="b", A="a", C="c", D="d")
        return m

    sol_ba = make_dp_2a(reverse_states=False).solve(tol=1e-9)
    assert sol_ba.method == "hjb"
    assert sol_ba.V.shape == (22, 20, 2)
    np.testing.assert_allclose(sol_ba.policy("c"), ref.c_policy, atol=1e-8)
    np.testing.assert_allclose(sol_ba.policy("d"), ref.d_policy, atol=1e-7)
    assert sol_ba.aggregates["B"] == pytest.approx(ref.htm_shares["mean_liquid"], rel=1e-8, abs=1e-8)
    assert sol_ba.aggregates["A"] == pytest.approx(ref.htm_shares["mean_illiquid"], rel=1e-8, abs=1e-8)

    # Reversed state declaration ("a", "b") transposes arrays cleanly and matches every aggregate & Lorenz statistic!
    sol_ab = make_dp_2a(reverse_states=True).solve(tol=1e-9)
    assert sol_ab.V.shape == (20, 22, 2)
    assert sol_ab.aggregates["B"] == pytest.approx(sol_ba.aggregates["B"], abs=1e-11)
    assert sol_ab.aggregates["A"] == pytest.approx(sol_ba.aggregates["A"], abs=1e-11)
    assert sol_ab.gini("a") == pytest.approx(sol_ba.gini("a"), abs=1e-11)
    assert sol_ab.to_microframe().data["weight"].sum() == pytest.approx(1.0, abs=1e-12)

    # Declarative 2-price continuous-time HJB general equilibrium (clearing bond market B and capital/tax budget)
    m_ge = dp.Model("ct_vector_ge")
    m_ge.parameters(rho=0.05, gamma=2.0, alpha=0.33, delta=0.05, tr_bar=0.08)
    m_ge.prices(r=(0.005, 0.046), tau=(0.01, 0.40))
    m_ge.exogenous("e", dp.Jump([0.4, 1.4], Az))
    m_ge.state("a", np.linspace(0.0, 25.0, 70))
    m_ge.local("w = (1 - alpha)*(alpha/(r + delta))^(alpha/(1 - alpha))")
    m_ge.control("c")
    m_ge.drift("a", "r*a + (1 - tau)*w*e + tr_bar - c")
    m_ge.reward("crra(c, gamma)")
    m_ge.aggregate(K="a", L="e", TAX="tau*w*e")
    m_ge.clear("K - L*(alpha/(r + delta))^(1/(1 - alpha))", "TAX - tr_bar")
    sol_ge = m_ge.solve(xtol=1e-10, tol=1e-9)
    assert sol_ge.equilibrium.converged
    assert sol_ge.equilibrium.residual < 1e-8
    assert abs(sol_ge.aggregates["TAX"] - 0.08) < 1e-8

    # Invalid 2-state HJB with only 1 control raises ModelSpecError
    m_bad = dp.Model("bad_2a_hjb").parameters(rho=0.05).state("b", b_g).state("a", a_g)
    m_bad.control("c").drift("b", "0.01*b - c").drift("a", "0.03*a").reward("log(c)")
    with pytest.raises(ModelSpecError, match="two controls"):
        m_bad.solve()

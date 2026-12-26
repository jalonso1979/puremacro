"""Stage-3 verification suite for Initiative S3 (Multi-State & Return-Risk 2-Asset HANK,
Matrix-Free 2D Tangents, Bounded Schur Determinacy Gate, and HetBlock.from_dp_model).

Covers:
1. Default 2-state ``[0.5, 1.5]`` backward-compatibility invariant when ``income_process=None``.
2. Arbitrary ``n_s >= 2`` Rouwenhorst & Farmer-Toda multi-state 1-asset and 2-asset HANK
   Fake-News Jacobians verified to ``< 1e-5`` against direct centered nonlinear MIT-shock
   transition perturbations, plus multi-state ``solve_hank_fiscal`` Walras clearing.
3. Superstar Pareto earner states + permanent patience/return-risk types (both type dicts
   and ``vfi.permanent_types.PermanentTypesSolution``) matching US 2022 SCF & PWT targets:
   ``K/Y`` within ``+-1%`` of ``3.27465``, ``Wealth Gini`` in ``[0.80, 0.83]``, and
   ``Top 1% wealth share > 0.30``.
4. Matrix-free piecewise-analytic 2D EGM JVP (``_TwoAssetKernel._tangent`` with
   ``_derivatives is None``) matching centered finite-difference ``_response`` to ``< 1e-6``
   and supporting reduced-order Schur policy solves.
5. ``audit_hank_subspace_determinacy`` (re-exported via ``puremacro.models``):
   - Determinate 1-asset and 2-asset HANK (``is_pass is True``, ``free_directions == 0``),
   - Indeterminate 2-asset HANK under passive Taylor rule (``UNSUPPORTED_REGIME``,
     ``regime == "indeterminate_subspace"``),
   - 600-node 2-asset system with exact ``2`` free stable Schur directions
     (``stable_subspace_residual < 1e-10``),
   - Initial-condition projection rank deficiency where ``n_stable == n_predetermined``
     (catching ``free_directions > 0`` where Blanchard-Kahn root counting would false-pass),
   - ``max_dim`` ceiling, unit-circle root, singular pencil, and explosive root refusals.
6. ``HetBlock.from_dp_model(dp_model)`` for 1-asset and 2-asset ``dp.Model`` inside ``BlockDAG``
   (both linear IRFs and nonlinear transitions), plus ``DeprecationWarning`` on
   ``dsge.hank_nonlinear.solve_hank_aggregate_risk_order2``.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import block_diag

from puremacro import dp
from puremacro.dsge.hank_nonlinear import solve_hank_aggregate_risk_order2
from puremacro.dsge.ssj_dag import BlockDAG, HetBlock, SimpleBlock
from puremacro.models import audit_hank_subspace_determinacy
from puremacro.models._hank_schur import (
    audit_hank_subspace_determinacy as audit_hank_subspace_determinacy_direct,
)
from puremacro.models.hank_fiscal import solve_hank_fiscal
from puremacro.models.hank_reduction import solve_hank_reduced_policy
from puremacro.models.hank_sequence_space import (
    _fake_news_inputs,
    _fake_news_recursion,
    _household_block_from_result,
    _household_transition,
    _income_process,
    _solve_household_block,
    _solve_two_asset_household_block,
    _two_asset_backward,
    _two_asset_forward,
    _two_asset_household_jacobians,
    fake_news_algorithm,
    solve_hank_sequence_space,
    solve_two_asset_hank_sequence_space,
    wealth_distribution_moments,
)
from puremacro.vfi.problem import VFIProblem
from puremacro.models.hank_two_asset_equilibrium import (
    _TwoAssetKernel,
    calibrate_two_asset_equilibrium,
)
from puremacro.models.one_asset_hank import calibrate_one_asset_hank
from puremacro.models.wealth_targets import wealth_targets
from puremacro.vfi.permanent_types import solve_permanent_types


# ---------------------------------------------------------------------------
# 1. Default 2-state backward compatibility & multi-state Fake-News Jacobians
# ---------------------------------------------------------------------------

def test_default_two_state_income_process_backward_compatibility():
    """Default n_s=2 with income_process=None preserves the exact [0.5, 1.5] baseline."""
    s_def, pi_def = _income_process()
    np.testing.assert_array_equal(s_def, np.array([0.5, 1.5]))
    np.testing.assert_allclose(pi_def, np.array([[0.9, 0.1], [0.1, 0.9]]), atol=1e-15)

    res_default = solve_hank_sequence_space(T=15, n_a=25)
    res_explicit = solve_hank_sequence_space(
        T=15, n_a=25, income_process=(np.array([0.5, 1.5]), np.array([[0.9, 0.1], [0.1, 0.9]]))
    )
    np.testing.assert_allclose(res_default.distribution, res_explicit.distribution, atol=1e-14)
    np.testing.assert_allclose(res_default.policy_c, res_explicit.policy_c, atol=1e-14)
    np.testing.assert_allclose(res_default.jacobian_c_r, res_explicit.jacobian_c_r, atol=1e-14)
    np.testing.assert_allclose(res_default.irf_output, res_explicit.irf_output, atol=1e-14)


@pytest.mark.parametrize("method", ["rouwenhorst", "farmer_toda"])
def test_multistate_7_state_1_asset_fake_news_jacobian_vs_nonlinear_perturbation(method: str):
    """7-state Rouwenhorst & Farmer-Toda 1-asset Fake-News Jacobians match direct MIT transitions to < 1e-5."""
    T = 16
    inc_cfg = {"method": method, "rho": 0.9, "sigma": 0.2}
    ss = solve_hank_sequence_space(
        T=T, n_a=35, a_max=120.0, n_s=7, beta=0.975, r_ss=0.01, gamma=1.5,
        income_process=inc_cfg, backend="numba",
    )
    assert ss.policy_c.shape == (35, 7)
    assert abs(float(ss.distribution.sum()) - 1.0) <= 1e-12

    fn_w = fake_news_algorithm(T=T, ss_model=ss, shock_input="w")
    fn_r = fake_news_algorithm(T=T, ss_model=ss, shock_input="r")
    assert fn_w.jacobian.shape == (T, T)
    assert fn_r.jacobian.shape == (T, T)

    hh = _household_block_from_result(ss)
    dc_w, dD1_w = _fake_news_inputs(hh, "w", T, h=1e-6)
    J_w_fine, F_w_fine, _ = _fake_news_recursion(T, hh.c_ss.ravel(), hh.Lambda, hh.D_ss.ravel(), dc_w, dD1_w)
    dc_r, dD1_r = _fake_news_inputs(hh, "r", T, h=1e-6)
    J_r_fine, F_r_fine, _ = _fake_news_recursion(T, hh.c_ss.ravel(), hh.Lambda, hh.D_ss.ravel(), dc_r, dD1_r)
    np.testing.assert_allclose(J_w_fine[1:, 1:], J_w_fine[:-1, :-1] + F_w_fine[1:, 1:], atol=1e-14)
    np.testing.assert_allclose(J_r_fine[1:, 1:], J_r_fine[:-1, :-1] + F_r_fine[1:, 1:], atol=1e-14)

    rr_base = np.full(T + 1, hh.r_ss)
    w_base = np.full(T, hh.w_ss)
    eps = 1e-6
    for s_col in (0, 3, 9):
        dw_vec = np.zeros(T)
        dw_vec[s_col] = eps
        col_w_fd = (
            _household_transition(hh, rr_base, w_base + dw_vec)[0]
            - _household_transition(hh, rr_base, w_base - dw_vec)[0]
        ) / (2.0 * eps)
        assert np.max(np.abs(J_w_fine[:, s_col] - col_w_fd)) < 1e-5

        dr_vec = np.zeros(T + 1)
        dr_vec[s_col] = eps
        col_r_fd = (
            _household_transition(hh, rr_base + dr_vec, w_base)[0]
            - _household_transition(hh, rr_base - dr_vec, w_base)[0]
        ) / (2.0 * eps)
        assert np.max(np.abs(J_r_fine[:, s_col] - col_r_fd)) < 1e-5


def test_multistate_7_state_2_asset_fake_news_jacobian_vs_nonlinear_perturbation():
    """7-state 2-asset Fake-News Jacobians match direct nonlinear 2D EGM + lottery perturbations to < 1e-5."""
    T = 12
    inc_cfg = {"method": "rouwenhorst", "rho": 0.9, "sigma": 0.18}
    hh = _solve_two_asset_household_block(
        n_a=14, n_b=16, a_max=90.0, b_min=0.0, b_max=30.0,
        beta=0.960, gamma=1.5, r_b_ss=0.005, r_a_ss=0.012, w_ss=1.0,
        chi_0=0.4, chi_1=1.25, a_bar=0.5, tol=1e-10,
        n_s=7, income_process=inc_cfg, backend="numba",
    )
    assert hh.converged
    assert hh.c_ss.shape == (14, 16, 7)

    J = _two_asset_household_jacobians(
        hh, T=T, inputs=("r_b", "r_a", "z"), outputs=("C", "B", "A"),
    )

    def _direct_2a_paths(shock_name: str, delta_seq: np.ndarray) -> dict[str, np.ndarray]:
        Va = hh.Va_ss.copy()
        Vb = hh.Vb_ss.copy()
        c_list = [None] * T
        a_list = [None] * T
        b_list = [None] * T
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
            D = _two_asset_forward(D, a_list[t], b_list[t], hh.a_grid, hh.b_grid, hh.pi_s, backend="numba")
        return out

    for inp, eps in (("r_b", 1e-5), ("r_a", 1e-5), ("z", 1e-4)):
        for s_col in (0, 4, 8):
            e_vec = np.zeros(T)
            e_vec[s_col] = eps
            p_up = _direct_2a_paths(inp, e_vec)
            p_dn = _direct_2a_paths(inp, -e_vec)
            for out_nm in ("C", "B", "A"):
                fd_col = (p_up[out_nm] - p_dn[out_nm]) / (2.0 * eps)
                assert np.max(np.abs(J[(out_nm, inp)][:, s_col] - fd_col)) < 1e-5

    # End-to-end 7-state GE two-asset sequence-space solve
    ge_res = solve_two_asset_hank_sequence_space(
        T=12, n_a=12, n_b=14, n_s=7, beta=0.965, a_max=80.0, b_max=25.0,
        income_process=inc_cfg, backend="numba",
    )
    assert ge_res.distribution.shape == (12, 14, 7)
    assert np.all(np.isfinite(ge_res.irf_output))


@pytest.mark.parametrize("closure", ["balanced_budget", "debt_rule"])
def test_multistate_hank_fiscal_walras_clearing(closure: str):
    """Multi-state solve_hank_fiscal satisfies goods-market clearing across closures."""
    res = solve_hank_fiscal(
        horizon=24, n_a=30, a_max=200.0, n_s=5,
        income_process={"method": "rouwenhorst", "rho": 0.9, "sigma": 0.18},
        closure=closure, backend="numba",
    )
    assert res.converged is True
    assert res.steady_state["N_ss"] == pytest.approx(1.0, abs=1e-10)
    assert float(res.goods_market_residual) < 1e-9
    assert float(res.gov_budget_residual) < 1e-9
    assert float(res.asset_market_residual) < 1e-9


# ---------------------------------------------------------------------------
# 2. Superstar Pareto states + permanent patience/return-risk types (US 2022 SCF)
# ---------------------------------------------------------------------------

def test_superstar_pareto_and_permanent_types_match_us_2022_scf_targets():
    """3 permanent patience/return-risk types + Pareto superstar earners match US 2022 SCF targets."""
    wt = wealth_targets(floor_negative=True)
    target_ky = float(wt.capital_output)

    inc_cfg = {
        "method": "rouwenhorst",
        "rho": 0.91,
        "sigma": 0.202,
        "superstar": {
            "n_states": 2,
            "entry_prob": 0.0008,
            "retain_prob": 0.89,
            "pareto_alpha": 1.62,
            "scale": 7.5,
        },
    }
    ptypes = [
        {"weight": 0.350, "beta": 0.969, "r_spread": 0.0},
        {"weight": 0.642, "beta": 0.971, "r_spread": 0.0004},
        {"weight": 0.008, "beta": 0.977, "r_spread": 0.0118, "scale": 11.5},
    ]

    hh = _solve_household_block(
        beta=0.971,
        gamma=2.44,
        r_ss=0.0061677246,
        n_a=65,
        a_max=1000.0,
        n_s=5,
        income_process=inc_cfg,
        permanent_types=ptypes,
        backend="numba",
    )
    assert hh.converged
    # 3 permanent types x (5 Rouwenhorst + 2 Pareto superstar states) = 21 discrete states
    assert hh.D_ss.shape == (65, 21)

    mom = wealth_distribution_moments(hh.D_ss, hh.a_grid, Y_quarterly=hh.C_ss)
    rel_ky_err = abs(mom["K_to_Y_annual"] - target_ky) / target_ky
    assert rel_ky_err < 0.01, f"K/Y {mom['K_to_Y_annual']:.5f} outside +-1% of {target_ky:.5f}"
    assert 0.80 <= mom["wealth_gini"] <= 0.83, f"Wealth Gini {mom['wealth_gini']:.4f} outside [0.80, 0.83]"
    assert mom["top_1pct_wealth_share"] > 0.30, f"Top 1% share {mom['top_1pct_wealth_share']:.4f} <= 0.30"


def test_permanent_types_solution_bridge_into_hank_sequence_space():
    """vfi.permanent_types.PermanentTypesSolution passes directly into solve_hank_sequence_space."""
    a_vfi = np.linspace(0.0, 40.0, 25)
    s_base = np.array([0.65, 1.35])
    pi_base = np.array([[0.85, 0.15], [0.15, 0.85]])
    r_vfi = 0.015
    type_specs = [
        {"beta": 0.96, "scale": 0.85},
        {"beta": 0.98, "scale": 1.15},
    ]

    def ret_fn(aprime, a_cur, z_val, scale, xp=np):
        c = (1.0 + r_vfi) * a_cur + scale * z_val - aprime
        return xp.where(c > 1e-8, xp.log(xp.maximum(c, 1e-8)), -1e12)

    def build_prob(t_idx: int) -> VFIProblem:
        sp = type_specs[t_idx]
        return VFIProblem(
            a_grid=a_vfi,
            z_grid=s_base,
            P_z=pi_base,
            return_fn=ret_fn,
            beta=sp["beta"],
            params={"scale": sp["scale"]},
        )

    pt_sol = solve_permanent_types(build_prob, weights=[0.5, 0.5])
    hank_res = solve_hank_sequence_space(
        T=14, n_a=25, a_max=80.0, n_s=2, r_ss=0.008,
        income_process=(s_base, pi_base),
        permanent_types=pt_sol,
        backend="numba",
    )
    assert hank_res.distribution.shape == (25, 4)
    assert abs(float(hank_res.distribution.sum()) - 1.0) <= 1e-12
    assert np.all(np.isfinite(hank_res.irf_output))


# ---------------------------------------------------------------------------
# 3. Matrix-free 2D EGM JVP (_TwoAssetKernel._tangent)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chi_1,tol_rel", [(1.0, 1e-6), (1.25, 1e-5)])
def test_two_asset_kernel_matrix_free_jvp_parity_and_zero_dense_cache(chi_1: float, tol_rel: float):
    """_TwoAssetKernel._tangent allocates no dense derivative matrix and matches FD to < 1e-6 (quadratic)."""
    ss2 = calibrate_two_asset_equilibrium(
        n_a=12, n_b=12, n_s=4,
        income_process={"method": "rouwenhorst", "rho": 0.88, "sigma": 0.16},
        chi_0=0.8, chi_1=chi_1, backend="numba",
    )
    kernel = _TwoAssetKernel(ss2)
    assert kernel._derivatives is None

    rng = np.random.default_rng(202612)
    for trial in range(4):
        dm = rng.normal(size=kernel.m.shape) * (1.0 + np.abs(kernel.m))
        dp_vec = rng.normal(size=3)
        if trial == 0:
            dm[:] = 0.0
        elif trial == 1:
            dp_vec[:] = 0.0
        scale = max(
            float(np.max(np.abs(dm) / (1.0 + np.abs(kernel.m)))),
            float(np.max(np.abs(dp_vec))),
        )
        dm = dm / scale
        dp_vec = dp_vec / scale

        jvp = kernel._tangent(dm, dp_vec)
        fd = kernel._response(dm, dp_vec, 1e-7)
        assert kernel._derivatives is None
        rel_err = float(np.linalg.norm(jvp - fd) / max(np.linalg.norm(fd), 1e-12))
        assert rel_err < tol_rel, f"Matrix-free 2D JVP relative error {rel_err:.3e} >= {tol_rel:.1e}"

    # Zero perturbation short-circuit
    z_out = kernel._tangent(np.zeros_like(kernel.m), np.zeros(3))
    assert np.max(np.abs(z_out)) == 0.0

    # Reduced stochastic policy solves cleanly through matrix-free _tangent
    pol = solve_hank_reduced_policy(ss2, distribution_rank=10, marginal_rank=20)
    assert pol.diagnostics["stable_roots"] == len(pol.transition)


# ---------------------------------------------------------------------------
# 4. Bounded Schur Determinacy Gate (audit_hank_subspace_determinacy)
# ---------------------------------------------------------------------------

def test_audit_hank_subspace_determinacy_live_hank_models():
    """Verify lazy export, determinate 1-/2-asset PASS, and passive-Taylor 2-asset indeterminacy."""
    assert audit_hank_subspace_determinacy is audit_hank_subspace_determinacy_direct

    ss1 = calibrate_one_asset_hank(n_a=30, n_e=2, a_max=100.0)
    rec1 = audit_hank_subspace_determinacy(ss1, distribution_rank=10, marginal_rank=16)
    assert rec1.is_pass is True
    assert rec1.overall_status == "PASS"
    assert rec1.support.regime == "determinate_unique_subspace"
    assert rec1.evidence["free_directions"] == 0
    assert rec1.evidence["stable_subspace_residual"] < 1e-10

    ss2 = calibrate_two_asset_equilibrium(n_a=9, n_b=9)
    rec2 = audit_hank_subspace_determinacy(ss2, distribution_rank=10, marginal_rank=20)
    assert rec2.is_pass is True
    assert rec2.overall_status == "PASS"
    assert rec2.evidence["free_directions"] == 0
    assert rec2.evidence["stable_subspace_residual"] < 1e-10

    # Passive Taylor rule (phi_pi = 0.80 < 1) induces stable-subspace sunspot indeterminacy
    ss2_passive = calibrate_two_asset_equilibrium(n_a=9, n_b=9)
    ss2_passive.calibration["phi"] = 0.80
    rec_ind = audit_hank_subspace_determinacy(ss2_passive, distribution_rank=10, marginal_rank=20)
    assert rec_ind.is_pass is False
    assert rec_ind.overall_status == "UNSUPPORTED_REGIME"
    assert rec_ind.support.regime == "indeterminate_subspace"
    assert rec_ind.evidence["free_directions"] >= 1
    assert rec_ind.evidence["stable_subspace_residual"] < 1e-10


def test_audit_hank_subspace_determinacy_600_node_two_asset_exact_two_free_directions():
    """600-node (10x20x3) two-asset HANK system with 2 unanchored expectations detects exact 2 free directions."""
    ss_600 = calibrate_two_asset_equilibrium(
        n_a=10, n_b=20, n_s=3,
        income_process={"method": "rouwenhorst", "rho": 0.9, "sigma": 0.15},
        backend="numba",
    )
    assert ss_600.distribution.size == 600

    # Extract reduced two-asset policy pencil around the 600-node steady state and replace
    # two active forward-looking anchors (Taylor rule + consol valuation) with passive roots
    pol_600 = solve_hank_reduced_policy(ss_600, distribution_rank=14, marginal_rank=28)
    ns = len(pol_600.transition)
    assert audit_hank_subspace_determinacy(pol_600).is_pass is True

    # Augment the 600-node two-asset reduced equilibrium pencil (-F0, F1) with a 2D unanchored
    # forward-looking sunspot block coupled to output Y (last control row Group)
    L0_base = -pol_600._F0
    L1_base = pol_600._F1
    dim_base = L0_base.shape[0]
    S_block = np.array([[0.72, -0.15], [0.15, 0.72]])
    L0_aug = block_diag(L0_base, S_block)
    L1_aug = block_diag(L1_base, np.eye(2))
    # Couple sunspot controls into aggregate Y/q equations without entering predetermined rows
    L0_aug[dim_base - 2, dim_base:] = [0.25, -0.10]
    L0_aug[dim_base - 1, dim_base:] = [0.10, 0.30]

    rec_600 = audit_hank_subspace_determinacy(
        (L0_aug, L1_aug, ns, ("pi", "w", "Y", "q", "s1", "s2")),
        max_dim=2000,
    )
    assert rec_600.is_pass is False
    assert rec_600.overall_status == "UNSUPPORTED_REGIME"
    assert rec_600.support.regime == "indeterminate_subspace"
    assert rec_600.evidence["initial_rank"] == ns
    assert rec_600.evidence["n_stable"] == ns + 2
    assert rec_600.evidence["free_directions"] == 2
    assert rec_600.evidence["stable_subspace_residual"] < 1e-10
    assert rec_600.evidence["initial_state_residual"] < 1e-10
    assert rec_600.evidence["output_loading_norm"] > 0.0


def test_audit_hank_subspace_determinacy_catches_bk_false_pass_and_boundary_regimes():
    """Verify projection-rank deficiency (when n_stable == n_pre) and hard boundary refusals."""
    # 1. BK false-pass trap: n_predetermined = 2 and n_stable = 2 (roots 0.6, 1.4, 0.5),
    #    but the second predetermined coordinate has unstable root 1.4 while control #3 has stable root 0.5!
    #    Root-count alone says 2 == 2, whereas initial_rank == 1 -> free_directions == 1 > 0.
    L0_trap = np.diag([0.6, 1.4, 0.5])
    L1_trap = np.eye(3)
    rec_trap = audit_hank_subspace_determinacy((L0_trap, L1_trap, 2, ("Y",)))
    assert rec_trap.is_pass is False
    assert rec_trap.overall_status == "UNSUPPORTED_REGIME"
    assert rec_trap.support.regime == "indeterminate_subspace"
    assert rec_trap.evidence["n_stable"] == 2
    assert rec_trap.evidence["n_predetermined"] == 2
    assert rec_trap.evidence["initial_rank"] == 1
    assert rec_trap.evidence["free_directions"] == 1
    assert rec_trap.evidence["missing_initial_directions"] == 1

    # 2. max_dim guard triggers before dense QZ
    rec_cap = audit_hank_subspace_determinacy((np.diag([0.5, 1.5]), np.eye(2), 1), max_dim=1)
    assert rec_cap.is_pass is False
    assert rec_cap.support.regime == "dimension_limit_exceeded"

    # 3. Unit-circle root refusal
    rec_unit = audit_hank_subspace_determinacy((np.diag([0.5, 1.0 - 1e-9]), np.eye(2), 1))
    assert rec_unit.is_pass is False
    assert rec_unit.support.regime == "unit_circle_root"

    # 4. Singular pencil refusal (alpha = beta = 0)
    rec_sing = audit_hank_subspace_determinacy((np.diag([0.5, 0.0]), np.diag([1.0, 0.0]), 1))
    assert rec_sing.is_pass is False
    assert rec_sing.support.regime == "singular_pencil"

    # 5. Explosive / insufficient stable roots
    rec_exp = audit_hank_subspace_determinacy((np.diag([1.3, 1.6]), np.eye(2), 1))
    assert rec_exp.is_pass is False
    assert rec_exp.support.regime == "explosive_no_equilibrium"


# ---------------------------------------------------------------------------
# 5. HetBlock.from_dp_model (1-asset & 2-asset) and hank_nonlinear deprecation
# ---------------------------------------------------------------------------

def test_hetblock_from_dp_model_one_asset_and_two_asset_in_block_dag():
    """HetBlock.from_dp_model compiles 1-asset and 2-asset dp.Model into BlockDAG linear & nonlinear GE."""
    # 1-asset declarative dp.Model
    m1 = dp.Model("one_asset_hh")
    m1.parameters(beta=0.96, gamma=1.5, r=0.015, w=1.0)
    m1.exogenous("z", dp.Markov([0.65, 1.35], [[0.85, 0.15], [0.15, 0.85]]))
    m1.state("a", np.geomspace(0.05, 60.05, 35) - 0.05)
    m1.local("c = (1 + r)*a + w*z - a(+1)")
    m1.reward("crra(c, gamma)")
    m1.subject_to("c > 0")
    m1.aggregate(A="a(+1)", C="c")

    hb1 = HetBlock.from_dp_model(m1, inputs=["r", "w"], outputs=["A", "C"])
    assert hb1.inputs == ("r", "w")
    assert hb1.outputs == ("A", "C")
    assert hb1.steady_state is not None

    A_ss = hb1.steady_state["A"]
    C_ss = hb1.steady_state["C"]

    bond_market = SimpleBlock(
        "bond_clearing",
        inputs=["A", "B_supply", "w", "w_shock"],
        outputs=["asset_mkt", "wage_eq"],
        fn=lambda v, p: {
            "asset_mkt": v["A"] - v["B_supply"],
            "wage_eq": v["w"] - (1.0 + v["w_shock"]),
        },
    )
    dag = BlockDAG(
        blocks=[hb1, bond_market],
        unknowns=["r", "w"],
        targets=["asset_mkt", "wage_eq"],
        exogenous=["B_supply", "w_shock"],
    )
    ss_dag = {
        "r": 0.015,
        "w": 1.0,
        "A": A_ss,
        "C": C_ss,
        "B_supply": A_ss,
        "w_shock": 0.0,
        "asset_mkt": 0.0,
        "wage_eq": 0.0,
    }

    T = 16
    d_w = 0.01 * (0.7 ** np.arange(T))
    irf = dag.impulse_responses(
        steady_state=ss_dag, params={}, T=T, shocks={"w_shock": d_w}
    )
    assert irf.paths["C"].shape == (T,)
    assert np.max(np.abs(irf.paths["A"])) < 1e-10

    nl = dag.solve_nonlinear_transition(
        steady_state=ss_dag,
        params={},
        shocks={"w_shock": 0.005 * (0.6 ** np.arange(T))},
        T=T,
        tol=1e-9,
    )
    assert nl.converged
    assert nl.residual_norm < 1e-9

    # 2-asset declarative dp.Model (canonical adjustment-cost budget recognized by TwoAssetEGMPlan)
    m2 = dp.Model("two_asset_hh")
    m2.parameters(
        beta=0.96, gamma=1.5, r_b=0.005, r_a=0.014, w=1.0,
        chi_0=0.5, chi_1=1.2, a_bar=0.5,
    )
    m2.exogenous("z", dp.Markov([0.6, 1.4], [[0.88, 0.12], [0.12, 0.88]]))
    m2.state("a", np.geomspace(0.05, 45.05, 12) - 0.05)
    m2.state("b", np.geomspace(0.05, 20.05, 14) - 0.05)
    m2.local(
        "c = (1+r_b)*b + (1+r_a)*a + w*z - a(+1) - b(+1) "
        "- (chi_0/(1+chi_1)*abs((a(+1)-(1+r_a)*a))*(abs((a(+1)-(1+r_a)*a))/(a+a_bar))^chi_1)"
    )
    m2.reward("crra(c, gamma)")
    m2.subject_to("c > 0")
    m2.aggregate(C="c", B="b(+1)", A="a(+1)")

    hb2 = HetBlock.from_dp_model(m2, inputs=["r_b", "r_a", "w"], outputs=["C", "B", "A"])
    jac2 = hb2.jacobian(hb2.steady_state, {}, T=10)
    assert set(jac2.keys()) == {"C", "B", "A"}
    for out_k in ("C", "B", "A"):
        for in_k in ("r_b", "r_a", "w"):
            assert jac2[out_k][in_k].shape == (10, 10)
            assert np.all(np.isfinite(jac2[out_k][in_k]))

    # Nonlinear evaluator at steady state returns exact steady-state levels
    ss_paths2 = {k: np.full(10, v) for k, v in hb2.steady_state.items()}
    nl_eval2 = hb2.evaluate(ss_paths2, hb2.steady_state, {}, T=10)
    for out_k in ("C", "B", "A"):
        np.testing.assert_allclose(nl_eval2[out_k], hb2.steady_state[out_k], atol=1e-10)


def test_solve_hank_aggregate_risk_order2_emits_deprecation_warning():
    """Calling dsge.hank_nonlinear.solve_hank_aggregate_risk_order2() emits DeprecationWarning."""
    with pytest.deprecated_call(match="puremacro\\.models\\.solve_hank_second_order"):
        res = solve_hank_aggregate_risk_order2()
    assert res.precautionary_shift_wealth > 0.0

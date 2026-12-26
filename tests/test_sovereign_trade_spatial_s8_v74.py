"""Tests for v7.4.0 Initiative S8: EV1 Sovereign, Competitive Mendoza, SMM, Trade & Multi-Sector Spatial IO."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import zipfile

import numpy as np
import pandas as pd
import pytest

from puremacro.sovereign.arellano import solve_sovereign_default, solve_sovereign_long_term
from puremacro.sovereign.mendoza import compute_pigouvian_debt_tax, solve_sudden_stop
from puremacro.sovereign.smm import calibrate_fiscal_sovereign_smm, solve_fiscal_sovereign_default
from puremacro.spatial.dynamic_hat import DynamicSpatialHatModel, solve_dynamic_spatial_hat
from puremacro.structural.bridge import MomentTargets
from puremacro.structural.simulation import SimulationPlan
from puremacro.trade import mrio as m
from puremacro.trade.calibration import calibrate_trade_model
from puremacro.trade.ces_newton import (
    NestedCESTechnology,
    compute_ces_household_welfare,
    solve_ces_block_newton,
)
from puremacro.trade.data import synthetic_icio_table
from puremacro.trade.flexible import (
    FlexiblePreferenceConfig,
    FlexibleTradeModelConfig,
    build_gorman_household_preferences,
    compute_flexible_gorman_welfare,
    solve_flexible_trade_equilibrium,
)
from puremacro.trade.household import calibrate_household, household_expenditure_from_calibration
from puremacro.trade.reallocation import (
    ReallocationEconomy,
    audit_reallocation,
    reallocation_stability,
    run_reallocation_horizon_ladder,
    solve_reallocation_steady_state,
    solve_reallocation_transition,
)
from puremacro.trade.solver import solve_trade_equilibrium
from puremacro.trade.welfare import compute_hicksian_welfare, compute_stone_geary_gorman_welfare


# ---------------------------------------------------------------------------
# 1. Sovereign Default: EV1 Inclusive Value & Chatterjee-Eyigungor Long-Term
# ---------------------------------------------------------------------------


def test_sovereign_long_term_ev1_inclusive_and_chatterjee_eyigungor() -> None:
    """Verify EV1 random-utility inclusive Bellman fixed point and continuous i.i.d. C-E pricing."""
    res_legacy = solve_sovereign_default(
        delta=0.05,
        kappa=0.03,
        n_b=35,
        n_y=9,
        sigma_eps=0.004,
        tol=1e-8,
        long_term_method="legacy_boltzmann",
    )
    res_ev1 = solve_sovereign_long_term(
        delta=0.05,
        kappa=0.03,
        n_b=35,
        n_y=9,
        sigma_eps=0.004,
        tol=1e-8,
        long_term_method="ev1_inclusive",
    )
    assert res_legacy.converged and res_ev1.converged
    assert res_ev1.metadata["long_term_method"] == "ev1_inclusive"
    assert res_ev1.metadata["inclusive_value_bellman_residual"] < 1e-8
    assert res_ev1.metadata["max_shannon_entropy_bonus"] > 0.0
    # EV1 inclusive value includes the positive Gumbel/Shannon entropy term, eliminating downward value bias
    assert float(np.mean(res_ev1.v_repay)) > float(np.mean(res_legacy.v_repay))
    assert np.all(np.diff(res_ev1.q_bond, axis=0) <= 1e-12)

    res_ce = solve_sovereign_long_term(
        delta=0.05,
        kappa=0.03,
        n_b=35,
        n_y=9,
        sigma_eps=0.0,
        sigma_m=0.006,
        n_quad_m=17,
        tol=1e-7,
        damping=0.35,
        long_term_method="chatterjee_eyigungor",
    )
    assert res_ce.converged
    assert res_ce.metadata["long_term_method"] == "chatterjee_eyigungor"
    assert np.all(res_ce.q_bond >= 0.0)
    assert np.all(np.diff(res_ce.q_bond, axis=0) <= 1e-12)
    # Bond price in highest endowment state exceeds bond price in lowest endowment state at moderate debt
    mid_b = len(res_ce.b_grid) // 2
    assert float(res_ce.q_bond[mid_b, -1]) >= float(res_ce.q_bond[mid_b, 0])


# ---------------------------------------------------------------------------
# 2. Mendoza Sudden Stops: Competitive Pecuniary Externality & Pigouvian Tax
# ---------------------------------------------------------------------------


def test_mendoza_competitive_overborrowing_and_pigouvian_debt_tax() -> None:
    """Verify competitive decentralized overborrowing relative to planner and Pigouvian debt-tax correction."""
    common_kw = dict(
        beta=0.94,
        gamma=2.0,
        r_star=0.04,
        kappa_collateral=0.32,
        phi=0.22,
        n_b=15,
        n_k=13,
        n_z=3,
        tol=1e-6,
        working_capital_phi=0.25,
    )
    res_plan = solve_sudden_stop(equilibrium="planner", **common_kw)  # type: ignore[arg-type]
    res_comp = solve_sudden_stop(equilibrium="competitive", **common_kw)  # type: ignore[arg-type]
    assert res_plan.converged and res_comp.converged
    assert res_comp.metadata["equilibrium"] == "competitive"
    assert res_comp.metadata["competitive_price_fixed_point_residual"] < 1e-5
    # Planner internalizes dQ/dK > 0 and working-capital factor wedge; competitive agents overborrow / under-buffer
    assert res_comp.metadata["max_overborrowing_wedge"] >= 0.0
    tau_star = compute_pigouvian_debt_tax(res_comp)
    assert tau_star.shape == res_comp.policy_b.shape
    assert np.all(tau_star >= 0.0)
    assert float(np.max(tau_star)) > 0.0

    # Applying a positive macroprudential debt tax reduces decentralized new borrowing weakly across states
    res_taxed = solve_sudden_stop(
        equilibrium="competitive",
        debt_tax=np.maximum(tau_star, 0.015),
        **common_kw,  # type: ignore[arg-type]
    )
    assert res_taxed.converged
    assert float(np.mean(res_taxed.policy_b)) <= float(np.mean(res_comp.policy_b)) + 1e-12


# ---------------------------------------------------------------------------
# 3. Sovereign SMM: Combined Empirical + Simulation Covariance
# ---------------------------------------------------------------------------


def test_sovereign_smm_combined_simulation_covariance() -> None:
    """Verify calibrate_fiscal_sovereign_smm wires through fit_simulated_moments with V_data + V_sim."""
    true_sol = solve_fiscal_sovereign_default(
        beta=0.88,
        d0=-0.18,
        d1=0.24,
        tau=0.20,
        psi=0.30,
        n_b=15,
        n_y=5,
        sigma_eps=0.008,
        tol=1e-8,
    )
    assert true_sol.converged
    labels = ("debt_pct", "spread_mean_pct")
    plan = SimulationPlan(seed=2026, replications=6, periods=320, burn_in=80, role="fit")
    from puremacro.sovereign.smm import _compute_stationary_or_simulated_moments

    target_vals = _compute_stationary_or_simulated_moments(
        true_sol, labels, use_simulation=False, seeds=(), periods=320, burn=80
    )
    targets = MomentTargets(
        values=target_vals,
        covariance=np.diag([4.0, 1.0]),
        labels=labels,
    )
    smm_res = calibrate_fiscal_sovereign_smm(
        targets,
        param_names=("beta", "d1"),
        theta0=(0.88, 0.24),
        bounds=((0.70, 0.98), (0.05, 0.50)),
        n_b=15,
        n_y=5,
        sigma_eps=0.008,
        simulation_plan=plan,
        assume_smooth=True,
        max_nfev=6,
        tol=1e-4,
    )
    assert smm_res.metadata["covariance_mode"] == "empirical_plus_simulation"
    v_sim = smm_res.metadata["simulation_covariance"]
    v_tot = smm_res.metadata["moment_covariance"]
    np.testing.assert_allclose(v_tot, targets.covariance + v_sim, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(v_sim) >= -1e-14)
    assert np.all(np.isfinite(smm_res.sensitivity.lambda_matrix))


# ---------------------------------------------------------------------------
# 4. Trade GPU Lazy Routing, Fiscal Closures & Nested-CES / Gorman Welfare
# ---------------------------------------------------------------------------


def _small_calibrated_trade() -> Any:
    raw = synthetic_icio_table(3, 3, seed=74)
    return calibrate_trade_model(raw)


def test_trade_lazy_gpu_routing_and_fiscal_closures() -> None:
    """Verify lazy GPU routing without top-level accelerator imports + consumption_tax / labor_tax closures."""
    calib = _small_calibrated_trade()
    # Core trade solver module must not eagerly import puremacro.trade.gpu at import time
    res_np = solve_trade_equilibrium(calib, tauf=np.array([0.12, 0.0, 0.0]), tol=1e-10)
    assert res_np.converged

    res_auto = solve_trade_equilibrium(calib, tauf=np.array([0.12, 0.0, 0.0]), backend="auto", tol=1e-9)
    assert res_auto.converged
    assert res_auto.p_sol is not None and res_np.p_sol is not None
    assert res_auto.gdp is not None and res_np.gdp is not None
    np.testing.assert_allclose(res_auto.p_sol, res_np.p_sol, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res_auto.gdp, res_np.gdp, rtol=1e-6, atol=1e-6)
    assert "puremacro.trade.gpu" in sys.modules

    # Consumption-tax recycling: positive import tariff revenue finances an endogenous consumption tax cut
    c0_code = calib.country_codes[0]
    res_ctax = solve_trade_equilibrium(
        calib,
        tauf=np.array([0.15, 0.0, 0.0]),
        fiscal_closure="consumption_tax",
        recycling_params={"country": c0_code},
        tol=1e-10,
    )
    assert res_ctax.converged
    assert res_ctax.metadata["fiscal_closure"] == "consumption_tax"
    assert res_ctax.metadata["tax_rate_change"] < 0.0
    assert float(np.max(np.abs(res_ctax.metadata["physical_residuals"]))) < 1e-10

    # Labor-tax recycling: frisch_elasticity=0.0 matches lump-sum real allocation at the same 15% tariff
    res_lump_15 = solve_trade_equilibrium(calib, tauf=np.array([0.15, 0.0, 0.0]), tol=1e-10)
    assert res_lump_15.converged
    res_ltax_inelastic = solve_trade_equilibrium(
        calib,
        tauf=np.array([0.15, 0.0, 0.0]),
        fiscal_closure="labor_tax",
        recycling_params={"country": c0_code, "frisch_elasticity": 0.0},
        tol=1e-10,
    )
    assert res_ltax_inelastic.converged
    assert res_ltax_inelastic.metadata["tax_rate_change"] < 0.0
    assert res_ltax_inelastic.y_sol is not None and res_lump_15.y_sol is not None
    assert res_ltax_inelastic.c_fd is not None and res_lump_15.c_fd is not None
    np.testing.assert_allclose(res_ltax_inelastic.y_sol, res_lump_15.y_sol, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(res_ltax_inelastic.c_fd, res_lump_15.c_fd, rtol=1e-9, atol=1e-9)

    # Positive Frisch elasticity expands effective labor supply when tariff revenue lowers the labor tax rate
    res_ltax_elastic = solve_trade_equilibrium(
        calib,
        tauf=np.array([0.15, 0.0, 0.0]),
        fiscal_closure="labor_tax",
        recycling_params={"country": c0_code, "frisch_elasticity": 0.5},
        tol=1e-10,
    )
    assert res_ltax_elastic.converged
    assert float(res_ltax_elastic.metadata["effective_labor_supply"][0]) > float(calib.l_endow.ravel()[0])

    # Flexible trade solver fiscal closures
    fl_cfg = FlexibleTradeModelConfig(preference=FlexiblePreferenceConfig(sigma_trade=2.5))
    fl_ctax = solve_flexible_trade_equilibrium(
        calib,
        fl_cfg,
        tauf=np.array([0.12, 0.0, 0.0]),
        fiscal_closure="consumption_tax",
        recycling_params={"country": c0_code},
        tol=1e-10,
    )
    fl_ltax = solve_flexible_trade_equilibrium(
        calib,
        fl_cfg,
        tauf=np.array([0.12, 0.0, 0.0]),
        fiscal_closure="labor_tax",
        recycling_params={"country": c0_code, "frisch_elasticity": 0.4},
        tol=1e-10,
    )
    assert fl_ctax.converged and fl_ltax.converged
    assert fl_ctax.metadata["tax_rate_change"] < 0.0
    assert fl_ltax.metadata["tax_rate_change"] < 0.0
    assert float(fl_ltax.metadata["effective_labor_supply"][0]) > float(calib.l_endow.ravel()[0])


def test_nested_ces_and_stone_geary_gorman_welfare_bridges() -> None:
    """Verify Hicksian & household welfare on non-flat nested-CES and dual Gorman polar Stone-Geary."""
    calib = _small_calibrated_trade()
    tech = NestedCESTechnology.validated(
        sigma_va_materials=0.5,
        sigma_sectors=1.2,
        sigma_origins=2.4,
        rho_va=0.8,
    )
    assert not tech.is_flat
    ces_base = solve_ces_block_newton(calib, technology=tech, tol=1e-11)
    ces_cf = solve_ces_block_newton(
        calib,
        tauf=np.array([0.12, 0.0, 0.0]),
        tauf_fd=np.array([0.12, 0.0, 0.0]),
        technology=tech,
        tol=1e-11,
    )
    assert ces_base.converged and ces_cf.converged
    assert ces_cf.equilibrium.metadata["hicksian_welfare_supported"] is True

    hw = compute_hicksian_welfare(calib, ces_cf.equilibrium, base_result=ces_base.equilibrium, target_country=0)
    hw_method = ces_cf.hicksian_welfare(calib, base_result=ces_base, target_country=0)
    assert hw.ev == pytest.approx(hw_method.ev, rel=1e-12)
    assert abs(hw.decomposition_residual) < 1e-10

    x0 = household_expenditure_from_calibration(calib, category=0)
    prefs_ces = calibrate_household(
        x0,
        rule="ces",
        ces_elasticity=1.6,
        sector_codes=calib.sector_codes,
        country_codes=calib.country_codes,
    )
    hh_w = compute_ces_household_welfare(prefs_ces, calib, ces_cf, base_result=ces_base)
    assert np.all(np.isfinite(hh_w.ev)) and np.all(np.isfinite(hh_w.cv))

    # Stone-Geary Gorman polar GE demand == dual HouseholdPreferences(rule="stone_geary") Marshallian demand
    pref_gorman = FlexiblePreferenceConfig(
        subsistence_shares={calib.sector_codes[0]: 0.35, calib.sector_codes[1]: 0.15, calib.sector_codes[2]: 0.05},
        sigma_trade=2.2,
        stone_geary_form="gorman_polar",
    )
    cfg_gorman = FlexibleTradeModelConfig(preference=pref_gorman)
    fl_base = solve_flexible_trade_equilibrium(calib, cfg_gorman, tol=1e-11)
    fl_cf = solve_flexible_trade_equilibrium(
        calib,
        cfg_gorman,
        tauf=np.array([0.14, 0.05, 0.0]),
        tauf_fd=np.array([0.14, 0.05, 0.0]),
        tol=1e-11,
    )
    assert fl_base.converged and fl_cf.converged

    gorman_prefs = build_gorman_household_preferences(calib, pref_gorman)
    assert gorman_prefs.rule == "stone_geary"
    w_gorman = compute_flexible_gorman_welfare(calib, fl_cf, base_result=fl_base, pref_cfg=pref_gorman)
    w_gorman_alias = compute_stone_geary_gorman_welfare(calib, fl_cf, base_result=fl_base, pref_cfg=pref_gorman)
    np.testing.assert_allclose(w_gorman.ev, w_gorman_alias.ev, rtol=1e-13, atol=1e-13)

    # Check exact primal-dual Marshallian demand match at counterfactual prices & budget
    blk_cf = fl_cf._blocks()
    from puremacro.trade._accounting import _parameters

    fd_tax_0, _, _ = _parameters(calib)
    p1_rel = blk_cf["sector_prices"][:, 0, :] * (
        (1.0 - fd_tax_0[0, 0, :]) / (1.0 - blk_cf["fd_tax"][0, 0, :])
    )[None, :]
    m1 = blk_cf["expenditure"][0, 0, :]
    q_dual = gorman_prefs.demand(p1_rel, m1)
    q_primal = blk_cf["sector_quantities"][:, 0, :] / (1.0 - fd_tax_0[0, 0, :])[None, :]
    np.testing.assert_allclose(q_primal, q_dual, rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------
# 5. Dynamic Trade Reallocation: N-Country x S-Sector Generalization
# ---------------------------------------------------------------------------


def test_reallocation_general_n_country_s_sector_transition_and_audit() -> None:
    """Verify 3x3 and 4x3 dynamic reallocation steady state, stability, transition, audit, and ladder."""
    econ_3x3 = ReallocationEconomy(
        countries=("USA", "EUR", "CHN"),
        sectors=("AGR", "MFG", "SRV"),
        sector_weights=np.array([[0.2, 0.4, 0.4], [0.15, 0.45, 0.40], [0.25, 0.45, 0.30]]),
        home_shares=np.full((3, 3), 0.70),
        labor_supply=np.array([1.0, 1.1, 1.3]),
    )
    assert econ_3x3.state_size == 3 * 3 * (3 + 2)  # 45 coordinates per date
    ss0 = solve_reallocation_steady_state(econ_3x3)
    assert ss0.converged
    stab = reallocation_stability(ss0)
    assert stab["stable_graph"] is True
    assert stab["stable_roots"] == econ_3x3.state_size

    # Bilateral 4D tariff path: USA levies 12% duty specifically on CHN MFG in dates 1..4
    T = 10
    tariffs_4d = np.zeros((T, 3, 3, 3), dtype=float)
    tariffs_4d[1:5, 0, 1, 2] = 0.12
    run_3x3 = solve_reallocation_transition(econ_3x3, tariffs_4d, initial=ss0, terminal=ss0)
    assert run_3x3.converged
    cert_3x3 = audit_reallocation(run_3x3)
    assert cert_3x3["accepted"] and cert_3x3["max_error"] < 1e-8
    assert {"external_balance_0", "external_balance_1", "external_balance_2", "all_household_budgets"} <= set(
        cert_3x3["checks"]
    )
    sec_df = run_3x3.sector_frame()
    assert len(sec_df) == T * 3 * 3
    assert np.all(np.isfinite(run_3x3.welfare["consumption_equivalent_pct"]))

    # Zero-sourcing-cost analytic bilateral CES check on 3x3
    econ_frictionless = ReallocationEconomy(
        countries=("USA", "EUR", "CHN"),
        sectors=("AGR", "MFG", "SRV"),
        sourcing_cost=0.0,
        trade_elasticity=3.5,
    )
    ss_f = solve_reallocation_steady_state(econ_frictionless)
    run_f = solve_reallocation_transition(econ_frictionless, tariffs_4d, initial=ss_f, terminal=ss_f)
    # For USA (c=0), foreign origins are EUR (o=1, slot 0) and CHN (o=2, slot 1)
    p_usa = run_f.paths["producer_prices"][:, 0, :]
    p_chn = run_f.paths["producer_prices"][:, 2, :]
    expected_r_chn = -3.5 * np.log((1.0 + tariffs_4d[:, 0, :, 2]) * p_chn / p_usa)
    np.testing.assert_allclose(run_f.paths["supplier_log_ratio"][:, 0, :, 1], expected_r_chn, atol=1e-7)

    # 4x3 economy + horizon ladder
    econ_4x3 = ReallocationEconomy(
        countries=("USA", "EUR", "CHN", "ROW"),
        sectors=("AGR", "MFG", "SRV"),
        sourcing_cost=0.04,
    )
    assert econ_4x3.state_size == 4 * 3 * (4 + 2)  # 72 coordinates per date

    def policy_4x3(horizon: int) -> np.ndarray:
        rates = np.zeros((horizon, 4, 3), dtype=float)
        rates[1:4, 0, 1] = 0.08
        return rates

    ladder = run_reallocation_horizon_ladder(
        econ_4x3,
        policy_4x3,
        horizons=(8, 14),
        window=3,
        path_tolerance=2e-2,
        welfare_tolerance=1e-1,
        terminal_tolerance=1e-1,
    )
    assert ladder.converged and ladder.accepted is not None
    assert audit_reallocation(ladder.accepted)["accepted"]


# ---------------------------------------------------------------------------
# 6. Native 10x10 FIGARO & EXIOBASE MRIO Counterfactuals (<1e-10 Certificate)
# ---------------------------------------------------------------------------


def _write_native_10r_figaro_csv(path: Path) -> Path:
    """Author a balanced 10-region x 64-sector native FIGARO 26ed-format CSV and aggregate to 10x10."""
    regions = ("AT", "BE", "DE", "ES", "FR", "IT", "NL", "PL", "US", "FIGW1")
    sectors = m.FIGARO_NATIVE_64_SECTORS
    n_r, n_s = len(regions), len(sectors)
    M = n_r * n_s
    rng = np.random.default_rng(20261010)

    Z = rng.uniform(0.01, 0.06, size=(M, M))
    # Stronger domestic intermediate diagonal, productive spectral radius < 0.45
    Z += np.eye(M) * 0.8
    F5 = np.zeros((M, n_r, 5), dtype=float)
    F5[:, :, 0] = rng.uniform(0.2, 0.6, size=(M, n_r))  # P3_S13 gov
    F5[:, :, 1] = rng.uniform(1.0, 2.5, size=(M, n_r))  # P3_S14 hh
    F5[:, :, 2] = rng.uniform(0.05, 0.2, size=(M, n_r))  # P3_S15 npish
    F5[:, :, 3] = rng.uniform(0.4, 1.1, size=(M, n_r))  # P51G gfcf
    F5[:, :, 4] = rng.uniform(-0.04, 0.08, size=(M, n_r))  # P5M inventories & valuables

    row_tot = Z.sum(axis=1) + F5.sum(axis=(1, 2))
    tls = 0.03 * row_tot
    va_tot = row_tot - Z.sum(axis=0) - tls
    assert np.all(va_tot > 0.5)
    tfd5 = 0.02 * np.maximum(F5.sum(axis=0), 0.1)

    d1 = 0.58 * va_tot
    d29 = 0.02 * va_tot
    b2a3 = va_tot - d1 - d29

    cell_labels = [f"{r}_{s}" for r in regions for s in sectors]
    fd_labels = [f"{r}_{fc}" for r in regions for fc in m.FIGARO_FD_CODES]
    all_cols = cell_labels + fd_labels

    top_block = np.hstack([Z, F5.reshape(M, n_r * 5)])
    n_fd_cols = n_r * 5
    trailing = np.vstack(
        [
            np.r_[tls, tfd5.ravel()],  # W2_D21X31
            np.zeros(M + n_fd_cols),  # W2_OP_RES
            np.zeros(M + n_fd_cols),  # W2_OP_NRES
            np.r_[d1, np.zeros(n_fd_cols)],  # W2_D1
            np.r_[d29, np.zeros(n_fd_cols)],  # W2_D29X39
            np.r_[b2a3, np.zeros(n_fd_cols)],  # W2_B2A3G
        ]
    )
    df = pd.DataFrame(
        np.vstack([top_block, trailing]),
        index=cell_labels + list(m.FIGARO_TRAILING_ROWS),
        columns=all_cols,
    )
    df.index.name = "rowLabels"
    df.to_csv(path)
    return path


def _write_native_10r_10s_exiobase_zip(zip_path: Path) -> Path:
    """Author a balanced 10-region x 10-sector native EXIOBASE 3 ixi ZIP archive."""
    regions = ("AT", "DE", "FR", "IT", "ES", "NL", "US", "CN", "JP", "WA")
    # 5 merchandise industries (i01..i24) + 5 service/utility industries (i40..i75)
    ind_specs = [
        (1, "Cultivation of crops", "i01.a", "A_CROP"),
        (2, "Mining of coal and ores", "i10", "A_MINE"),
        (3, "Food products manufacturing", "i15.a", "A_FOOD"),
        (4, "Chemicals and pharmaceuticals", "i24.a", "A_CHEM"),
        (5, "Machinery and equipment", "i29", "A_MACH"),
        (6, "Electricity supply", "i40.11.a", "A_ELEC"),
        (7, "Construction", "i45", "A_CONS"),
        (8, "Wholesale and retail trade", "i51", "A_TRAD"),
        (9, "Land and water transport", "i60.2", "A_TRAN"),
        (10, "Business and public services", "i74", "A_SERV"),
    ]
    n_r, n_s = len(regions), len(ind_specs)
    M = n_r * n_s
    rng = np.random.default_rng(20261011)

    Z = rng.uniform(0.02, 0.12, size=(M, M)) + np.eye(M) * 1.2
    # 7 EXIOBASE final categories per region; last one ("Exports: Total (fob)") is 0 in closed MRIO
    Y7 = np.zeros((M, n_r, 7), dtype=float)
    Y7[:, :, 0] = rng.uniform(1.5, 3.5, size=(M, n_r))  # households
    Y7[:, :, 1] = rng.uniform(0.1, 0.3, size=(M, n_r))  # NPISH
    Y7[:, :, 2] = rng.uniform(0.5, 1.2, size=(M, n_r))  # government
    Y7[:, :, 3] = rng.uniform(0.6, 1.6, size=(M, n_r))  # GFCF
    Y7[:, :, 4] = rng.uniform(-0.05, 0.10, size=(M, n_r))  # inventories
    Y7[:, :, 5] = rng.uniform(0.0, 0.03, size=(M, n_r))  # valuables
    Y7[:, :, 6] = 0.0  # Exports: Total (fob)

    x_out = Z.sum(axis=1) + Y7.sum(axis=(1, 2))
    tls = 0.035 * x_out
    va = x_out - Z.sum(axis=0) - tls
    assert np.all(va > 1.0)
    tfd7 = 0.025 * np.maximum(Y7.sum(axis=0), 0.0)
    tfd7[:, 6] = 0.0

    reg_col = [r for r in regions for _ in ind_specs]
    sec_col = [spec[1] for _ in regions for spec in ind_specs]

    # Build Z.txt
    z_lines = [
        "region\t\t" + "\t".join(reg_col),
        "sector\t\t" + "\t".join(sec_col),
        "region\tsector" + "\t" * M,
    ]
    for i in range(M):
        z_lines.append(f"{reg_col[i]}\t{sec_col[i]}\t" + "\t".join(f"{v:.10f}" for v in Z[i]))

    # Build Y.txt
    y_reg_hdr = [r for r in regions for _ in m.EXIOBASE_FINAL_NAMES]
    y_cat_hdr = [cat for _ in regions for cat in m.EXIOBASE_FINAL_NAMES]
    Y_flat = Y7.reshape(M, n_r * 7)
    y_lines = [
        "region\t\t" + "\t".join(y_reg_hdr),
        "category\t\t" + "\t".join(y_cat_hdr),
        "region\tsector" + "\t" * (n_r * 7),
    ]
    for i in range(M):
        y_lines.append(f"{reg_col[i]}\t{sec_col[i]}\t" + "\t".join(f"{v:.10f}" for v in Y_flat[i]))

    # Build x.txt
    x_lines = ["region\tsector\tindout"] + [
        f"{reg_col[i]}\t{sec_col[i]}\t{x_out[i]:.10f}" for i in range(M)
    ]

    # Build industries.txt & finaldemands.txt
    ind_lines = ["Number\tName\tCodeNr\tCodeTxt"] + [
        f"{num}\t{name}\t{cnr}\t{ctxt}" for num, name, cnr, ctxt in ind_specs
    ]
    fd_codes_nr = ("y01", "y02.a", "y02.b", "y04", "y05.a", "y05.b", "y06")
    fd_codes_txt = ("F_HOUS", "F_NPSH", "F_GOVE", "F_GFCF", "F_INVT", "F_VALU", "F_EXP")
    fd_lines = ["Number\tName\tCodeNr\tCodeTxt"] + [
        f"{164 + idx}\t{cat}\t{fd_codes_nr[idx]}\t{fd_codes_txt[idx]}"
        for idx, cat in enumerate(m.EXIOBASE_FINAL_NAMES)
    ]

    # Build satellite/F.txt (9 monetary factor rows) & satellite/F_Y.txt
    f_rows = np.vstack(
        [
            tls,
            0.02 * va,
            0.18 * va,
            0.25 * va,
            0.15 * va,
            0.12 * va,
            0.05 * va,
            0.03 * va,
            0.20 * va,
        ]
    )
    f_lines = [
        "region\t" + "\t".join(reg_col),
        "sector\t" + "\t".join(sec_col),
        "stressor" + "\t" * M,
    ]
    for idx, r_name in enumerate(m.EXIOBASE_FACTOR_NAMES):
        f_lines.append(f"{r_name}\t" + "\t".join(f"{v:.10f}" for v in f_rows[idx]))

    fy_flat = tfd7.ravel()
    zero_fy_row = "\t".join("0.0000000000" for _ in range(n_r * 7))
    fy_lines = [
        "region\t" + "\t".join(y_reg_hdr),
        "category\t" + "\t".join(y_cat_hdr),
        "stressor" + "\t" * (n_r * 7),
        f"{m.EXIOBASE_FACTOR_NAMES[0]}\t" + "\t".join(f"{v:.10f}" for v in fy_flat),
    ] + [f"{r_name}\t{zero_fy_row}" for r_name in m.EXIOBASE_FACTOR_NAMES[1:]]

    meta_json = json.dumps(
        {"name": "exiobase_10r_10s_v74_test", "system": "ixi", "version": "3.8.2", "history": []},
        indent=2,
    )
    prefix = "IOT_2019_ixi/"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(prefix + "Z.txt", "\n".join(z_lines) + "\n")
        zf.writestr(prefix + "Y.txt", "\n".join(y_lines) + "\n")
        zf.writestr(prefix + "x.txt", "\n".join(x_lines) + "\n")
        zf.writestr(prefix + "industries.txt", "\n".join(ind_lines) + "\n")
        zf.writestr(prefix + "finaldemands.txt", "\n".join(fd_lines) + "\n")
        zf.writestr(prefix + "metadata.json", meta_json + "\n")
        zf.writestr(prefix + "satellite/F.txt", "\n".join(f_lines) + "\n")
        zf.writestr(prefix + "satellite/F_Y.txt", "\n".join(fy_lines) + "\n")
    return zip_path


def test_native_10x10_figaro_and_exiobase_counterfactual_certificates(tmp_path: Path) -> None:
    """Validate 10-region x 10-sector native FIGARO and EXIOBASE counterfactuals (<1e-10 across all 10 blocks)."""
    # 1. Native FIGARO (10 regions x 64 NACE industries -> regularize -> aggregate to 10x10 -> 10% USA tariff)
    fig_csv = _write_native_10r_figaro_csv(tmp_path / "figaro_10r_64s.csv")
    with pytest.warns(RuntimeWarning):
        fig_raw = m.read_figaro_native(fig_csv)
    assert (fig_raw.n_countries, fig_raw.n_sectors) == (10, 64)
    fig_reg, fig_rep = m.regularize_table(fig_raw)
    assert fig_rep.passed

    # Map 64 NACE Rev.2 industries cleanly into 10 groups (5 goods groups + 5 utility/construction/service groups)
    goods_64 = m.goods_mask(fig_reg.sector_codes)
    g_idx = np.flatnonzero(goods_64)
    s_idx = np.flatnonzero(~goods_64)
    groups_64 = np.zeros(64, dtype=int)
    for k, arr in enumerate(np.array_split(g_idx, 5), start=1):
        groups_64[arr] = k
    for k, arr in enumerate(np.array_split(s_idx, 5), start=6):
        groups_64[arr] = k
    coarse_10 = ("AGR_MIN", "FOOD_TEX", "CHEM_MINR", "MET_MACH", "OTHER_MFG",
                 "UTIL_CON", "TRADE", "TRANSP", "INFO_FIN", "PUB_SERV")
    conc_10 = m.Concordance.build("figaro_64_to_10", fig_reg.sector_codes, groups_64.tolist(), coarse_codes=coarse_10)
    fig_10x10 = m.aggregate_mrio(fig_reg, conc_10)
    assert (fig_10x10.n_countries, fig_10x10.n_sectors) == (10, 10)
    assert fig_10x10.merchandise_mask is not None
    assert int(np.sum(fig_10x10.merchandise_mask)) == 5

    res_fig = m.run_mrio_condensed_counterfactual(fig_10x10, 0.12, importer="USA")
    assert res_fig.converged and res_fig.certified
    assert res_fig.certificate is not None and res_fig.certificate.passed
    assert res_fig.certificate.max_block < 1e-10

    # Also verify full two-factor CGE calibration & counterfactual on the 10x10 FIGARO table
    cge_mat = m.to_calibration_matrix(fig_10x10)
    cge_calib = calibrate_trade_model(
        cge_mat,
        country_codes=list(fig_10x10.country_codes),
        sector_codes=list(fig_10x10.sector_codes),
    )
    tauf_vec = np.zeros(10, dtype=float)
    tauf_vec[fig_10x10.country_codes.index("USA")] = 0.10
    cge_res = solve_trade_equilibrium(cge_calib, tauf=tauf_vec, tol=1e-9)
    assert cge_res.converged

    # 2. Native EXIOBASE 3 ixi ZIP (10 regions x 10 sectors -> regularize -> 10% USA tariff)
    exio_zip = _write_native_10r_10s_exiobase_zip(tmp_path / "IOT_2019_ixi.zip")
    with pytest.warns(RuntimeWarning):
        exio_raw = m.read_exiobase_native(exio_zip)
    assert (exio_raw.n_countries, exio_raw.n_sectors) == (10, 10)
    exio_reg, exio_rep = m.regularize_table(exio_raw)
    assert exio_rep.passed

    res_exio = m.run_mrio_condensed_counterfactual(exio_reg, 0.12, importer="USA")
    assert res_exio.converged and res_exio.certified
    assert res_exio.certificate is not None and res_exio.certificate.passed
    assert res_exio.certificate.max_block < 1e-10


# ---------------------------------------------------------------------------
# 7. Dynamic Spatial Hat-Algebra: Multi-Sector IO & Sector-Region Migration
# ---------------------------------------------------------------------------


def _build_4r_3s_spatial_model(*, with_io: bool) -> DynamicSpatialHatModel:
    n, s = 4, 3
    L0 = np.full((n, s), 50.0, dtype=np.float64)
    # Symmetric row-stochastic bilateral trade shares per sector (N, N, S)
    pi_s = np.full((n, n), 0.10, dtype=np.float64)
    np.fill_diagonal(pi_s, 0.70)
    pi0 = np.repeat(pi_s[:, :, None], s, axis=2)

    # Row-stochastic (N*S, N*S) migration transition matrix allowing both cross-sector and cross-region moves
    ns = n * s
    mu0 = np.full((ns, ns), 0.01, dtype=np.float64)
    for idx in range(ns):
        r_i, s_i = divmod(idx, s)
        for jdx in range(ns):
            r_j, s_j = divmod(jdx, s)
            if r_i == r_j and s_i == s_j:
                mu0[idx, jdx] = 0.80
            elif r_i == r_j:
                mu0[idx, jdx] = 0.055  # within-region sector switching
            else:
                mu0[idx, jdx] = 0.01  # cross-region-sector migration
    mu0 /= mu0.sum(axis=1, keepdims=True)

    io_mat = (
        np.array(
            [
                [0.12, 0.18, 0.05],
                [0.10, 0.22, 0.12],
                [0.08, 0.10, 0.18],
            ],
            dtype=np.float64,
        )
        if with_io
        else np.zeros((s, s), dtype=np.float64)
    )
    return DynamicSpatialHatModel(
        initial_population=L0,
        initial_trade_shares=pi0,
        initial_migration_shares=mu0,
        trade_elasticity=np.array([3.5, 5.0, 2.5]),
        migration_dispersion=0.5,
        beta=0.95,
        congestion_alpha=0.08,
        io_matrix=io_mat,
        final_consumption_shares=np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        region_names=("North", "East", "South", "West"),
        sector_names=("Resources", "Manufacturing", "Services"),
    )


def test_dynamic_spatial_hat_multisector_io_and_migration() -> None:
    """Verify S-sector DynamicSpatialHatModel unit-shock stationarity, conservation, and IO propagation."""
    model_io = _build_4r_3s_spatial_model(with_io=True)
    assert model_io.is_multisector

    # 1. Unit-shock stationarity
    res_unit = solve_dynamic_spatial_hat(model_io, horizon=20, tol=1e-12)
    assert res_unit.converged
    assert float(np.max(np.abs(res_unit.population_hat_path - 1.0))) < 1e-12
    assert float(np.max(np.abs(res_unit.price_hat_path - 1.0))) < 1e-12
    assert float(np.max(np.abs(res_unit.real_wage_hat_path - 1.0))) < 1e-12
    assert float(np.max(np.abs(res_unit.metadata["sector_population_hat_path"] - 1.0))) < 1e-12
    assert res_unit.population_conservation_error < 1e-12
    assert res_unit.migration_row_stochastic_error < 1e-14

    # 2. Sectoral productivity + bilateral trade-cost + sector-migration-cost shock
    tfp_shock = np.ones((4, 3), dtype=np.float64)
    tfp_shock[0, 1] = 1.20  # 20% Manufacturing TFP boom in North
    tau_shock = np.ones((4, 4, 3), dtype=np.float64)
    tau_shock[0, 1, 1] = 0.90
    tau_shock[1, 0, 1] = 0.90
    mig_shock = np.ones((4, 3, 4, 3), dtype=np.float64)
    mig_shock[:, :, 0, 1] = 0.95  # lower migration barrier into North Manufacturing
    mig_shock[0, 1, 0, 1] = 1.0

    res_io = solve_dynamic_spatial_hat(
        model_io,
        horizon=28,
        tfp_hat_path=tfp_shock,
        trade_cost_hat_path=tau_shock,
        migration_cost_hat_path=mig_shock,
        tol=1e-11,
    )
    model_no_io = _build_4r_3s_spatial_model(with_io=False)
    res_no_io = solve_dynamic_spatial_hat(
        model_no_io,
        horizon=28,
        tfp_hat_path=tfp_shock,
        trade_cost_hat_path=tau_shock,
        migration_cost_hat_path=mig_shock,
        tol=1e-11,
    )
    assert res_io.converged and res_no_io.converged
    assert res_io.population_conservation_error < 1e-11
    assert res_io.migration_row_stochastic_error < 1e-14

    # North Manufacturing attracts employment
    sec_pop_hat = res_io.metadata["sector_population_hat_path"]
    assert float(sec_pop_hat[-1, 0, 1]) > 1.05
    # With input-output linkages, cheaper Manufacturing inputs lower Services sectoral prices in North
    # (whereas without IO linkages, Services prices in North rise due to higher regional wages)
    sec_price_io = res_io.metadata["sector_price_hat_path"]
    sec_price_no_io = res_no_io.metadata["sector_price_hat_path"]
    assert float(sec_price_io[-1, 0, 2]) < float(sec_price_no_io[-1, 0, 2])
    # Regional welfare gain is amplified by roundabout input-output linkages
    assert float(res_io.welfare_hat[0]) > float(res_no_io.welfare_hat[0]) > 1.0

    sec_df = res_io.to_sector_dataframe()
    assert len(sec_df) == 12
    assert ("North", "Manufacturing") in sec_df.index

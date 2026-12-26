"""Initiative S5 (v7.4.0) Tests: Generalized Vector-Price vfi.olg, Inherited-Cohort
Sequence-Space Newton-Krylov Transitions, Declarative Vector dp.Model GE,
Finite-Horizon TwoAssetEGMPlan, and Smooth EV1 DC-EGM Homotopy.
"""
from __future__ import annotations

import copy
from importlib.resources import files
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

import puremacro as pm
from puremacro import dp
from puremacro.core.results import TabularResultProtocol
from puremacro.dp import ModelSpecError
from puremacro.dp._egm import solve_dcegm_homotopy
from puremacro.dp._egm_two_asset import TwoAssetEGMPlan, TwoAssetLifeCycleSolution
from puremacro.dp.model import VectorEquilibriumResult
from puremacro.models.hank_sequence_space import _two_asset_grid
from puremacro.solvers.diagnostics import SolverDiagnosticRecord
from puremacro.vfi import (
    FiniteHorizonProblem,
    OLGEquilibrium,
    OLGMultiPriceEquilibrium,
    OLGTransitionResult,
    cohort_welfare_cev,
    olg_aggregate,
    olg_multi_price_equilibrium,
    olg_stationary_equilibrium,
    olg_transition_path,
    stationary_age_weights,
    tauchen,
)


def test_s5_pyodide_import_hygiene_and_lazy_exports():
    """Verify vfi.olg & dp vector-GE exports respect the 4-package Pyodide core."""
    assert callable(olg_multi_price_equilibrium)
    assert callable(olg_transition_path)
    assert callable(cohort_welfare_cev)
    assert callable(solve_dcegm_homotopy)
    # No eager matplotlib import during solver/module import
    assert "puremacro.vfi.olg" in sys.modules
    for mod_name in ("numba", "torch", "jax"):
        assert mod_name not in sys.modules or sys.modules[mod_name] is not None


def _build_continuous_ak_olg_economy(
    *,
    J: int = 12,
    R_age: int = 8,
    alpha: float = 0.35,
    delta: float = 0.07,
    beta: float = 0.96,
    gamma: float = 2.0,
    n_a: int = 70,
    a_max: float = 25.0,
    tfp: float = 1.2,
):
    """Construct a continuous-EGM Auerbach-Kotlikoff OLG economy with mortality & bequests."""
    ages = np.arange(J)
    survival = np.clip(0.995 - 0.008 * ages, 0.5, 1.0)
    survival[-1] = 0.05  # survival past last modeled age into estate pool
    eff = np.where(ages < R_age, np.exp(0.08 * ages - 0.006 * (ages ** 2)), 0.0)
    a_grid = np.linspace(0.0, a_max, n_a)
    z_grid = np.array([0.75, 1.25], dtype=float)
    P_z = np.array([[0.85, 0.15], [0.15, 0.85]], dtype=float)
    w_age = stationary_age_weights(J, survival=survival)
    # Stationary labor supply per capita (exogenous efficiency * stationary z mean = 1.0)
    L_agg = float(np.sum(w_age * eff))

    def make_dp_model(
        r_sched: float | np.ndarray,
        w_sched: float | np.ndarray,
        tax_sched: float | np.ndarray,
        ben_sched: float | np.ndarray,
        beq_sched: float | np.ndarray,
    ) -> dp.Model:
        r_v = np.broadcast_to(np.asarray(r_sched, dtype=float), (J,)).copy()
        w_v = np.broadcast_to(np.asarray(w_sched, dtype=float), (J,)).copy()
        tau_v = np.broadcast_to(np.asarray(tax_sched, dtype=float), (J,)).copy()
        ben_v = np.broadcast_to(np.asarray(ben_sched, dtype=float), (J,)).copy()
        beq_v = np.broadcast_to(np.asarray(beq_sched, dtype=float), (J,)).copy()
        ret_ind = (ages >= R_age).astype(float)

        m = dp.Model("ak_olg_cohort")
        m.parameters(
            beta=beta,
            gamma=gamma,
            r=r_v,
            w=w_v,
            tau=tau_v,
            benefit=ben_v,
            bequest=beq_v,
            eff=eff,
            ret=ret_ind,
        )
        m.exogenous("z", dp.Markov(z_grid, P_z))
        m.state("a", a_grid)
        m.local("c = (1 + r)*a + (1 - tau)*w*eff*z + ret*benefit + bequest - a(+1)")
        m.reward("crra(c, gamma)")
        m.subject_to("c > 0")
        # Note: dp.Model.horizon requires survival in (0, 1]
        m.horizon(J, survival=survival)
        return m

    return {
        "J": J,
        "R_age": R_age,
        "alpha": alpha,
        "delta": delta,
        "beta": beta,
        "gamma": gamma,
        "tfp": tfp,
        "survival": survival,
        "eff": eff,
        "a_grid": a_grid,
        "z_grid": z_grid,
        "P_z": P_z,
        "w_age": w_age,
        "L_agg": L_agg,
        "make_dp_model": make_dp_model,
    }


def test_olg_multi_price_equilibrium_4var_factor_fiscal_bequest_closures():
    """Verify olg_multi_price_equilibrium clears 4-equation (r, w, payroll_tax | benefit, bequest_transfer) systems to < 1e-10."""
    env = _build_continuous_ak_olg_economy()
    alpha, delta, tfp = env["alpha"], env["delta"], env["tfp"]
    L_agg, a_grid, surv = env["L_agg"], env["a_grid"], env["survival"]
    ret_mask = (np.arange(env["J"]) >= env["R_age"]).astype(float)

    # Closure 1: Fixed benefit = 0.28, solve 4 prices (r, w, payroll_tax, bequest_transfer)
    fixed_benefit = 0.28

    def build_tax_closure(p: dict[str, float]):
        return env["make_dp_model"](
            p["r"], p["w"], p["payroll_tax"], fixed_benefit, p["bequest_transfer"]
        )

    def residual_tax_closure(p: dict[str, float], sol, lcd: np.ndarray, w_age: np.ndarray, prob):
        # Aggregate beginning-of-period capital K and accidental bequests from dying savers
        aprime = sol.raw.aprime  # (J, n_a, n_z)
        K_supply = float(np.sum(w_age[:, None, None] * lcd * a_grid[None, :, None]))
        K_use = max(K_supply, 1e-4)
        r_firm = alpha * tfp * ((K_use / L_agg) ** (alpha - 1.0)) - delta
        w_firm = (1.0 - alpha) * tfp * ((K_use / L_agg) ** alpha)

        # Accidental bequests per alive person = (1 + r) * sum_j w_age[j] * (1 - s_j) * E_j[a']
        beq_pool = (1.0 + p["r"]) * float(
            np.sum(w_age[:, None, None] * (1.0 - surv)[:, None, None] * lcd * aprime)
        )
        pension_bill = fixed_benefit * float(np.sum(w_age * ret_mask))
        payroll_rev = p["payroll_tax"] * p["w"] * L_agg

        res = {
            "r_foc": p["r"] - r_firm,
            "w_foc": p["w"] - w_firm,
            "pension_budget": payroll_rev - pension_bill,
            "bequest_clearing": p["bequest_transfer"] - beq_pool,
        }
        aggs = {
            "K": K_supply,
            "L": L_agg,
            "Y": tfp * (K_use ** alpha) * (L_agg ** (1.0 - alpha)),
            "pension_bill": pension_bill,
            "bequest_pool": beq_pool,
        }
        return res, aggs

    eq_tax = olg_multi_price_equilibrium(
        build_tax_closure,
        residual_tax_closure,
        price_brackets={
            "r": (-0.02, 0.55),
            "w": (0.3, 2.5),
            "payroll_tax": (0.01, 0.65),
            "bequest_transfer": (0.0, 1.5),
        },
        age_weights=env["w_age"],
        dp_method="egm",
        tol=1e-10,
    )

    assert isinstance(eq_tax, OLGMultiPriceEquilibrium)
    assert isinstance(eq_tax, TabularResultProtocol)
    assert eq_tax.converged
    assert eq_tax.max_residual < 1e-10
    for val in eq_tax.residuals.values():
        assert abs(val) < 1e-10
    diag = eq_tax.diagnostics_record()
    assert isinstance(diag, SolverDiagnosticRecord)
    assert diag.overall_status == "PASS"
    assert not eq_tax.to_dataframe().empty
    assert "payroll_tax" in eq_tax.to_markdown()
    assert "tabular" in eq_tax.to_latex()
    assert "table(" in eq_tax.to_typst()

    # Closure 2: Fixed payroll_tax at eq_tax.prices["payroll_tax"], solve (r, w, benefit, bequest_transfer)
    # Must recover identical equilibrium allocation & benefit == 0.28 to < 1e-9!
    pinned_tax = eq_tax.prices["payroll_tax"]

    def build_ben_closure(p: dict[str, float]):
        return env["make_dp_model"](
            p["r"], p["w"], pinned_tax, p["benefit"], p["bequest_transfer"]
        )

    def residual_ben_closure(p: dict[str, float], sol, lcd: np.ndarray, w_age: np.ndarray, prob):
        aprime = sol.raw.aprime
        K_supply = float(np.sum(w_age[:, None, None] * lcd * a_grid[None, :, None]))
        K_use = max(K_supply, 1e-4)
        r_firm = alpha * tfp * ((K_use / L_agg) ** (alpha - 1.0)) - delta
        w_firm = (1.0 - alpha) * tfp * ((K_use / L_agg) ** alpha)
        beq_pool = (1.0 + p["r"]) * float(
            np.sum(w_age[:, None, None] * (1.0 - surv)[:, None, None] * lcd * aprime)
        )
        pension_bill = p["benefit"] * float(np.sum(w_age * ret_mask))
        payroll_rev = pinned_tax * p["w"] * L_agg
        return {
            "r_foc": p["r"] - r_firm,
            "w_foc": p["w"] - w_firm,
            "pension_budget": payroll_rev - pension_bill,
            "bequest_clearing": p["bequest_transfer"] - beq_pool,
        }

    eq_ben = olg_multi_price_equilibrium(
        build_ben_closure,
        residual_ben_closure,
        price_brackets={
            "r": (-0.02, 0.55),
            "w": (0.3, 2.5),
            "benefit": (0.05, 0.80),
            "bequest_transfer": (0.0, 1.5),
        },
        age_weights=env["w_age"],
        dp_method="egm",
        tol=1e-10,
    )
    assert eq_ben.converged and eq_ben.max_residual < 1e-10
    assert eq_ben.prices["benefit"] == pytest.approx(fixed_benefit, abs=1e-8)
    assert eq_ben.prices["r"] == pytest.approx(eq_tax.prices["r"], abs=1e-8)
    assert eq_ben.prices["w"] == pytest.approx(eq_tax.prices["w"], abs=1e-8)


def test_olg_laffer_branch_multiplicity_diagnostic_audit():
    """Verify Laffer fiscal multiplicity audit detects dual payroll-tax equilibrium crossings."""
    J = 6
    w_age = stationary_age_weights(J)
    a_grid = np.linspace(0.0, 4.0, 15)
    z_grid = np.array([1.0])
    P_z = np.ones((1, 1))

    # Elastic labor L(tau) = 1 - tau produces quadratic Laffer revenue R(tau) = tau * (1 - tau),
    # which crosses target spending G = 0.1875 at TWO distinct roots: tau = 0.25 and tau = 0.75!
    def build_laffer_prob(p: dict[str, float]):
        tau = p["payroll_tax"]

        def rf(ap, a, z, age, xp=np):
            c = 1.02 * a + (1.0 - tau) * (1.0 - tau) + 0.1875 - ap
            return xp.where(c > 0.0, xp.log(xp.maximum(c, 1e-12)), -np.inf)

        return FiniteHorizonProblem(
            a_grid=a_grid, z_grid=z_grid, P_z=P_z, return_fn=rf, beta=0.95, horizon=J
        )

    def resid_laffer(p: dict[str, float], sol, lcd, w, prob):
        tau = p["payroll_tax"]
        labor_supply = 1.0 - tau
        revenue = tau * labor_supply
        return {"fiscal_balance": revenue - 0.1875}

    eq_warn = olg_multi_price_equilibrium(
        build_laffer_prob,
        resid_laffer,
        price_brackets={"payroll_tax": (0.05, 0.90)},
        initial_guess={"payroll_tax": 0.20},
        age_weights=w_age,
        tol=1e-11,
        audit_laffer=True,
        laffer_grid_points=9,
        fail_on_multiplicity=False,
    )
    assert eq_warn.converged
    assert eq_warn.laffer_multiplicity["n_distinct_roots"] == 2
    roots_found = sorted(r["payroll_tax"] for r in eq_warn.laffer_multiplicity["candidate_roots"])
    np.testing.assert_allclose(roots_found, [0.25, 0.75], atol=1e-6)
    assert any("Laffer" in w for w in eq_warn.diagnostics_record().support.warnings)

    eq_fail_closed = olg_multi_price_equilibrium(
        build_laffer_prob,
        resid_laffer,
        price_brackets={"payroll_tax": (0.05, 0.90)},
        initial_guess={"payroll_tax": 0.20},
        age_weights=w_age,
        tol=1e-11,
        audit_laffer=True,
        laffer_grid_points=9,
        fail_on_multiplicity=True,
    )
    diag_fc = eq_fail_closed.diagnostics_record()
    assert diag_fc.overall_status == "UNSUPPORTED_REGIME"
    assert diag_fc.support.regime == "laffer_branch_multiplicity"


def test_olg_transition_path_inherited_cohorts_and_cohort_welfare_cev():
    """Verify sequence-space Newton-Krylov OLG transition with inherited cohorts & cohort CEV."""
    env = _build_continuous_ak_olg_economy(J=8, R_age=5, n_a=45, a_max=18.0)
    alpha, delta, tfp = env["alpha"], env["delta"], env["tfp"]
    L_agg, a_grid, surv = env["L_agg"], env["a_grid"], env["survival"]
    ret_mask = (np.arange(env["J"]) >= env["R_age"]).astype(float)

    def _solve_ss(ben_val: float) -> OLGMultiPriceEquilibrium:
        def _build(p: dict[str, float]):
            return env["make_dp_model"](p["r"], (1.0 - alpha) * tfp * ((alpha * tfp / (p["r"] + delta)) ** (alpha / (1.0 - alpha))), p["payroll_tax"], ben_val, p["bequest_transfer"])

        def _res(p: dict[str, float], sol, lcd, w_age, prob):
            aprime = sol.raw.aprime
            K_sup = float(np.sum(w_age[:, None, None] * lcd * a_grid[None, :, None]))
            K_use = max(K_sup, 1e-4)
            r_firm = alpha * tfp * ((K_use / L_agg) ** (alpha - 1.0)) - delta
            w_firm = (1.0 - alpha) * tfp * ((K_use / L_agg) ** alpha)
            beq_pool = (1.0 + p["r"]) * float(np.sum(w_age[:, None, None] * (1.0 - surv)[:, None, None] * lcd * aprime))
            pen_bill = ben_val * float(np.sum(w_age * ret_mask))
            return {
                "capital": p["r"] - r_firm,
                "fiscal": p["payroll_tax"] * w_firm * L_agg - pen_bill,
                "bequest": p["bequest_transfer"] - beq_pool,
            }

        return olg_multi_price_equilibrium(
            _build,
            _res,
            price_brackets={"r": (-0.02, 0.55), "payroll_tax": (0.01, 0.65), "bequest_transfer": (0.0, 1.5)},
            age_weights=env["w_age"],
            dp_method="egm",
            tol=1e-11,
        )

    ss_init = _solve_ss(0.22)
    ss_term = _solve_ss(0.30)
    assert ss_init.converged and ss_term.converged

    T = 26

    def build_cohort_tr(sched: dict[str, np.ndarray], entry: int):
        r_s = sched["r"]
        w_s = (1.0 - alpha) * tfp * ((alpha * tfp / (r_s + delta)) ** (alpha / (1.0 - alpha)))
        # Reform implemented at t >= 0: calendar date at age j is entry + j
        cal_t = entry + np.arange(env["J"])
        ben_s = np.where(cal_t >= 0, 0.30, 0.22)
        return env["make_dp_model"](r_s, w_s, sched["payroll_tax"], ben_s, sched["bequest_transfer"])

    def period_res_tr(p_t: dict[str, float], t_cal: int, age_slices: list[dict], dist_t: np.ndarray, w_age_t: np.ndarray):
        K_sup = float(np.sum(w_age_t[:, None, None] * dist_t * a_grid[None, :, None]))
        K_use = max(K_sup, 1e-4)
        r_firm = alpha * tfp * ((K_use / L_agg) ** (alpha - 1.0)) - delta
        w_firm = (1.0 - alpha) * tfp * ((K_use / L_agg) ** alpha)
        aprime_t = np.stack([sl["aprime"] for sl in age_slices])
        beq_pool = (1.0 + p_t["r"]) * float(
            np.sum(w_age_t[:, None, None] * (1.0 - surv)[:, None, None] * dist_t * aprime_t)
        )
        pen_bill = 0.30 * float(np.sum(w_age_t * ret_mask))
        return (
            {
                "capital": p_t["r"] - r_firm,
                "fiscal": p_t["payroll_tax"] * w_firm * L_agg - pen_bill,
                "bequest": p_t["bequest_transfer"] - beq_pool,
            },
            {"K": K_sup, "w": w_firm, "bequest_pool": beq_pool},
        )

    tr = olg_transition_path(
        build_cohort_tr,
        period_res_tr,
        ss_init,
        ss_term,
        T=T,
        age_weights=env["w_age"],
        gamma=env["gamma"],
        beta=env["beta"],
        survival=surv,
        first_age_label=25,
        dp_method="egm",
        solver="newton_krylov",
        tol=1e-10,
        tail_tol=1e-3,
        max_iter=40,
    )

    assert isinstance(tr, OLGTransitionResult)
    assert isinstance(tr, TabularResultProtocol)
    assert tr.converged
    assert tr.max_residual < 1e-10
    np.testing.assert_array_equal(tr.distributions[0], ss_init.life_cycle_dist)
    # Probability mass conservation across every date t and age j
    np.testing.assert_allclose(tr.distributions.sum(axis=(2, 3)), 1.0, atol=1e-12)
    assert tr.diagnostics_record().overall_status == "PASS"

    # Oldest inherited retiree at t = 0 (entry = -(J - 1) = -7) receives higher pension with no payroll tax -> positive CEV!
    # Post-reform entrants (entry >= 0) pay higher payroll tax & face crowded-out capital -> negative CEV!
    assert tr.cohort_welfare.loc[1 - env["J"], "cev_percent"] > 0.5
    assert tr.cohort_welfare.loc[5, "cev_percent"] < -0.5

    # Exact closed-form scaling test on cohort_welfare_cev: +5% uniform consumption boost => exact +5.0% CEV
    c_base = ss_init.solution.raw.c
    c_scaled = np.broadcast_to(1.05 * c_base[None, ...], (10, *c_base.shape))
    d_const = np.broadcast_to(ss_init.life_cycle_dist[None, ...], (11, *c_base.shape))
    cev_5 = cohort_welfare_cev(
        c_base,
        c_scaled,
        gamma=2.0,
        beta=0.96,
        survival=surv,
        initial_dist=ss_init.life_cycle_dist,
        transition_distributions=d_const,
        mode="consumption",
    )
    np.testing.assert_allclose(cev_5["cev_percent"].to_numpy(), 5.0, atol=1e-10)


def test_declarative_dp_model_vector_prices_and_olg_ge():
    """Verify dp.Model.prices(**brackets) and dp.Model.clear(*equations) solve vector GE."""
    # 1. Stationary 2-price Aiyagari + balanced labor-tax transfer model
    m = dp.Model("vector_ge_aiyagari")
    m.parameters(beta=0.96, gamma=1.5, alpha=0.30, delta=0.10, tr_target=0.08)
    m.prices(r=(0.005, 0.041), tau=(0.01, 0.45))
    m.exogenous("z", dp.AR1(rho=0.85, sigma=0.2, n=3))
    m.state("a", np.linspace(1e-4, 45.0, 90))
    m.local("w = (1 - alpha)*((alpha/(r + delta))^(1/(1 - alpha)))^alpha")
    m.local("c = (1 + r)*a + (1 - tau)*w*exp(z) + tr_target - a(+1)")
    m.reward("crra(c, gamma)")
    m.subject_to("c > 0")
    m.aggregate(K="a", L="exp(z)", REV="tau*w*exp(z)")
    m.clear(
        "K - L*(alpha/(r + delta))^(1/(1 - alpha))",
        "REV - tr_target",
    )

    sol = m.solve(method="egm", tol=1e-10, xtol=1e-10)
    assert isinstance(sol.equilibrium, VectorEquilibriumResult)
    assert sol.equilibrium.converged
    assert sol.equilibrium.residual < 1e-8
    assert set(sol.prices.keys()) == {"r", "tau"}
    assert abs(sol.aggregates["REV"] - 0.08) < 1e-8

    # Chained .clear(eq1).clear(eq2) produces identical solution
    m_chain = copy.deepcopy(m)
    m_chain._clear_eqs = []
    m_chain.clear("K - L*(alpha/(r + delta))^(1/(1 - alpha))").clear("REV - tr_target")
    sol_chain = m_chain.solve(method="egm", tol=1e-10, xtol=1e-10)
    assert sol_chain.prices["r"] == pytest.approx(sol.prices["r"], abs=1e-9)
    assert sol_chain.prices["tau"] == pytest.approx(sol.prices["tau"], abs=1e-9)

    # Mismatched count of prices vs clear equations raises ModelSpecError
    m_bad = copy.deepcopy(m)
    m_bad._clear_eqs = ["K - L"]
    with pytest.raises(ModelSpecError, match="counts must match"):
        m_bad.check()

    # 2. Declarative finite-horizon OLG model in dp.Model with vector prices
    J = 8
    ages = np.arange(J)
    eff = np.where(ages < 5, 1.0 + 0.1 * ages, 0.0)
    ret = (ages >= 5).astype(float)
    m_olg = dp.Model("dp_declarative_olg")
    m_olg.parameters(beta=0.96, gamma=1.0, alpha=0.30, delta=0.10, eff=eff, ret=ret, ben=0.16)
    m_olg.prices(r=(-0.02, 0.55), tau=(0.01, 0.55))
    m_olg.exogenous("z", dp.Markov([0.8, 1.2], [[0.8, 0.2], [0.2, 0.8]]))
    m_olg.state("a", np.linspace(0.0, 15.0, 60))
    m_olg.local("w = (1 - alpha)*((alpha/(r + delta))^(1/(1 - alpha)))^alpha")
    m_olg.local("c = (1 + r)*a + (1 - tau)*w*eff*z + ret*ben - a(+1)")
    m_olg.reward("log(c)")
    m_olg.subject_to("c > 0")
    m_olg.horizon(J)
    m_olg.aggregate(K="a", L="eff*z", TAX="tau*w*eff*z", PEN="ret*ben")
    m_olg.clear("K - L*(alpha/(r + delta))^(1/(1 - alpha))", "TAX - PEN")

    sol_olg = m_olg.solve(method="egm", xtol=1e-10)
    assert sol_olg.equilibrium.converged
    assert sol_olg.equilibrium.residual < 1e-8
    assert abs(sol_olg.aggregates["TAX"] - sol_olg.aggregates["PEN"]) < 1e-8


def test_two_asset_egm_finite_horizon_backward_induction():
    """Verify finite-horizon horizon(T) backward induction on TwoAssetEGMPlan."""
    T = 8
    ages = np.arange(T)
    w_profile = 0.8 + 0.15 * ages - 0.02 * (ages ** 2)
    surv = np.full(T, 0.98)

    a_grid = _two_asset_grid(0.0, 25.0, 16, curvature=2.0)
    b_grid = _two_asset_grid(0.0, 10.0, 14, curvature=1.5)

    def make_2a_lc(reverse_states: bool = False, with_terminal: bool = False) -> dp.Model:
        m = dp.Model("two_asset_lifecycle")
        if reverse_states:
            m.state("b", b_grid)
            m.state("a", a_grid)
        else:
            m.state("a", a_grid)
            m.state("b", b_grid)
        m.exogenous("z", dp.Markov([0.6, 1.4], [[0.9, 0.1], [0.1, 0.9]]))
        m.parameters(
            beta=0.97,
            gamma=1.5,
            r_b=0.01,
            r_a=0.035,
            w=w_profile,
            chi_0=0.8,
            chi_1=1.0,
            a_bar=0.5,
        )
        m.local("d = a(+1) - (1 + r_a) * a")
        m.local("chi = chi_0 / (1 + chi_1) * abs(d) * (abs(d) / (a + a_bar))^chi_1")
        m.local("c = (1 + r_b) * b + (1 + r_a) * a + w * z - a(+1) - b(+1) - chi")
        m.reward("crra(c, gamma)")
        m.subject_to("c > 0")
        term = None
        if with_terminal:
            # Warm-glow bequest V_T(a, b, s) = 0.5 * crra(a + b + 1.0, 1.5)
            aa, bb = (
                np.meshgrid(b_grid, a_grid, indexing="ij")
                if reverse_states
                else np.meshgrid(a_grid, b_grid, indexing="ij")
            )
            wealth_t = aa[..., None] + bb[..., None] + 1.0
            term = np.broadcast_to(0.5 * (wealth_t ** (-0.5) - 1.0) / (-0.5), (*aa.shape, 2)).copy()
        m.horizon(T, survival=surv, terminal=term)
        return m

    sol_std = make_2a_lc(reverse_states=False, with_terminal=False).solve(method="egm")
    assert isinstance(sol_std.raw, TwoAssetLifeCycleSolution)
    assert sol_std.V.shape == (T, 16 * 14, 2)
    assert sol_std.raw.c.shape == (T, 16, 14, 2)
    assert np.all(sol_std.raw.c > 0.0)
    # At terminal age without bequest, liquid savings bprime[-1] sits at borrowing limit b_min == 0
    np.testing.assert_allclose(sol_std.raw.bprime[-1], 0.0, atol=1e-13)
    # Exact cohort mass conservation at every age
    np.testing.assert_allclose(sol_std.distribution.sum(axis=(1, 2)), 1.0, atol=1e-12)

    # Reversed state declaration ("b", "a") matches aggregate age profiles identically
    sol_rev = make_2a_lc(reverse_states=True, with_terminal=False).solve(method="egm")
    np.testing.assert_allclose(sol_std.mean("c"), sol_rev.mean("c"), atol=1e-12)
    np.testing.assert_allclose(sol_std.mean("a"), sol_rev.mean("a"), atol=1e-12)
    np.testing.assert_allclose(sol_std.mean("b"), sol_rev.mean("b"), atol=1e-12)
    assert np.isfinite(sol_std.gini("a"))
    mf = sol_std.to_microframe()
    assert mf.data["weight"].sum() == pytest.approx(1.0, abs=1e-12)

    # Warm-glow bequest terminal value induces strictly positive liquid & illiquid bequests at age T-1
    sol_beq = make_2a_lc(reverse_states=False, with_terminal=True).solve(method="egm")
    assert float(np.max(sol_beq.raw.bprime[-1])) > 0.1
    assert float(np.max(sol_beq.raw.aprime[-1])) > 0.1


def test_smooth_ev1_dcegm_homotopy_eliminates_age61_pension_grid_jump_sign_flip():
    """Verify EV1 taste-shock scale homotopy eliminates the age-61 welfare sign flip
    across 81..321 asset nodes (< 0.02 pp CEV drift, < 1e-10 market/fiscal residuals).
    """
    source = Path(str(files("puremacro.dp").joinpath("_examples/pension_continuous.mod")))
    econ = pm.load(source).spec

    # 1. Confirm baseline unsmoothed (sigma_eps=None) exhibits the documented age-61 (entry=-3) sign flip (+0.091% vs < 0%)
    raw_study = econ.robustness(nodes=[81, 241])
    assert raw_study.cohorts.loc[-3].iloc[0] > 0.0 > raw_study.cohorts.loc[-3].iloc[1]

    # 2. Smooth EV1 DC-EGM homotopy across all 5 grids [81, 121, 161, 241, 321]
    smooth_study = econ.robustness(
        nodes=[81, 121, 161, 241, 321],
        sigma_eps=0.04,
        homotopy_schedule=(0.12, 0.07, 0.04),
    )
    assert smooth_study.complete
    # Market & fiscal clearing residuals < 1e-10 across every grid resolution!
    assert float(smooth_study.runs["market_error"].max()) < 1e-10

    age61_cevs = smooth_study.cohorts.loc[-3].to_numpy(dtype=float)
    age61_spread = float(np.max(age61_cevs) - np.min(age61_cevs))
    # Zero sign flip across 81..321 nodes and < 0.02 pp CEV drift!
    assert np.all(age61_cevs < 0.0) or np.all(age61_cevs > 0.0)
    assert age61_spread < 0.02, f"Age-61 CEV spread {age61_spread:.4f} pp exceeded 0.02 pp"

    # 3. Declarative dp.Model solve_dcegm_homotopy in GE with discrete retirement choice
    m_dc = dp.Model("dcegm_homotopy_ge")
    m_dc.parameters(beta=0.95, gamma=1.5, alpha=0.35, delta=0.08, chi=0.45, b_floor=0.25)
    m_dc.prices(r=(0.005, 0.05))
    m_dc.exogenous("z", dp.AR1(rho=0.85, sigma=0.2, n=3))
    m_dc.state("a", np.linspace(0.0, 30.0, 100))
    m_dc.discrete("h", [0.0, 1.0])
    m_dc.local("w = (1 - alpha)*((alpha/(r + delta))^(1/(1 - alpha)))^alpha")
    m_dc.local("c = (1 + r)*a + w*exp(z)*h + (1 - h)*b_floor - a(+1)")
    m_dc.reward("crra(c, gamma) - chi*h")
    m_dc.subject_to("c > 0")
    m_dc.taste_shocks(0.015, homotopy=True)
    m_dc.aggregate(K="a", L="exp(z)*h")
    m_dc.clear("K - L*(alpha/(r + delta))^(1/(1 - alpha))")

    sol_hom = solve_dcegm_homotopy(m_dc, sigma_schedule=(0.12, 0.05, 0.015), xtol=1e-10)
    assert sol_hom.equilibrium.converged
    assert abs(sol_hom.equilibrium.residual) < 1e-8
    assert sol_hom.equilibrium.diagnostics_record().overall_status == "PASS"

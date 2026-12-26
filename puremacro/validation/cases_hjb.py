"""Validation cases for the ``hjb`` subsystem (continuous-time Achdou, Han,
Lasry, Lions & Moll 2022 implicit upwind HJB, adjoint Kolmogorov Forward
Equation, and continuous-time Aiyagari general equilibrium).

All checks execute strictly on the 4-package Pyodide core (numpy + scipy sparse):

* ANALYTICAL — the unconstrained CRRA wealth-consumption ("cake-eating") HJB
  solution matches Merton's closed-form linear consumption rule and power value
  function; the adjoint KFE stationary density on a non-uniform grid integrates
  to unit total mass, satisfies ``A^T (g * w) = 0``, and recovers the exact
  continuous-time Markov income marginal; the borrowing constraint enforces
  zero backward drift and exact cash-on-hand consumption at ``a_min`` for
  constrained low-income households; and incomplete-markets precautionary
  savings strictly depress the equilibrium interest rate below the discount
  rate (``r*(gamma=3.0) < r*(gamma=1.5) < rho``).
* INTERNAL — at the solved continuous-time Aiyagari general equilibrium,
  capital demand equals integrated household wealth supply and stationary KFE
  aggregate consumption equals net Cobb-Douglas output ``Y* - delta K*``.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ._model import Mechanism, Tol, ValidationCase

_CAKE = {"r": 0.03, "rho": 0.05, "gamma": 2.0, "a_min": 4.0, "a_max": 20.0, "Na": 600}


# ---------------------------------------------------------------------------
# 1. Merton / CRRA continuous-time cake-eating closed form
# ---------------------------------------------------------------------------
def _hjb_cake_eating() -> dict:
    from puremacro.vfi.hjb_achdou import solve_hjb_achdou

    sol = solve_hjb_achdou(
        r_rate=_CAKE["r"],
        w_rate=0.0,
        rho_val=_CAKE["rho"],
        gamma_r=_CAKE["gamma"],
        Na=int(_CAKE["Na"]),
        a_min=_CAKE["a_min"],
        a_max=_CAKE["a_max"],
        e_grid=np.array([1.0]),
        compute_kfe=False,
    )
    return {
        "converged": float(sol.converged),
        "c_policy": np.asarray(sol.c_policy[:, 0], dtype=float),
        "V": np.asarray(sol.V[:, 0], dtype=float),
    }


def _ref_hjb_cake_eating() -> dict:
    r, rho, gamma = _CAKE["r"], _CAKE["rho"], _CAKE["gamma"]
    a_grid = np.linspace(_CAKE["a_min"], _CAKE["a_max"], int(_CAKE["Na"]))
    mu = (rho - (1.0 - gamma) * r) / gamma
    c_exact = mu * a_grid
    v_exact = (mu ** (-gamma)) * (a_grid ** (1.0 - gamma)) / (1.0 - gamma)
    return {
        "converged": 1.0,
        "c_policy": c_exact,
        "V": v_exact,
    }


# ---------------------------------------------------------------------------
# 2. Adjoint KFE density conservation & CTMC marginal on a non-uniform grid
# ---------------------------------------------------------------------------
def _hjb_kfe_conservation_and_marginal() -> dict:
    from puremacro.vfi.hjb_achdou import _quadrature_weights, solve_hjb_achdou

    # Curved non-uniform asset grid + asymmetric 3-state Poisson income generator
    u = np.linspace(0.0, 1.0, 120)
    a_grid = 25.0 * (u ** 1.8)
    e_grid = np.array([0.4, 1.0, 1.8])
    A_z = np.array(
        [
            [-0.30, 0.25, 0.05],
            [0.15, -0.35, 0.20],
            [0.05, 0.35, -0.40],
        ]
    )
    sol = solve_hjb_achdou(
        r_rate=0.025,
        w_rate=1.0,
        rho_val=0.05,
        gamma_r=2.0,
        a_grid=a_grid,
        e_grid=e_grid,
        A_z=A_z,
        compute_kfe=True,
    )
    w_a = _quadrature_weights(a_grid)
    g = np.asarray(sol.g_dist, dtype=float)
    node_mass = (g * w_a[:, None]).ravel(order="F")
    kfe_null_res = float(np.max(np.abs(sol.A_generator.T @ node_mass)))
    income_marginal = np.sum(g * w_a[:, None], axis=0)
    return {
        "total_mass": float(np.sum(node_mass)),
        "min_neg_part": float(np.minimum(np.min(g), 0.0)),
        "kfe_null_residual": kfe_null_res,
        "income_marginal": income_marginal,
    }


def _ref_hjb_kfe_marginal() -> dict:
    A_z = np.array(
        [
            [-0.30, 0.25, 0.05],
            [0.15, -0.35, 0.20],
            [0.05, 0.35, -0.40],
        ]
    )
    # Solve A_z^T pi = 0, sum(pi) = 1 analytically via linear system
    M = A_z.T.copy()
    M[0, :] = 1.0
    pi_exact = np.linalg.solve(M, np.array([1.0, 0.0, 0.0]))
    return {
        "total_mass": 1.0,
        "min_neg_part": 0.0,
        "kfe_null_residual": 0.0,
        "income_marginal": pi_exact,
    }


# ---------------------------------------------------------------------------
# 3. Borrowing-constraint state boundary condition at a_min
# ---------------------------------------------------------------------------
def _hjb_borrowing_constraint_boundary() -> dict:
    from puremacro.vfi.hjb_achdou import solve_hjb_achdou

    a_min = -0.5
    r, w = 0.02, 1.0
    e_grid = np.array([0.35, 1.35])
    sol = solve_hjb_achdou(
        r_rate=r,
        w_rate=w,
        rho_val=0.05,
        gamma_r=2.0,
        Na=120,
        a_min=a_min,
        a_max=25.0,
        e_grid=e_grid,
        compute_kfe=True,
    )
    cash_flow_low = r * a_min + w * e_grid[0]
    # Low-income household at a_min with r < rho is borrowing-constrained:
    # backward drift is forbidden, so s(a_min, e_0) == 0 and c(a_min, e_0) == r*a_min + w*e_0.
    return {
        "s_low_at_amin": float(sol.s_drift[0, 0]),
        "c_low_minus_cashflow": float(sol.c_policy[0, 0] - cash_flow_low),
        "amin_neg_drift_violation": float(np.max(np.maximum(-sol.s_drift[0, :], 0.0))),
        "amax_pos_drift_violation": float(np.max(np.maximum(sol.s_drift[-1, :], 0.0))),
    }


# ---------------------------------------------------------------------------
# 4 & 5. Continuous-time Aiyagari precautionary rate ordering & GE clearing
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _aiyagari_pair():
    from puremacro.vfi.hjb_achdou import solve_aiyagari_continuous_hjb

    ge_15 = solve_aiyagari_continuous_hjb(
        alpha=0.33,
        delta=0.05,
        rho_val=0.05,
        gamma_r=1.5,
        Na=80,
        a_min=0.0,
        a_max=30.0,
        tol_ge=1e-6,
    )
    ge_30 = solve_aiyagari_continuous_hjb(
        alpha=0.33,
        delta=0.05,
        rho_val=0.05,
        gamma_r=3.0,
        Na=80,
        a_min=0.0,
        a_max=30.0,
        tol_ge=1e-6,
    )
    return ge_15, ge_30


def _hjb_aiyagari_precautionary_ordering() -> dict:
    ge_15, ge_30 = _aiyagari_pair()
    rho, alpha, delta = 0.05, 0.33, 0.05
    # Complete-markets representative-agent steady-state capital at r_RA = rho:
    K_ra = ge_15.L_star * ((alpha / (rho + delta)) ** (1.0 / (1.0 - alpha)))
    return {
        "rho_minus_r_gamma15": float(rho - ge_15.r_star),
        "r_drop_gamma15_to_gamma30": float(ge_15.r_star - ge_30.r_star),
        "precautionary_capital_excess": float(ge_15.K_star - K_ra),
    }


def _hjb_aiyagari_ge_walras_and_focs() -> dict:
    from puremacro.vfi.hjb_achdou import _quadrature_weights

    ge_15, _ = _aiyagari_pair()
    delta = 0.05
    sol = ge_15.hjb_solution
    w_a = _quadrature_weights(sol.a_grid)

    # Aggregate consumption from KFE density must equal net output Y* - delta K*
    C_agg = float(np.sum(sol.c_policy * ge_15.g_dist * w_a[:, None]))
    factor_income = float((ge_15.r_star + delta) * ge_15.K_star + ge_15.w_star * ge_15.L_star)
    return {
        "converged": float(ge_15.converged),
        "Ks_star": float(ge_15.Ks_star),
        "C_agg": C_agg,
        "factor_income": factor_income,
    }


def _ref_hjb_aiyagari_ge_walras_and_focs() -> dict:
    ge_15, _ = _aiyagari_pair()
    delta = 0.05
    return {
        "converged": 1.0,
        "Ks_star": float(ge_15.Kd_star),
        "C_agg": float(ge_15.Y_star - delta * ge_15.K_star),
        "factor_income": float(ge_15.Y_star),
    }


CASES: list[ValidationCase] = [
    ValidationCase(
        id="hjb.merton_cake_eating_closed_form",
        subsystem="hjb",
        title="Upwind HJB reproduces the CRRA continuous-time wealth-consumption closed form",
        title_es="El HJB upwind reproduce la solución en forma cerrada de consumo-riqueza CRRA en tiempo continuo",
        mechanism=Mechanism.ANALYTICAL,
        compute=_hjb_cake_eating,
        reference=_ref_hjb_cake_eating,
        tol=Tol.NUMERIC,
        citation=(
            "Merton, R. C. (1969), 'Lifetime Portfolio Selection under Uncertainty: The "
            "Continuous-Time Case', REStat 51(3), 247-257; Achdou, Y., Han, J., Lasry, "
            "J.-M., Lions, P.-L., and Moll, B. (2022), REStud 89(1), 45-86: with w = 0, "
            "da = (r a - c) dt and CRRA utility give c*(a) = [(rho - (1-gamma)r)/gamma] a."
        ),
    ),
    ValidationCase(
        id="hjb.kfe_density_conservation_and_income_marginal",
        subsystem="hjb",
        title="Adjoint KFE on a non-uniform grid conserves unit mass and recovers the CTMC income marginal",
        title_es="La ecuación adjunta KFE en malla no uniforme conserva masa unitaria y recupera la marginal CTMC del ingreso",
        mechanism=Mechanism.ANALYTICAL,
        compute=_hjb_kfe_conservation_and_marginal,
        reference=_ref_hjb_kfe_marginal,
        tol=Tol.EXACT,
        citation=(
            "Achdou, Y., Han, J., Lasry, J.-M., Lions, P.-L., and Moll, B. (2022), "
            "'Income and Wealth Distribution in Macroeconomics: A Continuous-Time "
            "Approach', REStud 89(1), 45-86, Section 2.3: the discrete KFE operator is "
            "the exact transpose A^T of the upwind HJB M-matrix generator, guaranteeing "
            "non-negative unit-mass densities and exact Poisson income marginals."
        ),
    ),
    ValidationCase(
        id="hjb.borrowing_constraint_state_boundary",
        subsystem="hjb",
        title="Borrowing limit enforces state-constraint boundary s(a_min, e_low) = 0 and c = r a_min + w e_low",
        title_es="El límite de endeudamiento impone la condición de frontera s(a_min, e_bajo) = 0 y c = r a_min + w e_bajo",
        mechanism=Mechanism.ANALYTICAL,
        compute=_hjb_borrowing_constraint_boundary,
        reference=lambda: {
            "s_low_at_amin": 0.0,
            "c_low_minus_cashflow": 0.0,
            "amin_neg_drift_violation": 0.0,
            "amax_pos_drift_violation": 0.0,
        },
        tol=Tol.EXACT,
        citation=(
            "Achdou et al. (2022), REStud 89(1), eqs. (8)-(10): state-constraint boundary "
            "conditions in viscosity-solution upwind finite differences forbid outward "
            "drift at a_min and bind low-income consumption to cash flow r a_min + w e_1."
        ),
    ),
    ValidationCase(
        id="hjb.aiyagari_precautionary_rate_ordering",
        subsystem="hjb",
        title="Continuous-time Aiyagari equilibrium satisfies r*(gamma=3) < r*(gamma=1.5) < rho and K* > K_RA",
        title_es="El equilibrio de Aiyagari en tiempo continuo cumple r*(gamma=3) < r*(gamma=1.5) < rho y K* > K_AR",
        mechanism=Mechanism.ANALYTICAL,
        compute=_hjb_aiyagari_precautionary_ordering,
        reference=lambda: {
            "rho_minus_r_gamma15": 0.01,
            "r_drop_gamma15_to_gamma30": 0.01,
            "precautionary_capital_excess": 1.0,
        },
        tol=Tol.QUALITATIVE,
        citation=(
            "Aiyagari, S. R. (1994), 'Uninsured Idiosyncratic Risk and Aggregate Saving', "
            "QJE 109(3), 659-684; Achdou et al. (2022), REStud 89(1), Proposition 3: "
            "uninsurable income jumps induce precautionary wealth accumulation above "
            "complete-markets capital K_RA, depressing r* strictly below rho."
        ),
    ),
    ValidationCase(
        id="hjb.aiyagari_ge_walras_and_euler_exhaustion",
        subsystem="hjb",
        title="Continuous-time Aiyagari GE clears capital and goods markets (C* = Y* - delta K*)",
        title_es="El equilibrio general de Aiyagari en tiempo continuo vacía los mercados de capital y bienes (C* = Y* - delta K*)",
        mechanism=Mechanism.INTERNAL,
        compute=_hjb_aiyagari_ge_walras_and_focs,
        reference=_ref_hjb_aiyagari_ge_walras_and_focs,
        tol=Tol.TIGHT,
        citation=(
            "Achdou et al. (2022), REStud 89(1), Section 3: integrating the household "
            "drift s(a,e) = r* a + w* e - c(a,e) against the stationary KFE density "
            "(where int s g da = 0) combined with Cobb-Douglas factor exhaustion yields "
            "exact aggregate goods clearing C* = Y* - delta K*."
        ),
    ),
]

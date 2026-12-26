"""Validation cases for the ``spatial_ge`` subsystem (quantitative spatial
general equilibrium: Allen & Arkolakis 2014 continuous-space trade/mobility GE
and Caliendo, Dvorkin & Parro 2019 dynamic migration hat-algebra).

All checks run on the 4-package Pyodide core (``backend="numpy"``) with zero
external dependencies or frozen goldens:

* ANALYTICAL — ``AllenArkolakisModel`` reproduces the exact closed-form price
  index, bilateral trade shares, population, and equalized welfare on a
  symmetric equidistant geography, as well as the exact heterogeneous
  population distribution ``L_i propto (a_i A_i)^{-1/(alpha+beta)}`` in the
  prohibitive-trade autarky limit; ``solve_dynamic_spatial_hat`` reproduces the
  exact closed-form price, real-wage, continuation-value, and welfare-hat
  trajectories ``W_hat = a_bar^{1/(1-beta)}`` under a uniform permanent TFP
  shock.
* INTERNAL — asymmetric 2D geographic ``AllenArkolakisModel`` satisfies
  Walrasian regional trade balance (sales = expenditure in every region),
  population conservation, and spatial utility equalization; dynamic spatial
  hat-algebra preserves a stationary baseline identically under unit shocks.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ._model import Mechanism, Tol, ValidationCase

_SYM: dict[str, float] = {"N": 5.0, "tau_off": 1.6, "theta": 4.0, "alpha": 0.10, "beta": -0.30, "A0": 1.4, "a0": 1.2, "L_bar": 10.0}
_AUT: dict[str, Any] = {
    "A_bar": np.array([0.8, 1.1, 1.5, 2.0]),
    "a_bar": np.array([1.3, 0.9, 1.2, 1.0]),
    "theta": 4.0,
    "alpha": 0.10,
    "beta": -0.35,
    "L_bar": 8.0,
}


# ---------------------------------------------------------------------------
# 1. Allen-Arkolakis (2014) symmetric-geography closed form
# ---------------------------------------------------------------------------
def _aa_symmetric_closed_form() -> dict:
    from puremacro.spatial.allen_arkolakis import AllenArkolakisModel

    N = int(_SYM["N"])
    tau = np.full((N, N), _SYM["tau_off"], dtype=float)
    np.fill_diagonal(tau, 1.0)
    model = AllenArkolakisModel(
        trade_costs=tau,
        fundamental_productivity=np.full(N, _SYM["A0"]),
        fundamental_amenity=np.full(N, _SYM["a0"]),
        theta=_SYM["theta"],
        alpha=_SYM["alpha"],
        beta=_SYM["beta"],
        total_population=_SYM["L_bar"],
    )
    res = model.solve_equilibrium(tol=1e-11, backend="numpy")
    off_mask = ~np.eye(N, dtype=bool)
    return {
        "converged": float(res.converged),
        "wages": res.wages,
        "population": res.population,
        "price_index": res.price_index,
        "own_trade_share": np.diag(res.trade_shares),
        "cross_trade_share": res.trade_shares[off_mask],
        "welfare": float(res.welfare),
    }


def _ref_aa_symmetric_closed_form() -> dict:
    N = int(_SYM["N"])
    tau_off, theta = _SYM["tau_off"], _SYM["theta"]
    alpha, beta = _SYM["alpha"], _SYM["beta"]
    A0, a0, L_bar = _SYM["A0"], _SYM["a0"], _SYM["L_bar"]

    L_i = L_bar / N
    A_eff = A0 * (L_i ** alpha)
    cma_factor = 1.0 + (N - 1) * (tau_off ** (-theta))
    P_i = (1.0 / A_eff) * (cma_factor ** (-1.0 / theta))
    pi_own = 1.0 / cma_factor
    pi_cross = (tau_off ** (-theta)) / cma_factor
    welfare = a0 * (L_i ** beta) * (1.0 / P_i)
    return {
        "converged": 1.0,
        "wages": np.ones(N),
        "population": np.full(N, L_i),
        "price_index": np.full(N, P_i),
        "own_trade_share": np.full(N, pi_own),
        "cross_trade_share": np.full(N * (N - 1), pi_cross),
        "welfare": float(welfare),
    }


# ---------------------------------------------------------------------------
# 2. Allen-Arkolakis heterogeneous autarky limit closed form
# ---------------------------------------------------------------------------
def _aa_heterogeneous_autarky_closed_form() -> dict:
    from puremacro.spatial.allen_arkolakis import AllenArkolakisModel

    N = len(_AUT["A_bar"])
    tau = np.full((N, N), 1e8, dtype=float)
    np.fill_diagonal(tau, 1.0)
    model = AllenArkolakisModel(
        trade_costs=tau,
        fundamental_productivity=_AUT["A_bar"],
        fundamental_amenity=_AUT["a_bar"],
        theta=_AUT["theta"],
        alpha=_AUT["alpha"],
        beta=_AUT["beta"],
        total_population=_AUT["L_bar"],
    )
    res = model.solve_equilibrium(tol=1e-11, max_iter=4000, backend="numpy")
    return {
        "converged": float(res.converged),
        "population": res.population,
        "real_wages": res.real_wages,
        "own_trade_shares": np.diag(res.trade_shares),
        "welfare": float(res.welfare),
    }


def _ref_aa_heterogeneous_autarky_closed_form() -> dict:
    A_bar, a_bar = _AUT["A_bar"], _AUT["a_bar"]
    alpha, beta, L_bar = _AUT["alpha"], _AUT["beta"], _AUT["L_bar"]
    # In autarky (pi_ii = 1), w_i / P_i = A_bar_i * L_i^alpha, so
    # u_i = a_bar_i * A_bar_i * L_i^{alpha + beta} = u_bar  (with alpha + beta < 0)
    exponent = -1.0 / (alpha + beta)
    weights = (a_bar * A_bar) ** exponent
    L_star = L_bar * (weights / np.sum(weights))
    real_wages = A_bar * (L_star ** alpha)
    u_star = float(a_bar[0] * A_bar[0] * (L_star[0] ** (alpha + beta)))
    return {
        "converged": 1.0,
        "population": L_star,
        "real_wages": real_wages,
        "own_trade_shares": np.ones(len(A_bar)),
        "welfare": u_star,
    }


# ---------------------------------------------------------------------------
# 3. Walrasian bilateral spatial trade balance & utility equalization
# ---------------------------------------------------------------------------
def _aa_walras_trade_balance() -> dict:
    from puremacro.spatial.allen_arkolakis import AllenArkolakisModel

    coords = np.array(
        [[0.0, 0.0], [1.2, 0.3], [2.5, 1.1], [0.4, 2.0], [1.9, 2.4], [3.1, 0.2]]
    )
    A_bar = np.array([1.4, 1.0, 1.25, 0.9, 1.15, 0.85])
    a_bar = np.array([1.0, 1.2, 0.95, 1.1, 1.05, 1.3])
    model = AllenArkolakisModel.from_coordinates(
        coords,
        fundamental_productivity=A_bar,
        fundamental_amenity=a_bar,
        distance_cost_param=0.25,
        distance_exponent=0.7,
        metric="euclidean",
        theta=4.0,
        alpha=0.08,
        beta=-0.28,
        total_population=6.0,
    )
    res = model.solve_equilibrium(tol=1e-11, max_iter=4000, backend="numpy")

    # Regional expenditure E_i = w_i * L_i; sales of j = sum_i pi[i, j] * E_i
    income = res.wages * res.population
    sales = res.trade_shares.T @ income
    trade_balance_err = float(np.max(np.abs(sales - income)))
    row_sum_err = float(np.max(np.abs(np.sum(res.trade_shares, axis=1) - 1.0)))
    return {
        "converged": float(res.converged),
        "trade_balance_err": trade_balance_err,
        "share_row_sum_err": row_sum_err,
        "labor_conservation_err": float(res.labor_conservation_residual),
        "utility_dispersion": float(res.spatial_utility_variance),
    }


# ---------------------------------------------------------------------------
# 4 & 5. Dynamic Spatial Migration Hat-Algebra (Caliendo-Dvorkin-Parro 2019)
# ---------------------------------------------------------------------------
def _stationary_hat_baseline():
    from puremacro.spatial.dynamic_hat import DynamicSpatialHatModel

    # Asymmetric 3-region stationary baseline:
    # mu0^T L0 == L0 and pi0^T Y0 == Y0 (with w0 = 1 -> Y0 = L0)
    L0 = np.array([2.0, 1.0, 1.0], dtype=float)
    pi0 = np.array(
        [
            [0.75, 0.15, 0.10],
            [0.30, 0.55, 0.15],
            [0.20, 0.15, 0.65],
        ]
    )
    mu0 = np.array(
        [
            [0.90, 0.06, 0.04],
            [0.12, 0.80, 0.08],
            [0.08, 0.08, 0.84],
        ]
    )
    return DynamicSpatialHatModel(
        initial_population=L0,
        initial_trade_shares=pi0,
        initial_migration_shares=mu0,
        trade_elasticity=4.0,
        migration_dispersion=0.5,
        beta=0.95,
        congestion_alpha=0.10,
    )


def _dynamic_hat_unit_shock_identity() -> dict:
    from puremacro.spatial.dynamic_hat import solve_dynamic_spatial_hat

    m = _stationary_hat_baseline()
    res = solve_dynamic_spatial_hat(m, horizon=16, tol=1e-12)
    return {
        "converged": float(res.converged),
        "max_L_hat_dev": float(np.max(np.abs(res.population_hat_path - 1.0))),
        "max_w_hat_dev": float(np.max(np.abs(res.wage_hat_path - 1.0))),
        "max_P_hat_dev": float(np.max(np.abs(res.price_hat_path - 1.0))),
        "max_u_hat_dev": float(np.max(np.abs(res.value_hat_path - 1.0))),
        "max_welfare_hat_dev": float(np.max(np.abs(res.welfare_hat - 1.0))),
        "pop_conservation_err": float(res.population_conservation_error),
    }


def _dynamic_hat_uniform_tfp_and_asymmetric_gravity() -> dict:
    from puremacro.spatial.dynamic_hat import solve_dynamic_spatial_hat

    m = _stationary_hat_baseline()
    a_bar = 1.10

    # (a) Uniform permanent TFP gain A_hat = a_bar across all regions -> exact closed form
    res_unif = solve_dynamic_spatial_hat(
        m,
        horizon=16,
        tfp_hat_path=np.full(3, a_bar),
        tol=1e-12,
    )

    # (b) Asymmetric regional TFP & bilateral trade-cost shock -> check gravity & Bellman clearing
    A_asym = np.array([1.15, 0.95, 1.05])
    tau_asym = np.array(
        [
            [1.0, 0.90, 1.05],
            [0.90, 1.0, 1.00],
            [1.05, 1.00, 1.0],
        ]
    )
    res_asym = solve_dynamic_spatial_hat(
        m,
        horizon=18,
        tfp_hat_path=A_asym,
        trade_cost_hat_path=tau_asym,
        tol=1e-11,
    )
    Y0 = np.asarray(m.initial_population, dtype=float)
    max_gravity_err = 0.0
    for t in range(res_asym.wage_hat_path.shape[0]):
        Y_t = res_asym.wage_hat_path[t] * res_asym.population_hat_path[t] * Y0
        sales_t = res_asym.trade_shares_path[t].T @ Y_t
        max_gravity_err = max(max_gravity_err, float(np.max(np.abs(sales_t - Y_t))))

    return {
        "both_converged": float(bool(res_unif.converged and res_asym.converged)),
        "unif_L_hat": res_unif.population_hat_path[-1],
        "unif_P_hat": res_unif.price_hat_path[0],
        "unif_omega_hat": res_unif.real_wage_hat_path[0],
        "unif_u_hat": res_unif.value_hat_path[0],
        "unif_welfare_hat": res_unif.welfare_hat,
        "asym_gravity_err": max_gravity_err,
        "asym_pop_err": float(res_asym.population_conservation_error),
        "asym_stoch_err": float(res_asym.migration_row_stochastic_error),
    }


def _ref_dynamic_hat_uniform_tfp() -> dict:
    a_bar = 1.10
    beta, nu = 0.95, 0.5
    u_exact = a_bar ** (1.0 / (nu * (1.0 - beta)))
    w_exact = a_bar ** (1.0 / (1.0 - beta))
    return {
        "both_converged": 1.0,
        "unif_L_hat": np.ones(3),
        "unif_P_hat": np.full(3, 1.0 / a_bar),
        "unif_omega_hat": np.full(3, a_bar),
        "unif_u_hat": np.full(3, u_exact),
        "unif_welfare_hat": np.full(3, w_exact),
        "asym_gravity_err": 0.0,
        "asym_pop_err": 0.0,
        "asym_stoch_err": 0.0,
    }


CASES: list[ValidationCase] = [
    ValidationCase(
        id="spatial_ge.allen_arkolakis_symmetric_closed_form",
        subsystem="spatial_ge",
        title="Allen-Arkolakis symmetric geography reproduces closed-form prices, trade shares, and welfare",
        title_es="La geografía simétrica de Allen-Arkolakis reproduce precios, cuotas comerciales y bienestar en forma cerrada",
        mechanism=Mechanism.ANALYTICAL,
        compute=_aa_symmetric_closed_form,
        reference=_ref_aa_symmetric_closed_form,
        tol=Tol.TIGHT,
        citation=(
            "Allen, T. and Arkolakis, C. (2014), 'Trade and the Topography of the Spatial "
            "Economy', QJE 129(3), 1085-1140, Theorem 1-2: on an N-region equidistant "
            "geography with uniform fundamentals, L_i* = L_bar/N, pi_{ii}* = 1/(1+(N-1)tau^{-theta}), "
            "and P_i* = A(L_i*)^{-1} [1+(N-1)tau^{-theta}]^{-1/theta}."
        ),
    ),
    ValidationCase(
        id="spatial_ge.allen_arkolakis_autarky_closed_form",
        subsystem="spatial_ge",
        title="Allen-Arkolakis prohibitive-trade limit matches closed-form heterogeneous population L_i propto (a_i A_i)^{-1/(alpha+beta)}",
        title_es="El límite de autarquía de Allen-Arkolakis coincide con la población heterogénea en forma cerrada L_i propto (a_i A_i)^{-1/(alpha+beta)}",
        mechanism=Mechanism.ANALYTICAL,
        compute=_aa_heterogeneous_autarky_closed_form,
        reference=_ref_aa_heterogeneous_autarky_closed_form,
        tol=Tol.TIGHT,
        citation=(
            "Allen, T. and Arkolakis, C. (2014), QJE 129(3), Section II: as bilateral "
            "frictions tau_{ij} -> inf (i != j), pi_{ii} -> 1 and spatial utility "
            "equalization u_i = a_bar_i A_bar_i L_i^{alpha+beta} = u_bar admits an exact "
            "closed-form heterogeneous spatial allocation."
        ),
    ),
    ValidationCase(
        id="spatial_ge.allen_arkolakis_walras_trade_balance",
        subsystem="spatial_ge",
        title="Asymmetric 2D coordinate Allen-Arkolakis equilibrium satisfies Walrasian regional trade balance",
        title_es="El equilibrio espacial 2D asimétrico de Allen-Arkolakis cumple el balance comercial regional walrasiano",
        mechanism=Mechanism.INTERNAL,
        compute=_aa_walras_trade_balance,
        reference=lambda: {
            "converged": 1.0,
            "trade_balance_err": 0.0,
            "share_row_sum_err": 0.0,
            "labor_conservation_err": 0.0,
            "utility_dispersion": 0.0,
        },
        tol=Tol.TIGHT,
        citation=(
            "Allen, T. and Arkolakis, C. (2014), QJE 129(3), eqs. (8)-(12): gravity "
            "market clearing equates total sales sum_i pi_{ij} w_i L_i to labor income "
            "w_j L_j in every region while conserving mobile population and equalizing utility."
        ),
    ),
    ValidationCase(
        id="spatial_ge.dynamic_hat_unit_shock_identity",
        subsystem="spatial_ge",
        title="Dynamic spatial hat-algebra preserves a stationary baseline under unit counterfactual paths",
        title_es="El álgebra de sombreros espacial dinámica preserva una base estacionaria bajo trayectorias unitarias",
        mechanism=Mechanism.INTERNAL,
        compute=_dynamic_hat_unit_shock_identity,
        reference=lambda: {
            "converged": 1.0,
            "max_L_hat_dev": 0.0,
            "max_w_hat_dev": 0.0,
            "max_P_hat_dev": 0.0,
            "max_u_hat_dev": 0.0,
            "max_welfare_hat_dev": 0.0,
            "pop_conservation_err": 0.0,
        },
        tol=Tol.EXACT,
        citation=(
            "Caliendo, L., Dvorkin, M., and Parro, F. (2019), 'Trade and Labor Market "
            "Dynamics: General Equilibrium Analysis of the China Trade Shock', "
            "Econometrica 87(3), 741-835, Proposition 2: exact relative-change hat "
            "algebra yields unit changes (x_hat = 1) at unperturbed fundamentals."
        ),
    ),
    ValidationCase(
        id="spatial_ge.dynamic_hat_bellman_closed_form_and_gravity",
        subsystem="spatial_ge",
        title="Dynamic spatial hat-algebra matches closed-form welfare a^{1/(1-beta)} and clears per-period gravity",
        title_es="El álgebra de sombreros espacial dinámica coincide con el bienestar en forma cerrada a^{1/(1-beta)} y vacía la gravedad por periodo",
        mechanism=Mechanism.ANALYTICAL,
        compute=_dynamic_hat_uniform_tfp_and_asymmetric_gravity,
        reference=_ref_dynamic_hat_uniform_tfp,
        tol=Tol.TIGHT,
        citation=(
            "Caliendo, L., Dvorkin, M., and Parro, F. (2019), Econometrica 87(3), "
            "eqs. (11)-(17): a uniform permanent productivity change A_hat = a leaves "
            "spatial shares invariant, lowers P_hat = 1/a, and raises EV1 continuation "
            "welfare by W_hat = u_0^nu = a^{1/(1-beta)}."
        ),
    ),
]

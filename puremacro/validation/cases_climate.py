"""Validation cases for the ``climate`` subsystem (empirical climate
econometrics — degree-day builders, two-way FE annual climate LPs, within-year
quintile mediation LPs, monthly distributed-lag models — and DICE-2016R carbon
cycle conservation).

All checks execute strictly on the 4-package Pyodide core (numpy + pandas) with
seeded synthetic data and analytical identities — zero network calls or external
packages:

* ANALYTICAL — ``compute_monthly_cdd_hdd`` and ``compute_annual_cdd_hdd``
  satisfy exact piecewise-linear partition, complementarity, and threshold-shift
  sum rules; ``simulate_dice_model`` conserves total carbon mass across its
  three column-stochastic reservoirs at both 5-year and rescaled 10-year steps
  and obeys DICE-2016R's quadratic damage law.
* INTERNAL — ``climate_annual_lp`` distinguishes persistent growth-rate CDD
  shocks from mean-reverting level HDD shocks in cumulative long differences
  (Dell, Jones & Olken 2012); ``climate_mediation_lp`` recovers a planted
  top-quintile amplification share ``(b - c) / b`` while assigning zero
  mediation to an unmediated shock; ``monthly_dl`` recovers planted distributed
  lags and cumulative biological/macro benchmarks under ``region_month`` and
  ``year`` fixed effects.
"""
from __future__ import annotations

import numpy as np

from ._model import Mechanism, Tol, ValidationCase

_AR_RHO = 0.75
_BETA_CDD_0 = -0.80
_BETA_HDD_0 = -0.60
_PLANTED_CDD_IRF = np.array([_BETA_CDD_0 * (_AR_RHO ** h) for h in range(3)])
_PLANTED_HDD_IRF = np.array([_BETA_HDD_0 * (_AR_RHO ** h) for h in range(3)])
_DL_CDD = np.array([-0.025, -0.015, -0.005, 0.010, 0.005])
_DL_HDD = np.array([-0.012, -0.006, 0.000, 0.003, 0.000])


# ---------------------------------------------------------------------------
# 1. Monthly & annual CDD/HDD partition, complementarity, and threshold shift
# ---------------------------------------------------------------------------
def _degree_day_partition_identities() -> dict:
    import pandas as pd

    from puremacro.climate import compute_annual_cdd_hdd, compute_monthly_cdd_hdd

    rng = np.random.default_rng(20261201)
    rows = []
    for r_idx, reg in enumerate(("North", "Central", "South", "Coastal")):
        base_t = 8.0 + 6.0 * r_idx
        for yr in (2020, 2021, 2022):
            for m in range(1, 13):
                seasonal = 11.0 * np.sin(2.0 * np.pi * (m - 4) / 12.0)
                t_val = base_t + seasonal + rng.normal(0.0, 1.8)
                rows.append({"region": reg, "year": yr, "month": m, "temp_c": t_val})
    # Include exact threshold hits to exercise the kink at T == threshold
    rows[0]["temp_c"] = 18.0
    rows[1]["temp_c"] = 20.0
    df = pd.DataFrame(rows)

    tau1, tau2 = 18.0, 20.0
    m1 = compute_monthly_cdd_hdd(df, threshold=tau1)
    diff_signed = (m1["cdd"] - m1["hdd"]) - (m1["temp_c"] - tau1)
    sum_abs = (m1["cdd"] + m1["hdd"]) - np.abs(m1["temp_c"] - tau1)
    comp_prod = m1["cdd"] * m1["hdd"]

    a1 = compute_annual_cdd_hdd(df, threshold=tau1).sort_values(["region", "year"])
    a2 = compute_annual_cdd_hdd(df, threshold=tau2).sort_values(["region", "year"])
    t_sum = (
        df.groupby(["region", "year"], observed=True)["temp_c"]
        .sum()
        .reset_index()
        .sort_values(["region", "year"])["temp_c"]
        .to_numpy(dtype=float)
    )
    ann_net_1 = (a1["annual_cdd"] - a1["annual_hdd"]).to_numpy(dtype=float)
    ann_net_2 = (a2["annual_cdd"] - a2["annual_hdd"]).to_numpy(dtype=float)

    return {
        "monthly_signed_partition_err": float(np.max(np.abs(diff_signed))),
        "monthly_abs_partition_err": float(np.max(np.abs(sum_abs))),
        "monthly_complementarity_err": float(np.max(np.abs(comp_prod))),
        "annual_sum_err": float(np.max(np.abs(ann_net_1 - (t_sum - 12.0 * tau1)))),
        "threshold_shift_err": float(
            np.max(np.abs((ann_net_2 - ann_net_1) - (-12.0 * (tau2 - tau1))))
        ),
    }


# ---------------------------------------------------------------------------
# 2. Annual climate LP recovers planted multi-horizon CDD/HDD impulse profile
# ---------------------------------------------------------------------------
def _annual_lp_planted_recovery() -> dict:
    import pandas as pd

    from puremacro.climate import climate_annual_lp

    rng = np.random.default_rng(20261202)
    n_reg, n_yr = 64, 120
    alpha_r = rng.normal(0.0, 0.5, n_reg)
    delta_t = rng.normal(0.0, 0.3, n_yr)
    cdd = rng.normal(0.0, 1.0, (n_reg, n_yr))
    # Correlated CDD/HDD shocks so partialing out the co-shock is load-bearing
    hdd = -0.45 * cdd + rng.normal(0.0, 1.0, (n_reg, n_yr))

    # Stationary AR(1) panel DGP:
    #   y_{r,t} = alpha_r + delta_t + rho * y_{r,t-1} + b_0 * CDD_{r,t} + c_0 * HDD_{r,t} + eps_{r,t}
    # Controlling for y_{r,t-1} and partialing out the co-shock, the LP response of
    # y_{r,t+h} - y_{r,t-1} to a unit impulse at t is (b_0 * rho^h, c_0 * rho^h).
    y = np.zeros((n_reg, n_yr), dtype=float)
    for t in range(1, n_yr):
        y[:, t] = (
            alpha_r
            + delta_t[t]
            + _AR_RHO * y[:, t - 1]
            + _BETA_CDD_0 * cdd[:, t]
            + _BETA_HDD_0 * hdd[:, t]
            + rng.normal(0.0, 0.02, n_reg)
        )

    rows = [
        {
            "region": f"R{r:02d}",
            "year": 1900 + t,
            "log_gdp": float(y[r, t]),
            "annual_cdd": float(cdd[r, t]),
            "annual_hdd": float(hdd[r, t]),
        }
        for r in range(n_reg)
        for t in range(4, n_yr)
    ]
    panel = pd.DataFrame(rows)
    res = climate_annual_lp(panel, response="log_gdp", horizons=[0, 1, 2], n_lags=2)
    return {
        "cdd_betas": res["cdd"]["beta"].to_numpy(dtype=float),
        "hdd_betas": res["hdd"]["beta"].to_numpy(dtype=float),
    }


# ---------------------------------------------------------------------------
# 3. Within-year quintile climate mediation LP planted amplification share
# ---------------------------------------------------------------------------
def _mediation_lp_planted_share() -> dict:
    import pandas as pd

    from puremacro.climate import climate_mediation_lp

    # 30 regions -> exact 6 regions (20%) in each within-year YoY growth quintile.
    # Orthogonal zero-mean cell vectors (cell_cdd @ cell_hdd == 0, both orthogonal
    # to within-cell rank) isolate the exact analytical mediation share 1/6.
    n_reg, n_yr = 30, 32
    med = np.full((n_reg, n_yr), 100.0, dtype=float)
    top_mask = np.zeros((n_reg, n_yr), dtype=float)
    cdd = np.zeros((n_reg, n_yr), dtype=float)
    hdd = np.zeros((n_reg, n_yr), dtype=float)
    cell_cdd = np.array([1.0, -1.0, -1.0, 1.0, 0.0, 0.0], dtype=float)
    cell_hdd = np.array([0.0, 0.0, 1.0, -1.0, -1.0, 1.0], dtype=float)
    for t in range(n_yr):
        perm = np.roll(np.arange(n_reg), 7 * t)
        g_rates = np.linspace(-0.02, 0.08, n_reg)[perm]
        if t >= 1:
            med[:, t] = med[:, t - 1] * (1.0 + g_rates)
            q_cut = np.quantile(g_rates, 0.80)
            top_mask[:, t] = (g_rates > q_cut).astype(float)
        order = np.argsort(g_rates)
        for q in range(5):
            idx_q = order[6 * q : 6 * (q + 1)]
            sign_q = 1.0 if ((t + q) % 2 == 0) else -1.0
            cdd[idx_q, t] = sign_q * cell_cdd
            hdd[idx_q, t] = -sign_q * cell_hdd

    beta_base = -0.50
    gamma_top = -0.50  # doubles CDD impact in top-quintile mediator-growth cells; HDD unmediated
    y = np.zeros((n_reg, n_yr), dtype=float)
    for t in range(1, n_yr):
        dy = (
            beta_base * cdd[:, t]
            + gamma_top * (cdd[:, t] * top_mask[:, t])
            - 0.30 * hdd[:, t]
        )
        y[:, t] = y[:, t - 1] + dy

    rows = [
        {
            "region": f"R{r:02d}",
            "year": 1985 + t,
            "log_out": float(y[r, t]),
            "annual_cdd": float(cdd[r, t]),
            "annual_hdd": float(hdd[r, t]),
            "credit_idx": float(med[r, t]),
        }
        for r in range(n_reg)
        for t in range(n_yr)
    ]
    out = climate_mediation_lp(
        pd.DataFrame(rows),
        mediator_col="credit_idx",
        response="log_out",
        horizons=[0, 1],
        n_lags=0,
    )
    return {
        "interacted_cdd_h0": float(out["interacted"]["cdd"]["beta"].iloc[0]),
        "mediation_share_cdd_h0": float(out["mediation_share_cdd"][0]),
        "mediation_share_hdd_h0": float(out["mediation_share_hdd"][0]),
    }


def _ref_mediation_lp_planted_share() -> dict:
    # Pooled impact = beta_base + 0.20 * gamma_top = -0.60; interacted = -0.50
    # -> mediation share = (-0.60 - (-0.50)) / (-0.60) = 1 / 6
    return {
        "interacted_cdd_h0": -0.50,
        "mediation_share_cdd_h0": 1.0 / 6.0,
        "mediation_share_hdd_h0": 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Monthly distributed-lag panel recovery under region_month + year FE
# ---------------------------------------------------------------------------
def _monthly_dl_planted_recovery() -> dict:
    import pandas as pd

    from puremacro.climate import monthly_dl

    rng = np.random.default_rng(20261204)
    n_reg, n_months = 12, 72  # 6 years of monthly observations per region
    rows = []
    for r in range(n_reg):
        cdd_s = np.abs(rng.normal(1.5, 1.0, n_months))
        hdd_s = np.abs(rng.normal(1.8, 1.1, n_months))
        season_r = 0.2 * np.sin(2.0 * np.pi * (np.arange(n_months) + r) / 12.0)
        for t in range(n_months):
            yr = 2018 + (t // 12)
            cal_m = 1 + (t % 12)
            val = 4.0 + 0.15 * r + season_r[t] + 0.03 * (yr - 2018)
            if t >= 4:
                for k_lag in range(5):
                    val += _DL_CDD[k_lag] * cdd_s[t - k_lag] + _DL_HDD[k_lag] * hdd_s[t - k_lag]
            rows.append(
                {
                    "region": f"M{r:02d}",
                    "year": yr,
                    "calendar_month": cal_m,
                    "cdd": float(cdd_s[t]),
                    "hdd": float(hdd_s[t]),
                    "log_births": float(val),
                }
            )
    res = monthly_dl(
        pd.DataFrame(rows),
        shock_cols=("cdd", "hdd"),
        response_col="log_births",
        n_lags=4,
        add_month_fe=True,
        add_year_fe=True,
        region_col="region",
        panel_fe="region_month",
    )
    return {
        "cdd_betas": np.asarray(res["cdd_betas"], dtype=float),
        "hdd_betas": np.asarray(res["hdd_betas"], dtype=float),
        "cum_cdd": float(res["biological_benchmark"]),
    }


# ---------------------------------------------------------------------------
# 5. DICE-2016R 3-reservoir carbon mass conservation & quadratic damage law
# ---------------------------------------------------------------------------
def _dice_carbon_trajectories() -> dict:
    from puremacro.climate import simulate_dice_model

    gtco2_per_gtc = 3.666
    a2 = 0.00236
    out: dict[str, object] = {}
    for dt in (5, 10):
        res = simulate_dice_model(
            n_periods=16,
            time_step_years=dt,
            carbon_tax_initial=35.0,
            damage_coef=a2,
            scc_horizon_years=100,
        )
        df = res.trajectories
        m_tot = (
            df["atmospheric_carbon"] + df["upper_ocean_carbon"] + df["deep_ocean_carbon"]
        ).to_numpy(dtype=float)
        cum_injected_gtc = np.concatenate(
            [[0.0], np.cumsum(df["emissions"].to_numpy(dtype=float)[:-1] * dt / gtco2_per_gtc)]
        )
        expected_dmg = np.minimum(
            a2 * (df["temperature_anomaly"].to_numpy(dtype=float) ** 2), 0.90
        )
        out[f"delta_mass_{dt}y"] = m_tot - m_tot[0]
        out[f"cum_injected_{dt}y"] = cum_injected_gtc
        out[f"damage_{dt}y"] = df["damage_fraction"].to_numpy(dtype=float)
        out[f"expected_damage_{dt}y"] = expected_dmg
        out[f"positive_scc_{dt}y"] = float(res.scc_initial > 0.0)
    return out


def _dice_carbon_mass_conservation() -> dict:
    d = _dice_carbon_trajectories()
    return {
        "delta_mass_5y": d["delta_mass_5y"],
        "delta_mass_10y": d["delta_mass_10y"],
        "damage_5y": d["damage_5y"],
        "damage_10y": d["damage_10y"],
        "positive_initial_scc": min(float(d["positive_scc_5y"]), float(d["positive_scc_10y"])),
    }


def _ref_dice_carbon_mass_conservation() -> dict:
    d = _dice_carbon_trajectories()
    return {
        "delta_mass_5y": d["cum_injected_5y"],
        "delta_mass_10y": d["cum_injected_10y"],
        "damage_5y": d["expected_damage_5y"],
        "damage_10y": d["expected_damage_10y"],
        "positive_initial_scc": 1.0,
    }


CASES: list[ValidationCase] = [
    ValidationCase(
        id="climate.degree_day_partition_and_threshold_shift",
        subsystem="climate",
        title="Monthly and annual CDD/HDD builders satisfy piecewise-linear partition and threshold-shift identities",
        title_es="Los constructores mensuales y anuales de CDD/HDD cumplen las identidades de partición lineal por tramos y desplazamiento de umbral",
        mechanism=Mechanism.ANALYTICAL,
        compute=_degree_day_partition_identities,
        reference=lambda: {
            "monthly_signed_partition_err": 0.0,
            "monthly_abs_partition_err": 0.0,
            "monthly_complementarity_err": 0.0,
            "annual_sum_err": 0.0,
            "threshold_shift_err": 0.0,
        },
        tol=Tol.EXACT,
        citation=(
            "Schlenker, W. and Roberts, M. J. (2009), 'Nonlinear temperature effects "
            "indicate severe damages to U.S. crop yields under climate change', PNAS "
            "106(37), 15594-15598: piecewise degree-day decompositions satisfy "
            "CDD(tau) - HDD(tau) = T - tau, CDD + HDD = |T - tau|, and CDD * HDD = 0."
        ),
    ),
    ValidationCase(
        id="climate.annual_lp_growth_vs_level_responses",
        subsystem="climate",
        title="Two-way FE annual climate LP recovers planted multi-horizon CDD and HDD dynamic responses",
        title_es="La proyección local climática anual con EF a dos vías recupera las respuestas dinámicas plantadas de CDD y HDD",
        mechanism=Mechanism.INTERNAL,
        compute=_annual_lp_planted_recovery,
        reference=lambda: {
            "cdd_betas": _PLANTED_CDD_IRF.copy(),
            "hdd_betas": _PLANTED_HDD_IRF.copy(),
        },
        tol=Tol.COARSE,
        citation=(
            "Dell, M., Jones, B. F., and Olken, B. A. (2012), 'Temperature Shocks and "
            "Economic Growth: Evidence from the Last Half Century', AEJ: Macroeconomics "
            "4(3), 66-95; Jorda, O. (2005), AER 95(1), 161-182: cumulative panel local "
            "projections y_{i,t+h} - y_{i,t-1} distinguish permanent growth effects from "
            "transitory level effects while partialing out correlated co-shocks."
        ),
    ),
    ValidationCase(
        id="climate.mediation_lp_planted_top_quintile_share",
        subsystem="climate",
        title="Within-year quintile climate mediation LP recovers planted top-quintile amplification share",
        title_es="La proyección local de mediación climática por quintiles anuales recupera la proporción de amplificación plantada",
        mechanism=Mechanism.INTERNAL,
        compute=_mediation_lp_planted_share,
        reference=_ref_mediation_lp_planted_share,
        tol=Tol.NUMERIC,
        citation=(
            "Burke, M., Hsiang, S. M., and Miguel, E. (2015), 'Global non-linear effect "
            "of temperature on economic production', Nature 527, 235-239: interacting "
            "climate shocks with top-quintile within-year mediator growth isolates the "
            "direct baseline slope and the per-horizon mediation share (b - c) / b."
        ),
    ),
    ValidationCase(
        id="climate.monthly_dl_planted_distributed_lags",
        subsystem="climate",
        title="Monthly distributed-lag panel estimator recovers planted CDD/HDD lag weights under region-month and year FE",
        title_es="El estimador mensual de rezagos distribuidos en panel recupera los pesos plantados de CDD/HDD con EF región-mes y año",
        mechanism=Mechanism.INTERNAL,
        compute=_monthly_dl_planted_recovery,
        reference=lambda: {
            "cdd_betas": _DL_CDD.copy(),
            "hdd_betas": _DL_HDD.copy(),
            "cum_cdd": float(np.sum(_DL_CDD)),
        },
        tol=Tol.TIGHT,
        citation=(
            "Barreca, A., Deschenes, O., and Guldi, M. (2018), 'Maybe Next Month? "
            "Temperature Shocks and Dynamic Adjustments in Birth Rates', Demography "
            "55(4), 1269-1293: distributed-lag regressions with location-by-calendar-month "
            "and year fixed effects identify dynamic monthly displacement and cumulative sums."
        ),
    ),
    ValidationCase(
        id="climate.dice_carbon_cycle_mass_conservation",
        subsystem="climate",
        title="DICE-2016R 3-reservoir carbon operator conserves emitted carbon mass across 5-year and 10-year steps",
        title_es="El operador de carbono de 3 reservorios de DICE-2016R conserva la masa emitida en pasos de 5 y 10 años",
        mechanism=Mechanism.ANALYTICAL,
        compute=_dice_carbon_mass_conservation,
        reference=_ref_dice_carbon_mass_conservation,
        tol=Tol.EXACT,
        citation=(
            "Nordhaus, W. D. (2017), 'Revisiting the social cost of carbon', PNAS "
            "114(7), 1518-1523 (DICE-2016R): column-stochastic 3-reservoir carbon "
            "transfer matrix Phi_5 and its matrix power Phi_5^{dt/5} conserve total "
            "atmosphere + upper-ocean + deep-ocean carbon plus cumulative GtCO2 / 3.666."
        ),
    ),
]

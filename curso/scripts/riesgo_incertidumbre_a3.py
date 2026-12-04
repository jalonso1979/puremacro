#!/usr/bin/env python3
"""Cálculos reproducibles del Mazo 3 (Slides3): riesgo, incertidumbre y mercados contingentes.

Ejecuta en modo 100% desconectado sobre los datos congelados en ``notebooks/data_curso/``
usando statsmodels y las APIs de ``puremacro`` (6.7.0):
  1. Estimación univariada AR(1)/AR(2) y conjunta VAR(1)/VAR(2) de la PTF agregada (a_t, Fernald)
     y la eficiencia específica al equipo (q_t = -log(PERIC_t), inverso del precio relativo 1/Q_t)
     en EE. UU. (1994T1-2019T4), diagnósticos ADF/KPSS/Phillips-Ouliaris/ARCH-LM/Ljung-Box y
     simulación de Monte Carlo del sesgo de Hurwicz con tendencia cuadrática.
  2. Estimación trimestral comparada de (a_t, q_t) en economías del panel (1995T1-2019T4).
  3. Volatilidad condicional GARCH(1,1) y correlación dinámica DCC sobre innovaciones (eps_a, eps_q).
  4. Comparación exacta de discretizaciones de Markov (Tauchen, Rouwenhorst y Farmer-Toda + GTH +
     cadena conjunta bivariada combine_markov_chains).
  5. Contraste empírico de reparto internacional del riesgo (anomalía de cantidad BKK con
     SigmaObject y regresión tipo Mace/Townsend de aseguramiento frente al ingreso propio).
  6. Solución cuantitativa bajo incertidumbre en puremacro 6.7.0:
       - Ahorro precautorio declarativo con ``puremacro.dp.solve_mod`` (EGM sobre cadena de Rouwenhorst).
       - Crecimiento neoclásico estocástico global en ``puremacro.dp.Model`` frente a perturbación
         de 1.er y 2.o orden (``ghs2``) en ``puremacro.dsge`` y referente exacto de Brock-Mirman.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.stattools import adfuller

from puremacro import cointegration_modern as coint_mod
from puremacro import dp, dsge, garch, var, volatility
from puremacro import _unit_root_core as urc
from puremacro.vfi import discretize

RAIZ = Path(__file__).resolve().parent.parent
DATA = RAIZ / "notebooks" / "data_curso"
OUT_REV = RAIZ / "reviews" / "2026-12-02-slides1-5" / "datos3"
OUT_JSON = DATA / "a3_riesgo_incertidumbre.json"


def _ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MCO exacto devolviendo (beta, residuos, errores estándar clásicos)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    s2 = float(resid @ resid) / max(n - k, 1)
    pinv = np.linalg.pinv(X)
    cov = s2 * pinv @ pinv.T
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return beta, resid, se


def quitar_componente_cambiario(q, reer):
    """Retira de Δq la proyección contemporánea sobre Δlog(REER) y conserva la deriva."""
    q = np.asarray(q, dtype=float)
    e = 100.0 * np.log(np.asarray(reer, dtype=float))
    de = np.diff(e)
    coef = np.linalg.lstsq(np.column_stack([np.ones_like(de), de]), np.diff(q), rcond=None)[0][1]
    return q - q[0] - coef * (e - e[0]), float(coef)


def bloque_1_pgd_var_usa() -> dict:
    """Estimación univariada y conjunta (VAR) de (a_t, q_t) en EE. UU., 1994T1-2019T4."""
    fern = pd.read_csv(DATA / "fernald_tfp.csv")
    fern["date"] = pd.to_datetime(fern["date"])
    fern = fern.sort_values("date").set_index("date")
    # Nivel acumulado en 100 * log (misma convención que pgd_fernald en figuras_curso.py)
    a_full = (fern["dtfp_util"] / 4.0).dropna().cumsum()
    a_full = a_full - float(a_full.iloc[0])

    peric = pd.read_csv(DATA / "PERIC.csv")
    peric["date"] = pd.to_datetime(peric["observation_date"])
    peric = peric.sort_values("date").set_index("date")["PERIC"].dropna()
    # q_t = -100 * ln(PERIC_t / PERIC_0) = +100 * ln(Q_t / Q_0), inverso del precio relativo 1/Q_t
    panel = pd.read_csv(DATA / "t01_quarterly.csv.gz", parse_dates=["date"])
    reer = panel.query("code == 'USA' and variable == 'reer'").set_index("date")["value"].dropna()
    idx = a_full.index.intersection(peric.index).intersection(reer.index).sort_values()
    idx = idx[idx <= "2019-12-31"]
    assert idx.equals(pd.date_range("1994-01-01", "2019-10-01", freq="QS"))
    a = a_full.loc[idx] - a_full.loc[idx[0]]
    p_rel = 100.0 * np.log(peric.loc[idx] / float(peric.loc[idx].iloc[0]))  # 100 * ln(1/Q_t)
    q_fx, beta_fx = quitar_componente_cambiario(-p_rel, reer.loc[idx])
    q = pd.Series(q_fx, index=idx)

    n_obs = len(idx)
    t_grid = np.arange(n_obs, dtype=float)
    X_tr = np.column_stack([np.ones(n_obs), t_grid, t_grid ** 2])

    # Tendencias cuadráticas y ciclos en 2 etapas
    ba_tr, ua, _ = _ols(X_tr, a.to_numpy())
    bq_tr, uq, _ = _ols(X_tr, q.to_numpy())
    trend_a = X_tr @ ba_tr
    trend_q = X_tr @ bq_tr

    rows = []

    def _univariate_specs(series_arr: np.ndarray, u_arr: np.ndarray, label: str, dates: pd.DatetimeIndex):
        # 1) Ecuación en 1 paso: x_{t+1} = alpha_0 + alpha_1 t + alpha_2 t^2 + rho x_t + eps_{t+1}
        T1 = len(series_arr) - 1
        tt = np.arange(T1, dtype=float)
        X1 = np.column_stack([np.ones(T1), tt, tt ** 2, series_arr[:-1]])
        b1, e1, se1 = _ols(X1, series_arr[1:])
        rho_1step, se_rho_1 = float(b1[3]), float(se1[3])
        sig_1step = float(np.std(e1, ddof=4))

        # 2) Ecuación en 2 pasos sobre residuo u_t
        X2 = np.column_stack([np.ones(T1), u_arr[:-1]])
        b2, e2, se2 = _ols(X2, u_arr[1:])
        rho_2step, se_rho_2 = float(b2[1]), float(se2[1])
        sig_2step = float(np.std(e2, ddof=2))

        # 3) AR(2) en 1 paso con tendencia cuadrática
        T2 = len(series_arr) - 2
        tt2 = np.arange(T2, dtype=float)
        X_ar2 = np.column_stack([np.ones(T2), tt2, tt2 ** 2, series_arr[1:-1], series_arr[:-2]])
        b_ar2, e_ar2, se_ar2 = _ols(X_ar2, series_arr[2:])
        roots_ar2 = np.roots([1.0, -float(b_ar2[3]), -float(b_ar2[4])])
        max_mod_ar2 = float(np.max(np.abs(roots_ar2)))

        # Diagnósticos
        dx = np.diff(series_arr)
        ac1_dx = float(np.corrcoef(dx[1:], dx[:-1])[0, 1])
        ac1_e1 = float(np.corrcoef(e1[1:], e1[:-1])[0, 1])
        ac1_ear2 = float(np.corrcoef(e_ar2[1:], e_ar2[:-1])[0, 1])
        adf_stat, adf_p = adfuller(series_arr, regression="ct", autolag="AIC")[:2]
        kpss_ct = urc.kpss_test(series_arr, regression="ct")
        arch1 = volatility.arch_lm_test(e1)
        lb2_1 = volatility.ljung_box_squared(e1)

        rows.append({
            "modelo": f"{label}_AR1_1paso",
            "muestra": f"{dates[0]:%Y}Q{(dates[0].month-1)//3+1}-{dates[-1]:%Y}Q{(dates[-1].month-1)//3+1}",
            "n_trans": T1,
            "rho1_o_Phi11": rho_1step,
            "se_rho1": se_rho_1,
            "rho2_o_Phi12": np.nan,
            "sigma_eps_100log": sig_1step,
            "sigma_eps_log": sig_1step / 100.0,
            "ac1_crecimiento": ac1_dx,
            "ac1_residuo": ac1_e1,
            "adf_ct_stat": float(adf_stat),
            "adf_ct_pval": float(adf_p),
            "kpss_ct_stat": float(kpss_ct["stat"]),
            "kpss_ct_pval": float(kpss_ct["p_value"]),
            "arch_lm_pval": float(arch1["p_value"]),
            "lb_sq_pval": float(lb2_1["p_value"]),
            "max_eig_mod": abs(rho_1step),
        })
        rows.append({
            "modelo": f"{label}_AR1_2pasos",
            "muestra": f"{dates[0]:%Y}Q{(dates[0].month-1)//3+1}-{dates[-1]:%Y}Q{(dates[-1].month-1)//3+1}",
            "n_trans": T1,
            "rho1_o_Phi11": rho_2step,
            "se_rho1": se_rho_2,
            "rho2_o_Phi12": np.nan,
            "sigma_eps_100log": sig_2step,
            "sigma_eps_log": sig_2step / 100.0,
            "ac1_crecimiento": ac1_dx,
            "ac1_residuo": float(np.corrcoef(e2[1:], e2[:-1])[0, 1]),
            "adf_ct_stat": float(adf_stat),
            "adf_ct_pval": float(adf_p),
            "kpss_ct_stat": float(kpss_ct["stat"]),
            "kpss_ct_pval": float(kpss_ct["p_value"]),
            "arch_lm_pval": float(volatility.arch_lm_test(e2)["p_value"]),
            "lb_sq_pval": float(volatility.ljung_box_squared(e2)["p_value"]),
            "max_eig_mod": abs(rho_2step),
        })
        rows.append({
            "modelo": f"{label}_AR2_1paso",
            "muestra": f"{dates[0]:%Y}Q{(dates[0].month-1)//3+1}-{dates[-1]:%Y}Q{(dates[-1].month-1)//3+1}",
            "n_trans": T2,
            "rho1_o_Phi11": float(b_ar2[3]),
            "se_rho1": float(se_ar2[3]),
            "rho2_o_Phi12": float(b_ar2[4]),
            "sigma_eps_100log": float(np.std(e_ar2, ddof=5)),
            "sigma_eps_log": float(np.std(e_ar2, ddof=5)) / 100.0,
            "ac1_crecimiento": ac1_dx,
            "ac1_residuo": ac1_ear2,
            "adf_ct_stat": float(adf_stat),
            "adf_ct_pval": float(adf_p),
            "kpss_ct_stat": float(kpss_ct["stat"]),
            "kpss_ct_pval": float(kpss_ct["p_value"]),
            "arch_lm_pval": float(volatility.arch_lm_test(e_ar2)["p_value"]),
            "lb_sq_pval": float(volatility.ljung_box_squared(e_ar2)["p_value"]),
            "max_eig_mod": max_mod_ar2,
        })
        return e1, e2

    e1_a, e2_a = _univariate_specs(a.to_numpy(), ua, "PTF_a", idx)
    e1_q, e2_q = _univariate_specs(q.to_numpy(), uq, "Equipo_q", idx)

    # 4) Estimación conjunta VAR(1) y VAR(2) sobre ciclos (u_a, u_q) con puremacro.var.fit_var
    #    y verificación exacta en 1 paso con tendencia cuadrática común
    U_mat = np.column_stack([ua, uq])
    lag_sel = var.lag_select(U_mat, max_lags=6, ic="aic")
    v1 = var.fit_var(U_mat, lags=1)
    v2 = var.fit_var(U_mat, lags=2)

    # También VAR(1) en 1 paso con tendencia cuadrática [1, t, t^2, a_t, q_t]
    T1 = n_obs - 1
    tt = np.arange(T1, dtype=float)
    X_var1 = np.column_stack([np.ones(T1), tt, tt ** 2, a.to_numpy()[:-1], q.to_numpy()[:-1]])
    ba_v1, ea_v1, sea_v1 = _ols(X_var1, a.to_numpy()[1:])
    bq_v1, eq_v1, seq_v1 = _ols(X_var1, q.to_numpy()[1:])
    Phi_1step = np.array([[ba_v1[3], ba_v1[4]], [bq_v1[3], bq_v1[4]]], dtype=float)
    se_Phi_1step = np.array([[sea_v1[3], sea_v1[4]], [seq_v1[3], seq_v1[4]]], dtype=float)
    E_v1 = np.column_stack([ea_v1, eq_v1])
    Sigma_1step = (E_v1.T @ E_v1) / (T1 - 5)
    corr_eps_v1 = float(Sigma_1step[0, 1] / np.sqrt(Sigma_1step[0, 0] * Sigma_1step[1, 1]))
    eig_v1 = np.linalg.eigvals(Phi_1step)

    # Contraste de cointegración de Phillips-Ouliaris entre a_t y q_t
    po_res = coint_mod.phillips_ouliaris(a.to_numpy(), q.to_numpy()[:, None])

    rows.append({
        "modelo": "VAR1_conjunto_a_ec",
        "muestra": "1994Q1-2019Q4",
        "n_trans": T1,
        "rho1_o_Phi11": float(Phi_1step[0, 0]),
        "se_rho1": float(se_Phi_1step[0, 0]),
        "rho2_o_Phi12": float(Phi_1step[0, 1]),
        "sigma_eps_100log": float(np.sqrt(Sigma_1step[0, 0])),
        "sigma_eps_log": float(np.sqrt(Sigma_1step[0, 0])) / 100.0,
        "ac1_crecimiento": float(np.corrcoef(np.diff(a.to_numpy())[1:], np.diff(a.to_numpy())[:-1])[0, 1]),
        "ac1_residuo": float(np.corrcoef(ea_v1[1:], ea_v1[:-1])[0, 1]),
        "adf_ct_stat": np.nan,
        "adf_ct_pval": np.nan,
        "kpss_ct_stat": np.nan,
        "kpss_ct_pval": np.nan,
        "arch_lm_pval": float(volatility.arch_lm_test(ea_v1)["p_value"]),
        "lb_sq_pval": float(volatility.ljung_box_squared(ea_v1)["p_value"]),
        "max_eig_mod": float(np.max(np.abs(eig_v1))),
    })
    rows.append({
        "modelo": "VAR1_conjunto_q_ec",
        "muestra": "1994Q1-2019Q4",
        "n_trans": T1,
        "rho1_o_Phi11": float(Phi_1step[1, 1]),
        "se_rho1": float(se_Phi_1step[1, 1]),
        "rho2_o_Phi12": float(Phi_1step[1, 0]),
        "sigma_eps_100log": float(np.sqrt(Sigma_1step[1, 1])),
        "sigma_eps_log": float(np.sqrt(Sigma_1step[1, 1])) / 100.0,
        "ac1_crecimiento": float(np.corrcoef(np.diff(q.to_numpy())[1:], np.diff(q.to_numpy())[:-1])[0, 1]),
        "ac1_residuo": float(np.corrcoef(eq_v1[1:], eq_v1[:-1])[0, 1]),
        "adf_ct_stat": np.nan,
        "adf_ct_pval": np.nan,
        "kpss_ct_stat": np.nan,
        "kpss_ct_pval": np.nan,
        "arch_lm_pval": float(volatility.arch_lm_test(eq_v1)["p_value"]),
        "lb_sq_pval": float(volatility.ljung_box_squared(eq_v1)["p_value"]),
        "max_eig_mod": float(np.max(np.abs(eig_v1))),
    })

    # Simulación Monte Carlo (2,000 réplicas) del sesgo de Hurwicz con tendencia cuadrática
    rng = np.random.default_rng(20261130)
    rho_true = 0.980
    mc_T = n_obs
    mc_rhos_const, mc_rhos_quad = [], []
    tt_mc = np.arange(mc_T - 1, dtype=float)
    X_base_q = np.column_stack([np.ones(mc_T - 1), tt_mc, tt_mc ** 2])
    for _ in range(2000):
        eps_mc = rng.normal(0.0, 0.85, size=mc_T)
        x_mc = np.zeros(mc_T)
        x_mc[0] = eps_mc[0] / np.sqrt(1.0 - rho_true ** 2)
        for s in range(1, mc_T):
            x_mc[s] = rho_true * x_mc[s - 1] + eps_mc[s]
        Xc = np.column_stack([np.ones(mc_T - 1), x_mc[:-1]])
        bc, *_ = np.linalg.lstsq(Xc, x_mc[1:], rcond=None)
        mc_rhos_const.append(float(bc[1]))
        Xq = np.column_stack([X_base_q, x_mc[:-1]])
        bq, *_ = np.linalg.lstsq(Xq, x_mc[1:], rcond=None)
        mc_rhos_quad.append(float(bq[3]))

    OUT_REV.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_REV / "pgd_var_tfp_equipo_usa.csv", index=False)

    # Guardar serie submuestreada/completa para figuras
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in idx],
        "a_100log": [round(float(x), 5) for x in a.to_numpy()],
        "q_100log": [round(float(x), 5) for x in q.to_numpy()],
        "p_rel_100log": [round(float(x), 5) for x in p_rel.to_numpy()],
        "trend_a": [round(float(x), 5) for x in trend_a],
        "trend_q": [round(float(x), 5) for x in trend_q],
        "u_a": [round(float(x), 5) for x in ua],
        "u_q": [round(float(x), 5) for x in uq],
        "eps_a_1step": [round(float(x), 5) for x in e1_a],
        "eps_q_1step": [round(float(x), 5) for x in e1_q],
        "eps_a_var1": [round(float(x), 5) for x in ea_v1],
        "eps_q_var1": [round(float(x), 5) for x in eq_v1],
        "summary": {
            "n_obs": n_obs,
            "beta_fx": beta_fx,
            "cum_a_100log": float(a.iloc[-1] - a.iloc[0]),
            "cum_q_100log": float(q.iloc[-1] - q.iloc[0]),
            "univariate_rows": rows,
            "var1_1step_Phi": Phi_1step.tolist(),
            "var1_1step_se": se_Phi_1step.tolist(),
            "var1_1step_Sigma": Sigma_1step.tolist(),
            "var1_1step_corr_eps": corr_eps_v1,
            "var1_1step_eig_abs": [float(abs(z)) for z in eig_v1],
            "var_fit_2step_Phi": np.asarray(v1.A_list[0]).tolist(),
            "var_fit_2step_spectral_radius": float(v1.spectral_radius),
            "var_lag_select_aic": int(lag_sel) if isinstance(lag_sel, (int, np.integer)) else str(lag_sel),
            "var2_is_stable": bool(var.is_stable(v2.A_list)),
            "var2_spectral_radius": float(v2.spectral_radius),
            "phillips_ouliaris_zt": float(po_res.z_t),
            "phillips_ouliaris_za": float(po_res.z_alpha),
            "monte_carlo_nickell_rho098": {
                "true_rho": rho_true,
                "T": mc_T,
                "mean_hat_rho_const": float(np.mean(mc_rhos_const)),
                "mean_hat_rho_quad_trend": float(np.mean(mc_rhos_quad)),
                "bias_const": float(np.mean(mc_rhos_const) - rho_true),
                "bias_quad_trend": float(np.mean(mc_rhos_quad) - rho_true),
            },
        },
        "_raw_eps_df": pd.DataFrame({"a": ea_v1, "q": eq_v1}, index=idx[1:]),
        "_var2_resid": pd.DataFrame(np.asarray(v2.resid), index=idx[2:], columns=["a", "q"]),
        "_raw_uni_eps_df": pd.DataFrame({"a": e1_a, "q": e1_q}, index=idx[1:]),
    }


def bloque_2_paises_ocde() -> dict:
    """Estimación trimestral comparada de (a_t, q_t) en economías del panel (1995Q1-2019Q4)."""
    qdf = pd.read_csv(DATA / "t01_quarterly.csv.gz")
    keep_vars = ["gdp", "gdp_defl", "inv", "inv_defl", "emp", "hours", "inv_equip_defl", "cons_hh_defl", "cons_defl", "reer"]
    sub = qdf[qdf["variable"].isin(keep_vars)].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub[(sub["date"] >= "1995-01-01") & (sub["date"] <= "2019-12-31")]

    alpha = 0.33
    delta_q = 0.015  # 6% anual

    out_rows = []
    for code, grp in sub.groupby("code"):
        piv = grp.pivot(index="date", columns="variable", values="value").sort_index().asfreq("QS")
        origen = grp.pivot(index="date", columns="variable", values="source").reindex(piv.index)
        if not {"gdp", "gdp_defl", "inv", "inv_defl", "inv_equip_defl", "reer"} <= set(piv):
            continue
        # Las cuentas de PIB y FBCF son a precios corrientes. Cada deflactor
        # corresponde al mismo concepto y a la misma fuente que su numerador.
        reales = {}
        for serie in ("gdp", "inv"):
            deflactor = serie + "_defl"
            volumen = 100 * piv[serie] / piv[deflactor]
            reales[serie] = volumen.where(origen[serie] == origen[deflactor])
        base = pd.DataFrame({**reales, "pe": piv.inv_equip_defl, "reer": piv.reer})
        muestras = []
        for trabajo in ("hours", "emp"):
            for defl_c in ("cons_hh_defl", "cons_defl"):
                if trabajo not in piv or defl_c not in piv:
                    continue
                candidato = base.assign(l=piv[trabajo], pc=piv[defl_c])
                valido = np.isfinite(candidato).all(axis=1) & candidato.gt(0).all(axis=1)
                # Cada bloque conserva trimestres positivos consecutivos; se evita
                # atravesar saltos anómalos en el deflactor del equipo.
                corte = ~valido | np.log(candidato.pe.where(candidato.pe>0)).diff().abs().gt(.35)
                for _, bloque in candidato[valido].groupby(corte.cumsum()[valido], sort=False):
                    if len(bloque) >= 64:
                        muestras.append((trabajo, defl_c, bloque))
        if not muestras:
            continue
        # Se prefieren horas y el deflactor de hogares. Dentro de esa definición,
        # se conserva la ventana más larga y, si empatan, la primera.
        trabajo, defl_c, df_c = min(muestras, key=lambda m: (m[0] != "hours", m[1] != "cons_hh_defl", -len(m[2])))
        assert np.all(np.diff(df_c.index.to_period("Q").asi8) == 1)

        # Capital de apertura. I[0] es FBCF real. La tasa inicial de crecimiento
        # de 0.5% trimestral se fija ex ante y no depende del PIB futuro.
        inv_arr = df_c["inv"].to_numpy(dtype=float)
        k_arr = np.zeros(len(df_c) + 1)
        k_arr[0] = inv_arr[0] / (0.005 + delta_q)
        for s in range(len(df_c)):
            k_arr[s + 1] = (1.0 - delta_q) * k_arr[s] + inv_arr[s]

        a_c = 100.0 * (np.log(df_c["gdp"].to_numpy()) - alpha * np.log(k_arr[:-1]) - (1.0 - alpha) * np.log(df_c["l"].to_numpy()))
        a_c = a_c - a_c[0]
        q_c = -100.0 * np.log(df_c["pe"].to_numpy() / df_c["pc"].to_numpy())
        q_c, beta_fx = quitar_componente_cambiario(q_c, df_c["reer"])

        Tc = len(df_c) - 1
        ttc = np.arange(Tc, dtype=float)
        Xa = np.column_stack([np.ones(Tc), ttc, ttc ** 2, a_c[:-1]])
        Xq = np.column_stack([np.ones(Tc), ttc, ttc ** 2, q_c[:-1]])
        ba, ea, _ = _ols(Xa, a_c[1:])
        bq, eq, _ = _ols(Xq, q_c[1:])

        Xv = np.column_stack([np.ones(Tc), ttc, ttc ** 2, a_c[:-1], q_c[:-1]])
        bva, eva, _ = _ols(Xv, a_c[1:])
        bvq, evq, _ = _ols(Xv, q_c[1:])
        Phi_c = np.array([[bva[3], bva[4]], [bvq[3], bvq[4]]])
        max_eig = float(np.max(np.abs(np.linalg.eigvals(Phi_c))))

        out_rows.append({
            "code": code,
            "insumo_laboral": trabajo,
            "deflactor_consumo": defl_c,
            "beta_fx": beta_fx,
            "n_quarters": len(df_c),
            "first_q": df_c.index[0].strftime("%Y-%m-%d"),
            "last_q": df_c.index[-1].strftime("%Y-%m-%d"),
            "rho_a": float(ba[3]),
            "sigma_a_100log": float(np.std(ea, ddof=4)),
            "rho_q": float(bq[3]),
            "sigma_q_100log": float(np.std(eq, ddof=4)),
            "corr_eps_aq": float(np.corrcoef(eva, evq)[0, 1]),
            "var1_max_eig": max_eig,
            "cum_q_100log": float(q_c[-1] - q_c[0]),
        })

    df_out = pd.DataFrame(out_rows).sort_values("code").reset_index(drop=True)
    df_out.to_csv(OUT_REV / "pgd_aq_paises_ocde.csv", index=False)
    return {
        "n_countries": int(len(df_out)),
        "median_rho_a": float(df_out["rho_a"].median()),
        "median_rho_q": float(df_out["rho_q"].median()),
        "median_sigma_a": float(df_out["sigma_a_100log"].median()),
        "median_sigma_q": float(df_out["sigma_q_100log"].median()),
        "median_corr_eps": float(df_out["corr_eps_aq"].median()),
        "countries": df_out.to_dict(orient="records"),
    }


def bloque_3_garch_dcc(eps_df: pd.DataFrame) -> dict:
    """GARCH(1,1) univariado y DCC bivariado sobre innovaciones de (a_t, q_t)."""
    ga = garch.garch11_fit(eps_df["a"], mean="zero")
    gq = garch.garch11_fit(eps_df["q"], mean="zero")
    dcc_res = garch.dcc_fit(eps_df[["a", "q"]], mean="zero")

    sig_a = pd.Series(np.asarray(ga.sigma, dtype=float), index=eps_df.index)
    sig_q = pd.Series(np.asarray(gq.sigma, dtype=float), index=eps_df.index)
    # Extraer correlación dinámica R_t[0, 1]
    R_arr = np.asarray(dcc_res.R, dtype=float)
    if R_arr.ndim == 3 and R_arr.shape[1:] == (2, 2):
        rho_t = pd.Series(R_arr[:, 0, 1], index=eps_df.index)
    else:
        corr_df = dcc_res.correlations
        rho_t = corr_df.iloc[:, 0]

    df_ts = pd.DataFrame({
        "date": eps_df.index.strftime("%Y-%m-%d"),
        "eps_a": eps_df["a"].to_numpy(),
        "eps_q": eps_df["q"].to_numpy(),
        "sigma_a": sig_a.to_numpy(),
        "sigma_q": sig_q.to_numpy(),
        "dcc_rho_aq": rho_t.to_numpy(),
    })
    df_ts.to_csv(OUT_REV / "garch_dcc_tfp_equipo.csv", index=False)

    regimes = {}
    for name, d0, d1 in [
        ("1994_2007", "1994-01-01", "2007-12-31"),
        ("2010_2019", "2010-01-01", "2019-12-31"),
        ("GFC_2008_09", "2008-01-01", "2009-12-31"),

    ]:
        m = (eps_df.index >= d0) & (eps_df.index <= d1)
        regimes[name] = {
            "mean_sigma_a": float(sig_a[m].mean()),
            "max_sigma_a": float(sig_a[m].max()),
            "mean_sigma_q": float(sig_q[m].mean()),
            "max_sigma_q": float(sig_q[m].max()),
            "mean_dcc_rho": float(rho_t[m].mean()),
        }

    return {
        "dates": df_ts["date"].tolist(),
        "sigma_a": [round(float(x), 5) for x in sig_a.to_numpy()],
        "sigma_q": [round(float(x), 5) for x in sig_q.to_numpy()],
        "dcc_rho": [round(float(x), 5) for x in rho_t.to_numpy()],
        "arch_p_lags4": {k: float(het_arch(eps_df[k], nlags=4)[1]) for k in ("a", "q")},
        "garch_a": {
            "omega": float(ga.omega),
            "alpha": float(ga.alpha),
            "beta": float(ga.beta),
            "persistence": float(ga.persistence),
            "converged": bool(ga.converged),
        },
        "garch_q": {
            "omega": float(gq.omega),
            "alpha": float(gq.alpha),
            "beta": float(gq.beta),
            "persistence": float(gq.persistence),
            "converged": bool(gq.converged),
        },
        "dcc": {
            "a": float(dcc_res.a),
            "b": float(dcc_res.b),
            "converged": bool(dcc_res.converged),
            "Qbar_01": float(np.asarray(dcc_res.Qbar)[0, 1]),
        },
        "regimes": regimes,
    }


def bloque_4_discretizacion(rho_a: float, sig_a: float, rho_q: float, sig_q: float) -> dict:
    """Comparación exacta de Tauchen, Rouwenhorst y Farmer-Toda + GTH + cadena conjunta."""
    def _chain_moments(grid: np.ndarray, P: np.ndarray) -> tuple[float, float, float]:
        pi = discretize.markov_stationary_gth(P)
        mu = float(pi @ grid)
        var_ = float(pi @ ((grid - mu) ** 2))
        sd = float(np.sqrt(max(var_, 0.0)))
        if var_ <= 0.0:
            return mu, 0.0, np.nan
        cov1 = float(((pi[:, None] * P) * np.outer(grid - mu, grid - mu)).sum())
        return mu, sd, cov1 / var_

    rows = []
    for label, rho, sig in [
        ("PTF_a_USA", rho_a, sig_a),
        ("Equipo_q_USA", rho_q, sig_q),
        ("Alta_persistencia_099", 0.99, 0.0088),
    ]:
        sd_true = sig / np.sqrt(1.0 - rho ** 2)
        for S in (5, 7, 9, 15):
            gt, Pt = discretize.tauchen(S, rho, sig, m=3.0)
            gr, Pr = discretize.rouwenhorst(S, rho, sig)
            gf, Pf = discretize.farmer_toda(S, rho, sig, m=3.0)
            for mname, g, P in [("Tauchen_m3", gt, Pt), ("Rouwenhorst", gr, Pr), ("Farmer_Toda", gf, Pf)]:
                _, sd_hat, rho_hat = _chain_moments(np.asarray(g), np.asarray(P))
                rows.append({
                    "proceso": label,
                    "S": S,
                    "metodo": mname,
                    "rho_verdadero": rho,
                    "sd_incond_verdadera": sd_true,
                    "rho_cadena": rho_hat,
                    "sd_cadena": sd_hat,
                    "razon_sd": sd_hat / sd_true,
                    "error_abs_rho": abs(rho_hat - rho),
                })

    # Cadena conjunta (a, q) con S_a = 5, S_q = 5 -> 25 estados vía combine_markov_chains
    ga5, Pa5 = discretize.rouwenhorst(5, rho_a, sig_a)
    gq5, Pq5 = discretize.rouwenhorst(5, rho_q, sig_q)
    joint_grids, P_joint = discretize.combine_markov_chains((ga5, Pa5), (gq5, Pq5))
    pi_joint = discretize.markov_stationary_gth(P_joint)

    df_disc = pd.DataFrame(rows)
    df_disc.to_csv(OUT_REV / "discretizacion_comparada.csv", index=False)
    return {
        "rows": rows,
        "joint_5x5_n_states": int(P_joint.shape[0]),
        "joint_pi_sum": float(pi_joint.sum()),
    }


def bloque_5_bkk_riesgo_compartido() -> dict:
    """Anomalía de cantidad BKK y regresiones de aseguramiento internacional del consumo."""
    bkk = pd.read_csv(DATA / "oecd_qna_bkk.csv")
    bkk["date"] = pd.to_datetime(bkk["date"])
    codes = ["USA", "CAN", "GBR", "DEU", "FRA", "ITA", "ESP", "NLD", "SWE", "JPN", "KOR", "AUS"]

    def_corrs = {}
    panels = {}
    for vname in ("log_gdp_real", "log_con_real"):
        w = bkk[bkk["variable"] == vname].pivot_table(index="date", columns="code", values="value")[codes]
        g = (100.0 * w.diff()).loc["1995-04-01":"2019-12-31"]
        R = g.corr(min_periods=40)
        s_obj = volatility.SigmaObject(g.std().to_numpy(), R.to_numpy(), sectors=codes)
        def_corrs[vname] = float(s_obj.mean_corr())
        panels[vname] = g

    # Regresión de reparto de riesgo (Townsend 1994 / Mace 1991 internacional):
    # dlog C_{i,t} = alpha_i + beta_i * dlog C_{OCDE,-i,t} + gamma_i * dlog Y_{i,t} + u_{i,t}
    # Bajo mercados completos y CRRA idéntica: beta_i = 1 y gamma_i = 0.
    gc = panels["log_con_real"]
    gy = panels["log_gdp_real"]
    rs_rows = []
    for c in codes:
        others = [k for k in codes if k != c]
        c_world = gc[others].mean(axis=1)
        df_i = pd.DataFrame({"dc": gc[c], "dc_w": c_world, "dy": gy[c]}).dropna()
        Xi = np.column_stack([np.ones(len(df_i)), df_i["dc_w"].to_numpy(), df_i["dy"].to_numpy()])
        fit = sm.OLS(df_i["dc"].to_numpy(), Xi).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        bi, sei = fit.params, fit.bse
        joint = fit.wald_test((np.array([[0, 1, 0], [0, 0, 1]]), [1, 0]), scalar=True)
        rs_rows.append({
            "code": c,
            "n_q": len(df_i),
            "beta_agregado_ocde": float(bi[1]),
            "se_beta": float(sei[1]),
            "gamma_pib_propio": float(bi[2]),
            "se_gamma": float(sei[2]),
            "p_wald_beta1_gamma0_HAC4": float(joint.pvalue),
            "corr_dc_ocde": float(df_i["dc"].corr(df_i["dc_w"])),
            "corr_dy_ocde": float(df_i["dy"].corr(gy[others].mean(axis=1))),
        })

    df_rs = pd.DataFrame(rs_rows)
    df_rs.to_csv(OUT_REV / "bkk_riesgo_compartido.csv", index=False)
    return {
        "mean_corr_gdp": def_corrs["log_gdp_real"],
        "mean_corr_con": def_corrs["log_con_real"],
        "median_beta_world": float(df_rs["beta_agregado_ocde"].median()),
        "median_gamma_own_gdp": float(df_rs["gamma_pib_propio"].median()),
        "rows": rs_rows,
    }


def bloque_6_dp_y_dsge() -> dict:
    """Ahorro precautorio en puremacro.dp y comparación global vs perturbación de orden 1 y 2."""
    # Parte A: Hogar con ingreso riesgoso y restricción a >= 0 vía puremacro.dp.solve_mod (EGM)
    dp_rows = []
    demo_curves = {}
    for gamma_val in (1.0, 2.0, 4.0):
        for sig_z in (1e-6, 0.12, 0.20):
            # Normalizar la media de exp(z) bajo la propia cadena finita
            z_grid, Pz = discretize.rouwenhorst(7, 0.92, sig_z)
            w_norm = 1.0 / float(discretize.markov_stationary_gth(Pz) @ np.exp(z_grid))
            mod_txt = f"""
            parameters beta gamma r w;
            beta = 0.96; gamma = {gamma_val}; r = 0.025; w = {w_norm:.10f};
            state a = 200*linspace(0, 1, 500)^2;
            exogenous z = rouwenhorst(rho=0.92, sigma={sig_z}, n=7);
            model;
              c = (1 + r)*a + w*exp(z) - a(+1);
              reward = crra(c, gamma);
            end;
            constraints; c > 0; end;
            aggregates; A = a; C = c; end;
            solve(method=egm, tol=1e-9);
            """
            sol = dp.solve_mod(mod_txt)
            a_grid = np.asarray(sol.grids["a"], dtype=float)
            dist = np.asarray(sol.distribution, dtype=float)
            frac_constrained = float(dist[0, :].sum())
            dp_rows.append({
                "experimento": f"Hogar_EGM_gamma{int(gamma_val)}_sig{sig_z:.2f}",
                "gamma": gamma_val,
                "sigma_z": sig_z,
                "activos_medios_A": float(sol.aggregates["A"]),
                "consumo_medio_C": float(sol.aggregates["C"]),
                "frac_restringida_a0": frac_constrained,
                "masa_tope_superior": float(dist[-1, :].sum()),
                "elapsed_ms": float(sol.elapsed * 1000.0),
            })
            if gamma_val == 2.0 and abs(sig_z - 0.20) < 1e-9:
                ap_pol = np.asarray(sol.policy("a(+1)"), dtype=float)
                c_pol = np.asarray(sol.policy("c"), dtype=float)
                demo_curves = {
                    "a_grid": [round(float(x), 5) for x in a_grid],
                    "da_low": [round(float(x), 5) for x in (ap_pol[:, 1] - a_grid)],
                    "da_mid": [round(float(x), 5) for x in (ap_pol[:, 3] - a_grid)],
                    "da_high": [round(float(x), 5) for x in (ap_pol[:, 5] - a_grid)],
                    "c_low": [round(float(x), 5) for x in c_pol[:, 1]],
                    "c_mid": [round(float(x), 5) for x in c_pol[:, 3]],
                    "c_high": [round(float(x), 5) for x in c_pol[:, 5]],
                    "marg_dist_a": [round(float(x), 6) for x in dist.sum(axis=1)],
                }

    # Parte B: Verificación exacta contra Brock-Mirman estocástico (delta = 1, log utilidad)
    m_bm = dp.Model("Brock-Mirman-Estocastico")
    m_bm.parameters(alpha=0.33, beta=0.96)
    m_bm.exogenous("a", dp.AR1(rho=0.90, sigma=0.03, n=5, method="rouwenhorst"))
    k_bm_grid = np.linspace(0.04, 0.55, 350)
    m_bm.state("k", k_bm_grid)
    m_bm.local("c = exp(a) * k^alpha - k(+1)")
    m_bm.reward("log(c)")
    m_bm.subject_to("c > 0")
    sol_bm = m_bm.solve("vfi", tol=1e-8)
    kp_bm = np.asarray(sol_bm.policy("k(+1)"), dtype=float)
    a_bm_grid = np.asarray(sol_bm.grids["a"], dtype=float)
    kp_exact = 0.33 * 0.96 * (k_bm_grid[:, None] ** 0.33) * np.exp(a_bm_grid[None, :])
    bm_max_err = float(np.max(np.abs(kp_bm - kp_exact)))

    # Parte C: Modelo neoclásico estocástico (1.er orden vs 2.o orden en dsge vs VFI global en dp.Model)
    # Usamos calibración trimestral con aversión al riesgo gamma_c = 3 y volatilidad sigma_a
    # para comparar en las mismas unidades el desplazamiento precautorio del capital.
    alpha_r, beta_r, delta_r, gamma_c = 0.33, 0.99, 0.025, 3.0
    k_ss = ((alpha_r * beta_r) / (1.0 - beta_r * (1.0 - delta_r))) ** (1.0 / (1.0 - alpha_r))
    c_ss = (k_ss ** alpha_r) - delta_r * k_ss

    rbc_comp_results = []
    for sig_val in (0.0088, 0.025, 0.040):
        rbc_mod = f"""
        var c k y a;
        varexo e_a;
        parameters alpha beta delta gamma_c rho_a sigma_a;
        alpha = {alpha_r}; beta = {beta_r}; delta = {delta_r};
        gamma_c = {gamma_c}; rho_a = 0.95; sigma_a = {sig_val};
        model;
          c^(-gamma_c) = beta * c(+1)^(-gamma_c) * (alpha * exp(a(+1)) * k^(alpha - 1) + 1 - delta);
          y = exp(a) * k(-1)^alpha;
          k = y - c + (1 - delta) * k(-1);
          a = rho_a * a(-1) + sigma_a * e_a;
        end;
        initval; a = 0; k = {k_ss:.8f}; y = {k_ss**alpha_r:.8f}; c = {c_ss:.8f}; end;
        shocks; var e_a; stderr 1.0; end;
        """
        m_lin = dsge.load_mod(rbc_mod)
        s2 = m_lin.solve(order=2)
        ghs2_k = float(s2.oo_dr.ghs2["k"])
        ghs2_c = float(s2.oo_dr.ghs2["c"])
        ghx_kk = float(s2.oo_dr.ghx.loc["k", "k"])
        # Desplazamiento estacionario ergódico de E[k] - k_ss en 2.o orden: 0.5 * ghs2_k / (1 - ghx_kk) + efecto varianza estado
        mom2 = s2.theoretical_moments()
        # VFI global con malla fina alrededor de k_ss
        m_rbc_dp = dp.Model("RBC-Global-Markov")
        m_rbc_dp.parameters(alpha=alpha_r, beta=beta_r, delta=delta_r, gamma_c=gamma_c)
        m_rbc_dp.exogenous("a", dp.AR1(rho=0.95, sigma=sig_val, n=7, method="rouwenhorst"))
        m_rbc_dp.state("k", np.linspace(0.25 * k_ss, 2.5 * k_ss, 901))
        m_rbc_dp.local(
            "y = exp(a) * k^alpha",
            "c = y + (1 - delta)*k - k(+1)",
        )
        m_rbc_dp.reward("crra(c, gamma_c)")
        m_rbc_dp.subject_to("c > 0")
        sol_rbc_dp = m_rbc_dp.solve("vfi", tol=1e-8)
        ek_dp = float(sol_rbc_dp.mean("k"))
        ec_dp = float(sol_rbc_dp.mean("c"))
        # Punto fijo condicional en a = 0 en 2.o orden: k - k_ss = ghx_kk*(k - k_ss) + 0.5*ghs2_k
        k_stoch_ss_2nd = k_ss + 0.5 * ghs2_k / (1.0 - ghx_kk)
        k_grid_dp = np.asarray(sol_rbc_dp.grids["k"])
        kp_mid_dp = np.asarray(sol_rbc_dp.policy("k(+1)"))[:, 3]  # nodo central a = 0
        idx_fp = int(np.argmin(np.abs(kp_mid_dp - k_grid_dp)))
        k_stoch_ss_dp = float(k_grid_dp[idx_fp])
        mass_bounds = float(sol_rbc_dp.distribution[[0, -1], :].sum())

        rbc_comp_results.append({
            "sigma_a": sig_val,
            "k_ss_orden1": k_ss,
            "k_punto_fijo_a0_orden2": k_stoch_ss_2nd,
            "Ek_ergodico_orden2": float(mom2.moments.loc["k", "Mean"]),
            "k_punto_fijo_a0_dp": k_stoch_ss_dp,
            "Ek_ergodico_dp": ek_dp,
            "pct_precautorio_Ek_dp": 100.0 * (ek_dp - k_ss) / k_ss,
            "ghs2_k": ghs2_k,
            "ghs2_c": ghs2_c,
            "Ec_ergodico_dp": ec_dp,
            "masa_extremos_dp": mass_bounds,
        })

    pd.DataFrame(dp_rows).to_csv(OUT_REV / "dp_dsge_precautorio_rbc.csv", index=False)
    pd.DataFrame(rbc_comp_results).to_csv(OUT_REV / "rbc_orden1_orden2_dp.csv", index=False)

    return {
        "household_egm": dp_rows,
        "demo_curves_gamma2_sig020": demo_curves,
        "brock_mirman_stochastic_max_err": bm_max_err,
        "rbc_order1_order2_dp": rbc_comp_results,
        "k_ss": k_ss,
        "c_ss": c_ss,
    }


def main() -> int:
    OUT_REV.mkdir(parents=True, exist_ok=True)
    b1 = bloque_1_pgd_var_usa()
    b1.pop("_raw_eps_df")
    b1.pop("_raw_uni_eps_df")

    b2 = bloque_2_paises_ocde()
    b3 = bloque_3_garch_dcc(b1.pop("_var2_resid"))

    # La cadena por producto ilustra el supuesto adicional de innovaciones independientes.
    u_rows = {r["modelo"]: r for r in b1["summary"]["univariate_rows"]}
    rho_a_u = u_rows["PTF_a_AR1_1paso"]["rho1_o_Phi11"]
    sig_a_u = u_rows["PTF_a_AR1_1paso"]["sigma_eps_log"]
    rho_q_disc = u_rows["Equipo_q_AR1_2pasos"]["rho1_o_Phi11"]
    sig_q_2step = u_rows["Equipo_q_AR1_2pasos"]["sigma_eps_log"]
    b4 = bloque_4_discretizacion(rho_a_u, sig_a_u, rho_q_disc, sig_q_2step)
    b5 = bloque_5_bkk_riesgo_compartido()
    b6 = bloque_6_dp_y_dsge()

    payload = {
        "pgd_var_usa": b1,
        "pgd_ocde": b2,
        "garch_dcc": b3,
        "discretizacion": b4,
        "bkk_riesgo": b5,
        "dp_dsge": b6,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    s = b1["summary"]
    print("=== BLOQUE 1: PGD y VAR (a_t, q_t) EE. UU. 1994Q1-2019Q4 ===")
    for r in s["univariate_rows"]:
        print(f"  {r['modelo']:22s} rho1={r['rho1_o_Phi11']:.4f} (se={r['se_rho1']:.4f}) "
              f"sig={r['sigma_eps_100log']:.3f} ac1_dx={r['ac1_crecimiento']:+.3f} "
              f"ac1_e={r['ac1_residuo']:+.3f} ADF_p={r['adf_ct_pval']:.3f} ARCH_p={r['arch_lm_pval']:.2e}")
    print("  VAR(1) Phi_1step:", np.round(s["var1_1step_Phi"], 4).tolist())
    print("  VAR(1) corr(eps_a, eps_q):", round(s["var1_1step_corr_eps"], 4), "eigs:", [round(x, 4) for x in s["var1_1step_eig_abs"]])
    print("  Monte Carlo AR(1) (rho=0.98):", s["monte_carlo_nickell_rho098"])
    print(f"=== BLOQUE 2: panel internacional ({b2['n_countries']} países) ===")
    print(f"  mediana rho_a={b2['median_rho_a']:.3f}, rho_q={b2['median_rho_q']:.3f}, "
          f"sig_a={b2['median_sigma_a']:.2f}, sig_q={b2['median_sigma_q']:.2f}, corr={b2['median_corr_eps']:+.3f}")
    print("=== BLOQUE 3: GARCH(1,1) y DCC ===")
    print("  GARCH a:", b3["garch_a"])
    print("  GARCH q:", b3["garch_q"])
    print("  DCC:", b3["dcc"])
    print("=== BLOQUE 5: BKK & Townsend/Mace ===")
    print(f"  corr(dY)={b5['mean_corr_gdp']:.3f}, corr(dC)={b5['mean_corr_con']:.3f}, "
          f"mediana beta_OCDE={b5['median_beta_world']:.3f}, gamma_Y_propio={b5['median_gamma_own_gdp']:.3f}")
    print("=== BLOQUE 6: puremacro.dp & dsge orden 2 ===")
    print(f"  Brock-Mirman estocástico max err (N=350): {b6['brock_mirman_stochastic_max_err']:.2e}")
    for r in b6["rbc_order1_order2_dp"]:
        print(f"  sigma_a={r['sigma_a']:.4f}: k_ss={r['k_ss_orden1']:.4f}, "
              f"k_fp_o2={r['k_punto_fijo_a0_orden2']:.4f}, E[k]_dp={r['Ek_ergodico_dp']:.4f} "
              f"({r['pct_precautorio_Ek_dp']:+.2f}%), ghs2_k={r['ghs2_k']:+.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

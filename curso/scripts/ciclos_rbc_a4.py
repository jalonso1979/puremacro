"""Mazo A4 (Slides04mav): Momentos RBC vs. datos, choque q_t, extensión monetaria (MIU/CIA)
y márgenes de horas.

Uso desde la raíz del repositorio:
    python3 -m scripts.ciclos_rbc_a4

Exporta resultados verificables en:
    data_curso/a4_rbc_momentos_extensiones.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter

from puremacro.dsge import load_mod
from puremacro.dsge.klein import klein_solve

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_curso"
OUT_JSON = DATA / "a4_rbc_momentos_extensiones.json"


def hamilton_cycle(series: pd.Series, h: int = 8, p: int = 4) -> pd.Series:
    """Componente cíclico unilateral de Hamilton (2018)."""
    lags = pd.concat([series.shift(h + j) for j in range(p)], axis=1).dropna()
    X = np.column_stack([np.ones(len(lags)), lags.to_numpy()])
    y = series.loc[lags.index].to_numpy()
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return pd.Series(resid, index=lags.index, name=series.name)


def _solve_rbc_klein(
    *,
    nu: float = 1.0,
    sigma: float = 1.0,
    alpha: float = 0.33,
    beta: float = 0.99,
    delta: float = 0.025,
    l_ss: float = 1.0 / 3.0,
    rho_a: float = 0.95,
    rho_q: float = 0.64,
    tau_ss: float = 0.0,
    gy_ss: float = 0.0,
    rho_tau: float = 0.90,
    rho_g: float = 0.90,
    elasticidad_cruzada_uc: float = 0.0,
):
    """Resuelve el RBC descentralizado/planificado log-linealizado por Klein (2000).

    Estados predeterminados (n_pre = 5): [k(-1), a, q, tau, g].
    Variables de control (n_fwd = 2): [c, l].
    """
    r_ss = 1.0 / beta - 1.0 + delta
    ky = alpha * (1.0 - tau_ss) / r_ss
    iy = delta * ky
    cy = 1.0 - gy_ss - iy
    phi_r = 1.0 - beta * (1.0 - delta)
    chi = alpha + nu * l_ss / (1.0 - l_ss)
    itax = 1.0 / (1.0 - tau_ss) if tau_ss < 1.0 else 1.0

    K, Aa, Q, T, Gg, Cc, Ll = range(7)
    A = np.zeros((7, 7))
    B = np.zeros((7, 7))
    C = np.zeros((7, 4))

    # (0) Restricción de recursos: (c/y)c + (k/y)k_t - (1-delta)(k/y)k(-1) - (i/y)q + (G/y)g - a - alpha*k(-1) - (1-alpha)*l = 0
    A[0, K] = ky
    B[0, K] = (1.0 - delta) * ky + alpha
    B[0, Aa] = 1.0
    B[0, Q] = iy
    B[0, Gg] = -gy_ss
    B[0, Cc] = -cy
    B[0, Ll] = 1.0 - alpha

    # (1)-(4) Procesos AR(1)
    for idx, rho, sh in ((Aa, rho_a, 0), (Q, rho_q, 1), (T, rho_tau, 2), (Gg, rho_g, 3)):
        A[idx, idx] = 1.0
        B[idx, idx] = rho
        C[idx, sh] = 1.0

    # (5) Euler intertemporal con q_t y cuña tributaria
    # Log utilidad marginal: -(sigma + gamma)*c + gamma*g.
    gamma = elasticidad_cruzada_uc
    A[5, Cc] = sigma + gamma
    A[5, Gg] = -gamma
    A[5, Aa] = -phi_r
    A[5, K] = phi_r * (1.0 - alpha)
    A[5, Ll] = -phi_r * (1.0 - alpha)
    A[5, T] = phi_r * itax
    A[5, Q] = (1.0 - delta) * beta
    B[5, Q] = 1.0
    B[5, Cc] = sigma + gamma
    B[5, Gg] = -gamma

    # (6) Oferta laboral intratemporal
    B[6, Cc] = sigma + gamma
    B[6, Gg] = -gamma
    B[6, Ll] = chi
    B[6, K] = -alpha
    B[6, Aa] = -1.0
    B[6, T] = itax

    sol = klein_solve(A, B, n_pre=5, C=C, strict=False)
    if sol.eu != (1, 1):
        raise RuntimeError(f"Klein no convergió (eu={sol.eu}) para nu={nu}.")
    return sol, dict(alpha=alpha, delta=delta, ky=ky, cy=cy, iy=iy)


def _simular_momentos_klein(
    sol,
    ss: dict,
    sigmas: tuple[float, float, float, float],
    n_sim: int = 80_000,
    burn: int = 1_000,
    seed: int = 202604,
) -> dict:
    """Simula una trayectoria log-lineal y calcula momentos HP, Hamilton y de primeras diferencias."""
    rng = np.random.default_rng(seed)
    G, F = sol.G, sol.F
    alpha, delta = ss["alpha"], ss["delta"]
    total = n_sim + burn
    eps = rng.normal(size=(total, 4)) * np.asarray(sigmas)

    y_arr = np.zeros(total)
    c_arr = np.zeros(total)
    i_arr = np.zeros(total)
    l_arr = np.zeros(total)
    x = np.zeros(5)

    for t in range(total):
        x = G @ x
        x[1:5] += eps[t]
        k_prev, a_t = x[0], x[1]
        c_hat, l_hat = F @ x
        y_hat = a_t + alpha * k_prev + (1.0 - alpha) * l_hat
        k_next = float((G @ x)[0])
        # Gasto en bienes de inversión, distinto del capital eficaz instalado.
        i_hat = (k_next - (1.0 - delta) * k_prev) / delta - x[2]
        y_arr[t] = y_hat
        c_arr[t] = c_hat
        i_arr[t] = i_hat
        l_arr[t] = l_hat

    df = pd.DataFrame({
        "y": y_arr[burn:],
        "c": c_arr[burn:],
        "i": i_arr[burn:],
        "l": l_arr[burn:],
    })
    df["prod"] = df["y"] - df["l"]

    out = {}
    for fname, ffn in (("hp1600", lambda s: hpfilter(s, 1600)[0]), ("hamilton", hamilton_cycle),
                       ("dlog", lambda s: s.diff())):
        cyc = df.apply(ffn).dropna()
        sy = cyc["y"].std()
        out[fname] = {
            "sigma_y_pct": round(100.0 * float(sy), 3),
            "sc_sy": round(float(cyc["c"].std() / sy), 3),
            "si_sy": round(float(cyc["i"].std() / sy), 3),
            "sl_sy": round(float(cyc["l"].std() / sy), 3),
            "corr_cy": round(float(cyc["c"].corr(cyc["y"])), 3),
            "corr_iy": round(float(cyc["i"].corr(cyc["y"])), 3),
            "corr_ly": round(float(cyc["l"].corr(cyc["y"])), 3),
            "corr_prod_l": round(float(cyc["prod"].corr(cyc["l"])), 3),
            "rho1_y": round(float(cyc["y"].autocorr(1)), 3),
        }
    return out


def series_eeuu(*, por_persona: bool = True) -> pd.DataFrame:
    """Logaritmos trimestrales. La opción por persona usa la población civil de 16 años o más.

    Las horas l (HOANBS) y el empleo e_ena (PRS85006013, un índice) cubren el mismo sector
    empresarial no agrícola del BLS: h_ena = l - e_ena es la jornada por ocupado y coincide
    con PRS85006023 salvo redondeo. e es el empleo civil de toda la economía (CE16OV), así
    que h_e = log(HOANBS/CE16OV) mezcla coberturas y no sirve para separar los dos márgenes.
    """
    series = {}
    for code in ("GDPC1", "PCECC96", "GPDIC1", "CNP16OV", "HOANBS", "CE16OV", "PRS85006013", "OPHNFB"):
        s = pd.read_csv(DATA / f"{code}.csv", index_col=0, parse_dates=[0])[code]
        series[code] = s.resample("QS").mean()
    d = pd.DataFrame(series).loc["1948":"2019"].dropna()

    cantidades = d[["GDPC1", "PCECC96", "GPDIC1", "HOANBS", "CE16OV", "PRS85006013"]]
    if por_persona:
        cantidades = cantidades.div(d["CNP16OV"], axis=0)
    niveles = np.log(cantidades).rename(
        columns={"GDPC1": "y", "PCECC96": "c", "GPDIC1": "i", "HOANBS": "l", "CE16OV": "e",
                 "PRS85006013": "e_ena"}
    )
    niveles["h_e"] = np.log(d["HOANBS"] / d["CE16OV"])
    niveles["h_ena"] = np.log(d["HOANBS"] / d["PRS85006013"])
    niveles["prod"] = np.log(d["OPHNFB"])
    return niveles


def margenes_laborales() -> pd.DataFrame:
    """Descompone las horas de un mismo universo en ventanas trimestrales comunes."""
    qna = pd.read_csv(DATA / "qna_mercado_laboral.csv", parse_dates=["date"])
    qna = qna.set_index(["code", "date"])[["hours", "emp"]].dropna()
    usa = pd.read_csv(DATA / "b1_empleo_horas_bls.csv", index_col="date", parse_dates=True)
    usa = usa.rename(columns={"CES0500000006": "emp", "AWHI": "hours"}).resample("QS").mean()
    datos = pd.concat([qna, pd.concat({"USA": usa}, names=["code", "date"])])
    filas = []
    for pais, g in datos.groupby(level="code"):
        for fin in [2019, 2023]:
            g0 = g.droplevel("code").reindex(pd.date_range("2005-01-01", f"{fin}-10-01", freq="QS"))
            if g0.isna().any().any():
                continue
            d = np.log(g0).diff().dropna()
            e, h, H = d.emp, d.hours - d.emp, d.hours
            cuotas = np.array([e.var(), h.var(), 2 * e.cov(h)]) / H.var()
            np.testing.assert_allclose(cuotas.sum(), 1, atol=1e-10)
            filas.append((pais, fin, len(d), *cuotas))
    return pd.DataFrame(filas, columns=["pais", "fin", "n", "empleo", "jornada", "covarianza"])


def hechos_eeuu_mexico() -> dict:
    """Momentos FRED por persona y QNA de gasto de los hogares."""
    pc = series_eeuu()
    usa_fred = {}
    for fname, ffn in (("hp1600", lambda s: hpfilter(s, 1600)[0]), ("hamilton", hamilton_cycle),
                       ("dlog", lambda s: s.diff())):
        cyc = pc.apply(ffn).dropna()
        sy = cyc["y"].std()
        usa_fred[fname] = {
            "n": int(len(cyc)),
            "sigma_y_pct": round(100.0 * float(sy), 3),
            "sc_sy": round(float(cyc["c"].std() / sy), 3),
            "si_sy": round(float(cyc["i"].std() / sy), 3),
            "sl_sy": round(float(cyc["l"].std() / sy), 3),
            "corr_ey": round(float(cyc["e"].corr(cyc["y"])), 3),
            "corr_hey": round(float(cyc["h_e"].corr(cyc["y"])), 3),
            "corr_prod_y": round(float(cyc["prod"].corr(cyc["y"])), 3),
            "se_sy": round(float(cyc["e"].std() / sy), 3),
            "she_sy": round(float(cyc["h_e"].std() / sy), 3),
            "corr_cy": round(float(cyc["c"].corr(cyc["y"])), 3),
            "corr_iy": round(float(cyc["i"].corr(cyc["y"])), 3),
            "corr_ly": round(float(cyc["l"].corr(cyc["y"])), 3),
            "corr_prod_l": round(float(cyc["prod"].corr(cyc["l"])), 3),
            "rho1_y": round(float(cyc["y"].autocorr(1)), 3),
        }

    # Ficha comparable OCDE hogares 1995-2019 (HP 1600): consumo de hogares vs. PIB real
    hog = pd.read_csv(DATA / "oecd_qna_ag_hogares.csv", parse_dates=["date"])
    qna = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"])
    oecd_comparada = {}
    for code in ("USA", "MEX"):
        sub = hog[hog["code"] == code].pivot(index="date", columns="variable", values="value").loc["1995":"2019"].dropna()
        cy = hpfilter(100.0 * sub["log_gdp_real"], 1600)[0]
        cc = hpfilter(100.0 * sub["log_conh_real"], 1600)[0]
        qg = (
            qna[qna["code"] == code]
            .set_index("date")
            .sort_index()
            .loc["1995":"2019", ["gdp", "gdp_defl", "inv", "inv_defl"]]
            .dropna()
        )
        qi = hpfilter(100.0 * np.log(qg["inv"] / qg["inv_defl"]), 1600)[0]
        qyg = hpfilter(100.0 * np.log(qg["gdp"] / qg["gdp_defl"]), 1600)[0]
        oecd_comparada[code] = {
            "sigma_y_pct": round(float(cy.std()), 3),
            "sc_sy": round(float(cc.std() / cy.std()), 3),
            "si_sy": round(float(qi.std() / qyg.std()), 3),
            "corr_cy": round(float(cc.corr(cy)), 3),
            "corr_iy": round(float(qi.corr(qyg)), 3),
        }

    # Ambas ventanas empiezan en 2005T1. La ventana completa termina en 2023T4.
    margenes = margenes_laborales()
    margenes_horas = {}
    for muestra, fin in [("pre_covid", 2019), ("completa", 2023)]:
        margenes_horas[muestra] = {
            fila.pais: {
                "n": fila.n,
                "cuota_E": round(fila.empleo, 3),
                "cuota_h": round(fila.jornada, 3),
                "cuota_2cov": round(fila.covarianza, 3),
            }
            for fila in margenes[margenes.fin == fin].itertuples()
        }

    return {"usa_fred_pc": usa_fred, "oecd_1995_2019_hp": oecd_comparada, "margenes_horas": margenes_horas}


def calibracion_peric() -> dict:
    """Reproduce el diagnóstico del precio relativo del equipo (PERIC) en niveles vs. Delta log."""
    df = pd.read_csv(DATA / "PERIC.csv", parse_dates=["observation_date"]).set_index("observation_date").sort_index()
    p = np.log(df["PERIC"]).to_numpy()
    t = np.arange(len(p))
    X_q = np.column_stack([np.ones(len(t)), t, t ** 2])
    pc = p - X_q @ np.linalg.lstsq(X_q, p, rcond=None)[0]
    X_ar = np.column_stack([np.ones(len(pc) - 1), pc[:-1]])
    b_niv = np.linalg.lstsq(X_ar, pc[1:], rcond=None)[0]
    res_niv = pc[1:] - X_ar @ b_niv

    dp = np.diff(p)
    X_d = np.column_stack([np.ones(len(dp) - 1), dp[:-1]])
    b_d = np.linalg.lstsq(X_d, dp[1:], rcond=None)[0]
    res_d = dp[1:] - X_d @ b_d
    return {
        "n_trimestres": int(len(p)),
        "niveles_cuadratica": {"rho_hat": round(float(b_niv[1]), 4), "sigma_hat": round(float(res_niv.std()), 4)},
        "delta_log": {"rho_hat": round(float(b_d[1]), 4), "sigma_hat": round(float(res_d.std()), 4)},
    }


def anclas_monetarias():
    """Inflación geométrica y tasa efectiva de fondos federales, 1984T1–2019T4."""
    def trimestral(code):
        serie = pd.read_csv(DATA / f"{code}.csv", index_col=0, parse_dates=True)[code]
        return serie.resample("QS").mean()

    inflacion = np.log(trimestral("CPIAUCSL")).diff().loc["1984":"2019"]
    nominal = trimestral("FEDFUNDS").loc["1984":"2019"].mean() / 400
    gamma = float(np.exp(inflacion.mean()))
    return dict(Gamma_ss=gamma, beta=float(gamma / (1 + nominal)))


def peso_dinero(eta_m, anclas, objetivo_mc=.45):
    """Peso CES para mantener la misma razón de saldos a consumo en ambas MIU."""
    i = anclas["Gamma_ss"] / anclas["beta"] - 1
    razon = objetivo_mc ** (eta_m - 1) / i
    return razon / (1 + razon)


def comparar_extensiones_monetarias(horizon: int = 20) -> dict:
    """Resuelve a4_rbc_miu.mod y a4_rbc_cia.mod y exporta IRFs ante +1% de crecimiento monetario e_m."""
    specs = [
        ("miu_separable", "a4_rbc_miu.mod", dict(sigma=2.0, eta_m=-1.0, rho_m=0.80)),
        ("miu_complementos", "a4_rbc_miu.mod", dict(sigma=1.5, eta_m=-2.0, rho_m=0.80)),
        ("cia_persistente", "a4_rbc_cia.mod", dict(sigma=2.0, rho_m=0.80)),
        ("cia_iid", "a4_rbc_cia.mod", dict(sigma=2.0, rho_m=0.0)),
    ]
    out_irfs = {}
    anclas = anclas_monetarias()
    for label, mod_name, params in specs:
        params.update(anclas)
        if "eta_m" in params:
            params["omega_c"] = peso_dinero(params["eta_m"], anclas)
        m = load_mod(ROOT / "modelos" / mod_name, params=params)
        irf = m.irf("e_m", horizon=horizon, size=0.01)
        ss = m.steady_state
        entry = {"params": params, "ss_l": round(float(ss["l"]), 4), "ss_i_nom": round(float(ss["i_nom"]), 4)}
        for var in ("y", "c", "i", "l", "m", "pi", "i_nom"):
            arr = irf[var].to_numpy()
            if var in ("pi", "i_nom"):
                vals = 100.0 * arr
            else:
                vals = 100.0 * arr / float(ss[var])
            entry[var] = [round(float(x), 4) for x in vals]
        out_irfs[label] = entry

    # Impuesto inflacionario de largo plazo en CIA, mu fijo, de 0% a 10% de inflación anual compuesta
    alpha, beta, delta, sigma, nu, l_ref = 0.33, anclas["beta"], 0.025, 2.0, 1.5, 1.0 / 3.0
    rk = 1.0 / beta - 1.0 + delta
    ky = alpha / rk
    cy_ratio = 1.0 - delta * ky
    w_ss = (1.0 - alpha) * (ky ** (alpha / (1.0 - alpha)))
    # Calibración base en la inflación histórica; mu fijo
    y_ref = l_ref * (ky ** (alpha / (1.0 - alpha)))
    c_ref = cy_ratio * y_ref
    lam1_ref = beta * (c_ref ** (-sigma)) / anclas["Gamma_ss"]
    mu_fix = lam1_ref * w_ss * ((1.0 - l_ref) ** nu)

    from scipy.optimize import brentq

    ss_gradiente = {}
    for g_val in (1.00, anclas["Gamma_ss"], 1.10**0.25):
        def resid(lv: float) -> float:
            yv = lv * (ky ** (alpha / (1.0 - alpha)))
            cv = cy_ratio * yv
            return (beta / g_val) * (cv ** (-sigma)) * w_ss - mu_fix * ((1.0 - lv) ** (-nu))

        l_eq = float(brentq(resid, 0.05, 0.85))
        ss_gradiente[f"Gamma_{g_val:.3f}"] = {
            "inflacion_anual_pct": round(100.0 * (g_val**4 - 1.0), 2),
            "l_eq": round(l_eq, 4),
            "dl_sobre_base_pct": round(100.0 * (l_eq / l_ref - 1.0), 3),
        }

    return {"horizon": list(range(horizon + 1)), "irfs_em_1pct": out_irfs, "cia_estado_estacionario": ss_gradiente}


def resumen_produccion_domestica_b1() -> dict:
    """Extrae momentos e IRFs de b1_home_prod_ces.mod para respaldo de fig_b1_home_prod_ces."""
    out = {}
    for label, p in (("base_s60", dict(s=0.60, v=0.05, chi=0.4590, eta=0.2615)),
                     ("alta_s75", dict(s=0.75, v=-0.20, chi=0.5100, eta=0.4390))):
        m = load_mod(ROOT / "modelos" / "b1_home_prod_ces.mod", params=p)
        irf = m.irf("e_m", horizon=20, size=0.01)
        ss = m.steady_state
        cov = m.theoretical_moments(hp_filter=1600, lags=0).covariance
        sd_y = float(np.sqrt(cov.loc["ym", "ym"]) / ss["ym"])
        sd_c = float(np.sqrt(cov.loc["cm", "cm"]) / ss["cm"])
        sd_l = float(np.sqrt(cov.loc["l_m", "l_m"]) / ss["l_m"])
        out[label] = {
            "sigma_cm_ym": round(sd_c / sd_y, 3),
            "sigma_lm_ym": round(sd_l / sd_y, 3),
            "irf_em": {
                v: [round(float(100.0 * x / ss[v]), 4) for x in irf[v].to_numpy()]
                for v in ("ym", "cm", "l_m", "l_d")
            },
        }
    return out


def main() -> None:
    datos = hechos_eeuu_mexico()

    # Modelos RBC bajo exactamente la misma tubería de filtros (sigma_a = 0.007)
    variantes_rbc = {}
    cfgs = [
        ("rbc_div_nu4", dict(nu=4.0, rho_q=0.64), (0.007, 0.0, 0.0, 0.0)),
        ("rbc_div_nu1", dict(nu=1.0, rho_q=0.64), (0.007, 0.0, 0.0, 0.0)),
        ("rbc_hr_loterias", dict(nu=0.001, rho_q=0.64), (0.007, 0.0, 0.0, 0.0)),
        ("rbc_multichoque", dict(nu=1.0, rho_a=0.6573, rho_q=0.8685, tau_ss=0.25, gy_ss=0.15),
         (0.007332, 0.007933, 0.006, 0.025)),
    ]
    for name, kws, sigmas in cfgs:
        sol, ss = _solve_rbc_klein(**kws)
        variantes_rbc[name] = _simular_momentos_klein(sol, ss, sigmas)

    res = {
        "datos": datos,
        "rbc_modelos": variantes_rbc,
        "peric_diagnostico": calibracion_peric(),
        "monetario_miu_cia": comparar_extensiones_monetarias(),
        "home_prod_b1": resumen_produccion_domestica_b1(),
    }

    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Escrito: {OUT_JSON}")
    print("EUA FRED Hamilton:", datos["usa_fred_pc"]["hamilton"])
    print("EUA FRED HP1600:", datos["usa_fred_pc"]["hp1600"])
    print("OCDE 1995-2019:", datos["oecd_1995_2019_hp"])
    for k, v in variantes_rbc.items():
        print(f"Modelo {k} Hamilton:", v["hamilton"])
        print(f"Modelo {k} HP1600:", v["hp1600"])
    print("PERIC:", res["peric_diagnostico"])
    print("CIA steady state:", res["monetario_miu_cia"]["cia_estado_estacionario"])


if __name__ == "__main__":
    main()

"""Datos, IRF y momentos de los modelos SOE del Mazo 7. Ejecutar desde MAV."""
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks/data_curso"
EMERGENTES = set("ARG BGR BRA CHL COL CRI HRV HUN IDN IND KOR MEX POL ROU RUS SAU TUR ZAF".split())


def momentos_paises():
    datos = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"])
    filas = []
    variables = ["gdp", "cons_hh", "inv"]
    columnas = variables + [k + "_defl" for k in variables] + ["exports", "imports"]
    for code, sub in datos.groupby("code"):
        q = sub.set_index("date").sort_index().loc["1995":"2019", columnas].dropna()
        if len(q) < 40:
            continue
        if not np.all(np.diff(q.index.to_period("Q").asi8) == 1):
            raise ValueError(f"Trimestres discontinuos en {code}.")
        y, c, i = [hpfilter(100 * np.log(q[k] / q[k + "_defl"]), 1600)[0] for k in variables]
        saldo = 100 * (q.exports - q.imports) / q.gdp
        tb = hpfilter(saldo, 1600)[0]
        filas.append(
            dict(
                code=code,
                em=code in EMERGENTES,
                n=len(y),
                sy=y.std(),
                sc_sy=c.std() / y.std(),
                si_sy=i.std() / y.std(),
                stb=tb.std(),
                rho=tb.corr(y),
            )
        )
        if code == "MEX":
            copia = pd.read_csv(DATA / "oecd_qna_apertura.csv", parse_dates=["date"])
            otra = copia[copia.code == code].pivot(index="date", columns="variable", values="value").loc[q.index]
            np.testing.assert_allclose(saldo, 100 * (otra.exp_nom - otra.imp_nom) / otra.gdp_nom)
    return pd.DataFrame(filas)


def empleo_vs_balanza():
    """Volatilidad relativa del empleo vs. correlación de TB/Y con PIB (1995-2019, HP 1600)."""
    soe = momentos_paises()
    qna = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"])
    qna_l = pd.read_csv(DATA / "qna_mercado_laboral.csv", parse_dates=["date"])
    t01q = pd.read_csv(DATA / "t01_quarterly.csv.gz", parse_dates=["date"])

    filas = []
    for _, row in soe.iterrows():
        code = row["code"]
        qg = qna[qna["code"] == code].set_index("date").sort_index().loc["1995":"2019", ["gdp", "gdp_defl", "exports", "imports"]].dropna()
        ql = qna_l[qna_l["code"] == code].set_index("date").sort_index().loc["1995":"2019", ["emp"]].dropna()
        fuente = "qna"
        if len(ql) < 40:
            sub_lfs = t01q[(t01q["code"] == code) & (t01q["variable"] == "emp_lfs")].set_index("date").sort_index().loc["1995":"2019", ["value"]].rename(columns={"value": "emp"}).dropna()
            if len(sub_lfs) >= 40:
                ql = sub_lfs
                fuente = "lfs"
            else:
                continue
        j = qg.join(ql, how="inner").dropna()
        if len(j) < 40 or not np.all(np.diff(j.index.to_period("Q").asi8) == 1):
            continue
        cy = hpfilter(100 * np.log(j["gdp"] / j["gdp_defl"]), 1600)[0]
        ce = hpfilter(100 * np.log(j["emp"]), 1600)[0]
        ctb = hpfilter(100 * (j["exports"] - j["imports"]) / j["gdp"], 1600)[0]
        filas.append(dict(code=code, em=bool(row["em"]), n=len(j), fuente=fuente, se_sy=ce.std() / cy.std(), rho_tby=ctb.corr(cy)))
    return pd.DataFrame(filas)


def calibracion_spreads_y_gasto_mex():
    """Estima diferencial real trimestral MEX-EUA y gasto público de México (1995/97-2019)."""
    t01m = pd.read_csv(DATA / "t01_monthly.csv.gz", parse_dates=["date"])
    t01q = pd.read_csv(DATA / "t01_quarterly.csv.gz", parse_dates=["date"])

    def tasa_real(cc, col):
        sub = t01m[t01m["code"] == cc].pivot(index="date", columns="variable", values="value").sort_index()
        inf = 100.0 * (sub["cpi"] / sub["cpi"].shift(12) - 1.0)
        return ((sub[col] - inf) / 400.0).resample("QS").mean()

    sp_3m = (tasa_real("MEX", "rate_3m") - tasa_real("USA", "rate_3m")).loc["1997":"2019"].dropna()
    xd = (sp_3m - sp_3m.mean()).to_numpy()
    rho_p = float(np.linalg.lstsq(xd[:-1, None], xd[1:], rcond=None)[0][0])
    sigma_p = float((xd[1:] - rho_p * xd[:-1]).std(ddof=1))

    mq = t01q[t01q["code"] == "MEX"].pivot(index="date", columns="variable", values="value").sort_index()
    g_real = np.log(mq.loc["1995":"2019", "cons_gov"] / mq.loc["1995":"2019", "cons_gov_defl"]).dropna()
    t_idx = np.arange(len(g_real))
    g_det = g_real.to_numpy() - np.polyval(np.polyfit(t_idx, g_real.to_numpy(), 1), t_idx)
    rho_g = float(np.linalg.lstsq(g_det[:-1, None], g_det[1:], rcond=None)[0][0])
    sigma_g_log = float((g_det[1:] - rho_g * g_det[:-1]).std(ddof=1))
    sub_g = mq.loc["2008":"2019", ["cons_gov", "inv_gov", "gdp"]].dropna()
    gy_mean = float(((sub_g["cons_gov"] + sub_g["inv_gov"]) / sub_g["gdp"]).mean())
    return {
        "sp_mean_pp_trim": 100 * float(sp_3m.mean()),
        "rho_p": rho_p,
        "sigma_p": sigma_p,
        "gy_mean": gy_mean,
        "rho_g": rho_g,
        "sigma_g_pib": gy_mean * sigma_g_log,
    }


def mexico_crisis_82_95():
    """Compara la crisis de deuda de 1982-1987 frente a la crisis del Tequila de 1995 en México."""
    t01a = pd.read_csv(DATA / "t01_annual.csv.gz")
    mex = t01a[t01a["code"] == "MEX"].pivot(index="date", columns="variable", values="value").sort_index()
    mex["tby"] = 100.0 * (mex["exports"] - mex["imports"]) / mex["gdp"]
    mex["cons_r"] = mex["cons_hh"] / mex["cons_hh_defl"]
    mex["inv_r"] = mex["inv"] / mex["inv_defl"]
    mex["g_y"] = 100.0 * mex["gdp_real"].pct_change()
    mex["g_c"] = 100.0 * mex["cons_r"].pct_change()
    mex["g_i"] = 100.0 * mex["inv_r"].pct_change()
    mex.index = pd.to_datetime(mex.index).year
    return mex[["gdp_real", "cons_r", "inv_r", "tby", "g_y", "g_c", "g_i"]]


def experimentos():
    from puremacro.dsge import load_mod

    resultados = []
    for nombre, archivo, params in [
        ("SGU calibrado (phi_k=5.3)", "sgu", {}),
        ("SOE completo (fisco+spread+wkcap)", "completo", {}),
        ("SOE completo sin cap. trabajo (zeta=0)", "completo", {"zeta": 0.0}),
        ("SOE completo spread exógeno (eta_a=0)", "completo", {"eta_a": 0.0}),
    ]:
        m = load_mod(ROOT / "modelos" / f"b1_soe_{archivo}.mod", params=params)
        ss = m.steady_state
        cov = m.theoretical_moments(hp_filter=1600, lags=0, fevd_horizons=(1, 8)).covariance
        sd = np.sqrt(np.diag(cov.loc[["y", "c", "i", "tby"], ["y", "c", "i", "tby"]]))
        sd = sd / np.r_[ss[["y", "c", "i"]], 1.0]
        resultados.append([nombre, 100 * sd[0], sd[1] / sd[0], sd[2] / sd[0], 100 * sd[3], cov.tby.y / np.sqrt(cov.y.y * cov.tby.tby)])
        print(f"\n=== {nombre} ===")
        print("FEVD (%):\n", m.fevd(horizons=(1, 8)).loc[["y", "c", "i", "tby"]].round(2))
        for shock in m.shocks:
            idx = list(m.shocks).index(shock)
            size = float(np.sqrt(m._shock_cov[idx, idx]))
            ir = m.irf(shock, 8, size=size).loc[[0, 4, 8], ["y", "c", "i", "tby"]]
            print(f"IRF {shock} (1 d.e.={size:.5f}):\n", (100 * ir / np.r_[ss[["y", "c", "i"]], 1.0]).round(4))
    return pd.DataFrame(resultados, columns=["modelo", "sdY", "C/Y", "I/Y", "sdTB/Y", "corr(TB/Y,Y)"])


if __name__ == "__main__":
    panel = momentos_paises()
    print("=== Panel SOE 48 países (1995-2019, HP 1600) ===")
    print(panel.groupby("em")[["sy", "sc_sy", "si_sy", "stb", "rho"]].agg(["mean", "median"]).round(4))
    print("\n=== México (1995-2019) ===")
    print(panel.loc[panel.code == "MEX"].round(4).to_string(index=False))
    emp_tb = empleo_vs_balanza()
    print(f"\n=== Empleo vs TB/Y ({len(emp_tb)} países) ===")
    print(emp_tb.groupby("em")[["se_sy", "rho_tby"]].median().round(4))
    print("\n=== Calibración empírica México (spread y G) ===")
    print(calibracion_spreads_y_gasto_mex())
    print("\n=== Crisis México 1982-1987 vs 1994-1996 ===")
    mex82 = mexico_crisis_82_95()
    print(mex82.loc[1980:1988, ["g_y", "g_c", "g_i", "tby"]].round(2))
    print(mex82.loc[1993:1997, ["g_y", "g_c", "g_i", "tby"]].round(2))
    print("\n=== Experimentos SOE ===")
    print(experimentos().round(4).to_string(index=False))

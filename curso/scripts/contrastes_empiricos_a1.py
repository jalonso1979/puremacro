"""Tablas del Mazo 1. Desde MAV: python -m scripts.contrastes_empiricos_a1"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tsa.filters.hp_filter import hpfilter

from scripts.hechos_estilizados_a1 import bloque_kaldor_cy
from scripts.modelos_crecimiento_a2 import alinear_grupos_educativos

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks" / "data_curso"
OUT = (ROOT / "reviews" / "2026-12-03-slides1" / "datos" if (ROOT / "Slides01mav.tex").exists()
       else ROOT / "outputs" / "slides1")
# Miembros desde enero de 2001 o antes, toda la ventana de la comparación.
EURO_2001 = "AUT BEL DEU ESP FIN FRA GRC IRL ITA LUX NLD PRT".split()


def panel_anual(archivo, variables):
    df = pd.read_csv(DATA / archivo)
    df = df[df.variable.isin(variables)].copy()
    df["year"] = df.date.str[:4].astype(int)
    return df.pivot(index=["code", "year"], columns="variable", values="value")


def participacion_anual():
    cols = ["gdp_income", "taxes_prod_imp_net", "comp_emp", "mixed_income", "emp", "emp_employees"]
    p = panel_anual("t01_blocks/y_oecd_ana.csv.gz", cols).xs(2019, level="year").dropna().copy()
    ingreso = p.gdp_income - p.taxes_prod_imp_net
    p["sin_ajuste"] = 100 * p.comp_emp / ingreso
    p["reparto_mixto"] = 100 * p.comp_emp / (ingreso - p.mixed_income)
    p["salario_imputado"] = p.sin_ajuste * p.emp / p.emp_employees
    return p


def estimaciones_horas(output_dir=OUT):
    # Mismas cuentas nacionales y mismos países en los dos contrastes.
    datos = panel_anual("t01_blocks/y_oecd_ana.csv.gz", ["hours", "emp"]).dropna()
    pwt = pd.read_csv(DATA / "t01_pwt110.csv.gz").set_index(["code", "year"])
    p = datos.join(pwt[["rgdpe", "rgdpna", "pop"]]).dropna().reset_index()
    p = p[p.year.between(1995, 2019)].copy()
    p = p.loc[p.groupby("code").year.transform("size") == 25].copy()
    p["horas"] = 1000 * p.hours / p.emp
    p["log_ppa"] = np.log(p.rgdpe / p["pop"])
    p["log_real"] = np.log(p.rgdpna / p["pop"])
    p["log_horas"] = np.log(p.horas)
    corte = smf.ols("log_horas ~ log_ppa", data=p[p.year == 2019]).fit(cov_type="HC1")
    panel = smf.ols("log_horas ~ log_real + C(code) + C(year)", data=p).fit(
        cov_type="cluster", cov_kwds={"groups": p.code}
    )
    p.to_csv(output_dir / "horas_panel.csv", index=False)
    return [("Horas entre países", corte, ["log_ppa"]), ("Horas dentro del país", panel, ["log_real"])]


def estimaciones_klems(output_dir=OUT):
    panel = alinear_grupos_educativos(pd.read_csv(DATA / "korv_panel_klems.csv"))
    cols = ["dlog_ls_lu", "dlog_ws_wu", "dlog_pk_pc"]
    panel = panel.dropna(subset=cols)
    medias = 100 * panel.groupby("code")[cols].mean()
    medias = medias.join(panel.groupby("code").year.agg(["min", "max", "count"]))
    medias.to_csv(output_dir / "klems_regresion.csv")
    ajuste = smf.ols("dlog_ws_wu ~ dlog_ls_lu + dlog_pk_pc", data=medias).fit(cov_type="HC1")

    # Edición marzo de 2008. Cada columna es un porcentaje del total (rama TOT).
    antiguo = pd.read_csv(DATA / "a1_klems_2008_horas_pagos.csv").set_index(["code", "year"])
    oferta = antiguo.H_HS / (100 - antiguo.H_HS)
    prima = antiguo.LABHS / (100 - antiguo.LABHS) / oferta
    niveles = pd.DataFrame({"oferta": oferta, "prima": prima})
    anual = 100 * np.log(niveles.xs(2005, level="year") / niveles.xs(1995, level="year")) / 10
    anual.to_csv(output_dir / "klems_pacifico.csv")
    return [("Prima salarial", ajuste, ["dlog_ls_lu", "dlog_pk_pc"])]


def muestra_consumo():
    resumen = json.loads((DATA / "a1_hechos_estilizados.json").read_text())
    ciclos = pd.DataFrame(resumen["consumo_duraderos_rbc"]["countries"]).set_index("code")
    wdi = panel_anual("t01_blocks/y_wdi.csv.gz", ["gdp", "exports", "imports", "gdp_pc_ppp"])
    usa = wdi.xs("USA").gdp_pc_ppp
    filas = []
    for code, r in ciclos.iterrows():
        inicio, fin = pd.Period(r.start, freq="Q"), pd.Period(r.end, freq="Q")
        # Sólo años civiles completos comprendidos en la ventana trimestral del país.
        years = range(inicio.year + int(inicio.quarter > 1), fin.year + int(fin.quarter < 4) + 1)
        x = wdi.xs(code).reindex(years)
        if x.isna().any().any() or (x.gdp <= 0).any() or (x.gdp_pc_ppp <= 0).any():
            continue
        apertura = (10 * (x.exports + x.imports) / x.gdp).mean()  # diez puntos del PIB
        ingreso = np.log2(x.gdp_pc_ppp / usa.loc[x.index]).mean()
        filas.append((code, years.start, years.stop - 1, apertura, ingreso, r.sc_tot_hp, r.sc_star_hp))
    return pd.DataFrame(filas, columns=["code", "inicio", "fin", "apertura10", "log2_relativo", "compras", "servicios"])


def estimaciones_consumo(output_dir=OUT):
    p = muestra_consumo()
    p.to_csv(output_dir / "consumo_regresion.csv", index=False)
    return [(var, smf.ols(f"{var} ~ apertura10 + log2_relativo", p).fit(cov_type="HC1"),
             ["apertura10", "log2_relativo"]) for var in ["compras", "servicios"]]


def precios_y_tasas():
    m = pd.read_csv(DATA / "t01_monthly.csv.gz", parse_dates=["date"])
    idx = pd.date_range("2000-01-01", "2026-08-01", freq="MS")
    ipc = m[m.variable == "cpi"].pivot(index="date", columns="code", values="value").reindex(idx)
    pi = 100 * ipc.pct_change(12, fill_method=None)
    i = m[m.variable == "policy_rate"].pivot(index="date", columns="code", values="value").reindex(idx)
    bce = pd.read_csv(DATA / "a1_bce_deposito.csv", index_col=0, parse_dates=[0]).tasa
    cierre = bce.reindex(idx + pd.offsets.MonthEnd(0), method="ffill")
    cierre.index = idx
    for cc in EURO_2001:
        i.loc["2001":, cc] = cierre.loc["2001":]
    return pi, i


def tabla_inflacion(pi, tipos):
    picos = []
    for cc in "USA DEU GBR JPN MEX CHL BRA CAN AUS KOR SWE CHE NOR POL COL".split():
        pre = pi[cc].loc["2001":"2019"]
        repunte, i = pi[cc].loc["2021":].dropna(), tipos[cc].loc["2021":].dropna()
        assert pre.count() == 228 and len(repunte) >= 36 and len(i) >= 36
        picos.append((cc, pre.mean(), pre.std(), repunte.max(), i.max(), i.index[-1].strftime("%Y-%m"),
                      repunte.index[-1].strftime("%Y-%m"), repunte.idxmax().strftime("%Y-%m"),
                      i.idxmax().strftime("%Y-%m"), len(repunte), len(i)))
    return pd.DataFrame(picos, columns=["code", "media_pi", "sd_pi", "pico_pi", "pico_i", "fin_i",
                                        "fin_pi", "mes_pico_pi", "mes_pico_i", "meses_pi", "meses_i"])


def comparaciones_nominales(output_dir=OUT):
    pi, tipos = precios_y_tasas()
    tabla_inflacion(pi, tipos).to_csv(output_dir / "inflacion.csv", index=False)
    q = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"])
    q = q.set_index(["date", "code"])
    y = (q.gdp / q.gdp_defl).unstack().asfreq("QS")
    c = (q.cons_hh / q.cons_hh_defl).unstack().asfreq("QS")
    crecimiento = 100 * y.pct_change(4, fill_method=None)
    rend = pd.read_csv(DATA / "t01_blocks/m_rates.csv.gz", parse_dates=["date"])
    bonos = rend.query('variable == "yield_10y"').pivot(index="date", columns="code", values="value")
    foco = "USA GBR MEX DEU ESP ITA PRT GRC IRL FRA".split()
    episodios = []
    for nombre, a, b in [("Gran Recesión", "2007", "2009"), ("Deuda europea", "2010", "2013")]:
        n = int(b) - int(a) + 1
        for cc in foco:
            datos = [crecimiento[cc].loc[a:b], pi[cc].loc[a:b], tipos[cc].loc[a:b]]
            if [z.count() for z in datos] != [4*n, 12*n, 12*n]:
                continue
            referencia = "USA" if cc in ("USA", "MEX") else "DEU" if cc in EURO_2001 else None
            diferencial = pd.Series(dtype=float)
            if referencia and cc in bonos:
                diferencial = (bonos[cc] - bonos[referencia]).loc[a:b].dropna()
            mes = diferencial.idxmax().strftime("%Y-%m") if not diferencial.empty else None
            episodios.append((nombre, cc, datos[0].min(), datos[1].max(), datos[2].min(),
                              diferencial.max(), referencia, len(diferencial), 12*n, mes))
    pd.DataFrame(episodios, columns=["episodio", "code", "min_g", "max_pi", "min_i", "max_spread",
                                     "referencia", "meses_observados", "meses_ventana", "mes_max_spread"]).to_csv(
        output_dir / "crisis.csv", index=False
    )

    def trimestre_completo(valores):
        return valores.resample("QS").mean().where(valores.resample("QS").count() == 3)

    series = {"PIB": 100*np.log(y), "Consumo": 100*np.log(c),
              "Inflación": trimestre_completo(pi), "Tasa": trimestre_completo(tipos)}
    fechas = pd.date_range("2001-01-01", "2019-10-01", freq="QS")
    cubiertos = sorted(set.intersection(*(set(z.reindex(fechas).dropna(axis=1).columns) for z in series.values())))
    ciclos = {k: z.loc[fechas, cubiertos].apply(lambda s: hpfilter(s, 1600)[0]) for k, z in series.items()}
    pib = ciclos["PIB"]
    momentos = []
    for k, z in ciclos.items():
        momentos.append((k, len(cubiertos), len(fechas), z.std().median(), z.corrwith(pib).median(),
                         z.mean(axis=1).std(), z.mean(axis=1).corr(pib.mean(axis=1))))
    pd.DataFrame(momentos, columns=["variable","paises","trimestres","sd_mediana","rho_mediana",
                                    "sd_comun","rho_comun"]).to_csv(output_dir / "momentos_globales.csv", index=False)
    pd.concat(ciclos, axis=1).rename_axis("date").stack(level="code").to_csv(output_dir / "ciclos_globales.csv")


def tabla_regresiones(estimaciones):
    filas = []
    for nombre, fit, variables in estimaciones:
        for var in variables:
            filas.append((nombre, var, int(fit.nobs), fit.params[var], fit.bse[var], fit.rsquared))
    return pd.DataFrame(filas, columns=["modelo", "variable", "n", "beta", "ee", "r2"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bloque_kaldor_cy(OUT)
    participacion_anual().to_csv(OUT / "participacion_ocde_2019.csv")
    tabla_regresiones(estimaciones_horas() + estimaciones_klems() + estimaciones_consumo()).to_csv(
        OUT / "regresiones.csv", index=False)
    comparaciones_nominales()


if __name__ == "__main__":
    main()

"""Contrastes del Mazo 1. Ejecutar con python -m scripts.senales_y_margenes_a1."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from figuras_curso import guardar, setup_style
from scripts.comparaciones_internacionales_a1 import calibrar_capital, datos_capital, grafica_gasto
from scripts.contrastes_empiricos_a1 import (
    DATA, ROOT, comparaciones_nominales, estimaciones_consumo, estimaciones_horas,
    estimaciones_klems, tabla_regresiones,
)
from scripts.fisco_y_trabajo_a1 import beveridge, bloque, fuente, instituciones_y_margenes, okun_y_phillips
from scripts.momentos_soe_b1 import momentos_paises


OUT = (ROOT / "reviews/2026-12-04-slides1/datos" if (ROOT / "Slides01mav.tex").is_file()
       else ROOT / "outputs/slides1")


def gasto_cofog():
    """Cuotas sobre gasto total y sobre protección social, con sus respectivos denominadores."""
    datos = pd.read_csv(DATA / "a1_ocde_cofog_2019.csv").pivot(
        index="REF_AREA", columns="COFOG", values="VALUE_XDC_MN")
    funciones = datos[[f"GF{i:02d}" for i in range(1, 11)]]
    total = funciones.sum(axis=1, min_count=10)
    # EUA comunica nueve divisiones. En 2019 suman el total publicado, 38.241% del PIB.
    total.loc["USA"] = funciones.loc["USA"].sum(min_count=9)
    cuotas = funciones.div(total, axis=0).mul(100).rename_axis("code")
    detalle = datos.loc[:, datos.columns.str.startswith("GF10") & (datos.columns.str.len() == 6)]
    proteccion = detalle.div(funciones.GF10, axis=0).mul(100).rename_axis("code")
    return cuotas, proteccion


def progresividad_mexico():
    """Ecuaciones del capítulo México de Taxing Wages 2024, persona sola sin hijos."""
    tablas = pd.read_csv(DATA / "a1_ocde_isr_mexico_2023.csv")
    niveles = np.arange(50, 251)
    salario = 172991 * niveles / 100
    uma = 103.74
    exento = np.minimum(salario * 3 / 365, 15 * uma) + np.minimum(salario * 15 / 365, 30 * uma)
    base = salario - exento
    isr = tablas[tablas.tabla.eq("isr")].set_index("desde_pesos")
    tramos = isr.iloc[isr.index.searchsorted(base, side="right") - 1]
    impuesto = tramos.cuota_pesos.values + (base - tramos.index.values) * tramos.tasa_marginal.values
    subsidio = tablas[tablas.tabla.eq("subsidio")].set_index("desde_pesos").cuota_pesos
    credito = subsidio.iloc[subsidio.index.searchsorted(base, side="right") - 1].values
    uma_anual = uma * 30.4 * 12
    cuotas = .0125 * np.minimum(salario, 25 * uma_anual) + .004 * np.clip(
        salario - 3 * uma_anual, 0, 22 * uma_anual)
    return pd.DataFrame({"pct_salario_medio": niveles, "salario": salario, "base_isr": base,
                         "isr_bruto": impuesto, "subsidio": credito, "cuotas": cuotas,
                         "tasa_neta": 100 * (impuesto - credito + cuotas) / salario})


def sahm_internacional():
    """Comparar las dos señales en el mismo trimestre, con series revisadas."""
    u = bloque("m_oecd_lfs.csv.gz", "urate").unstack("code").asfreq("MS")
    promedio = u.rolling(3).mean()
    sahm = promedio - promedio.shift(1).rolling(12).min()
    # Los tres meses deben estar observados para poder clasificar un trimestre.
    trimestres = sahm.resample("QS")
    maximo = trimestres.max().where(trimestres.count().eq(3))
    raw = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"]).set_index(["date", "code"])
    y = (raw.gdp / raw.gdp_defl).unstack("code").asfreq("QS")
    crecimiento = y.pct_change(fill_method=None)
    previo = crecimiento.shift(1)
    contraccion = ((crecimiento < 0) & (previo < 0)).astype(float).where(crecimiento.notna() & previo.notna())
    fechas = pd.date_range("2001-01-01", "2024-10-01", freq="QS", name="date")
    # Ventana balanceada de 96 trimestres. No se interpola un mes ni un trimestre.
    muestra = maximo.reindex(fechas).dropna(axis=1).columns.intersection(
        contraccion.reindex(fechas).dropna(axis=1).columns)
    df = pd.concat({"max_sahm_pp": maximo.loc[fechas, muestra].stack(),
                    "dos_caidas": contraccion.loc[fechas, muestra].astype(int).stack()}, axis=1)
    df["senal"] = df.max_sahm_pp.ge(.5 - 1e-10)
    df["coincidencia"] = df.senal & df.dos_caidas.eq(1)
    df["solo_sahm"] = df.senal & df.dos_caidas.eq(0)
    tabla = df.groupby("code").agg(trimestres=("senal", "size"), dos_caidas=("dos_caidas", "sum"),
                                   sahm=("senal", "sum"), ambas=("coincidencia", "sum"),
                                   solo_sahm=("solo_sahm", "sum"))
    return df, tabla


def margenes_y_seguro():
    base, _ = instituciones_y_margenes()
    tasas = fuente("a1_ocde_reemplazo.csv").reemplazo_67
    panel = base.join(tasas, how="inner").copy()
    panel["reemplazo10"] = panel.reemplazo_67 / 10
    panel["indemnizacion"] = panel.al_menos_seis_meses_20_anos
    filas = []
    for etiqueta, variables in (("solo_indemnizacion", "indemnizacion"),
                                ("ambos", "indemnizacion + reemplazo10")):
        for margen in ["sh_ext", "sh_int", "sh_cov"]:
            ajuste = smf.ols(f"{margen} ~ {variables}", panel).fit(cov_type="HC1")
            for var in ajuste.params.index:
                low, high = ajuste.conf_int().loc[var]
                filas.append((etiqueta, margen, var, ajuste.params[var], ajuste.bse[var],
                              low, high, int(ajuste.nobs)))
    america = base.join(fuente("a1_seguro_americas_2019.csv")[["seguro_periodico"]], how="inner")
    return (panel, pd.DataFrame(filas, columns=["modelo", "margen", "variable", "beta", "se_HC1",
                                                "ic95_inf", "ic95_sup", "paises"]), america)


def grafica_beveridge():
    tasas = pd.read_csv(DATA / "beveridge_uv.csv", parse_dates=["date"]).set_index(["code", "date"])
    stocks, _ = beveridge(False)
    fechas = pd.date_range("2014-01-01", "2019-10-01", freq="QS")
    filas = [(tasas, "urate", "vrate", "USA DEU GBR SWE ESP FRA NLD POL", "Vacantes (%)"),
             (stocks, "desempleo", "indice_vacantes", "USA DEU GBR SWE AUS CZE PRT", "Índice de vacantes")]
    fig = plt.figure(figsize=(5.5, 2.1), layout="constrained")
    fig.get_layout_engine().set(w_pad=.02, h_pad=.02, wspace=.03, hspace=.05)
    rejilla = fig.add_gridspec(2, 1)
    for n, (panel, desempleo, vacantes, paises, unidad) in enumerate(filas):
        codigos = paises.split()
        ejes_fila = rejilla[n].subgridspec(1, len(codigos)).subplots()
        for ax, cc in zip(ejes_fila, codigos):
            par = panel.loc[cc, [desempleo, vacantes]].reindex(fechas)
            if par.isna().any().any():
                raise ValueError(f"{cc}: faltan trimestres para la curva de Beveridge.")
            u, v = par[desempleo], par[vacantes]
            ax.scatter(u, v, s=9, c=".58", lw=0)
            ax.scatter(u.iloc[[0, -1]], v.iloc[[0, -1]], s=16, facecolors=["white", "black"],
                       edgecolors="black", linewidths=.7, zorder=3)
            ax.set_title(cc, fontsize=8, pad=1)
            ax.tick_params(labelsize=6.6, pad=1)
            ax.locator_params(axis="both", nbins=3)
            ax.margins(x=.16, y=.12)
        ejes_fila[0].set_ylabel(unidad, fontsize=7)
    fig.supxlabel("Desempleo (% de la fuerza laboral)", fontsize=8)
    guardar(fig, "fig_a1_beveridge_comparada.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=OUT)
    parser.add_argument("--solo-figuras", action="store_true")
    args = parser.parse_args()
    setup_style()
    grafica_gasto(momentos_paises())
    grafica_beveridge()
    if args.solo_figuras:
        return
    out = args.salida
    out.mkdir(parents=True, exist_ok=True)
    capital = datos_capital()
    ventanas = []
    for inicio in [1960, 1970]:
        b, delta = calibrar_capital(capital.GDPC1.to_numpy(), capital.GPDIC1.to_numpy(),
                                    capital.dep.to_numpy(), capital.index, inicio, 2000)
        ventanas.append((inicio, 2000, int(capital.index.to_series().between(inicio, 2000).sum()), b, delta))
    pd.DataFrame(ventanas, columns=["inicio", "fin", "N", "b", "delta"]).to_csv(
        out / "capital_ventanas.csv", index=False)
    funciones, proteccion = gasto_cofog()
    funciones.to_csv(out / "cofog_funciones_2019.csv")
    proteccion.to_csv(out / "cofog_proteccion_2019.csv")
    progresividad_mexico().to_csv(out / "progresividad_mexico_2023.csv", index=False)
    horas = []
    modelos_horas = estimaciones_horas(out)
    for nombre, modelo, (var,) in modelos_horas:
        beta = modelo.params[var]
        horas.append((nombre, var, beta, modelo.bse[var], int(modelo.nobs),
                      100 * np.expm1(beta * np.log(1.10))))
    pd.DataFrame(horas, columns=["modelo", "variable", "elasticidad", "ee", "N", "efecto_10_pct"]).to_csv(
        out / "elasticidad_horas.csv", index=False)
    tabla_regresiones(modelos_horas + estimaciones_klems(out) + estimaciones_consumo(out)).to_csv(
        out / "regresiones.csv", index=False)
    comparaciones_nominales(out)
    panel, resumen = sahm_internacional()
    panel.to_csv(out / "sahm_trimestres.csv")
    resumen.to_csv(out / "sahm_paises.csv")
    margenes, coefs, america = margenes_y_seguro()
    margenes.to_csv(out / "margenes_seguro_paises.csv")
    coefs.to_csv(out / "margenes_seguro_coeficientes.csv", index=False)
    america.to_csv(out / "margenes_seguro_americas.csv")
    anual, pendientes = okun_y_phillips()
    anual.to_csv(out / "okun_phillips_anual.csv", index=False)
    pendientes.to_csv(out / "okun_phillips_pendientes.csv", index=False)


if __name__ == "__main__":
    main()

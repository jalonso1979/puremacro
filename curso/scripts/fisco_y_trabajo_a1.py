"""Mazo 1, fisco y mercado laboral. Ejecutar con python -m scripts.fisco_y_trabajo_a1."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from figuras_curso import LAMINA, setup_style
from scripts.contrastes_empiricos_a1 import DATA, ROOT, muestra_consumo
from scripts.momentos_trabajo_b1 import margenes


OUT = (ROOT / "reviews/2026-12-03-slides1-noche/datos" if (ROOT / "Slides01mav.tex").is_file()
       else ROOT / "outputs/slides1")


def fuente(archivo):
    return pd.read_csv(DATA / archivo, index_col="code")


def gasto_funcional():
    publicado = fuente("a1_ocde_cofog.csv")
    funciones = publicado.drop(columns="year")
    total = funciones.sum(axis=1, skipna=False)
    cuotas = funciones.div(total, axis=0).mul(100)
    if not np.allclose(cuotas.sum(axis=1), 100):
        raise ValueError("La distribución funcional no suma 100.")
    return publicado[["year"]].assign(total_pct_pib=total).join(cuotas)


def consumo_con_seguro(base):
    tasas = fuente("a1_ocde_reemplazo.csv").reemplazo_67
    datos = base.join(tasas, how="inner").dropna()
    datos["reemplazo10"] = datos.reemplazo_67 / 10
    resultados = []
    for variable in ("compras", "servicios"):
        for nombre, formula in (("base", "apertura10 + log2_relativo"),
                                ("con_seguro", "apertura10 + log2_relativo + reemplazo10")):
            modelo = smf.ols(f"{variable} ~ {formula}", datos).fit(cov_type="HC1")
            for x in modelo.params.index:
                limites = modelo.conf_int().loc[x]
                resultados.append((variable, nombre, x, modelo.params[x], modelo.bse[x],
                                   limites.iloc[0], limites.iloc[1], len(datos), modelo.rsquared))
    tabla = pd.DataFrame(resultados, columns=["consumo", "modelo", "variable", "pendiente", "se_HC1",
                                              "ic95_inf", "ic95_sup", "paises", "r2"])
    return datos.sort_index(), tabla


def instituciones_y_margenes():
    indemnizacion = fuente("a1_ocde_indemnizacion.csv").al_menos_seis_meses_20_anos
    datos = margenes().set_index("code").join(indemnizacion, how="inner")
    cuotas = ["sh_ext", "sh_int", "sh_cov"]
    datos[cuotas] *= 100
    grupos = datos.groupby(indemnizacion.name)
    tabla = grupos[cuotas].mean().join(grupos.size().rename("paises"))
    tabla["mediana_ext"] = grupos.sh_ext.median()
    return datos.sort_index(), tabla


def minimo_mexicano():
    salarios = pd.read_csv(DATA / "a1_minimo_mexico.csv", index_col="date", parse_dates=["date"])
    m = pd.read_csv(DATA / "t01_monthly.csv.gz", parse_dates=["date"])
    ipc = m.loc[(m.code == "MEX") & (m.variable == "cpi")].set_index("date").value
    salarios["ipc"] = ipc.loc[salarios.index]
    real = salarios.pesos_dia / salarios.ipc
    salarios["indice_real"] = 100 * real / real.iloc[0]
    return salarios


def bloque(nombre, variable):
    tabla = pd.read_csv(DATA / "t01_blocks" / nombre, parse_dates=["date"])
    return tabla.loc[tabla.variable == variable].set_index(["code", "date"]).value


def beveridge(consultar_ocde):
    if consultar_ocde:
        from puremacro.fetch import oecd_lfs_panel, oecd_vacancies
        vacantes = oecd_vacancies(freq="Q").vacancies
        desempleo = oecd_lfs_panel(freq="Q").urate
    else:
        # Copias congeladas de esas mismas dos funciones públicas de PureMacro.
        vacantes = bloque("q_oecd_vac.csv.gz", "vacancies")
        desempleo = bloque("q_oecd_lfs.csv.gz", "urate")
    par = pd.concat([vacantes.rename("vacantes_miles"), desempleo.rename("desempleo")], axis=1)
    fechas = pd.date_range("2014-01-01", "2019-10-01", freq="QS")
    paises = []
    for cc, grupo in par.groupby(level="code"):
        serie = grupo.droplevel("code").reindex(fechas)
        if serie.isna().any().any() or (serie.vacantes_miles <= 0).any():
            continue
        serie["indice_vacantes"] = 100 * serie.vacantes_miles / serie.vacantes_miles.iloc[0]
        paises.append(serie.rename_axis("date").assign(code=cc).reset_index())
    panel = pd.concat(paises, ignore_index=True).set_index(["code", "date"]).sort_index()
    estadisticas = []
    for cc, serie in panel.groupby(level="code"):
        estadisticas.append((cc, len(serie), serie.desempleo.iloc[0], serie.desempleo.iloc[-1],
                             serie.indice_vacantes.iloc[-1], serie.desempleo.corr(serie.indice_vacantes)))
    return panel, pd.DataFrame(estadisticas, columns=["code", "T", "u_inicial", "u_final", "v_final", "corr_uv"])


def figura_beveridge(panel, carpeta):
    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=LAMINA["ancha"], layout="constrained")
    nombres = {"USA": "Estados Unidos", "DEU": "Alemania", "GBR": "Reino Unido",
               "AUS": "Australia", "CZE": "Chequia", "SWE": "Suecia"}
    for ax, (cc, nombre) in zip(axes.flat, nombres.items()):
        par = panel.xs(cc)
        u, v = par.desempleo, par.indice_vacantes
        ax.plot(u, v, color=".50", lw=.85, marker=".", ms=3)
        ax.scatter(u.iloc[[0, -1]], v.iloc[[0, -1]], s=20, facecolors=["white", "black"],
                   edgecolors="black", linewidths=.7, zorder=3)
        ax.set_title(nombre, fontsize=8)
        ax.tick_params(labelsize=7)
    fig.supxlabel("Desempleo (% de la fuerza laboral)", fontsize=8)
    fig.supylabel("Vacantes sin cubrir (2014T1 = 100)", fontsize=8)
    carpeta.mkdir(parents=True, exist_ok=True)
    fig.savefig(carpeta / "fig_a1_beveridge_ocde.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def medias_anuales(panel, frecuencia):
    panel = panel.sort_index()
    anios = panel.groupby(panel.index.year)
    return anios.mean().where(anios.count() == frecuencia)


def okun_y_phillips():
    q = pd.read_csv(DATA / "qna_gasto.csv", parse_dates=["date"]).set_index(["date", "code"])
    y = medias_anuales((q.gdp / q.gdp_defl).unstack("code"), 4)
    u = medias_anuales(bloque("q_oecd_lfs.csv.gz", "urate").unstack("code"), 4)
    m = pd.read_csv(DATA / "t01_monthly.csv.gz", parse_dates=["date"])
    precios = m.loc[m.variable == "cpi"].pivot(index="date", columns="code", values="value")
    ipc = medias_anuales(precios, 12)
    # Una variación nunca atraviesa un año faltante.
    anios = range(1999, 2020)
    pi = 100 * np.log(ipc.reindex(anios)).diff()
    series = {"g": 100 * np.log(y.reindex(anios)).diff(), "u": u.reindex(anios),
              "du": u.reindex(anios).diff(), "dpi": pi.diff()}
    panel = pd.concat({k: v.rename_axis(index="year", columns="code").stack()
                       for k, v in series.items()}, axis=1).sort_index().loc[2001:2019].dropna().reset_index()
    panel = panel.loc[panel.groupby("code").year.transform("size") == 19].copy()
    panel["brecha_u"] = panel.u - panel.groupby("code").u.transform("mean")
    resultados = []
    for nombre, formula, x in [("Okun", "du ~ g", "g"), ("Phillips", "dpi ~ brecha_u", "brecha_u")]:
        for cc, grupo in panel.groupby("code"):
            modelo = smf.ols(formula, grupo.sort_values("year")).fit(cov_type="HAC", cov_kwds={"maxlags": 1})
            resultados.append((cc, nombre, len(grupo), modelo.params[x], modelo.bse[x]))
        for cc, efectos in (("EF_pais", "C(code)"), ("EF_pais_anio", "C(code) + C(year)")):
            modelo = smf.ols(f"{formula} + {efectos}", panel).fit(
                cov_type="cluster", cov_kwds={"groups": panel.code})
            resultados.append((cc, nombre, len(panel), modelo.params[x], modelo.bse[x]))
    return panel, pd.DataFrame(resultados, columns=["code", "relacion", "N", "pendiente", "ee"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, default=OUT)
    parser.add_argument("--figuras", type=Path, default=ROOT / "graphs")
    parser.add_argument("--consultar-ocde", action="store_true",
                        help="Obtener ambas series de Beveridge con el conector de PureMacro.")
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    gasto_funcional().to_csv(args.salida / "gasto_funcional.csv")
    base = muestra_consumo().set_index("code")
    consumo, coef = consumo_con_seguro(base)
    consumo.to_csv(args.salida / "consumo_seguro_paises.csv")
    coef.to_csv(args.salida / "consumo_seguro_coeficientes.csv", index=False)
    america = fuente("a1_seguro_americas_2019.csv").join(
        base[["compras", "servicios"]], how="left", validate="one_to_one")
    if america[["compras", "servicios"]].isna().any().any():
        raise ValueError("Faltan momentos de consumo para la comparación americana.")
    america.to_csv(args.salida / "consumo_seguro_americas.csv")
    margenes_pais, grupos = instituciones_y_margenes()
    margenes_pais.to_csv(args.salida / "margenes_indemnizacion.csv")
    grupos.to_csv(args.salida / "margenes_indemnizacion_grupos.csv")
    minimo_mexicano().to_csv(args.salida / "minimo_mexico_real.csv")
    panel, resumen = beveridge(args.consultar_ocde)
    panel.to_csv(args.salida / "beveridge_ocde_trimestres.csv")
    resumen.to_csv(args.salida / "beveridge_ocde_paises.csv", index=False)
    figura_beveridge(panel, args.figuras)
    panel_anual, pendientes = okun_y_phillips()
    panel_anual.to_csv(args.salida / "okun_phillips_anual.csv", index=False)
    pendientes.to_csv(args.salida / "okun_phillips_pendientes.csv", index=False)


if __name__ == "__main__":
    main()

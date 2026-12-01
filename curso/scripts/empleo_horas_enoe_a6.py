"""Historial de salario por hora y empleo posterior en el panel de la ENOE.

Desde la raíz del curso:
    python -m scripts.empleo_horas_enoe_a6 /ruta/ENOE --salida notebooks/data_curso/a6_enoe_empleo_horas.csv

Por omisión usa la ventana 2005T1–2019T4 (60 trimestres, 56 cohortes de entrada), cinco entrevistas trimestrales
por persona. El análisis usa el factor de la primera entrevista (`fac` o `fac_tri`).
En las primeras tres entrevistas se exige trabajo asalariado e ingreso y horas
válidos. En las últimas dos se admite cualquier situación laboral; para la
ocupación no se exige observar las horas. El salario es ING_X_HRS de INEGI.
Las horas son las efectivamente trabajadas en la semana de referencia.
Una ausencia temporal con vínculo laboral conserva la ocupación y aporta 0h.
Las horas no especificadas se tratan como faltantes.

Se proyecta cada resultado posterior en el promedio de log salarios 1–2
y la desviación de la entrevista 3 respecto a ese historial. Los dos
coeficientes se estiman simultáneamente. Los efectos fijos de cohorte de
entrada × entrevista de resultado × sexo × edad (décadas) × educación
(cuatro niveles) comparan personas de características semejantes, observadas
en las mismas fechas. Absorben también cualquier deflactor trimestral común.
La sensibilidad controla las dos mismas medidas del log de horas previas:
ING_X_HRS se construye usando horas en el denominador y las jornadas persisten.
Los intervalos linealizados agrupan por entidad y UPM; son condicionales a las
personas retenidas. FAC / FAC_TRI de entrada es un peso de corte transversal,
sin corrección por pérdida de seguimiento. Estos momentos predictivos no
identifican una elasticidad de Frisch ni miden la riqueza.

Microdatos: https://www.inegi.org.mx/programas/enoe/15ymas/#microdatos
Diccionario: https://www.inegi.org.mx/contenidos/programas/enoe/15ymas/doc/enoe_325_fd_c_bas_amp.pdf
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.persistencia_enoe_a6 import (
    IDENTIDAD,
    LLAVE,
    mapear_sdemt,
    rango_trimestres,
)


def leer_panel(raiz, inicio="2005T1", fin="2019T4"):
    archivos = mapear_sdemt(raiz)
    trimestres = rango_trimestres(inicio, fin)
    max_entrada = len(trimestres) - 5
    partes = []
    columnas = LLAVE + [
        "sex",
        "nac_anio",
        "nac_mes",
        "nac_dia",
        "eda",
        "niv_ins",
        "n_ent",
        "r_def",
        "c_res",
        "clase2",
        "remune2c",
        "hrsocup",
        "dur9c",
        "ingocup",
        "ing_x_hrs",
    ]
    for t, (anio, trimestre) in enumerate(trimestres):
        periodo = f"{trimestre}{anio % 100:02d}"
        rutas = archivos.get(periodo, [])
        if len(rutas) != 1:
            raise ValueError(f"Se requiere un solo archivo SDEMT{periodo}: {rutas}")
        with pd.read_stata(rutas[0], iterator=True, convert_categoricals=False) as r:
            vars_dta = set(r.variable_labels())
            entidad = "ent" if "ent" in vars_dta else "cve_ent"
            ponderador = "fac_tri" if "fac_tri" in vars_dta else "fac"
            nombres = [entidad if c == "ent" else c for c in columnas] + [ponderador]
            d = r.read(columns=nombres).rename(
                columns={entidad: "ent", ponderador: "fac_tri"}
            )
        d = d.apply(pd.to_numeric, errors="raise")
        d["entrada"] = t - d.n_ent + 1
        valido = (
            d.r_def.eq(0)
            & d.c_res.isin([1, 3])
            & d.n_ent.between(1, 5)
            & d.entrada.between(0, max_entrada)
            & d.clase2.isin([1, 2, 3, 4])
            & d.sex.isin([1, 2])
            & d.nac_anio.between(anio - 80, anio - 15)
            & d.nac_mes.between(1, 12)
            & d.nac_dia.between(1, 31)
        )
        primero = d.n_ent.eq(1)
        entrada_valida = (
            d.eda.between(25, 64) & d.niv_ins.between(1, 4) & d.fac_tri.gt(0)
        )
        asalariado = (
            d.clase2.eq(1)
            & d.remune2c.eq(1)
            & d.ing_x_hrs.between(0, 999999, inclusive="neither")
            & d.ingocup.between(0, 999999, inclusive="neither")
            & d.hrsocup.between(1, 168)
        )
        d = d.loc[
            valido & (~primero | entrada_valida) & (d.n_ent.ge(4) | asalariado)
        ].copy()
        if d[IDENTIDAD].isna().any().any() or d.duplicated(IDENTIDAD + ["n_ent"]).any():
            raise ValueError(f"Identificador ausente o duplicado en {rutas[0]}")
        d["grupo_edad"] = (d.eda - 25) // 10
        d["ocupado"] = d.clase2.eq(1).astype(float)
        duracion_conocida = d.dur9c.between(2, 8) & d.hrsocup.between(1, 168)
        d["horas"] = d.hrsocup.where(duracion_conocida)
        cero = d.clase2.ne(1) | d.dur9c.eq(1)
        d.loc[cero, "horas"] = 0.0
        partes.append(
            d[
                IDENTIDAD
                + [
                    "n_ent",
                    "fac_tri",
                    "grupo_edad",
                    "niv_ins",
                    "ing_x_hrs",
                    "hrsocup",
                    "ocupado",
                    "horas",
                ]
            ]
        )
    datos = pd.concat(partes, ignore_index=True)
    visitas = {k: v.set_index(IDENTIDAD) for k, v in datos.groupby("n_ent", sort=False)}
    v1 = visitas[1]
    panel = v1[["fac_tri", "grupo_edad", "niv_ins"]].copy()
    for j in [1, 2, 3]:
        salarios = np.log(visitas[j][["ing_x_hrs", "hrsocup"]])
        salarios.columns = [f"lw{j}", f"lh{j}"]
        panel = panel.join(salarios, how="inner", validate="one_to_one")
    tres = len(panel)
    peso_tres = panel.fac_tri.sum()
    for j in [4, 5]:
        panel = panel.join(
            visitas[j][["ocupado", "horas"]].add_suffix(str(j)),
            how="inner",
            validate="one_to_one",
        )
    if panel.empty:
        raise ValueError("Ningún historial completo")
    muestra = {
        "personas_asalariadas_entrada": len(v1),
        "personas_con_tres_salarios": tres,
        "personas_seguidas_cinco": len(panel),
        "seguimiento_tras_tres_salarios_pct_ponderado": 100
        * panel.fac_tri.sum()
        / peso_tres,
    }
    panel = panel.reset_index()
    panel["upm_unica"] = pd.MultiIndex.from_frame(panel[["ent", "upm"]]).factorize()[0]
    for v in ["lw", "lh"]:
        panel[f"{v}_historial"] = (panel[f"{v}1"] + panel[f"{v}2"]) / 2
        panel[f"{v}_cambio"] = panel[f"{v}3"] - panel[f"{v}_historial"]
    muestras = []
    for j in [4, 5]:
        s = panel[
            [
                "fac_tri",
                "entrada",
                "upm_unica",
                "sex",
                "grupo_edad",
                "niv_ins",
                "lw_historial",
                "lw_cambio",
                "lh_historial",
                "lh_cambio",
            ]
        ].copy()
        s["entrevista"] = j
        s["empleo_pp"] = 100 * panel[f"ocupado{j}"]
        s["horas_persona"] = panel[f"horas{j}"]
        s["horas_ocupado"] = s.horas_persona.where(s.empleo_pp.eq(100))
        muestras.append(s)
    return pd.concat(muestras, ignore_index=True), muestra


def estimar(datos, resultado, controles_horas):
    d = datos.loc[datos[resultado].notna()].copy()
    variables = ["lw_historial", "lw_cambio"]
    if controles_horas:
        variables += ["lh_historial", "lh_cambio"]
    efectos = ["entrada", "entrevista", "sex", "grupo_edad", "niv_ins"]
    celda = pd.MultiIndex.from_frame(d[efectos]).factorize()[0]
    w = d.fac_tri.to_numpy()
    pesos_celda = np.bincount(celda, weights=w)
    y = d[resultado].to_numpy()
    medias = np.average(y, weights=w)

    # Frisch–Waugh–Lovell: las ecuaciones de momentos E[w * X * residuo] = 0
    # se aplican a los regresores y el resultado centrados en cada celda.
    def centrar(v):
        media_celda = np.bincount(celda, weights=w * v) / pesos_celda
        return v - media_celda[celda]

    x = np.column_stack([centrar(d[c].to_numpy()) for c in variables])
    yt = centrar(y)
    inv = np.linalg.inv(x.T @ (w[:, None] * x))
    b = inv @ (x.T @ (w * yt))
    residuo = yt - x @ b
    upm = d.upm_unica.factorize()[0]
    puntaje = x * (w * residuo)[:, None]
    suma_upm = np.column_stack([np.bincount(upm, weights=v) for v in puntaje.T])
    grupos = len(suma_upm)
    n = len(d)
    k = len(b) + len(pesos_celda)
    ajuste = grupos / (grupos - 1) * (n - 1) / (n - k)
    vcov = ajuste * inv @ (suma_upm.T @ suma_upm) @ inv
    factor = np.log(1.10)
    filas = []
    for j, reg in enumerate(["historial", "desviacion_propia"]):
        valor = b[j] * factor
        ee = np.sqrt(vcov[j, j]) * factor
        filas.append(
            dict(
                especificacion=(
                    "ajuste_jornadas_previas" if controles_horas else "principal"
                ),
                resultado=resultado,
                regresor=reg,
                por_10pct=valor,
                ee_upm=ee,
                ic95_inf=valor - 1.96 * ee,
                ic95_sup=valor + 1.96 * ee,
                media_ponderada=medias,
                entrevistas_resultado=n,
                upm=grupos,
                celdas=len(pesos_celda),
            )
        )
    return filas


def main():
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("raiz", type=Path)
    p.add_argument("--inicio", default="2005T1", help="Primer trimestre (p.ej. 2005T1)")
    p.add_argument("--fin", default="2019T4", help="Último trimestre (p.ej. 2019T4)")
    p.add_argument("--salida", type=Path)
    args = p.parse_args()
    d, muestra = leer_panel(args.raiz, args.inicio, args.fin)
    filas = []
    for controles_horas in [False, True]:
        for resultado in ["empleo_pp", "horas_persona", "horas_ocupado"]:
            filas.extend(estimar(d, resultado, controles_horas))
    resultados = pd.DataFrame(filas).assign(**muestra, ventana=f"{args.inicio}–{args.fin}")
    if args.salida:
        resultados.to_csv(args.salida, index=False)
    print(resultados.to_string(index=False))


if __name__ == "__main__":
    main()

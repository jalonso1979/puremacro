"""Salario por hora en el panel rotatorio ENOE (por omisión, 2005T1–2019T4).

Desde MAV: python -m scripts.persistencia_enoe_a6 /ruta/ENOE --salida resultados.csv
Para GMM en diferencias, añadir --gmm panel_dinamico.json.
Archivos SDEMT de INEGI (.dta) en subcarpetas, sin modificar ni redistribuir microdatos.
https://www.inegi.org.mx/programas/enoe/15ymas/#microdatos
https://www.inegi.org.mx/contenidos/programas/enoe/15ymas/doc/enoe_325_fd_c_bas_amp.pdf
"""

import json
import re
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

LLAVE = ["cd_a", "ent", "con", "upm", "n_pro_viv", "v_sel", "n_hog", "h_mud", "n_ren"]
IDENTIDAD = LLAVE + ["entrada", "sex", "nac_anio", "nac_mes", "nac_dia"]
CAMPOS = [
    "r_def",
    "c_res",
    "n_ent",
    "eda",
    "sex",
    "nac_anio",
    "nac_mes",
    "nac_dia",
    "niv_ins",
    "pos_ocu",
    "remune2c",
    "hrsocup",
    "ing_x_hrs",
    "ingocup",
]


def parsear_trimestre(texto):
    """Convierte '2005T1' en (2005, 1)."""
    m = re.fullmatch(r"(\d{4})[TQ]([1-4])", texto.strip().upper())
    if not m:
        raise ValueError(f"Trimestre inválido (use AAAATQ, p.ej. 2005T1): {texto}")
    return int(m.group(1)), int(m.group(2))


def rango_trimestres(inicio, fin):
    """Lista de pares (anio, trimestre) entre inicio y fin inclusive."""
    a0, t0 = parsear_trimestre(inicio)
    a1, t1 = parsear_trimestre(fin)
    idx0, idx1 = 4 * a0 + (t0 - 1), 4 * a1 + (t1 - 1)
    if idx1 - idx0 + 1 < 5:
        raise ValueError(f"La ventana {inicio}–{fin} debe abarcar al menos 5 trimestres.")
    return [(k // 4, k % 4 + 1) for k in range(idx0, idx1 + 1)]


def mapear_sdemt(raiz):
    """Indexa archivos SDEMT por código de trimestre 'QAA'."""
    archivos = {}
    for ruta in raiz.rglob("*.[dD][tT][aA]"):
        nombre = ruta.stem.upper()
        if "SDEMT" in nombre:
            archivos.setdefault(nombre.rsplit("SDEMT", 1)[1], []).append(ruta)
    return archivos


def cargar(raiz, solo_asalariados=False, inicio="2005T1", fin="2019T4"):
    archivos = mapear_sdemt(raiz)
    trimestres = rango_trimestres(inicio, fin)
    n_trim = len(trimestres)
    max_entrada = n_trim - 5
    partes = []
    for t, (anio, trimestre) in enumerate(trimestres):
        periodo = f"{trimestre}{anio % 100:02d}"
        candidatos = archivos.get(periodo, [])
        if len(candidatos) != 1:
            raise ValueError(
                f"Se requiere una tabla SDEMT de {anio}T{trimestre}; hay {len(candidatos)}"
            )
        archivo = candidatos[0]
        with pd.read_stata(
            archivo, iterator=True, convert_categoricals=False
        ) as lector:
            nombres = set(lector.variable_labels())
            entidad = "ent" if "ent" in nombres else "cve_ent"
            ponderador = "fac_tri" if "fac_tri" in nombres else "fac"
            cols = [entidad if k == "ent" else k for k in LLAVE + CAMPOS] + [ponderador]
            d = lector.read(columns=cols).rename(
                columns={entidad: "ent", ponderador: "fac_tri"}
            )
        d = d.apply(pd.to_numeric, errors="raise")
        d = d.loc[
            d.r_def.eq(0)
            & d.c_res.isin([1, 3])
            & d.pos_ocu.eq(1)
            & d.eda.between(25, 64)
            & d.ing_x_hrs.between(0, 999999, inclusive="neither")
            & d.ingocup.between(0, 999999, inclusive="neither")
            & d.hrsocup.between(1, 168)
            & d.niv_ins.between(1, 4)
            & d.sex.isin([1, 2])
            & d.fac_tri.gt(0)
            & d.n_ent.between(1, 5)
            & d.nac_anio.between(anio - 80, anio - 15)
            & d.nac_mes.between(1, 12)
            & d.nac_dia.between(1, 31)
        ].copy()
        if solo_asalariados:
            d = d.loc[d.remune2c.eq(1)].copy()
        if d.empty or d.duplicated(LLAVE + ["n_ent"]).any():
            raise ValueError(f"Llave sociodemográfica no unívoca en {archivo}")
        d["t"] = t
        d["entrada"] = t - d.n_ent + 1
        d["edad_grupo"] = (d.eda - 25) // 10
        d["log_w"] = np.log(d.ing_x_hrs)
        partes.append(
            d[IDENTIDAD + ["edad_grupo", "niv_ins", "t", "n_ent", "log_w", "fac_tri"]]
        )
    return pd.concat(partes, ignore_index=True), max_entrada


def preparar(d, winsor=False, max_entrada=55):
    d = d.copy()
    if winsor:
        # Sensibilidad: limitar extremos al percentil 1 y 99 de cada trimestre.
        por_t = d.groupby("t")["log_w"]
        d["log_w"] = d.log_w.clip(
            por_t.transform("quantile", q=0.01), por_t.transform("quantile", q=0.99)
        )
    # Al restar estas medias, una deflactación nacional trimestral del salario
    # produciría exactamente los mismos residuos del logaritmo.
    celdas = ["t", "edad_grupo", "sex", "niv_ins"]
    d["suma_w"] = d.log_w * d.fac_tri
    g = d.groupby(celdas)
    d["y"] = d.log_w - g.suma_w.transform("sum") / g.fac_tri.transform("sum")
    d = d.loc[d.entrada.between(0, max_entrada)].copy()
    id_t = IDENTIDAD + ["n_ent"]
    if d.duplicated(id_t).any():
        raise ValueError("Personas duplicadas en una entrevista")
    mat = d.pivot(index=IDENTIDAD, columns="n_ent", values="y").dropna()
    pesos = d.loc[d.n_ent.eq(1)].set_index(IDENTIDAD).fac_tri.reindex(mat.index)
    if len(mat) == 0 or mat.shape[1] != 5 or pesos.isna().any():
        raise ValueError("Panel incompleto")
    psu = mat.index.to_frame(index=False)[["ent", "upm"]]
    return (
        mat.to_numpy(),
        pesos.to_numpy(),
        pd.MultiIndex.from_frame(psu).factorize()[0],
    )


def contribuciones(y):
    # Para cada horizonte las personas aportan el mismo número de pares.
    diferencias = [y[:, k:] - y[:, :-k] for k in range(1, 5)]
    primeros = [v.mean(axis=1) for v in diferencias]
    segundos = [(v**2).mean(axis=1) for v in diferencias]
    return np.column_stack(primeros + segundos)


def varianzas(promedios):
    return promedios[4:] - promedios[:4] ** 2


def componentes(rhos, m):
    # Dado rho, la varianza transitoria (intercepto) y la de la innovación
    # (pendiente) se eligen por mínimos cuadrados no negativos en sólo dos columnas.
    x = 2 * np.cumsum(rhos[:, None] ** np.arange(4), axis=1) / (1 + rhos[:, None])
    xc = x - x.mean(axis=1, keepdims=True)
    denom = np.sum(xc**2, axis=1)
    beta = np.divide(xc @ m, denom, out=np.zeros_like(denom), where=denom > 1e-25)
    beta = np.maximum(beta, 0)
    intercepto = m.mean() - beta * x.mean(axis=1)
    restringida = intercepto < 0
    beta[restringida] = (x[restringida] @ m) / np.sum(x[restringida] ** 2, axis=1)
    intercepto = np.maximum(intercepto, 0)
    error = np.sum((x * beta[:, None] + intercepto[:, None] - m) ** 2, axis=1)
    return error, beta, intercepto / 2


def ajustar(m):
    # Perfilar en todo [0,1] evita depender de un punto inicial cuando los
    # cuatro momentos casi no varían con el horizonte.
    malla = np.linspace(0, 1, 401)
    errores = componentes(malla, m)[0]
    if np.ptp(errores) < 1e-14:
        return np.array([np.nan, 0.0, np.sqrt(m.mean() / 2), np.nan, 0.0])
    candidatos = [0.0, 1.0]
    locales = (
        np.flatnonzero((errores[1:-1] < errores[:-2]) & (errores[1:-1] <= errores[2:]))
        + 1
    )
    tramos = [(malla[j - 1], malla[j + 1]) for j in locales]
    if errores[0] < errores[1]:
        tramos.append((malla[0], malla[1]))
    if errores[-1] < errores[-2]:
        tramos.append((malla[-2], malla[-1]))
    for limites in tramos:
        opt = minimize_scalar(
            lambda r: componentes(np.array([r]), m)[0][0],
            bounds=limites,
            method="bounded",
            options={"xatol": 1e-10},
        )
        candidatos.append(opt.x)
    candidatos = np.array(candidatos)
    err, innov, ruido = componentes(candidatos, m)
    j = np.argmin(err)
    rho, v_p, v_e = candidatos[j], innov[j], ruido[j]
    if v_p < 1e-12:
        return np.array([np.nan, 0.0, np.sqrt(v_e), np.nan, 0.0])
    # La innovación anual suma cuatro innovaciones trimestrales, ponderadas.
    return np.array(
        [
            rho,
            np.sqrt(v_p),
            np.sqrt(v_e),
            rho**4,
            np.sqrt(v_p * np.sum(rho ** (2 * np.arange(4)))),
        ]
    )


def correlacion(x, y, pesos):
    x = x - np.average(x, weights=pesos)
    y = y - np.average(y, weights=pesos)
    return np.sum(pesos * x * y) / np.sqrt(
        np.sum(pesos * x * x) * np.sum(pesos * y * y)
    )


def estimar(d, winsor, replicas, max_entrada=55):
    y, w, psu = preparar(d, winsor, max_entrada=max_entrada)
    indiv = contribuciones(y)
    m = varianzas(np.average(indiv, weights=w, axis=0))
    ajuste = ajustar(m)
    names = [
        "rho_trimestral",
        "sigma_innov_trimestral",
        "sigma_transitoria",
        "rho_anual_implicita",
        "sigma_innov_anual_implicita",
    ]
    row = dict(
        muestra="winsor_1_99" if winsor else "sin_recorte",
        personas=len(w),
        upm=len(np.unique(psu)),
        pares_un_anio=len(w),
    )
    for k in range(1, 5):
        row[f"var_cambio_{k}"] = m[k - 1]
        row[f"correlacion_{k}"] = correlacion(
            y[:, :-k].ravel(), y[:, k:].ravel(), np.repeat(w, 5 - k)
        )
    row["entrantes_elegibles"] = len(
        d.loc[d.n_ent.eq(1) & d.entrada.between(0, max_entrada)]
    )
    row.update(dict(zip(names, ajuste)))
    if replicas:
        # Remuestreo de conglomerados (UPM); mantiene dependencia entre personas
        # y entrevistas y fija la depuración salarial. No corrige selección.
        # Los momentos de la correlación observada a cuatro trimestres se
        # remuestrean con exactamente los mismos conglomerados.
        x, z = y[:, 0], y[:, -1]
        productos = np.column_stack([indiv, x, z, x * x, z * z, x * z])
        numerador = np.stack(
            [np.bincount(psu, weights=w * v) for v in productos.T], axis=1
        )
        denominador = np.bincount(psu, weights=w)
        rng = np.random.default_rng(20261124)
        estimates, corr = [], []
        for _ in range(replicas):
            muestra = rng.integers(0, len(denominador), size=len(denominador))
            promedios = numerador[muestra].sum(axis=0) / denominador[muestra].sum()
            estimates.append(ajustar(varianzas(promedios[:8])))
            ex, ez, e2x, e2z, exz = promedios[8:]
            corr.append((exz - ex * ez) / np.sqrt((e2x - ex**2) * (e2z - ez**2)))
        boot = np.asarray(estimates)
        for j, nombre in enumerate(names):
            val = boot[:, j]
            # Con innovación nula todo rho de 0 a 1 ajusta igual: extremos
            # conservadores para la banda percentil de los parámetros rho.
            row[f"{nombre}_p025"] = np.quantile(np.nan_to_num(val, nan=0.0), 0.025)
            row[f"{nombre}_p975"] = np.quantile(np.nan_to_num(val, nan=1.0), 0.975)
        row["correlacion_4_p025"], row["correlacion_4_p975"] = np.quantile(
            corr, [0.025, 0.975]
        )
        row["replicas"] = replicas
        row["replicas_rho_no_identificada"] = np.isnan(boot[:, 0]).sum()
        row["replicas_rho_mayor_9999"] = np.sum(boot[:, 0] > 0.9999)
    return row


def panel_dinamico(y, w, upm):
    """GMM en diferencias; el ruido clásico en niveles requiere rezagos 3 o más.

    Para las entrevistas 4 y 5, usamos y[t-3]. En la última ecuación se
    añade y[t-4]. Centramos cada variable por entrevista final. Los errores
    estándar y el conjunto de Anderson–Rubin agrupan por UPM.
    """
    from numpy.polynomial import Polynomial
    from scipy.stats import chi2

    def centrar(x):
        return x - np.average(x, axis=0, weights=w)

    x = centrar(np.diff(y, axis=1)[:, 1:3])  # cambio en t-1
    d = centrar(np.diff(y, axis=1)[:, 2:4])  # cambio en t
    instrumentos = np.stack(
        [centrar(y[:, :2]), centrar(np.column_stack([np.zeros(len(y)), y[:, 0]]))],
        axis=-1,
    )
    z = instrumentos.reshape(-1, 2)
    pesos = np.repeat(w / w.mean(), 2)
    grupo = np.repeat(upm, 2)
    nupm = len(np.unique(grupo))
    z_pond = pesos[:, None] * z
    Szz = z_pond.T @ z
    zx, zy = z_pond.T @ x.ravel(), z_pond.T @ d.ravel()
    primera = np.linalg.solve(Szz, zx)
    rho = (primera @ zy) / (primera @ zx)

    def sumas_upm(objetivo):
        return np.column_stack(
            [np.bincount(grupo, weights=z_pond[:, j] * objetivo) for j in range(2)]
        )

    score_x, score_y = sumas_upm(x.ravel()), sumas_upm(d.ravel())
    gmm = score_y - rho * score_x
    correccion = nupm / (nupm - 1)
    se = np.sqrt(correccion * np.sum((gmm @ primera) ** 2)) / (primera @ zx)
    score_1 = sumas_upm(x.ravel() - z @ primera)
    cov_1 = correccion * score_1.T @ score_1
    f = (zx @ np.linalg.solve(cov_1, zx)) / 2
    r2 = (primera @ zx) / (pesos @ x.ravel() ** 2)

    # Se invierte la prueba conjunta de los dos momentos en el parámetro admisible.
    critico = chi2.ppf(0.95, 2)
    # Forma cuadrática de los scores agrupados. Reutilizar estos tres
    # productos mantiene idéntico el contraste en cada punto del perfil.
    yy = score_y.T @ score_y
    xy = score_x.T @ score_y
    xx = score_x.T @ score_x

    def covarianza(i, j):
        return correccion * Polynomial([yy[i, j], -(xy + xy.T)[i, j], xx[i, j]])

    def raices_interiores(polinomio):
        return sorted(
            v.real for v in polinomio.roots() if abs(v.imag) < 1e-8 and 0 < v.real < 1
        )

    v11, v12, v22 = covarianza(0, 0), covarianza(0, 1), covarianza(1, 1)
    det = v11 * v22 - v12**2
    if min(det(r) for r in [0.0, 1.0, *raices_interiores(det.deriv())]) <= 0:
        raise ValueError("La matriz de los momentos no es invertible en [0, 1].")
    s1, s2 = (Polynomial([y0, -x0]) for y0, x0 in zip(zy, zx))
    # AR(r) <= crítico si y sólo si este polinomio de grado <= 4 es no positivo.
    contraste = s1**2 * v22 - 2 * s1 * s2 * v12 + s2**2 * v11 - critico * det
    extremos = [0.0, *raices_interiores(contraste), 1.0]
    conjunto = [
        [a, b]
        for a, b in zip(extremos[:-1], extremos[1:])
        if contraste((a + b) / 2) <= 0
    ]
    # Una raíz tangente (o un extremo del dominio) puede aceptarse aisladamente.
    for r in extremos:
        if not any(a <= r <= b for a, b in conjunto) and (
            0 < r < 1 or contraste(r) <= 0
        ):
            conjunto.append([r, r])
    return dict(
        personas=len(w),
        ecuaciones=2 * len(w),
        upm=nupm,
        rho_trimestral_iv=rho,
        ee_cluster=se,
        primera_etapa_F=f,
        primera_etapa_R2=r2,
        AR95_rho_trimestral=sorted(conjunto),
        instrumentos="y[t-3] en entrevistas 4 y 5; y[t-4] sólo en entrevista 5",
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("raiz", type=Path)
    p.add_argument("--inicio", default="2005T1", help="Primer trimestre (p.ej. 2005T1)")
    p.add_argument("--fin", default="2019T4", help="Último trimestre (p.ej. 2019T4)")
    p.add_argument("--salida", type=Path)
    p.add_argument(
        "--gmm",
        type=Path,
        help="Guarda el estimador de panel dinámico y diagnósticos en JSON.",
    )
    p.add_argument(
        "--solo-asalariados",
        action="store_true",
        help="exigir REMUNE2C=1 en las cinco entrevistas",
    )
    p.add_argument("--replicas", type=int, default=499)
    args = p.parse_args()
    if args.replicas < 0:
        p.error("--replicas debe ser no negativo")
    datos, max_entrada = cargar(args.raiz, args.solo_asalariados, args.inicio, args.fin)
    resultados = pd.DataFrame(
        [estimar(datos, win, args.replicas, max_entrada=max_entrada) for win in (False, True)]
    )
    if args.gmm:
        ajustes = {
            nombre: panel_dinamico(*preparar(datos, recorte, max_entrada=max_entrada))
            for nombre, recorte in [("sin_recorte", False), ("winsor_1_99", True)]
        }
        out = dict(
            ventana=f"{args.inicio}–{args.fin}",
            fuente="INEGI, SDEMT, https://www.inegi.org.mx/programas/enoe/15ymas/#microdatos",
            muestra="Edad 25–64, cinco entrevistas seguidas con ingreso por hora observado; POS_OCU=1."
            + (" Se exige además REMUNE2C=1." if args.solo_asalariados else ""),
            modelo="Tipo fijo, componente AR(1) y error transitorio clásico independientes. Primeras diferencias, instrumentos colapsados de niveles, ponderación de la visita 1, constante por visita final.",
            inferencia="EE y Wald conjunto de primera etapa agrupados por entidad y UPM. Prueba de Anderson–Rubin conjunta (dos momentos, crítico chi-cuadrada de 2 grados de libertad) invertida buscando todos los ceros de su polinomio característico en [0,1]. Se condiciona en la depuración salarial; no se corrige selección.",
            especificaciones=ajustes,
        )
        args.gmm.write_text(
            json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
    if args.salida:
        resultados.to_csv(args.salida, index=False)
    print(resultados.T.to_string())

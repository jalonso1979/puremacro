"""Modelo laboral de A6 con participación, horas y producción doméstica.

Ejecutar desde MAV: python -m scripts.aiyagari_empleo [carpeta_ZIP_SCF]
Opciones: --estados 25 --activos 600 --casa 0.40.
La calibración estadounidense se ejecuta con --eeuu. Con --sensibilidad
se recalibran los parámetros en otras mallas y escalas de producción en casa.
--salida ARCHIVO.json guarda los resultados. La carpeta de ZIP de la SCF
permite recalcular los objetivos y los umbrales de jornada de los asalariados.
El costo iid de trabajar, observado antes de decidir, es exponencial de media F.
En casa se producen b bienes. En el mercado se eligen horas n y se incurre
en desutilidad psi*n³/3, además del costo fijo.
Los dos problemas de ahorro condicionales optimizan sobre a' continuo con
interpolación lineal del valor futuro. Numba es opcional y acelera la búsqueda.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, root
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from puremacro import vfi

from scripts.aiyagari_horas import por_quintil

BETA, ALPHA, DELTA = 0.96, 0.36, 0.08
PSI, BIEN_DOMESTICO = 1.8, 0.40
HORAS_SCF = 42.63111293698267
# SCF 2022: personas de referencia y parejas elegibles de 25–64 años.
EMPLEO_SCF = 0.7920914033235936


def rama(a, recursos, valor_futuro, salario, psi=PSI, precio=1.0, piso=0.0):
    """Máximo global en cada intervalo de a', con poda por monotonicidad.

    El ahorro condicional es creciente en recursos (diferencias crecientes).
    Dentro de cada intervalo el valor de continuación es lineal, de modo que
    probamos su óptimo interior o el extremo relevante.
    """
    N = len(a)
    valores = np.zeros(N)
    politica = np.zeros(N)
    horas = np.zeros(N)
    escala = np.sqrt(salario / (psi * precio))
    pendiente = (valor_futuro[1:] - valor_futuro[:-1]) / np.diff(a)
    consumo = 1 / np.sqrt(precio * np.maximum(pendiente, 1e-30))
    horas_interiores = np.maximum(piso, np.minimum(1.0, escala / consumo))
    pila = [(0, N - 1, 0, N - 2)]
    while pila:
        ilo, ihi, jlo, jhi = pila.pop()
        i = (ilo + ihi) // 2
        mejor, jopt = -1e20, jlo
        for j in range(jlo, jhi + 1):
            if a[j] >= recursos[i] + salario:
                break
            ap = min(
                max(
                    recursos[i] + salario * horas_interiores[j] - precio * consumo[j],
                    a[j],
                ),
                a[j + 1],
            )
            b = recursos[i] - ap
            if salario:
                # Dado a', la CPO interior es c*n=sqrt(salario/(psi*precio)).
                c_int = (
                    0.5 * (b + np.sqrt(b * b + 4 * precio * salario * escala)) / precio
                )
                c = max(
                    (b + salario * piso) / precio, min(c_int, (b + salario) / precio)
                )
            else:
                c = b / precio
            if c <= 0:
                continue
            n = max(piso, min(1.0, escala / c))
            v = -1.0 / c - psi * n**3 / 3 + valor_futuro[j] + (ap - a[j]) * pendiente[j]
            if v > mejor:
                mejor, jopt, politica[i], horas[i] = v, j, ap, n
        valores[i] = mejor
        if i > ilo:
            pila.append((ilo, i - 1, jlo, jopt))
        if i < ihi:
            pila.append((i + 1, ihi, jopt, jhi))
    return valores, politica, horas


try:
    from numba import njit
except ImportError:
    pass
else:
    rama = njit(rama)


def alternativas(a, dinero, ev, salario, psi, precio, piso, casa):
    """V, a', n, c para trabajo o casa. En casa las compras deben ser >=0."""
    v, ap, n = rama(a, dinero + precio * casa, ev, salario, psi, precio, piso)
    if casa:
        for i in np.flatnonzero(ap > dinero + 1e-12):
            # Hay que reexaminar cada tramo admisible cuando el principal
            # que se pretende ahorrar incluye parte del bien no comerciable.
            fin = np.searchsorted(a[:-1], dinero[i], side="right")
            slopes = np.diff(ev)[:fin] / np.diff(a)[:fin]
            cand = np.clip(
                dinero[i]
                + precio * casa
                - precio / np.sqrt(precio * np.maximum(slopes, 1e-30)),
                a[:fin],
                np.minimum(a[1 : fin + 1], dinero[i]),
            )
            c = casa + (dinero[i] - cand) / precio
            scores = -1 / c + ev[:fin] + (cand - a[:fin]) * slopes
            j = np.argmax(scores)
            ap[i] = cand[j]
            v[i] = scores[j]
    c = (dinero + salario * n - ap) / precio + casa
    return v, ap, n, c


def loteria_trabajo(a, P, p, politicas):
    """Transición conjunta con probabilidad p de aceptar el turno."""
    N, Z = p.shape
    fila_a, fila_z = np.indices((N, Z))
    fila = (fila_a * Z + fila_z).ravel()
    filas, columnas, pesos = [], [], []
    for masa, ap in zip((1 - p, p), politicas):
        j = np.searchsorted(a, ap, side="right").clip(1, N - 1) - 1
        t = (ap - a[j]) / (a[j + 1] - a[j])
        for vecino, parte in ((j, 1 - t), (j + 1, t)):
            for zp in range(Z):
                filas.append(fila)
                columnas.append((vecino * Z + zp).ravel())
                pesos.append((masa * parte * P[fila_z, zp]).ravel())
    Q = coo_matrix(
        (np.concatenate(pesos), (np.concatenate(filas), np.concatenate(columnas))),
        shape=(N * Z, N * Z),
    ).tocsr()
    Q.eliminate_zeros()
    return Q


def estacionario(
    r,
    F,
    n_a=600,
    a_max=100.0,
    v0=None,
    n_z=25,
    casa=BIEN_DOMESTICO,
    *,
    beta=BETA,
    alpha=ALPHA,
    delta=DELTA,
    psi=PSI,
    rho=0.90,
    sigma=0.20,
    rouwenhorst_normalizado=False,
    iterar_politica=False,
):
    if rouwenhorst_normalizado:
        z, P = vfi.rouwenhorst(n_z, rho, sigma)
    else:
        z, P = vfi.tauchen(n_z, rho, sigma, 3.0)
    a = a_max * np.linspace(0, 1, n_a) ** 3
    z, P = np.exp(np.asarray(z)), np.asarray(P)
    if rouwenhorst_normalizado:
        z /= np.asarray(vfi.markov_stationary(P)) @ z
    kl = (alpha / (r + delta)) ** (1 / (1 - alpha))
    w = (1 - alpha) * kl**alpha
    recursos = (1 + r) * a[:, None] + np.zeros_like(z)
    v = np.zeros_like(recursos) if v0 is None else v0.copy()
    for _ in range(200):
        esperado = beta * (v @ P.T)
        vals = []
        aps = []
        for trabajar in (False, True):
            resultados = [
                alternativas(
                    a,
                    recursos[:, j],
                    esperado[:, j],
                    w * z[j] if trabajar else 0.0,
                    psi,
                    precio=1.0,
                    piso=0.0,
                    casa=0.0 if trabajar else casa,
                )
                for j in range(len(z))
            ]
            vals.append(np.column_stack([x[0] for x in resultados]))
            aps.append(np.column_stack([x[1] for x in resultados]))
        n = np.column_stack([x[2] for x in resultados])  # horas si trabaja
        # Umbral de costo; el segundo término integra f sobre quienes trabajan.
        umbral = np.maximum(vals[1] - vals[0], 0.0)
        p = -np.expm1(-umbral / F)
        costo_integrado = F * p - umbral * np.exp(-umbral / F)
        actualizado = (1 - p) * vals[0] + p * vals[1] - costo_integrado
        if np.max(np.abs(actualizado - v)) < 1e-9:
            break
        # Evaluación de Howard con ambas decisiones y los pesos de lotería.
        Q = loteria_trabajo(a, P, p, aps)
        c0 = recursos + casa - aps[0]
        c1 = recursos + w * z * n - aps[1]
        flujo = (
            (1 - p) * (-1.0 / c0) + p * (-1.0 / c1 - psi * n**3 / 3) - costo_integrado
        )
        if iterar_politica:
            nivel = v.ravel()
            for _ in range(45):
                siguiente = flujo.ravel() + beta * (Q @ nivel)
                residuo = siguiente - nivel
                nivel = siguiente
            # Un nivel común no cambia las políticas; acelera la contracción.
            v = (
                nivel + beta * (residuo.min() + residuo.max()) / (2 * (1 - beta))
            ).reshape(p.shape)
        else:
            v = spsolve(
                eye(Q.shape[0], format="csr") - beta * Q, flujo.ravel()
            ).reshape(p.shape)
    else:
        raise RuntimeError("La Bellman no convergió")
    Q = loteria_trabajo(a, P, p, aps)
    mu = np.full(Q.shape[0], 1 / Q.shape[0])
    QT = Q.T.tocsr()
    for _ in range(10000):
        nueva = QT @ mu
        if np.max(abs(nueva - mu)) < 1e-13:
            break
        mu = nueva
    else:
        raise RuntimeError("La distribución no convergió")
    mu = nueva.reshape(p.shape)
    K = (mu * a[:, None]).sum()
    L = (mu * z * p * n).sum()
    empleo = (mu * p).sum()
    c0 = recursos + casa - aps[0]
    c1 = recursos + w * z * n - aps[1]
    C = (mu * ((1 - p) * c0 + p * c1)).sum()
    return dict(
        a=a,
        z=z,
        n=p * n,
        p=p,
        horas_trabajo=n,
        produccion_domestica=casa * (1 - empleo),
        mu=mu,
        K=K,
        L=L,
        r=r,
        w=w,
        v=v,
        F=F,
        C=C,
        empleo=empleo,
        exceso=K - kl * L,
        P=P,
        ahorro_casa=aps[0],
        ahorro_trabajo=aps[1],
        psi=psi,
        casa=casa,
        residuo_bellman=np.max(abs(actualizado - v)),
        residuo_distribucion=np.max(abs(QT @ mu.ravel() - mu.ravel())),
    )


def calibrar(
    n_a=600, objetivo=EMPLEO_SCF, inicio=(0.022, 0.056), n_z=25, casa=BIEN_DOMESTICO
):
    """F y r se eligen para igualar la tasa nacional y vaciar el mercado."""
    previo = None

    def residuos(x):
        nonlocal previo
        r, logF = x
        previo = estacionario(
            r,
            np.exp(logF),
            n_a,
            v0=None if previo is None else previo["v"],
            n_z=n_z,
            casa=casa,
        )
        return [previo["exceso"], previo["empleo"] - objetivo]

    ajuste = root(residuos, [inicio[0], np.log(inicio[1])], tol=2e-9)
    errores = residuos(ajuste.x)
    if not np.isfinite(errores).all() or max(abs(v) for v in errores) > 1e-7:
        raise RuntimeError(f"Residuos de equilibrio y de empleo: {errores}")
    s = previo
    bienes = (
        s["K"] ** ALPHA * s["L"] ** (1 - ALPHA)
        + s["produccion_domestica"]
        - s["C"]
        - DELTA * s["K"]
    )
    if abs(bienes) > 1e-7 or s["mu"][-1].sum() > 1e-7 or abs(s["mu"].sum() - 1) > 1e-10:
        raise RuntimeError("Verificar recursos, masa en el tope y masa total")
    s["residuo_bienes"] = bienes
    s["residuo_salario"] = s["w"] - (1 - ALPHA) * (s["K"] / s["L"]) ** ALPHA
    if abs(s["residuo_salario"]) > 1e-7:
        raise RuntimeError("El salario difiere del producto marginal del trabajo")
    return s


def trabajo_por_quintil(s, horas_scf=HORAS_SCF):
    # Misma partición de riqueza que en el caso intensivo; el promedio de
    # horas entre los ocupados pondera por la probabilidad de trabajar.
    tasas = np.array([q for q, _ in por_quintil(dict(s, n=s["p"]))])
    jornadas = np.array([q for q, _ in por_quintil(s)])
    media_condicional = (s["mu"] * s["n"]).sum() / s["empleo"]
    horas_por_unidad = horas_scf / media_condicional
    return 100 * tasas, horas_por_unidad * jornadas / tasas


def momentos_scf(carpeta):
    from scripts.tablas_scf_a6 import load

    datos = load(carpeta)
    tasas, jornadas = [], []
    for _, familias in datos.groupby(datos["Y1"] % 10):
        ocupados = elegibles = horas = 0.0
        for edad, estado, h1, h2 in (
            ("x14", "x4106", "x4110", "x4507"),
            ("x19", "x4706", "x4710", "x5107"),
        ):
            personas = familias.loc[familias[edad].between(25, 64)]
            elegibles += personas["WGT"].sum()
            trabajan = personas.loc[personas[estado].gt(0)]
            ocupados += trabajan["WGT"].sum()
            horas += (
                trabajan["WGT"] * (trabajan[h1] + trabajan[h2].clip(lower=0))
            ).sum()
        tasas.append(ocupados / elegibles)
        jornadas.append(horas / ocupados)
    return float(np.mean(tasas)), float(np.mean(jornadas))


def umbrales_scf(carpeta):
    """Proporción que cumple la jornada entre asalariados con salario horario bajo."""
    import pandas as pd
    from zipfile import ZipFile
    from scripts.tablas_scf_a6 import load, quintile_weights

    d = load(carpeta)
    cols = ["y1", "x4111", "x4112", "x4113", "x4711", "x4712", "x4713"]
    with ZipFile(carpeta / "scf2022s.zip") as archive, archive.open("p22i6.dta") as src:
        extra = pd.read_stata(src, columns=cols, convert_categoricals=False)
    d = d.merge(extra.rename(columns={"y1": "Y1"}), on="Y1", validate="one_to_one")
    parts = []
    for age, job, hours, other, weeks, wage, freq in (
        ("x14", "x4106", "x4110", "x4507", "x4111", "x4112", "x4113"),
        ("x19", "x4706", "x4710", "x5107", "x4711", "x4712", "x4713"),
    ):
        x = d.loc[
            d[age].between(25, 64) & d[job].eq(1) & d[wage].gt(0) & d[hours].gt(0)
        ]
        frequency = x[freq]
        hourly = x[wage].where(frequency.eq(18))
        weekly = x[wage] * frequency.map({2: 1.0, 3: 0.5})
        annual = x[wage] * frequency.map(
            {4: 12.0, 5: 4.0, 6: 1.0, 11: 2.0, 12: 6.0, 31: 24.0}
        )
        wage_per_hour = hourly.fillna(weekly / x[hours]).fillna(
            annual / (x[weeks].where(x[weeks].gt(0)) * x[hours])
        )
        parts.append(
            pd.DataFrame(
                dict(
                    imp=x.Y1 % 10,
                    WGT=x.WGT,
                    wage=wage_per_hour,
                    directo=frequency.eq(18),
                    hours=x[hours] + x[other].clip(lower=0),
                )
            )
        )
    personas = pd.concat(parts, ignore_index=True).dropna(subset=["wage"])
    resultados = {}
    for nombre, muestra in (
        ("asalariados", personas),
        ("solo_pago_declarado_por_hora", personas.loc[personas.directo]),
    ):
        rows = []
        for _, people in muestra.groupby("imp"):
            low = quintile_weights(people, "wage")[0]
            rows.append(
                [
                    len(people),
                    int(np.sum(low > 0)),
                    people.loc[low > 0, "wage"].max(),
                    np.average(people.hours >= 20, weights=low),
                    np.average(people.hours >= 40, weights=low),
                ]
            )
        result = np.mean(rows, axis=0)
        resultados[nombre] = dict(
            individuos_primera_imputacion=rows[0][0],
            casos_con_peso_Q1_primera_imputacion=rows[0][1],
            salario_corte_promedio_dolares_hora=result[2],
            fraccion_al_menos_20_h=result[3],
            fraccion_al_menos_40_h=result[4],
        )
    return dict(
        fuente="https://www.federalreserve.gov/econres/files/codebk2022.txt",
        poblacion="Personas de referencia y parejas asalariadas de 25–64. Quintiles ponderados de salario por hora del empleo principal por imputación con empates fraccionales; promedio de cinco imputaciones. Jornada usual en todos los empleos. Falta el salario de oferta de los no ocupados.",
        conversion="Pago positivo por hora, semana, quincena de dos semanas, mes, trimestre, año, semestre, bimestre o dos veces al mes. Los pagos semanales o bisemanales se convierten a pago semanal y se dividen por horas usuales del empleo principal. Las otras frecuencias periódicas se anualizan y se dividen por horas semanales multiplicadas por semanas usuales trabajadas al año. En el subconjunto directo el salario por hora se observa sin usar la jornada.",
        **resultados,
    )


def umbrales_modelo(s, horas_disponibles):
    mu, p, n = s["mu"], s["p"], s["horas_trabajo"]
    pi = mu.sum(axis=0)
    fraccion = np.clip((0.2 - (np.cumsum(pi) - pi)) / pi, 0, 1)
    out = {}
    for grupo, pesos in (
        ("todos", mu),
        ("quinto_de_menor_productividad", mu * fraccion),
    ):
        divisor = pesos.sum()
        out[grupo] = dict(
            masa=divisor,
            empleo=(pesos * p).sum() / divisor,
            fraccion_al_menos_20_h=(pesos * p * (horas_disponibles * n >= 20)).sum()
            / divisor,
            fraccion_al_menos_40_h=(pesos * p * (horas_disponibles * n >= 40)).sum()
            / divisor,
        )
    return out


def calibrar_usa(
    n_a,
    n_z,
    parametros,
    horas_disponibles,
    fraccion_casa=0.25,
    inicio=(0.08, 0.194, 6.74),
    objetivo=EMPLEO_SCF,
    horas=HORAS_SCF,
):
    """Elige simultáneamente r, F y psi. La unidad de jornada se fija antes del ajuste."""
    beta, alpha, delta, rho, sigma = (
        parametros[k] for k in ("beta", "alpha", "delta", "rho", "sigma")
    )
    previo = None

    def residuos(x):
        nonlocal previo
        r, F, psi = x[0], np.exp(x[1]), np.exp(x[2])
        kl = (alpha / (r + delta)) ** (1 / (1 - alpha))
        w = (1 - alpha) * kl**alpha
        b = fraccion_casa * w * horas / horas_disponibles
        previo = estacionario(
            r,
            F,
            n_a,
            n_z=n_z,
            casa=b,
            v0=None if previo is None else previo["v"],
            beta=beta,
            alpha=alpha,
            delta=delta,
            psi=psi,
            rho=rho,
            sigma=sigma,
            rouwenhorst_normalizado=True,
            iterar_politica=True,
        )
        jornadas = np.sum(previo["mu"] * previo["n"]) / previo["empleo"]
        return [
            np.log(previo["K"] / (kl * previo["L"])),
            np.log(previo["empleo"] / objetivo),
            np.log(jornadas * horas_disponibles / horas),
        ]

    x0 = np.array([inicio[0], np.log(inicio[1]), np.log(inicio[2])])
    fit = least_squares(
        residuos,
        x0,
        bounds=(
            [0.001, np.log(0.0001), np.log(0.05)],
            [1 / beta - 1 - 0.00005, np.log(50.0), np.log(200.0)],
        ),
        diff_step=5e-5,
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10,
        max_nfev=50,
    )
    res = np.asarray(residuos(fit.x))
    if not fit.success or max(abs(res)) > 1e-6:
        raise RuntimeError(
            f"Falló calibración de participación: {fit.message}, residuos {res}"
        )
    s = previo
    K, L, mu, p, n = (s[k] for k in ("K", "L", "mu", "p", "n"))
    Y = K**alpha * L ** (1 - alpha)
    pi = mu.sum(axis=0)
    ss = dict(
        nodos_activos=n_a,
        nodos_z=n_z,
        beta=beta,
        alpha=alpha,
        delta=delta,
        rho=rho,
        sigma=sigma,
        horas_disponibles=horas_disponibles,
        fraccion_ingreso_casa=fraccion_casa,
        casa=s["casa"],
        psi=s["psi"],
        F=s["F"],
        r=s["r"],
        w=s["w"],
        K=K,
        L=L,
        Y=Y,
        K_sobre_Y=K / Y,
        C=s["C"],
        produccion_domestica=s["produccion_domestica"],
        empleo=s["empleo"],
        horas_entre_ocupados=horas_disponibles * (mu * n).sum() / s["empleo"],
        tasa_hogar_sin_empleo_sin_activos=(mu[0] * (1 - p[0])).sum() / mu[0].sum(),
        fraccion_sin_activos=mu[0].sum(),
        residuos=dict(
            capital=s["exceso"],
            salario=s["w"] - (1 - alpha) * Y / L,
            retorno=s["r"] - (alpha * Y / K - delta),
            bienes=Y + s["produccion_domestica"] - s["C"] - delta * K,
            masa=mu.sum() - 1,
            productividad_media=pi @ s["z"] - 1,
            masa_tope=mu[-1].sum(),
            bellman=s["residuo_bellman"],
            distribucion=s["residuo_distribucion"],
        ),
    )
    if max(abs(x) for x in ss["residuos"].values()) > 2e-7:
        raise RuntimeError(f"Verificar cierre: {ss['residuos']}")
    tasas = np.array([x for x, _ in por_quintil(dict(s, n=p))])
    horas_total = np.array([x for x, _ in por_quintil(s)])
    ss["empleo_por_quintil_pct"] = (100 * tasas).tolist()
    ss["horas_ocupados_por_quintil"] = (
        horas_disponibles * horas_total / tasas
    ).tolist()
    ss["umbrales_horas_sin_programa"] = umbrales_modelo(s, horas_disponibles)
    return ss


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("carpeta_scf", nargs="?", type=Path)
    parser.add_argument(
        "--estados", type=int, default=25, help="estados de productividad"
    )
    parser.add_argument("--activos", type=int, default=600, help="nodos de activos")
    parser.add_argument(
        "--casa", type=float, default=BIEN_DOMESTICO, help="bienes producidos en casa"
    )
    parser.add_argument(
        "--eeuu",
        action="store_true",
        help="usar PWT 2022, NLSY97 y dos objetivos de la SCF",
    )
    parser.add_argument(
        "--fraccion-casa",
        type=float,
        default=0.25,
        help="producción en casa como fracción de w por jornada media de un ocupado (EE.UU.)",
    )
    parser.add_argument(
        "--sensibilidad",
        action="store_true",
        help="recalibrar en mallas alternativas y con otra producción en casa",
    )
    parser.add_argument(
        "--salida", type=Path, help="guardar los resultados de EE.UU. en JSON"
    )
    args = parser.parse_args()
    if args.estados < 2 or args.activos < 2:
        parser.error("--estados y --activos deben ser enteros de al menos 2")
    if not np.isfinite(args.casa) or args.casa <= 0:
        parser.error("--casa debe ser finito y positivo para consumir aun sin activos")
    objetivo, horas_scf = (
        momentos_scf(args.carpeta_scf) if args.carpeta_scf else (EMPLEO_SCF, HORAS_SCF)
    )
    if args.eeuu:
        from scripts.aiyagari_usa_a6 import HORAS_DISPONIBLES, calibracion

        parametros = calibracion()

        def ejecutar(na, nz, b):
            return calibrar_usa(
                na,
                nz,
                parametros,
                HORAS_DISPONIBLES,
                fraccion_casa=b,
                objetivo=objetivo,
                horas=horas_scf,
            )

        if not 0 < args.fraccion_casa < 1:
            parser.error("--fraccion-casa debe estar entre 0 y 1")
        resultados = dict(
            objetivos_scf_2022=dict(empleo=objetivo, horas_ocupados=horas_scf),
            interpretacion="Un adulto por hogar. b equivale al porcentaje indicado del ingreso laboral de una persona de productividad uno a la jornada media de un ocupado. Es una hipótesis de escala. No se presuponen horas de trabajo positivo para los no ocupados.",
            referencia=ejecutar(args.activos, args.estados, args.fraccion_casa),
        )
        if args.sensibilidad:
            resultados["sensibilidad"] = [
                ejecutar(n, z, fraccion)
                for n, z, fraccion in (
                    (350, 15, args.fraccion_casa),
                    (480, 25, args.fraccion_casa),
                    (330, 35, args.fraccion_casa),
                    (230, 15, 0.15),
                    (230, 15, 0.35),
                )
            ]
        if args.carpeta_scf:
            resultados["umbrales_scf_2022"] = umbrales_scf(args.carpeta_scf)
        salida = (
            json.dumps(resultados, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )
        if args.salida:
            args.salida.write_text(salida, encoding="utf-8")
        else:
            print(salida, end="")
        raise SystemExit(0)
    s = calibrar(args.activos, objetivo=objetivo, n_z=args.estados, casa=args.casa)
    tasas, horas = trabajo_por_quintil(s, horas_scf)
    print(
        f"{args.estados} estados, {args.activos} nodos, b={args.casa}: r={s['r']:.6f}, F={s['F']:.6f}, empleo={100*s['empleo']:.4f}%"
    )
    print(
        f"K={s['K']:.6f}, L={s['L']:.6f}, C={s['C']:.6f}, producción doméstica por persona={s['produccion_domestica']:.6f}"
    )
    print("Empleo por quintil (%):", np.round(tasas, 3))
    print("Horas por semana entre ocupados:", np.round(horas, 3))
    print(
        "Residuos (capital, salario, bienes):",
        s["exceso"],
        s["residuo_salario"],
        s["residuo_bienes"],
    )

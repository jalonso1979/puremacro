"""Verifica los programas permanentes de A6 con una búsqueda independiente.

python -m scripts.verificar_programas_usa_a6 --salida verificacion.csv
Con --robustez repite las dos mallas alternativas. También acepta rutas de
resultados como argumentos. A precios publicados enumera todos los intervalos
de ahorro en cada estado. Luego reconstruye flujos, elecciones y bienestar.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
from puremacro import vfi

from .aiyagari_usa_a6 import resolver_usa
from .participacion_programas_usa_a6 import DATOS, economias
from .programas_permanentes_usa_a6 import estacionario, elegibilidad
from .transferencias_bienestar_a6 import distribucion_q1

CARPETA = DATOS.parent
ARCHIVOS = (
    "a6_programas_permanentes_usa.csv",
    "a6_participacion_programas_permanentes_usa.csv",
)
MALLAS = (
    "a6_programas_permanentes_usa_malla1600.csv",
    "a6_participacion_programas_permanentes_usa_malla35.csv",
)


def rama_global(a, caja, futuro, wz, psi, precio, piso=0.0, casa=0.0):
    """Prueba el máximo interior y los extremos en cada tramo lineal de continuación."""
    pendientes = np.diff(futuro) / np.diff(a)
    c_euler = (precio * np.maximum(pendientes, 1e-50)) ** -0.5
    escala = np.sqrt(wz / (psi * precio))
    horas_euler = np.clip(escala / c_euler, piso, 1)
    resultado = np.empty((4, len(a)))
    for inicio in range(0, len(a), 128):
        rango = slice(inicio, inicio + 128)
        caja_actual = caja[rango, None]
        recursos = caja_actual + precio * casa
        # El bien no comerciable no puede ahorrarse ni venderse.
        techo = np.minimum(a[1:], caja_actual) if casa else a[1:]
        ap = np.minimum(
            np.maximum(recursos + wz * horas_euler - precio * c_euler, a[:-1]), techo
        )
        liquido = recursos - ap
        if wz:
            c_int = (liquido + np.sqrt(liquido**2 + 4 * precio * wz * escala)) / (
                2 * precio
            )
            c = np.clip(c_int, (liquido + wz * piso) / precio, (liquido + wz) / precio)
            n = np.clip(escala / np.maximum(c, 1e-30), piso, 1)
        else:
            c = liquido / precio
            n = np.zeros_like(c)
        valor = (
            -1 / np.maximum(c, 1e-50)
            - psi * n**3 / 3
            + futuro[:-1]
            + (ap - a[:-1]) * pendientes
        )
        valor[(c <= 0) | (ap < a[:-1])] = -np.inf
        indice = (np.arange(len(ap)), valor.argmax(axis=1))
        resultado[:, rango] = [x[indice] for x in (valor, ap, c, n)]
    return resultado


def reconstruir(s, a, z, P, config, piso, programa):
    beta, psi, alpha, delta = (config[k] for k in ("beta", "psi", "alpha", "delta"))
    r, w, T, tau = (s[k] for k in ("r", "w", "T", "tau"))
    casa, F = config.get("casa", 0.0), config.get("F", 0.0)
    V, mu = s["v"], s["mu"]
    q = elegibilidad(P) if programa else np.zeros(len(z))
    caja = (1 + r) * a
    dim = (4, len(a), len(z))
    prob, ap, horas, pagos = (np.zeros(dim) for _ in range(4))
    consumo = np.ones(dim)
    costos = np.zeros_like(V)
    flujo_optimo = np.zeros_like(V)
    esperado = beta * V @ P.T
    for j, wz in enumerate(w * z):
        trabajar = rama_global(a, caja, esperado[:, j], wz, psi, 1 + tau)
        hogar = (
            rama_global(a, caja, esperado[:, j], 0.0, psi, 1 + tau, casa=casa)
            if F
            else None
        )
        for elegible, masa in enumerate((1 - q[j], q[j])):
            if masa == 0:
                continue
            trabajo = trabajar
            no_trabajo = hogar
            cobra = np.zeros(len(a), dtype=bool)
            if elegible:
                con_pago = rama_global(
                    a, caja + T, esperado[:, j], wz, psi, 1 + tau, piso
                )
                cobra = con_pago[0] >= trabajar[0]
                trabajo = np.where(cobra, con_pago, trabajar)
                if F and piso == 0:
                    no_trabajo = rama_global(
                        a, caja + T, esperado[:, j], 0.0, psi, 1 + tau, casa=casa
                    )
            p = np.ones(len(a))
            k = 2 * elegible
            if F:
                d = np.maximum(trabajo[0] - no_trabajo[0], 0.0)
                p = -np.expm1(-d / F)
                costo = F * p - d * np.exp(-d / F)
                costos[:, j] += masa * costo
                flujo_optimo[:, j] += masa * ((1 - p) * no_trabajo[0] - costo)
                prob[k, :, j] = masa * (1 - p)
                ap[k, :, j], consumo[k, :, j], horas[k, :, j] = no_trabajo[1:]
                pagos[k, :, j] = elegible and piso == 0
            flujo_optimo[:, j] += masa * p * trabajo[0]
            prob[k + 1, :, j] = masa * p
            ap[k + 1, :, j], consumo[k + 1, :, j], horas[k + 1, :, j] = trabajo[1:]
            pagos[k + 1, :, j] = cobra
    flujo = np.sum(prob * (-1 / consumo - psi * horas**3 / 3), axis=0) - costos
    inv = np.sum(prob / consumo, axis=0)
    lo = np.clip(np.searchsorted(a, ap, side="right") - 1, 0, len(a) - 2)
    frac = (ap - a[lo]) / (a[lo + 1] - a[lo])

    def descontar(f):
        valor = f / (1 - beta)
        for _ in range(1000):
            futuro = valor @ P.T
            sig = f + beta * np.sum(
                prob
                * (
                    (1 - frac) * futuro[lo, np.arange(len(z))]
                    + frac * futuro[lo + 1, np.arange(len(z))]
                ),
                axis=0,
            )
            if np.max(abs(sig - valor)) < 1e-12:
                return sig
            valor = sig
        raise RuntimeError("No converge la valoración de la política reconstruida")

    V2 = descontar(flujo)
    D = descontar(inv)
    masa = mu * prob
    K = np.sum(mu * a[:, None])
    A = np.sum(masa * ap)
    C = np.sum(masa * consumo)
    L = np.sum(masa * horas * z)
    E = np.sum(masa[1::2])
    Y = K**alpha * L ** (1 - alpha)
    H = np.sum(masa * horas)
    mercado = C - casa * (1 - E)
    trans = T * np.sum(masa * pagos)
    mu_sig = sum(
        vfi.lottery_push(mu * pb, politica, a, P) for pb, politica in zip(prob, ap)
    )
    errores = dict(
        bellman=np.max(abs(V - flujo_optimo)),
        valor=np.max(abs(V - V2)),
        probabilidad=np.max(abs(prob.sum(axis=0) - 1)),
        distribucion=np.max(abs(mu_sig - mu)),
        capital=A - K,
        bienes=Y + casa * (1 - E) - C - K * delta,
        impuesto=tau * mercado - trans,
        transferencia=trans - s["gasto"],
        salario=w - (1 - alpha) * Y / L,
        tasa=r + delta - alpha * Y / K,
        consumo=C - s["C"],
        trabajo=L - s["L"],
        empleo=E - s.get("empleo", 1.0),
    )
    if max(abs(x) for x in errores.values()) > 1e-7:
        raise RuntimeError(f"Error de equilibrio u optimalidad: {errores}")
    return dict(
        V=V2,
        D=D,
        mu=mu,
        flujo=np.sum(mu * flujo),
        inverso=np.sum(mu * inv),
        horas=80 * H,
        empleo=E,
        cobran=np.sum(masa * pagos),
        errores=errores,
    )


def verificar(archivo):
    tabla = pd.read_csv(archivo)
    participacion = "regimen" in tabla
    if participacion:
        na, nz = int(tabla.nodos_activos.iloc[0]), int(tabla.nodos_z.iloc[0])
        cfg = json.loads(DATOS.read_text())
        # Los primeros CSV publicados sólo contienen la referencia del 25%.
        fraccion_casa = float(tabla.iloc[0].get("fraccion_ingreso_casa", 0.25))
        config = next(
            k
            for k in [cfg["referencia"], *cfg["sensibilidad"]]
            if (k["nodos_activos"], k["nodos_z"], k["fraccion_ingreso_casa"])
            == (na, nz, fraccion_casa)
        )
        logz, P = vfi.rouwenhorst(nz, config["rho"], config["sigma"])
        z = np.exp(logz)
        z /= z @ vfi.markov_stationary(P)
        a = 100 * np.linspace(0, 1, na) ** 3
    else:
        na = int(tabla.n_a.iloc[0])
        config = resolver_usa(n_a=na)
        a, z, P = config["a"], np.exp(config["z"]), config["P"]
        nz = len(z)
    anterior = None
    inicial = None
    for _, row in tabla.iterrows():
        nombre = row["regimen" if participacion else "programa"]
        programa = nombre != "Sin programa"
        umbral = next(
            (float(x) for x in nombre.split() if x.replace(".", "").isdigit()), 0.0
        )
        precios = (row.r, row.tau, row["T"])
        if participacion:
            v0 = np.zeros((na, nz)) if anterior is None else anterior
            s = economias(z, P, a, v0, precios, config, umbral / 80, programa)
        else:
            s = estacionario(config, precios, umbral / 80, programa, anterior)
        anterior = s["v"]
        calc = reconstruir(s, a, z, P, config, umbral / 80, programa)
        if inicial is None:
            if programa:
                raise ValueError("La primera fila debe ser el régimen sin programa")
            inicial = calc
            q1 = distribucion_q1(dict(mu=inicial["mu"]))

        def equivalente(d, m):
            return 100 * d / (m - d)

        def comun(peso):
            d = np.sum(peso * (calc["V"] - inicial["V"]))
            return equivalente(d, np.sum(peso * inicial["D"]))

        estacionario_prop = equivalente(
            calc["flujo"] - inicial["flujo"], inicial["inverso"]
        )
        general = comun(inicial["mu"])
        pobres = comun(inicial["mu"] * q1)
        dif = [
            estacionario_prop
            - row[
                (
                    "bienestar_estacionario_pct"
                    if participacion
                    else "cev_estacionario_pct"
                )
            ],
            general
            - row["bienestar_inicial_comun_pct" if participacion else "cev_pct"],
        ]
        if "cev_q1_pct" in row:
            dif.append(pobres - row.cev_q1_pct)
        if max(abs(np.array(dif))) > 1e-5:
            raise RuntimeError(f"Discrepancia de bienestar: {dif}")
        fila = dict(
            modelo="Participación y horas" if participacion else "Horas",
            n_a=na,
            n_z=nz,
            regimen=nombre,
            empleo_pct=100 * calc["empleo"],
            horas=calc["horas"],
            cobertura_pct=100 * calc["cobran"],
            cev_estacionario_pct=estacionario_prop,
            cev_comun_pct=general,
            cev_comun_q1_pct=pobres,
            max_diferencia_cev_pct=max(abs(np.array(dif))),
            **{f"error_{k}": v for k, v in calc["errores"].items()},
        )
        print(
            f"{fila['modelo']}, {na} × {nz}, {nombre}: CEV estacionario {estacionario_prop:.6f}%",
            flush=True,
        )
        yield fila


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archivos", nargs="*", type=Path)
    cli.add_argument("--robustez", action="store_true")
    cli.add_argument("--salida", type=Path)
    args = cli.parse_args()
    files = args.archivos or [
        CARPETA / n for n in ARCHIVOS + (MALLAS if args.robustez else ())
    ]
    filas = [fila for f in files for fila in verificar(f)]
    if args.salida:
        pd.DataFrame(filas).to_csv(args.salida, index=False)

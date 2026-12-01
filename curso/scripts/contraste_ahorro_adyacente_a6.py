"""Patrimonio bajo en GE: elegir ahorro o elegir una lotería de carteras.

Desde MAV:
    python -m scripts.contraste_ahorro_adyacente_a6 --salida notebooks/data_curso/a6_ahorro_adyacente.json

Un activo. En la especificación determinista se permiten todos los niveles
de ahorro. El valor de continuación se interpola entre nodos consecutivos.
Su tramo que contiene el corte aproxima una discontinuidad en malla finita.
La alternativa permite mezclar carteras de cualquier distancia. En cada
malla y especificación se recalibra la base a idénticos objetivos laborales.
Se comparan la base y el test patrimonial con iguales umbral y gasto. El
refinamiento de 360 a 719 nodos duplica los intervalos y conserva cada nodo.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import root

from .portafolio_ge_a6 import hogares
from .portafolio_estacionario_usa_a6 import Calibracion, DATOS, malla


@njit
def resolver_ahorro(
    x,
    v,
    nodos,
    caja,
    indices,
    wage,
    precio,
    completa,
    psi,
    minimo,
    maximo,
    casa,
    adyacente,
    frisch=0.5,
):
    if not adyacente:
        return hogares(
            x,
            v,
            nodos,
            caja,
            indices,
            wage,
            precio,
            completa,
            psi,
            minimo,
            maximo,
            casa,
            frisch,
        )
    # Cada aumento de pendiente rompe la concavidad. Dentro de cada tramo
    # cóncavo sirven las CPO habituales; se compara su máximo con TODOS los
    # demás. Sólo se interpola entre nodos vecinos del conjunto ordenado.
    cantidad = len(indices)
    mejor = np.full(cantidad, -np.inf)
    bajo = np.zeros(cantidad, np.int32)
    alto = np.zeros(cantidad, np.int32)
    fraccion = np.zeros(cantidad)
    consumo = np.zeros(cantidad)
    horas = np.zeros(cantidad)
    pendientes = np.diff(v[nodos]) / np.diff(x[nodos])
    primero = 0
    for i in range(1, len(pendientes) + 1):
        if i < len(pendientes) and pendientes[i] <= pendientes[i - 1]:
            continue
        tramo = nodos[primero : i + 1]
        primero = i
        ahorro_min = x[tramo[0]]
        factible = caja[indices] + precio * casa + wage * maximo > ahorro_min
        if casa > 0:
            factible &= caja[indices] >= ahorro_min
        filas = np.flatnonzero(factible)
        if len(filas) == 0:
            continue
        valor, lo, hi, f, c, n = hogares(
            x,
            v,
            tramo,
            caja,
            indices[filas],
            wage,
            precio,
            completa,
            psi,
            minimo,
            maximo,
            casa,
            frisch,
        )
        for k, fila in enumerate(filas):
            if valor[k] > mejor[fila]:
                mejor[fila] = valor[k]
                bajo[fila], alto[fila], fraccion[fila] = lo[k], hi[k], f[k]
                consumo[fila], horas[fila] = c[k], n[k]
    if not np.all(np.isfinite(mejor)):
        raise ValueError("Un hogar carece de alternativas de ahorro factibles")
    return mejor, bajo, alto, fraccion, consumo, horas


def contraste(na, nz, adyacente):
    # La importación local permite que el motor estacionario reutilice
    # resolver_ahorro sin importar también su propia rutina de equilibrio.
    from .reglas_empleo_cartera_a6 import economia, planes

    p = Calibracion.desde_datos()
    g, _ = malla(na, 1, p, nz=nz, bmax=50, kmax=40)
    referencia = json.loads((DATOS / "a6_empleo_participacion_usa.json").read_text())[
        "referencia"
    ]
    casa = referencia["casa"]
    limite = 0.5 * referencia["w"] * referencia["L"] / referencia["empleo"]
    e_obj = 0.7920914033235936
    horas_obj = 42.63111293698267
    v = np.full((na, nz), -20.0)
    mu = np.full_like(v, 1 / v.size)
    resultados = {}
    base = {}
    for regla, nombre in [(0, "sin_programa"), (4, "patrimonio_bajo")]:
        actual = {}

        def evaluar(x):
            nonlocal v, mu, actual
            if regla == 0:
                r, log_psi, log_f = x
                psi, F = np.exp(log_psi), np.exp(log_f)
                tau, pago = 0.0, 0.0
            else:
                r, tau, pago = x
                psi, F = base["psi"], base["F"]
            actual, v, mu = economia(
                g,
                p,
                regla,
                limite,
                (r, tau, pago),
                v,
                mu,
                psi,
                F,
                casa,
                0.0,
                1.0,
                adyacente=adyacente,
            )
            mercado = actual["capital"] / 3.4
            if regla == 0:
                return [
                    mercado,
                    actual["empleo"] / e_obj - 1,
                    actual["horas_ocupado"] / horas_obj - 1,
                ]
            return [
                mercado,
                (tau * actual["Cmerc"] - p.presupuesto) / p.presupuesto,
                actual["gasto"] / p.presupuesto - 1,
            ]

        if regla == 0:
            x0 = [0.08, np.log(referencia["psi"]), np.log(referencia["F"])]
        else:
            x0 = [base["r"], p.presupuesto / base["Cmerc"], p.presupuesto / 0.30]
        sol = root(evaluar, x0, tol=1e-9, options={"eps": 1e-9})
        err = np.max(np.abs(evaluar(sol.x)))
        # Al cambiar la cartera óptima puede cambiar la pendiente del exceso
        # de demanda de capital. Recalcular el jacobiano con un paso menor.
        if err > 2e-7:
            for paso in (1e-10, 1e-12, 1e-13):
                sol = root(
                    evaluar, sol.x, tol=1e-10, options={"eps": paso, "factor": 0.01}
                )
                err = np.max(np.abs(evaluar(sol.x)))
                if err <= 2e-7:
                    break
        if err > 2e-7 or abs(actual["bienes"]) > 1e-7 or abs(actual["gobierno"]) > 1e-8:
            raise RuntimeError(
                f"Equilibrio no resuelto ({na}, {nombre}, {adyacente}): {err}"
            )
        _, lo, hi, frac, _, _, _, prob, _ = planes(
            g,
            v,
            actual["r"],
            actual["w"],
            actual["tasa"],
            actual["pago"],
            regla,
            limite,
            actual["psi"],
            actual["F"],
            casa,
            p.beta,
            0.0,
            1.0,
            adyacente,
        )
        # Masa ex ante (antes de conocer el sorteo) de las decisiones que
        # asignan probabilidad positiva a cada lado del corte.
        mezcla = (frac > 1e-7) & (frac < 1 - 1e-7)
        cruce = mezcla & (g.total[lo] <= limite) & (g.total[hi] > limite)
        remoto = cruce & ((hi - lo) > 1)
        peso = mu * prob
        masa = peso[remoto].sum()
        if adyacente and (np.any((hi - lo)[prob > 0] > 1) or masa != 0):
            raise ArithmeticError("Se saltó un nodo bajo interpolación adyacente")
        actual["masa_cruza_corte"] = float(peso[cruce].sum())
        actual["masa_cruza_corte_no_adyacente"] = float(masa)
        actual["distancia_media_cruce_no_adyacente"] = (
            float((peso * (g.total[hi] - g.total[lo]))[remoto].sum() / masa)
            if masa
            else None
        )
        if regla == 0:
            base = actual.copy()
        cambio = actual["utilidad"] - base["utilidad"]
        actual["cev_pct"] = 100 * cambio / (-base["consumo_util"] - cambio)
        resultados[nombre] = actual
    return dict(
        n_activos=na,
        n_z=nz,
        interpolacion_adyacente=adyacente,
        umbral=limite,
        presupuesto=p.presupuesto,
        casa=casa,
        resultados=resultados,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--activos", type=int, nargs="+", default=[360, 719])
    parser.add_argument("--estados", type=int, default=15)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    if min(args.activos) < 3 or args.estados < 2:
        parser.error("Use por lo menos tres nodos de activos y dos de productividad")
    resultados = [
        contraste(na, args.estados, adyacente)
        for na in args.activos
        for adyacente in [False, True]
    ]
    datos = dict(
        metodo="CEV de consumo respecto a la base de la misma especificación y malla, con la distribución estacionaria propia en cada régimen.",
        resultados=resultados,
    )
    args.salida.write_text(json.dumps(datos, indent=2, ensure_ascii=False) + "\n")
    for caso in resultados:
        s = caso["resultados"]["patrimonio_bajo"]
        print(caso["n_activos"], caso["interpolacion_adyacente"], s["cev_pct"])


if __name__ == "__main__":
    main()

"""SOE de dotación con riesgo individual y dos choques comunes (Mazo 7).

Desde MAV: python scripts/soe_hogares_b1.py
La decisión de ahorro se resuelve con EGM. El estado agregado realizado es
común a todos: sólo el riesgo individual se diversifica en la sección cruzada.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from puremacro.vfi.distribution import lottery_distribution, lottery_push
from puremacro.vfi.egm import solve_egm
from statsmodels.tsa.filters.hp_filter import hpfilter


def markov(p):
    return np.array([[p, 1-p], [1-p, p]])


def calibrar():
    """Volatilidad del PIB mexicano y componente salarial persistente del Mazo 6."""
    datos = Path(__file__).resolve().parents[1] / "notebooks" / "data_curso"
    qna = pd.read_csv(datos / "qna_gasto.csv", parse_dates=["date"])
    mex = qna.loc[qna.code == "MEX"].set_index("date").sort_index().loc["1995":"2019"]
    ciclo = hpfilter(np.log(mex.gdp / mex.gdp_defl), 1600)[0]
    frecuencia = 2*np.pi*np.arange(16384)/16384
    coseno = np.cos(frecuencia)
    penalizacion = 1600*(2-2*coseno)**2
    ganancia = penalizacion / (1+penalizacion)
    rho = .80  # persistencia supuesta de la dotación sin filtrar
    espectro = ganancia**2 * (1-rho**2)/(1+rho**2-2*rho*coseno)
    amplitud = np.tanh(ciclo.std() / np.sqrt(espectro.mean()))
    enoe = pd.read_csv(datos / "a6_persistencia_enoe.csv").set_index("muestra").loc["winsor_1_99"]
    rho_e = enoe.rho_trimestral
    sd_e = enoe.sigma_innov_trimestral / np.sqrt(1-rho_e**2)
    return (1+rho)/2, amplitud, (1+rho_e)/2, np.tanh([sd_e, 1.5*sd_e])


def ejercicio(n_activos=280, max_activo=32., periodos=20000, semilla=719):
    beta, r, gamma = .985, .01, 2.
    activos = -.5 + (max_activo + .5) * np.linspace(0., 1., n_activos)**2
    # Orden de estados comunes: (Y bajo, dispersión baja/alta), (Y alto, baja/alta).
    p_y, amplitud, p_e, dispersion_e = calibrar()
    niveles = np.repeat([1-amplitud, 1+amplitud], 2)
    dispersion = np.tile(dispersion_e, 2)
    ingresos = niveles[:, None] * (1 + dispersion[:, None] * np.array([-1., 1.]))
    comun = np.kron(markov(p_y), markov(.85))
    individual = markov(p_e)
    P = np.kron(comun, individual)
    sol = solve_egm(activos, np.arange(8), ingresos.ravel(), P, beta=beta, r=r,
                    gamma=gamma, tol=1e-11)
    conjunta = lottery_distribution(sol.aprime, activos, P, tol=1e-13)
    # Comprueba la condición de Euler en los activos efectivamente elegidos.
    marginal = sol.c**(-gamma)
    error = np.empty_like(marginal)
    for j in range(8):
        futuro = np.array([np.interp(sol.aprime[:, j], activos, marginal[:, k]) for k in range(8)])
        residuo = 1 - beta * (1+r) * (P[j] @ futuro) / marginal[:, j]
        error[:, j] = np.where(sol.aprime[:, j] <= activos[0]+1e-10, np.maximum(-residuo, 0), abs(residuo))
    if np.any(sol.c <= 0) or conjunta[-1].sum() > 1e-8 or np.sum(conjunta * error) > 1e-4:
        raise ArithmeticError("Revisar la malla o las condiciones de optimalidad.")
    cons = sol.c.reshape(n_activos, 4, 2)
    ahorro = sol.aprime.reshape(n_activos, 4, 2)
    distrib = conjunta.reshape(n_activos, 4, 2)
    np.testing.assert_allclose(distrib.sum(axis=0), .125, atol=1e-9)

    def avanzar(masa, estado):
        return lottery_push(masa, ahorro[:, estado], activos, individual)

    # En t-1 el país tenía ingreso alto y dispersión baja. Fijamos la distribución
    # heredada en su media condicional. Las alternativas parten de esa misma masa.
    previo = 2
    inicial = avanzar(distrib[:, previo] / distrib[:, previo].sum(), previo)
    def respuesta(estado, horizonte=9):
        masas = np.zeros_like(distrib)
        masas[:, estado] = inicial
        filas = []
        for _ in range(horizonte):
            prob = masas.sum(axis=(0, 2))
            Y = prob @ niveles
            C = np.sum(masas * cons)
            filas.append([Y, C, Y-C])
            enviadas = np.stack([avanzar(masas[:, s], s) for s in range(4)], axis=1)
            masas = np.einsum("asi,sj->aji", enviadas, comun)
        return np.array(filas)
    base = respuesta(previo)
    irf = {nombre: pd.DataFrame(100*(respuesta(s)-base), columns=["Y", "C", "TB"])
           for nombre, s in (("menor ingreso", 0), ("mayor dispersión", 3))}
    # Contraste por ingreso individual: composición y activos heredados fijos.
    impacto_por_tipo = 100*(inicial*(cons[:, 3]-cons[:, previo])).sum(axis=0)/inicial.sum(axis=0)
    np.testing.assert_allclose(impacto_por_tipo.mean(), irf["mayor dispersión"].C.iloc[0])

    # FEVD exacta a un paso para esta distribución. Independencia de las dos
    # transiciones permite separar los dos efectos principales y su interacción.
    probs = comun[previo].reshape(2, 2)
    consumo_impacto = np.einsum("ai,asi->s", inicial, cons)
    def participaciones(valores):
        x = valores.reshape(2, 2)
        py, pdist = probs.sum(axis=1), probs.sum(axis=0)
        media = np.sum(probs * x)
        y = x @ pdist - media
        d = py @ x - media
        total = np.sum(probs * (x-media)**2)
        inter = x - media - y[:, None] - d[None, :]
        partes = np.array([py @ y**2, pdist @ d**2, np.sum(probs * inter**2)])
        np.testing.assert_allclose(partes.sum(), total, rtol=1e-9)
        return 100 * partes / total
    fevd = pd.DataFrame({k: participaciones(v) for k, v in
                         (("Y", niveles), ("C", consumo_impacto), ("TB", niveles-consumo_impacto))},
                        index=["Ingreso", "Dispersión", "Interacción"]).T
    rng = np.random.default_rng(semilla)
    estado, masa = previo, inicial.copy()
    serie = np.empty((periodos+1000, 4))
    transiciones = comun.cumsum(axis=1)
    for t, u in enumerate(rng.random(len(serie))):
        estado = np.searchsorted(transiciones[estado], u)
        Y = niveles[estado]
        C = np.sum(masa * cons[:, estado])
        A = np.sum(masa * activos[:, None])
        A1 = np.sum(masa * ahorro[:, estado])
        if abs(A1 - ((1+r)*A + Y-C)) > 1e-9:
            raise ArithmeticError("No cierra la cuenta externa.")
        serie[t] = (Y, C, (Y-C)/Y, np.sum(masa * (ahorro[:, estado] <= activos[0]+1e-10)))
        masa = avanzar(masa, estado)
    Y, C, tb, limite = serie[1000:].T
    y, c, tb = [hpfilter(x, 1600)[0] for x in (100*np.log(Y), 100*np.log(C), 100*tb)]
    momentos = {"sd(Y), %": y.std(ddof=1), "sd(C)/sd(Y)": c.std()/y.std(),
                "sd(TB/Y), pp": tb.std(ddof=1), "corr(TB/Y,Y)": np.corrcoef(tb,y)[0,1],
                "hogares en el límite, %": 100*limite.mean()}
    diagnostico = {"error Euler/KKT ponderado": np.sum(conjunta * error),
                   "error máximo con masa > 1e-10": error[conjunta>1e-10].max(),
                   "masa en extremo superior": conjunta[-1].sum(),
                   "impacto C, ingreso bajo (% Y medio)": impacto_por_tipo[0],
                   "impacto C, ingreso alto (% Y medio)": impacto_por_tipo[1]}
    return irf, fevd, momentos, diagnostico


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--activos", type=int, default=280)
    p.add_argument("--tope", type=float, default=32.)
    p.add_argument("--periodos", type=int, default=20000)
    args = p.parse_args()
    print("Permanencia y amplitud de Y; permanencia individual y dispersión efectiva:", calibrar())
    irf, fevd, momentos, diagnostico = ejercicio(args.activos, args.tope, args.periodos)
    for nombre, tabla in irf.items():
        print(nombre, tabla.iloc[[0, 4, 8]].round(4), sep="\n")
    print("Varianza condicional a un trimestre (%)", fevd.round(4), sep="\n")
    print(pd.Series(momentos).round(5))
    print(pd.Series(diagnostico))

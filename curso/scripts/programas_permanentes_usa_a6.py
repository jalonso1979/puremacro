"""Dos transferencias permanentes en el Aiyagari estadounidense de un activo.

python -m scripts.programas_permanentes_usa_a6 --salida resultados.csv
La elegibilidad depende de la productividad actual; en el tipo fronterizo se
sortea antes de consumir, ahorrar y trabajar. T y tau equilibran un presupuesto
anual común en todos los regímenes. El bienestar usa la misma mu inicial con
los precios estacionarios propios de cada régimen mantenidos indefinidamente.
"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from puremacro.vfi import markov_stationary
from scipy.optimize import root
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve

from .aiyagari_empleo import loteria_trabajo, rama
from .aiyagari_usa_a6 import HORAS_DISPONIBLES, resolver_usa
from .transferencias_bienestar_a6 import distribucion_q1

FRACCION_PIB_BASE = 0.0032


def elegibilidad(P):
    pi = np.asarray(markov_stationary(P))
    return np.clip((0.2 - np.r_[0.0, np.cumsum(pi[:-1])]) / pi, 0, 1)


def estacionario(base, precios, piso, programa, v_inicial):
    r, tau, T = precios
    alpha, delta, beta, psi = (base[k] for k in ("alpha", "delta", "beta", "psi"))
    a, z, P = base["a"], np.exp(base["z"]), base["P"]
    kl = (alpha / (r + delta)) ** (1 / (1 - alpha))
    w = (1 - alpha) * kl**alpha
    q = elegibilidad(P) if programa else np.zeros_like(z)
    recursos = (1 + r) * a
    precio = 1 + tau
    v = np.zeros((len(a), len(z))) if v_inicial is None else v_inicial.copy()
    for _ in range(150):
        ev = beta * v @ P.T
        salida = [
            rama(a, recursos, ev[:, j], w * z[j], psi, precio, 0.0)
            for j in range(len(z))
        ]
        v0, ap0, n0 = map(np.column_stack, zip(*salida))
        v1, ap1, n1 = v0.copy(), ap0.copy(), n0.copy()
        for j in np.flatnonzero(q):
            v1[:, j], ap1[:, j], n1[:, j] = rama(
                a, recursos + T, ev[:, j], w * z[j], psi, precio, piso
            )
        p = q * (v1 > v0)
        vf = v0 + p * (v1 - v0)
        if np.max(abs(vf - v)) < 2e-10:
            break
        Q = loteria_trabajo(a, P, p, [ap0, ap1])
        c0 = (recursos[:, None] + w * z * n0 - ap0) / precio
        c1 = (recursos[:, None] + w * z * n1 + T - ap1) / precio
        f0 = -1 / c0 - psi * n0**3 / 3
        f1 = -1 / c1 - psi * n1**3 / 3
        v = spsolve(
            eye(Q.shape[0], format="csr") - beta * Q, ((1 - p) * f0 + p * f1).ravel()
        ).reshape(p.shape)
    else:
        raise RuntimeError("No converge la Bellman estacionaria")
    Q = loteria_trabajo(a, P, p, [ap0, ap1])
    QT = Q.T.tocsr()
    m = base["mu"].ravel().copy()
    for _ in range(20000):
        nueva = QT @ m
        if np.max(abs(nueva - m)) < 3e-14:
            break
        m = nueva
    else:
        raise RuntimeError("No converge la distribución")
    mu = nueva.reshape(v.shape)
    c0 = (recursos[:, None] + w * z * n0 - ap0) / precio
    c1 = (recursos[:, None] + w * z * n1 + T - ap1) / precio
    n = n0 + p * (n1 - n0)
    c = c0 + p * (c1 - c0)
    K = np.sum(mu * a[:, None])
    L = np.sum(mu * n * z)
    Y = K**alpha * L ** (1 - alpha)
    C = np.sum(mu * c)
    cobertura = np.sum(mu * p)
    flujos = (1 - p) * (-1 / c0 - psi * n0**3 / 3) + p * (-1 / c1 - psi * n1**3 / 3)
    error_bellman = np.max(abs(vf.ravel() - flujos.ravel() - beta * (Q @ vf.ravel())))
    error_hogar = max(
        np.max(abs(precio * c0 + ap0 - recursos[:, None] - w * z * n0)),
        np.max(abs(precio * c1 + ap1 - recursos[:, None] - w * z * n1 - T)),
    )
    return dict(
        K=K,
        L=L,
        Y=Y,
        C=C,
        H=np.sum(mu * n),
        r=r,
        w=w,
        tau=tau,
        T=T,
        cobertura=cobertura,
        gasto=T * cobertura,
        impuesto=tau * C,
        horas_piso=np.sum(mu * p * (abs(n1 - piso) < 1e-9)),
        mu=mu,
        v=vf,
        Q=Q,
        c=c,
        a=a,
        z=z,
        p=p,
        n=n,
        pi_elegibles=np.sum(mu * q),
        error_bellman=error_bellman,
        error_hogar=error_hogar,
        error_activos=K - kl * L,
        error_ahorro=np.sum(mu * (ap0 + p * (ap1 - ap0))) - K,
        error_bienes=Y - C - delta * K,
        error_salario=w - (1 - alpha) * Y / L,
        error_tasa=r + delta - alpha * Y / K,
        error_mu=np.max(abs(nueva - QT @ nueva)),
        masa_tope=mu[-1].sum(),
    )


def calcular(n_a, horas):
    referencia = resolver_usa()
    base = referencia if n_a == 1000 else resolver_usa(n_a=n_a)
    beta = base["beta"]
    programas = [("Sin programa", 0.0, False), ("Sin requisito", 0.0, True)]
    programas += [(f"Mínimo {h:g} horas", h / HORAS_DISPONIBLES, True) for h in horas]
    basico = None
    B = FRACCION_PIB_BASE * referencia["Y"]
    for nombre, piso, programa in programas:
        vprev = basico["v"] if basico is not None else None
        anterior = None

        def evaluar(x):
            nonlocal vprev, anterior
            r = x[0]
            tau, T = x[1:] if programa else (0.0, 0.0)
            e = estacionario(base, (r, tau, T), piso, programa, vprev)
            vprev = e["v"]
            anterior = e
            if programa:
                return np.array(
                    [
                        e["error_activos"] / base["K"],
                        (e["gasto"] - B) / B,
                        (e["impuesto"] - B) / B,
                    ]
                )
            return np.array([e["error_activos"] / base["K"]])

        inicio = (
            [base["r"], B / np.sum(base["mu"] * base["c"]), B / 0.2]
            if programa
            else [base["r"]]
        )
        opt = root(evaluar, inicio, tol=1e-10)
        err = evaluar(opt.x)
        s = anterior
        checks = np.r_[
            err,
            s["error_ahorro"],
            s["error_bienes"],
            s["error_salario"],
            s["error_tasa"],
            s["error_mu"],
            s["error_hogar"],
            s["error_bellman"],
            s["mu"].sum() - 1,
            s["masa_tope"],
            s["pi_elegibles"] - (0.20 if programa else 0.0),
        ]
        if not opt.success or not np.isfinite(checks).all() or max(abs(checks)) > 2e-7:
            raise RuntimeError(
                f"Mercados, distribución o techo en {nombre}: {opt.message}, {checks}"
            )
        if basico is None:
            basico = s
            peso = basico["mu"]
            q1 = distribucion_q1(basico)
            D = spsolve(
                eye(s["Q"].shape[0], format="csr") - beta * s["Q"], (1 / s["c"]).ravel()
            ).reshape(peso.shape)
        dv = s["v"] - basico["v"]

        def cev(grupo):
            ganancia = np.sum(grupo * dv)
            return 100 * ganancia / (np.sum(grupo * D) - ganancia)

        fila = {
            k: s[k]
            for k in (
                "K",
                "L",
                "Y",
                "C",
                "H",
                "r",
                "w",
                "tau",
                "T",
                "cobertura",
                "gasto",
                "impuesto",
                "horas_piso",
                "pi_elegibles",
                "error_activos",
                "error_ahorro",
                "error_bienes",
                "error_salario",
                "error_tasa",
                "error_mu",
                "error_hogar",
                "error_bellman",
                "masa_tope",
            )
        }
        # Comparación ex ante al extraer un hogar al azar en cada distribución invariante.
        ganancia_estacionaria = np.sum(s["mu"] * s["v"]) - np.sum(peso * basico["v"])
        cev_estacionario = (
            100 * ganancia_estacionaria / (np.sum(peso * D) - ganancia_estacionaria)
        )
        fila.update(
            programa=nombre,
            convergencia=opt.success,
            evaluaciones=opt.nfev,
            residuo_normalizado_max=np.max(abs(err)),
            porcentaje_gasto_quintil_inferior=(
                100 * np.sum(s["mu"] * distribucion_q1(s) * s["p"]) / s["cobertura"]
                if programa
                else 0.0
            ),
            cev_estacionario_pct=cev_estacionario,
            gasto_sobre_Y_base=B / referencia["Y"] if programa else 0.0,
            proporc_elegibles_cumplian_en_base=np.sum(
                peso * elegibilidad(base["P"]) * (basico["n"] >= piso)
            )
            / 0.2,
            n_a=n_a,
            horas_semanales=80 * s["H"],
            cev_pct=cev(peso),
            cev_q1_pct=cev(peso * q1),
            cev_q2q5_pct=cev(peso * (1 - q1)),
            error_fiscal=s["impuesto"] - s["gasto"],
        )
        for k in ("K", "C", "L", "H", "Y"):
            fila[f"cambio_{k}_pct"] = 100 * (s[k] / basico[k] - 1)
        print(
            nombre,
            {
                k: round(fila[k], 8)
                for k in (
                    "K",
                    "C",
                    "horas_semanales",
                    "tau",
                    "T",
                    "cobertura",
                    "cev_pct",
                    "cev_q1_pct",
                )
            },
            flush=True,
        )
        yield fila


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--activos", type=int, default=1000)
    p.add_argument("--pisos", type=float, nargs="+", default=[20.0, 40.0])
    p.add_argument("--salida", type=Path)
    args = p.parse_args()
    if args.activos < 20 or any(not 0 < h <= 80 for h in args.pisos):
        p.error("Revisar nodos y jornadas")
    tabla = pd.DataFrame(calcular(args.activos, args.pisos))
    if args.salida:
        tabla.to_csv(args.salida, index=False)

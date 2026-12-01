"""Comprobaciones independientes de las economías de un activo de la unidad A6.

Desde MAV: python -m scripts.comprobar_equilibrio_a6 [--empleo]
Las políticas, distribuciones y precios proceden de los solucionadores de clase.
Aquí se reconstruyen las condiciones de equilibrio a partir de esos objetos.
"""

from argparse import ArgumentParser

import numpy as np
from puremacro.vfi import lottery_push

from .aiyagari_horas import resolver
from .aiyagari_transicion import transicion

ALPHA, DELTA, BETA = 0.36, 0.08, 0.96


def revisar(titulo, errores, tolerancia=1e-8):
    print(titulo)
    for nombre, valores in errores.items():
        maximo = np.max(np.abs(valores))
        print(f"  {nombre}: {maximo:.4g}")
        if not np.isfinite(maximo) or maximo > tolerancia:
            raise RuntimeError(f"{nombre} excede {tolerancia:g}")


def factores(K, L, Z, r, w, alpha=ALPHA, delta=DELTA):
    Y = Z * K**alpha * L ** (1 - alpha)
    return {"salario": w - (1 - alpha) * Y / L, "tasa": r - (alpha * Y / K - delta)}


def estacionario(s):
    alpha, delta, beta, psi, frisch, flexible = (
        s[k] for k in ("alpha", "delta", "beta", "psi", "frisch", "flexible")
    )
    a, mu, P, c, n, ap = (s[k] for k in ("a", "mu", "P", "c", "n", "ap"))
    K, L, r, w = (s[k] for k in ("K", "L", "r", "w"))
    z = np.exp(s["z"])
    A = np.sum(mu * ap)
    errores = {
        **factores(K, L, 1.0, r, w, alpha, delta),
        "patrimonio": K - np.sum(mu * a[:, None]),
        "ahorro": A - K,
        "trabajo efectivo": L - np.sum(mu * n * z),
        "presupuesto individual": c + ap - (1 + r) * a[:, None] - w * z * n,
        "invariancia": mu - lottery_push(mu, ap, a, P),
        "bienes": K**alpha * L ** (1 - alpha) + (1 - delta) * K - A - np.sum(mu * c),
    }
    if flexible:
        horas = np.minimum(1.0, (w * z / (psi * c**2)) ** frisch)
        errores["elección de jornada"] = n - horas
    revisar("Estacionario", errores)
    # Interpolamos utilidad marginal de mañana y medimos el error de Euler en
    # unidades de consumo relativo. En los dos límites sólo cuenta la violación
    # de la desigualdad correspondiente.
    futuro = c**-2 @ P.T
    esperado = np.column_stack(
        [np.interp(ap[:, j], a, col) for j, col in enumerate(futuro.T)]
    )
    error = 1 - (beta * (1 + r) * c**2 * esperado) ** -0.5
    error = np.where(ap == a[0], np.maximum(error, 0), error)
    error = np.where(ap == a[-1], np.minimum(error, 0), error)
    revisar(
        "Euler (error relativo medio ponderado)",
        {"consumo": np.sum(mu * abs(error))},
        5e-4,
    )
    return s


def transitorio(s, T):
    alpha, delta = s["alpha"], s["delta"]
    Z = 1 + 0.01 * 0.85 ** np.arange(T)
    d = transicion(s, T=T, guardar_distribucion=True)
    K, L, r, w, C = (d[k] for k in ("K", "L", "r", "w", "C"))
    mu = d["mu"]
    Kmu = (mu * s["a"][None, :, None]).sum(axis=(1, 2))
    ahorro = np.r_[Kmu[1:], d["K_fin"]]
    errores = {
        **factores(Kmu, L, Z, r, w, alpha, delta),
        "capital inicial": Kmu[0] - s["K"],
        "capital de la distribución": K - Kmu,
        "masa": mu.sum(axis=(1, 2)) - 1,
        "bienes": Z * Kmu**alpha * L ** (1 - alpha) + (1 - delta) * Kmu - C - ahorro,
    }
    revisar(f"Choque agregado de PTF, {T} años", errores)
    return d


def participacion(usa=False):
    from .aiyagari_empleo import (
        BIEN_DOMESTICO,
        EMPLEO_SCF,
        HORAS_SCF,
        calibrar,
        estacionario as economia_laboral,
    )

    alpha, delta, b = ALPHA, DELTA, BIEN_DOMESTICO
    if usa:
        import json
        from .participacion_programas_usa_a6 import DATOS

        cfg = json.loads(DATOS.read_text())["referencia"]
        alpha, delta, b = cfg["alpha"], cfg["delta"], cfg["casa"]
        s = economia_laboral(
            cfg["r"],
            cfg["F"],
            cfg["nodos_activos"],
            n_z=cfg["nodos_z"],
            casa=b,
            **{k: cfg[k] for k in ("beta", "alpha", "delta", "psi", "rho", "sigma")},
            rouwenhorst_normalizado=True,
            iterar_politica=True,
        )
    else:
        s = calibrar()
    K, L, C, mu, p = (s[k] for k in ("K", "L", "C", "mu", "p"))
    domestico = b * np.sum(mu * (1 - p))
    errores = {
        **factores(K, L, 1.0, s["r"], s["w"], alpha, delta),
        "patrimonio": K - np.sum(mu * s["a"][:, None]),
        "trabajo": L - np.sum(mu * p * s["horas_trabajo"] * s["z"]),
        "empleo": np.sum(mu * p) - EMPLEO_SCF,
        "producción doméstica": domestico - s["produccion_domestica"],
        "bienes": K**alpha * L ** (1 - alpha) + domestico - C - delta * K,
        "masa": mu.sum() - 1,
    }
    if usa:
        errores["horas semanales por ocupado"] = (
            80 * np.sum(mu * s["n"]) / s["empleo"] - HORAS_SCF
        )
    revisar("Participación y jornada", errores)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--empleo", action="store_true", help="incluir calibración de participación"
    )
    parser.add_argument(
        "--usa", action="store_true", help="revisar la calibración estadounidense"
    )
    args = parser.parse_args()
    if args.usa:
        from .aiyagari_usa_a6 import resolver_usa

        base = estacionario(resolver_usa())
    else:
        base = estacionario(resolver())
    corta, larga = (transitorio(base, T) for T in (100, 150))
    revisar(
        "Primeros 20 años al ampliar el horizonte",
        {k: corta[k][:20] - larga[k][:20] for k in ("K", "L", "C", "r", "w")},
    )
    if args.empleo:
        participacion(usa=args.usa)

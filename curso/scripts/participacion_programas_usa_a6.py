"""Transferencias permanentes con elección anual de empleo y jornada en EE. UU.

python -m scripts.participacion_programas_usa_a6 --activos 600 --estados 25 --salida archivo.csv
Cada régimen equilibra mercados y fisco. La producción doméstica se consume
en el hogar y está exenta del impuesto a las compras. El costo de trabajar y
el sorteo de elegibilidad se observan antes de elegir. Se admite trabajar sin
cobrar el pago condicionado. Las dos medidas de bienestar están en porcentaje.
La malla de 350 activos y 15 productividades cumple el presupuesto con los
programas de cero y 20 horas. Con 40 horas queda un residuo fiscal relativo de
4.6e-4 en esa malla. Las mallas 600×25, 480×25 y 330×35 cierran los tres.
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import pandas as pd
from puremacro import vfi
from scipy.optimize import root

from .aiyagari_empleo import alternativas
from .programas_permanentes_usa_a6 import elegibilidad, FRACCION_PIB_BASE
from .aiyagari_usa_a6 import resolver_usa

DATOS = (
    Path(__file__).resolve().parents[1]
    / "notebooks/data_curso/a6_empleo_participacion_usa.json"
)


def economias(z, P, a, v, precios, config, piso, oferta):
    r, tau, T = precios
    psi, F, beta, b = (config[k] for k in ("psi", "F", "beta", "casa"))
    alpha, delta = config["alpha"], config["delta"]
    kl = (alpha / (r + delta)) ** (1 / (1 - alpha))
    w = (1 - alpha) * kl**alpha
    Pcons = 1 + tau
    dinero = (1 + r) * a
    q = elegibilidad(P) if oferta else np.zeros(len(z))
    Z = len(z)
    indices = np.arange(Z)

    def obtener(v):
        ev = beta * v @ P.T
        prob = np.zeros((4, len(a), Z))
        aps = np.empty_like(prob)
        c = np.empty_like(prob)
        n = np.empty_like(prob)
        aceptacion = np.zeros_like(v)
        gastos = np.zeros_like(v)
        error_presupuesto = 0.0
        values = np.zeros_like(v)
        flujo = np.zeros_like(v)
        for j in range(Z):
            casa = alternativas(a, dinero, ev[:, j], 0.0, psi, Pcons, 0.0, b)
            work = alternativas(a, dinero, ev[:, j], w * z[j], psi, Pcons, 0.0, 0.0)
            for h, prob_elig in enumerate((1 - q[j], q[j])):
                hogar, trabajo = casa, work
                branch = 2 * h
                cobra = np.zeros(len(a), dtype=bool)
                if h and prob_elig:
                    trabajo_oferta = alternativas(
                        a, dinero + T, ev[:, j], w * z[j], psi, Pcons, piso, 0.0
                    )
                    cobra = trabajo_oferta[0] >= work[0]
                    trabajo = tuple(
                        np.where(cobra, x, y) for x, y in zip(trabajo_oferta, work)
                    )
                    if piso == 0:
                        hogar = alternativas(
                            a, dinero + T, ev[:, j], 0.0, psi, Pcons, 0.0, b
                        )
                d = np.maximum(trabajo[0] - hogar[0], 0.0)
                p = -np.expm1(-d / F)
                fixed = F * p - d * np.exp(-d / F)
                prob[branch, :, j] = prob_elig * (1 - p)
                prob[branch + 1, :, j] = prob_elig * p
                for branch_id, plan in ((branch, hogar), (branch + 1, trabajo)):
                    _, aps[branch_id, :, j], n[branch_id, :, j], c[branch_id, :, j] = (
                        plan
                    )
                if prob_elig:
                    derecho = h and oferta
                    recibo_casa = T if derecho and piso == 0 else 0.0
                    recibo_trabajo = T * cobra if derecho else 0.0
                    err0 = Pcons * (hogar[3] - b) + hogar[1] - dinero - recibo_casa
                    err1 = (
                        Pcons * trabajo[3]
                        + trabajo[1]
                        - dinero
                        - w * z[j] * trabajo[2]
                        - recibo_trabajo
                    )
                    error_presupuesto = max(
                        error_presupuesto, np.max(abs(err0)), np.max(abs(err1))
                    )
                values[:, j] += prob_elig * (hogar[0] + d - F * p)
                flujo[:, j] += prob_elig * (
                    (1 - p) * (-1 / hogar[3])
                    + p * (-1 / trabajo[3] - psi * trabajo[2] ** 3 / 3)
                    - fixed
                )
                if h and prob_elig:
                    aceptacion[:, j] = q[j] * (
                        p * cobra + ((1 - p) if piso == 0 else 0.0)
                    )
                    if piso:
                        gastos[:, j] = (
                            q[j] * p * cobra * (abs(trabajo[2] - piso) < 1e-10)
                        )
        lo = np.searchsorted(a, aps, side="right").clip(1, len(a) - 1) - 1
        t = (aps - a[lo]) / (a[lo + 1] - a[lo])
        return (
            values,
            flujo,
            prob,
            aps,
            n,
            c,
            aceptacion,
            gastos,
            lo,
            t,
            error_presupuesto,
        )

    def espera(v, prob, lo, t):
        vf = v @ P.T
        return np.sum(
            prob * ((1 - t) * vf[lo, indices] + t * vf[lo + 1, indices]), axis=0
        )

    for _ in range(125):
        actual, flujo, prob, aps, n, c, claim, piso_activo, lo, t, error_presupuesto = (
            obtener(v)
        )
        resid_bellman = np.max(abs(actual - v))
        if resid_bellman < 2e-10:
            break
        for _ in range(40):
            nuevo = flujo + beta * espera(v, prob, lo, t)
            diff = nuevo - v
            v = nuevo
        v = v + beta * (diff.min() + diff.max()) / (2 * (1 - beta))
    else:
        raise RuntimeError("No converge Bellman")

    def siguiente(mu):
        m = np.zeros_like(mu)
        for i in range(4):
            for ind, weight in ((lo[i], 1 - t[i]), (lo[i] + 1, t[i])):
                idx = (ind * Z + indices).ravel()
                m += np.bincount(
                    idx, (mu * prob[i] * weight).ravel(), minlength=mu.size
                ).reshape(mu.shape)
        return m @ P

    mu = np.full_like(v, 1 / v.size)
    for _ in range(10000):
        nuevo = siguiente(mu)
        if np.max(abs(nuevo - mu)) < 5e-14:
            break
        mu = nuevo
    else:
        raise RuntimeError("No converge la distribución")
    K = (mu * a[:, None]).sum()
    weights = mu * prob
    H = (weights * n).sum()
    L = (weights * n * z).sum()
    E = weights[[1, 3]].sum()
    C = (weights * c).sum()
    Y = K**alpha * L ** (1 - alpha)
    home = b * (1 - E)
    Cmerc = C - home
    A = (weights * aps).sum()
    cobra = (mu * claim).sum()
    minimo_compras_casa = (c[::2] - b).min()
    if (
        min(c.min(), Cmerc) <= 0
        or minimo_compras_casa < -1e-10
        or abs(mu.sum() - 1) > 1e-8
    ):
        raise RuntimeError("Inviabilidad de consumo o masa")
    return dict(
        v=v,
        mu=mu,
        annual_marginal=(weights / c).sum(),
        flujos=(mu * flujo).sum(),
        r=r,
        w=w,
        tau=tau,
        T=T,
        empleo=E,
        horas_cond=80 * H / E,
        horas_por_adulto=80 * H,
        K=K,
        L=L,
        Y=Y,
        C=C,
        Cmerc=Cmerc,
        casa_total=home,
        cobran=cobra,
        gasto=T * cobra,
        impuesto=tau * Cmerc,
        piso_vinculante=(mu * piso_activo).sum(),
        exceso_K=K - kl * L,
        bienes=Y + home - C - delta * K,
        ahorro=A - K,
        distribucion=np.max(abs(nuevo - mu)),
        bellman=resid_bellman,
        masa_tope=mu[-1].sum(),
        w_error=w - (1 - alpha) * Y / L,
        r_error=r + delta - alpha * Y / K,
        error_presupuesto_hogar=error_presupuesto,
        minimo_compras_casa=minimo_compras_casa,
        error_valor_estacionario=abs(np.sum(mu * v) - (mu * flujo).sum() / (1 - beta)),
    )


def calcular(config, presupuesto, pisos):
    n_a, n_z = config["nodos_activos"], config["nodos_z"]
    z, P = vfi.rouwenhorst(n_z, config["rho"], config["sigma"])
    z = np.exp(np.asarray(z))
    P = np.asarray(P)
    z /= z @ np.asarray(vfi.markov_stationary(P))
    a = 100 * np.linspace(0, 1, n_a) ** 3
    beta = config["beta"]
    filas = []
    inicial = None
    for horas in [None, *pisos]:
        oferta = horas is not None
        piso = (horas or 0.0) / 80
        previo = inicial["v"] if inicial is not None else np.zeros((n_a, n_z))
        actual = None

        def residuos(x):
            nonlocal previo, actual
            r = x[0]
            tau, T = (x[1], x[2]) if oferta else (0.0, 0.0)
            actual = economias(z, P, a, previo, (r, tau, T), config, piso, oferta)
            previo = actual["v"]
            eq = [actual["exceso_K"] / config["K"]]
            if oferta:
                eq.extend(
                    [
                        (actual["impuesto"] - presupuesto) / presupuesto,
                        (actual["gasto"] - presupuesto) / presupuesto,
                    ]
                )
            return np.asarray(eq)

        x0 = [config["r"]]
        if oferta:
            x0 += [
                presupuesto / (config["C"] - config["produccion_domestica"]),
                presupuesto / (0.2 if piso == 0 else 0.14),
            ]
        sol = root(residuos, x0, tol=1e-9, options={"eps": 1.0e-10})
        err = residuos(sol.x)
        if max(abs(err)) > 3e-7:
            raise RuntimeError(f"Mercados sin cerrar, horas {horas}: {err}")
        s = actual
        if not oferta:
            inicial = s
        error = max(
            abs(s[k])
            for k in (
                "exceso_K",
                "bienes",
                "ahorro",
                "distribucion",
                "bellman",
                "w_error",
                "r_error",
                "masa_tope",
                "error_presupuesto_hogar",
                "error_valor_estacionario",
            )
        )
        if error > 1e-7:
            raise RuntimeError(f"Error de equilibrio: {error}")
        base_val = np.sum(inicial["mu"] * inicial["v"])
        A0 = inicial["annual_marginal"] / (1 - beta)

        def equivalent(d):
            return 100 * d / (A0 - d)

        cev_comun = equivalent(np.sum(inicial["mu"] * (s["v"] - inicial["v"])))
        cev_ee = equivalent(np.sum(s["mu"] * s["v"]) - base_val)
        row = dict(
            regimen=(
                "Sin programa"
                if not oferta
                else ("Sin requisito" if horas == 0 else f"{horas:g} horas")
            ),
            nodos_activos=n_a,
            nodos_z=n_z,
            fraccion_ingreso_casa=config["fraccion_ingreso_casa"],
            bienestar_inicial_comun_pct=cev_comun,
            bienestar_estacionario_pct=cev_ee,
            B_comun=presupuesto,
            **{
                k: v
                for k, v in s.items()
                if k not in ("mu", "v", "flujos", "annual_marginal")
            },
        )
        filas.append(row)
        print(
            row["regimen"],
            n_a,
            n_z,
            "CEV",
            cev_comun,
            cev_ee,
            "empleo",
            s["empleo"],
            "cobertura",
            s["cobran"],
            "residuo",
            error,
            flush=True,
        )
    return filas


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--activos", type=int, default=600)
    p.add_argument("--estados", type=int, default=25)
    p.add_argument(
        "--fraccion-casa",
        type=float,
        default=0.25,
        help="escala de producción doméstica de la calibración elegida",
    )
    p.add_argument("--horas", type=float, nargs="+", default=[0.0, 20.0, 40.0])
    p.add_argument("--salida", type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads(DATOS.read_text())
    matches = [
        s
        for s in [cfg["referencia"], *cfg.get("sensibilidad", [])]
        if (s["nodos_activos"], s["nodos_z"]) == (a.activos, a.estados)
        and abs(s["fraccion_ingreso_casa"] - a.fraccion_casa) < 1e-10
    ]
    if len(matches) != 1:
        p.error("Se requiere una de las mallas verificadas de la calibración.")
    if min(a.horas) < 0 or max(a.horas) > 80:
        p.error("Horas fuera de [0,80].")
    B = FRACCION_PIB_BASE * resolver_usa()["Y"]
    pd.DataFrame(calcular(matches[0], B, a.horas)).to_csv(a.salida, index=False)

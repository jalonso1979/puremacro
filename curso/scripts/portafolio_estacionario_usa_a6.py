"""Dos activos en EE.UU., con transferencias permanentes e impuesto al consumo.

Desde MAV: python -m scripts.portafolio_estacionario_usa_a6 --estados /tmp/a6_usa
Para variar el diferencial o la probabilidad de acceso, use --spread o
--parametros (JSON con los parámetros modificados), --solo-base y --salida.
Cada régimen tiene sus propios precios, decisiones, distribución invariante y
presupuesto equilibrado. Se calcula el bienestar tanto en la distribución
propia de cada régimen como en los estados iniciales de la economía sin transferencia.
"""

import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from math import comb
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import brentq, least_squares

from .portafolio_ge_a6 import Malla, decidir, fraccion_quintil

DATOS = Path(__file__).resolve().parents[1] / "notebooks" / "data_curso"


@dataclass(frozen=True)
class Calibracion:
    beta: float
    psi: float
    alpha: float
    delta: float
    rho: float
    sigma: float
    acceso: float
    objetivo_liquido: float
    presupuesto: float

    @classmethod
    def desde_datos(cls, directorio=DATOS):
        """Toma la calibración común y el gasto de un activo, y la meta financiera de la SCF."""
        with (directorio / "a6_aiyagari_usa.csv").open(
            newline="", encoding="utf-8"
        ) as archivo:
            [base] = list(csv.DictReader(archivo))
        if (
            base["metodo"].lower() != "rouwenhorst"
            or int(base["n_z"]) != 7
            or base["productividad_media_uno"].lower() != "true"
            or float(base["horas_disponibles"]) != 80
        ):
            raise ValueError(
                "Revise la discretización y las unidades de ambos modelos antes de compararlos."
            )
        liquidez = json.loads(
            (directorio / "a6_usa_liquidez_scf.json").read_text(encoding="utf-8")
        )
        comunes = {
            nombre: float(base[nombre])
            for nombre in ("beta", "psi", "alpha", "delta", "rho", "sigma")
        }
        return cls(
            **comunes,
            acceso=0.25,
            objetivo_liquido=liquidez["estimaciones"]["fraccion_liquida_no_negativa"],
            presupuesto=float(base["B_programas"]),
        )


def malla(nb, nk, p, nz=7, bmax=12.0, kmax=35.0):
    persist = (1 + p.rho) / 2
    P = np.array([[persist, 1 - persist], [1 - persist, persist]])
    for n in range(3, nz + 1):
        nueva = np.zeros((n, n))
        nueva[:-1, :-1] += persist * P
        nueva[:-1, 1:] += (1 - persist) * P
        nueva[1:, :-1] += (1 - persist) * P
        nueva[1:, 1:] += persist * P
        nueva[1:-1] /= 2
        P = nueva
    prob = np.array([comb(nz - 1, i) * 0.5 ** (nz - 1) for i in range(nz)])
    escala = p.sigma * np.sqrt((nz - 1) / (1 - p.rho**2))
    z = np.exp(np.linspace(-escala, escala, nz))
    z /= prob @ z
    b = bmax * np.linspace(0, 1, nb) ** 2
    k = kmax * np.linspace(0, 1, nk) ** 2
    bb, kk = np.meshgrid(b, k, indexing="ij")
    bb, kk = bb.ravel(), kk.ravel()
    a = bb + kk
    return Malla(b, k, z, P, bb, kk, a, np.argsort(a)), prob


def elegibilidad(prob):
    return np.clip((0.2 - (prob.cumsum() - prob)) / prob, 0.0, 1.0)


@njit
def elegir(g, v, r, w, tau, pago, piso, beta, psi, spread, acceso, q):
    base = decidir(g, v, r, w, tau, 0.0, False, beta, psi, spread, 0.0)
    V, L, H, X, C, N = base
    E = np.zeros((4, V.shape[1], V.shape[2]))
    lo = np.empty(E.shape, np.int32)
    hi = np.empty(E.shape, np.int32)
    f = np.empty_like(E)
    c = np.empty_like(E)
    n = np.empty_like(E)
    pesos = np.empty((4, V.shape[2]))
    toma = np.zeros_like(E)
    for d in range(4):
        ac = d % 2
        pesos[d] = (acceso if ac else 1 - acceso) * (q if d >= 2 else 1 - q)
        E[d], lo[d], hi[d], f[d], c[d], n[d] = V[ac], L[ac], H[ac], X[ac], C[ac], N[ac]
    if pago > 0:
        subv = decidir(g, v, r, w, tau, pago, False, beta, psi, spread, piso)
        for ac in range(2):
            d = 2 + ac
            for i in range(V.shape[1]):
                for j in range(V.shape[2]):
                    if q[j] > 0 and subv[0][ac, i, j] >= V[ac, i, j]:
                        E[d, i, j] = subv[0][ac, i, j]
                        lo[d, i, j] = subv[1][ac, i, j]
                        hi[d, i, j] = subv[2][ac, i, j]
                        f[d, i, j] = subv[3][ac, i, j]
                        c[d, i, j] = subv[4][ac, i, j]
                        n[d, i, j] = subv[5][ac, i, j]
                        toma[d, i, j] = 1.0
    valor = E[0] * pesos[0] + E[1] * pesos[1] + E[2] * pesos[2] + E[3] * pesos[3]
    return valor, lo, hi, f, c, n, toma, pesos


@njit
def media_ramas(datos, pesos):
    return (
        datos[0] * pesos[0]
        + datos[1] * pesos[1]
        + datos[2] * pesos[2]
        + datos[3] * pesos[3]
    )


@njit
def valorar(P, pol, v, flujo, beta, iters):
    _, lo, hi, f, _, _, _, pesos = pol
    for t in range(iters):
        ev = v @ P.T
        sig = flujo.copy()
        for j in range(4):
            for z in range(P.shape[0]):
                prob = beta * pesos[j, z]
                if prob:
                    for i in range(v.shape[0]):
                        sig[i, z] += prob * (
                            (1 - f[j, i, z]) * ev[lo[j, i, z], z]
                            + f[j, i, z] * ev[hi[j, i, z], z]
                        )
        v = sig
    return v


@njit
def avanzar(P, mu, pol):
    _, lo, hi, f, _, _, _, pesos = pol
    out = np.zeros_like(mu)
    for j in range(4):
        for z in range(P.shape[0]):
            pr = pesos[j, z]
            if pr:
                for i in range(mu.shape[0]):
                    masa = mu[i, z] * pr
                    out[lo[j, i, z], z] += masa * (1 - f[j, i, z])
                    out[hi[j, i, z], z] += masa * f[j, i, z]
    return out @ P


def economia(g, p, q, r, spread, tau, pago, piso, v, mu):
    kl = (p.alpha / (r + p.delta)) ** (1 / (1 - p.alpha))
    w = (1 - p.alpha) * kl**p.alpha
    for j in range(135):
        pol = elegir(g, v, r, w, tau, pago, piso, p.beta, p.psi, spread, p.acceso, q)
        err_v = np.max(abs(pol[0] - v))
        if err_v < 2e-10:
            break
        flujo = media_ramas(-1 / pol[4] - p.psi * pol[5] ** 3 / 3, pol[7])
        v = valorar(g.P, pol, v, flujo, p.beta, 75)
    else:
        raise RuntimeError(f"Bellman {err_v:.3g}")
    for j in range(30000):
        sig = avanzar(g.P, mu, pol)
        err_mu = abs(sig - mu).sum()
        if err_mu < 3e-13:
            break
        mu = sig
    else:
        raise RuntimeError(f"Distribución {err_mu:.3g}")
    c = media_ramas(pol[4], pol[7])
    n = media_ramas(pol[5], pol[7])
    toma = media_ramas(pol[6], pol[7])
    C, H, L = (np.sum(mu * x) for x in (c, n, n * g.z))
    b, k = (np.sum(mu * x[:, None]) for x in (g.liquido, g.iliquido))
    K = b + k
    Y = K**p.alpha * L ** (1 - p.alpha)
    masa_cobro = np.sum(mu * toma)
    out = dict(
        r=r,
        w=w,
        tau=tau,
        pago=pago,
        spread=spread,
        umbral_horas=80 * piso,
        C=C,
        H=H,
        horas_semana=80 * H,
        L=L,
        Y=Y,
        K=K,
        b=b,
        k=k,
        capital_producto=K / Y,
        fraccion_liquida=b / K,
        masa_cobro=masa_cobro,
        gasto=pago * masa_cobro,
        costo_liquidez=spread * b,
        residuo_K_L=np.log(K / L / kl),
        residuo_bienes=Y - p.delta * K - C - spread * b,
        residuo_gobierno=tau * C - pago * masa_cobro,
        error_bellman=err_v,
        distancia_estacionaria=err_mu,
        masa_bordes=[mu[g.liquido == g.b[-1]].sum(), mu[g.iliquido == g.k[-1]].sum()],
    )
    return out, v, mu, pol


def equilibrio(
    g,
    p,
    q,
    piso,
    origen=None,
    spread_fijo=0.00063,
    reportar=False,
    intervalo_r=(0.075, 0.089),
):
    """Ajusta el rendimiento en la base y además el IVA y pago en cada programa."""
    base = origen is None
    if base:
        v = np.full((g.total.size, g.z.size), -25.0)
        mu = np.full_like(v, 1 / v.size)
    else:
        base_mom, v, mu, _ = origen
        x0 = np.array(
            [base_mom["r"], p.presupuesto / base_mom["C"], p.presupuesto / 0.2]
        )
        spread_fijo = base_mom["spread"]

    def calcular(x):
        nonlocal v, mu
        if base:
            r = x[0]
            spread = spread_fijo
            tau = pago = 0.0
        else:
            r, tau, pago = x
            spread = spread_fijo
        res = economia(g, p, q, r, spread, tau, pago, piso, v, mu)
        datos, v, mu, _ = res
        # Incorporar trabajo y ahorro de los hogares en el mercado de capital.
        err = [datos["residuo_K_L"]]
        if not base:
            err.extend(
                [
                    (tau * datos["C"] - p.presupuesto) / p.presupuesto,
                    (datos["gasto"] - p.presupuesto) / p.presupuesto,
                ]
            )
        if reportar:
            print("evaluación", np.round(x, 8), np.round(err, 8), flush=True)
        return np.asarray(err), res

    if base:
        rr = brentq(lambda rt: calcular([rt])[0][0], *intervalo_r, xtol=1e-13)
        errors, res = calcular([rr])
        if abs(errors[0]) > 2e-6:
            raise RuntimeError(f"Mercado de capital: {errors} a r={rr}")
        return res

    adj = least_squares(
        lambda x: calcular(x)[0],
        x0,
        bounds=(np.zeros(len(x0)) + 1e-7, np.full(len(x0), 0.23)),
        x_scale=np.maximum(np.abs(x0), 0.001),
        diff_step=1e-5,
        ftol=1e-12,
        xtol=1e-11,
        gtol=1e-11,
        max_nfev=80,
    )
    errors, resultado = calcular(adj.x)
    if np.max(abs(errors)) > 2e-5 or abs(resultado[0]["residuo_bienes"]) > 3e-6:
        raise RuntimeError(f"No converge {piso=}: {adj.x} {errors}")
    return resultado


def diagnostico(g, p, base, eq):
    d0, v0, mu0, pol0 = base
    d, v, mu, pol = eq
    ann = valorar(
        g.P,
        pol0,
        np.full_like(v0, 30.0),
        media_ramas(1 / pol0[4], pol0[7]),
        p.beta,
        1200,
    )
    ganancia_invariante = np.sum(mu * v) - np.sum(mu0 * v0)
    d["cev_estacionario_pct"] = (
        100 * ganancia_invariante / (np.sum(mu0 * ann) - ganancia_invariante)
    )
    d["utilidad_anual_invariante"] = np.sum(
        mu * media_ramas(-1 / pol[4] - p.psi * pol[5] ** 3 / 3, pol[7])
    )
    prob = np.linalg.lstsq(
        np.vstack([g.P.T - np.eye(len(g.z)), np.ones(len(g.z))]),
        np.r_[np.zeros(len(g.z)), 1.0],
        rcond=None,
    )[0]
    q = elegibilidad(prob)
    d["masa_elegible"] = np.sum(mu * q)
    d["fraccion_elegible_cumple_piso_en_base"] = (
        np.sum(mu0 * q * media_ramas(pol0[5] >= d["umbral_horas"] / 80, pol0[7])) / 0.2
    )
    d["ingreso_laboral_medio"] = d["w"] * d["L"]
    q1 = fraccion_quintil(g, mu0)
    pocas = g.liquido <= d0["w"] * d0["L"] / 24
    rico = g.iliquido >= d0["w"] * d0["L"] / 12
    c0 = media_ramas(pol0[4], pol0[7])
    c = media_ramas(pol[4], pol[7])
    grupos = {}
    for nom, frac in [
        ("Todos", 1.0),
        ("Q1_patrimonio", q1),
        ("Q2_Q5_patrimonio", 1 - q1),
        ("ricos_al_dia", (pocas & rico)[:, None]),
        ("pobres_al_dia", (pocas & ~rico)[:, None]),
        ("con_liquidez", (~pocas)[:, None]),
    ]:
        masa = mu0 * frac
        gan = np.sum(masa * (v - v0))
        grupos[nom] = dict(
            fraccion=masa.sum(),
            cev_por_ciento=100 * gan / (np.sum(masa * ann) - gan),
            cambio_consumo_estados_comunes_pct=100
            * (np.sum(masa * c) / np.sum(masa * c0) - 1),
        )
    d["grupos_base_comun"] = grupos
    d["promedios_invariantes_vs_base_pct"] = {
        key: 100 * (d[key] / d0[key] - 1)
        for key in ("C", "H", "L", "Y", "K", "b", "k", "w")
    }
    d["Q1_riqueza_propia_media_consumo"] = (
        np.sum(mu * fraccion_quintil(g, mu) * c) / 0.2
    )


def ejecutar(
    p,
    nb,
    nk,
    *,
    spread_fijo=0.00063,
    reportar=False,
    estados=None,
    solo_base=False,
    intervalo_r=(0.075, 0.089),
):
    g, prob = malla(nb, nk, p)
    q = elegibilidad(prob)
    base = equilibrio(
        g,
        p,
        q,
        0.0,
        spread_fijo=spread_fijo,
        reportar=reportar,
        intervalo_r=intervalo_r,
    )
    out = {}
    casos = (
        [("Base", 0.0)]
        if solo_base
        else [("Base", 0.0), ("Libre", 0.0), ("20 horas", 0.25), ("40 horas", 0.5)]
    )
    for nom, piso in casos:
        eq = (
            base
            if nom == "Base"
            else equilibrio(g, p, q, piso, base, reportar=reportar)
        )
        diagnostico(g, p, base, eq)
        out[nom] = eq[0]
        if estados:
            estados.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(
                estados / (nom + ".npz"),
                v=eq[1],
                mu=eq[2],
                b=g.b,
                k=g.k,
                z=g.z,
                P=g.P,
                q=q,
                prob=prob,
            )
        print(
            nom,
            eq[0]["r"],
            eq[0]["spread"],
            eq[0]["horas_semana"],
            eq[0]["residuo_K_L"],
            flush=True,
        )
    return dict(
        calibracion=asdict(p),
        fuentes=dict(
            preferencias_tecnologia="Mismos parámetros de scripts.aiyagari_usa_a6 (PWT 11.0, SCF 2022, NLSY97).",
            cartera="SCF 2022: a6_usa_liquidez_scf.json. El diferencial se elige por aproximación a b/(b+k). Acceso anual 0.25 es un supuesto.",
        ),
        interpretacion="Cada régimen tiene precios y distribución invariantes propios. Se gasta 0.32% del producto base de un activo por año. CEV en % de consumo permanente: cev_estacionario_pct integra cada valor bajo su distribución; grupos_base_comun integra las dos funciones bajo los mismos estados iniciales sin política. Se mantiene la jornada de la política base al reescalar consumo.",
        umbrales_cartera="Escasa liquidez si b ≤ wL/24 y patrimonio ilíquido significativo si k ≥ wL/12, con salario anual medio del equilibrio base.",
        malla=[nb, nk, len(g.z)],
        estados_productividad=g.z.tolist(),
        probabilidades=prob.tolist(),
        elegibilidad=q.tolist(),
        regimenes=out,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nb", type=int, default=105)
    ap.add_argument("--nk", type=int, default=55)
    ap.add_argument(
        "--parametros",
        type=Path,
        help="JSON con parámetros del modelo anual de un activo",
    )
    ap.add_argument(
        "--spread",
        type=float,
        default=0.00063,
        help="Diferencial líquido anual. Caso de clase: .00063 (6.3 puntos base).",
    )
    ap.add_argument(
        "--solo-base",
        action="store_true",
        help="Calcula sólo la economía sin programa; permite comparar distintas hipótesis de liquidez.",
    )
    ap.add_argument(
        "--salida", type=Path, default=DATOS / "a6_dos_activos_usa_estacionario.json"
    )
    ap.add_argument(
        "--intervalo-r",
        nargs=2,
        type=float,
        default=(0.075, 0.089),
        metavar=("MIN", "MAX"),
        help="Intervalo del rendimiento que acota el precio del capital en la economía base.",
    )
    ap.add_argument("--estados", type=Path)
    ap.add_argument("--detalles", action="store_true")
    args = ap.parse_args()
    p = Calibracion.desde_datos()
    if args.parametros:
        p = replace(p, **json.loads(args.parametros.read_text(encoding="utf-8")))
    out = ejecutar(
        p,
        args.nb,
        args.nk,
        spread_fijo=args.spread,
        solo_base=args.solo_base,
        intervalo_r=args.intervalo_r,
        reportar=args.detalles,
        estados=args.estados,
    )
    args.salida.write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )

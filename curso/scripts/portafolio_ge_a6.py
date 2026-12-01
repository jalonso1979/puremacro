"""Ejercicio de transición de un año con dos activos y trabajo flexible.

Usa la calibración ilustrativa previa a la estadounidense. La comparación de
programas permanentes de las láminas se reproduce con portafolio_estacionario_usa_a6.

Desde MAV: python -m scripts.portafolio_ge_a6 --csv niveles.csv
Opciones --csv-impactos impactos.csv y --resumen resultados.json. Dependencias:
numpy, scipy, numba y puremacro. El ejemplo transitorio usa 105 × 55 × 7 estados y
115 años. Tras el último año se impone la continuación estacionaria, y se
registra la distancia entre la distribución terminal y la de largo plazo.
El intermediario emplea s unidades del bien por cada bono líquido que vence.
Los dos activos financian la misma tecnología. Las oportunidades de convertir
el principal ilíquido llegan al comienzo del año con probabilidad 1/4.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.optimize import brentq, root
from puremacro import vfi

BETA, PSI, ALPHA, DELTA, SPREAD, ACCESO = 0.96, 1.8, 0.36, 0.08, 0.02051, 0.25


class Malla(NamedTuple):
    b: np.ndarray
    k: np.ndarray
    z: np.ndarray
    P: np.ndarray
    liquido: np.ndarray
    iliquido: np.ndarray
    total: np.ndarray
    orden: np.ndarray


def malla(nb, nk, bmax=36.0, kmax=75.0):
    z, P = vfi.tauchen(7, 0.90, 0.20, 3.0)
    b = bmax * np.linspace(0, 1, nb) ** 2
    k = kmax * np.linspace(0, 1, nk) ** 2
    bb, kk = np.meshgrid(b, k, indexing="ij")
    bb, kk = bb.ravel(), kk.ravel()
    a = bb + kk
    return Malla(b, k, np.exp(z), np.asarray(P), bb, kk, a, np.argsort(a))


@njit
def frontera(x, val, orden):
    """Envolvente cóncava superior por segmentos de un valor de continuación."""
    hull = np.empty(orden.size, dtype=np.int64)
    nh = 0
    for i in orden:
        if nh and x[i] == x[hull[nh - 1]]:
            if val[i] <= val[hull[nh - 1]]:
                continue
            nh -= 1
        while nh >= 2:
            p, j = hull[nh - 2], hull[nh - 1]
            if (val[i] - val[j]) * (x[j] - x[p]) < (val[j] - val[p]) * (x[i] - x[j]):
                break
            nh -= 1
        hull[nh] = i
        nh += 1
    return hull[:nh]


@njit
def hogares(x, v, nodos, caja, indices, wage, price, completa, psi=PSI, minimo=0.0, maximo=1.0, casa=0.0, frisch=0.5):
    """Optimización continua de ahorro: CPO en cada segmento o quiebre adyacente."""
    N = len(indices)
    low = np.zeros(N, np.int32)
    high = np.zeros(N, np.int32)
    mezcla = np.zeros(N)
    c = np.zeros(N)
    n = np.zeros(N)
    valor = np.zeros(N)
    j0, j1 = nodos[:-1], nodos[1:]
    paso = x[j1] - x[j0]
    m = (v[j1] - v[j0]) / paso
    cstar = 1 / np.sqrt(price * np.maximum(m, 1e-20))
    escala = (wage / (psi * price)) ** frisch
    nstar = (
        np.ones(len(m))
        if completa
        else np.minimum(maximo, np.maximum(minimo, escala * cstar ** (-2 * frisch)))
    )
    gasto = price * cstar - wage * nstar
    fin = x[j1] + gasto
    for i in range(N):
        recursos = caja[indices[i]] + price * casa
        j = min(np.searchsorted(fin, recursos), len(fin) - 1)
        s = min(max(recursos - gasto[j], x[j0[j]]), x[j1[j]])
        if casa > 0.0 and s > caja[indices[i]]:
            # El bien doméstico se consume en especie y no puede ahorrarse.
            s = caja[indices[i]]
            j = min(np.searchsorted(x[j1], s), len(fin) - 1)
        neto = recursos - s
        if wage == 0.0:
            h = 0.0
        elif completa:
            h = 1.0
        elif s > x[j0[j]] and s < x[j1[j]] and casa == 0.0:
            h = nstar[j]
        elif frisch == 0.5:
            d = np.sqrt(neto**2 + 4 * price * wage * escala)
            cint = (
                (neto + d) / (2 * price)
                if neto >= 0
                else 2 * wage * escala / (d - neto)
            )
            h = min(maximo, max(minimo, escala / cint))
        else:
            # Con ahorro ya fijado, el beneficio marginal del trabajo decrece
            # en h. La forma multiplicativa también sirve si el límite da c<=0.
            l, u = minimo, maximo
            for _ in range(35):
                h = 0.5 * (l + u)
                cc = max(0.0, (neto + wage * h) / price)
                if psi * price * h ** (1 / frisch) * cc ** 2 < wage:
                    l = h
                else:
                    u = h
            h = 0.5 * (l + u)
        c[i] = (neto + wage * h) / price
        n[i] = h
        low[i] = j0[j]
        high[i] = j1[j]
        mezcla[i] = (s - x[j0[j]]) / paso[j]
        valor[i] = -1 / c[i] - psi * h**(1 + 1/frisch) / (1 + 1/frisch) + v[j0[j]] + m[j] * (s - x[j0[j]])
    return valor, low, high, mezcla, c, n


@njit
def decidir(
    g,
    v,
    r,
    w,
    tau=0.0,
    pago=0.0,
    completa=False,
    beta=BETA,
    psi=PSI,
    spread=SPREAD,
    minimo=0.0,
):
    """Resultados condicionales a productividad y apertura de la cuenta."""
    M, Z = v.shape
    ev = beta * (v @ g.P.T)
    caja = (1 + r - spread) * g.liquido + (1 + r) * g.iliquido + pago
    estados = np.arange(M)
    forma = (2, M, Z)
    V = np.empty(forma)
    lo = np.empty(forma, np.int32)
    hi = np.empty(forma, np.int32)
    t = np.empty(forma)
    c = np.empty(forma)
    n = np.empty(forma)
    for z in range(Z):
        wage = w * g.z[z]
        futuro = ev[:, z]
        # Con acceso se elige el total ahorrado sobre la frontera de (b'+k', EV).
        # Cada segmento interpola entre las dos carteras que forman sus extremos.
        hull = frontera(g.total, futuro, g.orden)
        vj, l, h, f, cj, nj = hogares(
            g.total, futuro, hull, caja, estados, wage, 1 + tau, completa, psi, minimo
        )
        V[1, :, z], lo[1, :, z], hi[1, :, z], t[1, :, z], c[1, :, z], n[1, :, z] = (
            vj,
            l,
            h,
            f,
            cj,
            nj,
        )
        for k in range(len(g.k)):
            ids = estados[k :: len(g.k)]
            hull = frontera(g.total, futuro, ids)
            vj, l, h, f, cj, nj = hogares(
                g.total, futuro, hull, caja, ids, wage, 1 + tau, completa, psi, minimo
            )
            for j, idx in enumerate(ids):
                V[0, idx, z], lo[0, idx, z], hi[0, idx, z] = vj[j], l[j], h[j]
                t[0, idx, z], c[0, idx, z], n[0, idx, z] = f[j], cj[j], nj[j]
    return V, lo, hi, t, c, n


@njit
def promedio(x):
    return (1 - ACCESO) * x[0] + ACCESO * x[1]


@njit
def evaluar(g, pol, v, flujo, iteraciones):
    _, lo, hi, t, c, n = pol
    for _ in range(iteraciones):
        ev = v @ g.P.T
        out = flujo.copy()
        for a, p in enumerate((1 - ACCESO, ACCESO)):
            for i in range(v.shape[0]):
                for z in range(v.shape[1]):
                    f = t[a, i, z]
                    out[i, z] += (
                        BETA
                        * p
                        * ((1 - f) * ev[lo[a, i, z], z] + f * ev[hi[a, i, z], z])
                    )
        v = out
    return v


@njit
def propagar(g, mu, pol):
    _, lo, hi, t, c, n = pol
    out = np.zeros_like(mu)
    for a, prob in enumerate((1 - ACCESO, ACCESO)):
        for i in range(mu.shape[0]):
            for z in range(mu.shape[1]):
                f = t[a, i, z]
                peso = prob * mu[i, z]
                out[lo[a, i, z], z] += peso * (1 - f)
                out[hi[a, i, z], z] += peso * f
    return out @ g.P


@njit
def agregar(g, mu, pol):
    """Consumo físico, horas y trabajo efectivo por hogar."""
    c, n = promedio(pol[4]), promedio(pol[5])
    return np.array([np.sum(mu * c), np.sum(mu * n), np.sum(mu * n * g.z)])


def precios(kl):
    return ALPHA * kl ** (ALPHA - 1) - DELTA, (1 - ALPHA) * kl**ALPHA


def estacionario(g):
    v = np.full((len(g.total), len(g.z)), -25.0)
    mu = np.full_like(v, 1 / v.size)

    def exceso(r):
        nonlocal v, mu
        kl = (ALPHA / (r + DELTA)) ** (1 / (1 - ALPHA))
        _, w = precios(kl)
        for _ in range(130):
            pol = decidir(g, v, r, w)
            if abs(promedio(pol[0]) - v).max() < 3e-10:
                break
            flujo = promedio(-1 / pol[4] - PSI * pol[5] ** 3 / 3)
            v = evaluar(g, pol, v, flujo, 65)
        else:
            raise RuntimeError("Bellman estacionaria no convergió")
        for _ in range(40000):
            sig = propagar(g, mu, pol)
            if abs(sig - mu).sum() < 2e-13:
                break
            mu = sig
        else:
            raise RuntimeError("Distribución inicial no convergió")
        L = agregar(g, mu, pol)[2]
        return np.sum(mu * g.total[:, None]) / L - kl

    r = brentq(exceso, 0.004, 0.036, xtol=3e-12)
    err = exceso(r)
    kl = (ALPHA / (r + DELTA)) ** (1 / (1 - ALPHA))
    _, w = precios(kl)
    pol = decidir(g, v, r, w)
    c, h, L = agregar(g, mu, pol)
    K = np.sum(mu * g.total[:, None])
    b = np.sum(mu * g.liquido[:, None])
    k = K - b
    Y = K**ALPHA * L ** (1 - ALPHA)
    error_recursos = Y - DELTA * K - c - SPREAD * b
    if abs(err) >= 3e-7 or abs(error_recursos) >= 3e-8:
        raise RuntimeError(
            f"Equilibrio estacionario: exceso de K/L {err:.9g}, "
            f"residuo de recursos {error_recursos:.9g}"
        )
    assert min(mu.ravel()) >= 0 and abs(mu.sum() - 1) < 1e-9
    bordes = [mu[g.liquido == g.b[-1]].sum(), mu[g.iliquido == g.k[-1]].sum()]
    assert max(bordes) < 1e-5, bordes
    return dict(
        v=v,
        mu=mu,
        pol=pol,
        r=r,
        w=w,
        kl=kl,
        C=c,
        H=h,
        L=L,
        Y=Y,
        K=K,
        b=b,
        k=k,
        bordes=bordes,
    )


def fraccion_patrimonio(g, mu, inferior, superior):
    """Fracción de cada estado en el intervalo de rangos, repartiendo los empates."""
    if not 0 <= inferior < superior <= 1:
        raise ValueError("El intervalo de percentiles debe pertenecer a [0,1].")
    _, grupo = np.unique(g.total, return_inverse=True)
    masa = np.bincount(grupo, weights=mu.sum(axis=1))
    fin = masa.cumsum()
    p = np.maximum(0., np.minimum(fin, superior) - np.maximum(fin - masa, inferior))
    f = np.divide(p, masa, out=np.zeros_like(masa), where=masa > 0)[grupo, None]
    assert np.isclose((mu * f).sum(), superior - inferior)
    return f


def fraccion_quintil(g, mu):
    return fraccion_patrimonio(g, mu, 0, .2)


def camino(g, s, regla, B, x, guardar=False):
    """Recorrido hacia atrás del valor y hacia delante de la distribución.

    Las incógnitas son log((K/L)_t/(K/L)_ss) y el IVA de t=0. El primer
    residuo por año compara K/L de los hogares con el cociente propuesto.
    El último residuo compara el IVA que financia la política con el propuesto.
    """
    ratios = s["kl"] * np.exp(x[:-1])
    tau = x[-1]
    rs, ws = precios(ratios)
    v = s["v"]
    futuros = []
    # En el recorrido hacia delante sólo se usan los índices, pesos, c y n.
    vacio = np.empty((0, 0, 0))
    for t in range(len(rs) - 1, 0, -1):
        p = decidir(g, v, rs[t], ws[t])
        futuros.append((vacio, *p[1:]))
        v = promedio(p[0])
    base = decidir(g, v, rs[0], ws[0], tau)
    cond = regla == "Q1 completa"
    pago = 0.04 if cond else (B if regla == "Universal" else 5 * B)
    oferta = decidir(g, v, rs[0], ws[0], tau, pago, cond)
    cobra = oferta[0] >= base[0]
    recibe = tuple(np.where(cobra, a, b) for a, b in zip(oferta, base))
    q1 = fraccion_quintil(g, s["mu"])
    elig = np.ones_like(q1) if regla == "Universal" else q1
    mu = s["mu"]
    mp = mu * elig
    mn = mu * (1 - elig)
    cub = (mp * promedio(cobra)).sum()
    gasto = pago * cub
    C, H, L = agregar(g, mp, recibe) + agregar(g, mn, base)
    filas = []
    errores = np.empty(len(x))
    max_recurso = 0.0
    max_precio = 0.0
    max_gobierno = abs(tau * C - gasto)
    for t in range(len(rs)):
        K = np.sum(mu * g.total[:, None])
        liq = np.sum(mu * g.liquido[:, None])
        if t == 0:
            post = propagar(g, mp, recibe) + propagar(g, mn, base)
        else:
            p = futuros[-t]
            C, H, L = agregar(g, mu, p)
            post = propagar(g, mu, p)
        siguiente = np.sum(post * g.total[:, None])
        siguiente_liq = np.sum(post * g.liquido[:, None])
        Y = K**ALPHA * L ** (1 - ALPHA)
        errores[t] = np.log(K / L / ratios[t])
        max_precio = max(
            max_precio,
            abs(ws[t] - (1 - ALPHA) * Y / L),
            abs(rs[t] - (ALPHA * Y / K - DELTA)),
        )
        max_recurso = max(
            max_recurso, abs(Y + (1 - DELTA) * K - siguiente - C - SPREAD * liq)
        )
        if guardar:
            filas.append(
                [
                    t,
                    C,
                    H,
                    L,
                    Y,
                    K,
                    liq,
                    siguiente,
                    siguiente_liq,
                    rs[t],
                    ws[t],
                    gasto if t == 0 else 0.0,
                    tau if t == 0 else 0.0,
                ]
            )
        mu = post
    c0 = (agregar(g, mp, recibe) + agregar(g, mn, base))[0]
    # Si el gasto supera la recaudación, debe subir la tasa propuesta.
    errores[-1] = (gasto - tau * c0) / c0
    if not guardar:
        return errores
    anua = s["anualidad"]
    v0 = s["v"]
    vb = promedio(base[0])
    vr = promedio(recibe[0])
    delta0 = ((mn * (vb - v0)) + (mp * (vr - v0))).sum()
    q1_delta = (s["mu"] * q1 * (vr - v0)).sum()

    def cev(d, m):
        return 10000 * d / (m - d)

    m_all = (s["mu"] * anua).sum()
    m_q = (s["mu"] * q1 * anua).sum()
    ingreso_laboral = s["w"] * s["L"]
    ricos = (g.liquido <= ingreso_laboral / 24) & (g.iliquido >= ingreso_laboral / 12)
    grupos = {}
    for nombre, frac in [
        ("Todos", 1.0),
        ("Q1", q1),
        ("Q2-Q5", 1 - q1),
        ("ricos_al_dia", ricos[:, None]),
    ]:
        elegibilidad = elig
        if regla != "Universal" and nombre in ("Q1", "Q2-Q5"):
            elegibilidad = float(nombre == "Q1")
        masa_grupo = s["mu"] * frac
        peso = masa_grupo / masa_grupo.sum()
        cprog = elegibilidad * promedio(recibe[4]) + (1 - elegibilidad) * promedio(
            base[4]
        )
        nprog = elegibilidad * promedio(recibe[5]) + (1 - elegibilidad) * promedio(
            base[5]
        )
        ganancia = np.sum(
            masa_grupo * (elegibilidad * vr + (1 - elegibilidad) * vb - v0)
        )
        grupos[nombre] = dict(
            fraccion=masa_grupo.sum(),
            consumo_impacto_por_B=np.sum(peso * (cprog - promedio(s["pol"][4])))
            / gasto,
            ingreso_laboral_impacto_por_B=np.sum(
                peso * g.z * (ws[0] * nprog - s["w"] * promedio(s["pol"][5]))
            )
            / gasto,
            cev_pb=cev(ganancia, np.sum(masa_grupo * anua)),
        )
    return dict(
        filas=np.array(filas),
        gasto=gasto,
        pago=pago,
        cobran=cub,
        grupos=grupos,
        residuo_precios=max_precio,
        residuo_gobierno=max_gobierno,
        cev=[
            cev(delta0, m_all),
            cev(q1_delta, m_q),
            cev(delta0 - q1_delta, m_all - m_q),
        ],
        errores=errores,
        max_recurso=max_recurso,
        terminal_L1=np.abs(mu - s["mu"]).sum(),
    )


def resolver(nb=105, nk=55, T=115, reportar=False):
    g = malla(nb, nk)
    s = estacionario(g)
    s["anualidad"] = evaluar(
        g, s["pol"], np.full_like(s["v"], 25.0), promedio(1 / s["pol"][4]), 800
    )
    programas = {}
    B = 0.0
    for regla in ("Q1 completa", "Universal", "Q1 libre"):

        def residuos(x):
            return camino(g, s, regla, B, x)

        x0 = np.r_[np.zeros(T), 0.0045]
        ajuste = root(
            residuos,
            x0,
            method="anderson",
            options={"fatol": 2e-8, "maxiter": 75, "jac_options": {"alpha": 0.55}},
        )
        resultado = camino(g, s, regla, B, ajuste.x, True)
        resid = max(abs(resultado["errores"]))
        if reportar:
            print(
                regla,
                "nfev",
                ajuste.nfev,
                "residuo",
                resid,
                "recursos",
                resultado["max_recurso"],
                "B",
                resultado["gasto"],
                "CEV",
                resultado["cev"],
                flush=True,
            )
        if (
            resid > 5e-7
            or resultado["max_recurso"] > 2e-6
            or resultado["residuo_gobierno"] > 5e-7
        ):
            raise RuntimeError(f"{regla}: residuos {resid}, {resultado['max_recurso']}")
        if regla == "Q1 completa":
            B = resultado["gasto"]
        assert np.isclose(resultado["gasto"], B, atol=1e-10)
        programas[regla] = resultado
    return g, s, programas


def grupos_iniciales(g, s):
    y = s["w"] * s["L"]
    pocos = g.liquido <= y / 24
    k_significativo = g.iliquido >= y / 12
    oferta = decidir(g, s["v"], s["r"], s["w"], 0.0, 0.04)
    respuesta = promedio(oferta[4] - s["pol"][4]) / 0.04
    grupos = {}
    for nombre, grupo in [
        ("ricos_al_dia", pocos & k_significativo),
        ("pobres_al_dia", pocos & ~k_significativo),
        ("con_liquidez", ~pocos),
    ]:
        peso = s["mu"] * grupo[:, None]
        grupos[nombre] = dict(
            fraccion=peso.sum(), pmc_bruta=np.sum(peso * respuesta) / peso.sum()
        )
    return grupos


COLUMNAS = [
    "t",
    "C",
    "H",
    "L",
    "Y",
    "K",
    "b",
    "K_siguiente",
    "b_siguiente",
    "r",
    "w",
    "gasto",
    "tau",
]


def exportar(g, s, R, args):
    base = {k: v for k, v in s.items() if k not in ("v", "mu", "anualidad", "pol")}
    programa_ordenado = ["Universal", "Q1 libre", "Q1 completa"]
    resumen = {}
    rutas = []
    breves = []
    for nombre in programa_ordenado:
        resultado = R[nombre]
        B = resultado["gasto"]
        for fila in resultado["filas"]:
            t, c, h, L, Y, K, b, Kp, bp, r, w, _, _ = fila
            rutas.append([nombre, int(t), *fila[1:]])
            if t <= 10:
                breves.append(
                    [
                        nombre,
                        int(t),
                        (c - s["C"]) / B,
                        (w * L - s["w"] * s["L"]) / B,
                        (bp - s["b"]) / B,
                        ((Kp - bp) - s["k"]) / B,
                        (h - s["H"]) / B,
                    ]
                )
        resumen[nombre] = {
            k: v for k, v in resultado.items() if k not in ("errores", "filas", "cev")
        }
        resumen[nombre]["residuo_max"] = float(abs(resultado["errores"]).max())
        primer = dict(zip(COLUMNAS, resultado["filas"][0]))
        final = dict(zip(COLUMNAS, resultado["filas"][-1]))
        resumen[nombre]["impacto"] = {
            k: primer[k] for k in ("r", "w", "tau", "K", "Y", "C")
        }
        resumen[nombre]["impacto"]["consumo_por_B"] = (primer["C"] - s["C"]) / B
        resumen[nombre]["impacto"]["producto_por_B"] = (primer["Y"] - s["Y"]) / B
        resumen[nombre]["impacto"]["ahorro_total_por_B"] = (
            primer["K_siguiente"] - s["K"]
        ) / B
        resumen[nombre]["terminal_desviacion"] = {
            k: final[k] - s[k] for k in ("K", "b", "r", "w", "C")
        }
    for destino, col, datos in [
        (args.csv, ["programa", *COLUMNAS], rutas),
        (
            args.csv_impactos,
            [
                "programa",
                "t",
                "consumo",
                "ingreso_laboral",
                "ahorro_liquido",
                "ahorro_iliquido",
                "horas",
            ],
            breves,
        ),
    ]:
        if destino:
            with destino.open("w", newline="", encoding="utf-8") as out:
                writer = csv.writer(out)
                writer.writerow(col)
                writer.writerows(datos)
    info = dict(
        malla=[args.nb, args.nk, len(g.z)],
        horizonte=args.periodos,
        unidades="Flujos y activos en bienes por hogar. Tasas en fracciones anuales. En la trayectoria breve, diferencias respecto al estacionario divididas por el gasto fiscal por hogar en t=0. CEV en puntos base de consumo permanente.",
        parametros=dict(
            beta=BETA, psi=PSI, alpha=ALPHA, delta=DELTA, spread=SPREAD, acceso=ACCESO
        ),
        estacionario=base,
        grupos_iniciales=grupos_iniciales(g, s),
        programas=resumen,
    )
    if args.resumen:
        args.resumen.write_text(
            json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nb", type=int, default=105)
    p.add_argument("--nk", type=int, default=55)
    p.add_argument("--periodos", type=int, default=115)
    p.add_argument("--csv", type=Path, help="Niveles de la transición completa")
    p.add_argument(
        "--csv-impactos",
        type=Path,
        help="Respuestas en años 0–10 por peso de gasto en t=0",
    )
    p.add_argument(
        "--resumen",
        type=Path,
        help="Momentos estacionarios, incidencia, bienestar y residuos de equilibrio",
    )
    args = p.parse_args()
    if min(args.nb, args.nk) < 3 or args.periodos < 11:
        p.error("Se requieren tres nodos por activo y al menos once periodos.")
    g, s, R = resolver(args.nb, args.nk, args.periodos, True)
    resumen = exportar(g, s, R, args)
    print(json.dumps(resumen, indent=2, ensure_ascii=False))

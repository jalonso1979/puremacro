"""Modelo de A6 con impuesto federal a la renta, cotizaciones y EITC de EUA en 2022.

Desde MAV se ejecuta con python -m scripts.fisco_federal_usa_a6. Para reigualar
las medias nacionales se añade --igualar-medias --activos 320 --estados 15.
Cada hogar representa un adulto de 25–64 años soltero y sin hijos. El activo
rinde interés imponible. Antes del contrafactual se fija la escala monetaria
igualando el ingreso laboral medio del ocupado al AWI 2022 de la SSA. Los
umbrales legales se expresan en dólares corrientes de 2022.
El costo laboral para la empresa incluye salario bruto y cotización patronal.
El hogar recibe el salario bruto menos cotizaciones propias e impuesto
progresivo, más el crédito reembolsable EITC. Una función continua une los
umbrales del crédito publicados por el IRS. El gobierno dedica los ingresos
netos a compras públicas y equilibra su presupuesto cada año.
El ejercicio cubre el impuesto ordinario, el EITC y las cotizaciones de este
tipo de contribuyente en edad activa. Pensiones, prestaciones en especie,
carteras con distintos tratamientos fiscales y tributos estatales quedan
fuera del cálculo.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import brentq, root
from puremacro import vfi

from scripts.aiyagari_empleo import alternativas, loteria_trabajo
from scripts.aiyagari_horas import por_quintil

DATA = Path(__file__).resolve().parents[1] / "notebooks" / "data_curso"
IRS = "https://www.irs.gov/irb/2021-48_IRB"
SSA = "https://www.ssa.gov/policy/docs/statcomps/eedata_sc/2022/intro.html"
AWI = "https://www.ssa.gov/oact/COLA/AWI.html"
# Umbrales sobre ingreso ordinario, incluyendo la deducción estándar.
UMBRALES = 12950 + np.array([0, 10275, 41775, 89075, 170050, 215950, 539900])
TASAS = np.array([0.10, 0.12, 0.22, 0.24, 0.32, 0.35, 0.37])
CAMBIOS = np.diff(np.r_[0.0, TASAS])


def componentes(bruto, interes):
    """ISR ordinario, aportación patronal, aportación personal y crédito (USD)."""
    renta = np.zeros(np.broadcast_shapes(np.shape(bruto), np.shape(interes)))
    for umbral, cambio in zip(UMBRALES, CAMBIOS):
        renta += cambio * np.maximum(bruto + interes - umbral, 0)
    patron = 0.062 * np.minimum(bruto, 147000) + 0.0145 * bruto
    personal = patron + 0.009 * np.maximum(bruto - 200000, 0)
    credito = 560 * np.maximum(
        0, np.minimum(np.minimum(bruto / 7320, 1), (16480 - bruto - interes) / 7320)
    )
    return renta, patron, personal, np.where(interes <= 10300, credito, 0.0)


def bruto_sobre_coste(coste):
    return np.where(
        coste <= 147000 * 1.0765, coste / 1.0765, (coste - 0.062 * 147000) / 1.0145
    )


def segmentos(a, z, r, w, dolar):
    """Intersecciones de todos los tramos legales en n, para cada riqueza y z."""
    interes = r * a * dolar
    maxbruto = bruto_sobre_coste(w * z * dolar)
    candidatos = [np.zeros_like(a), np.full_like(a, maxbruto)]
    candidatos += [x - interes for x in UMBRALES]  # ISR: ingreso total
    candidatos += [np.full_like(a, x) for x in [7320, 147000, 200000]]
    # Cuando hay intereses, las dos rampas del crédito pueden cruzarse antes de $560.
    candidatos += [9160 - interes, 16480 - interes, (16480 - interes) / 2]
    bruto = np.clip(np.sort(np.stack(candidatos, axis=1), axis=1), 0, maxbruto)
    renta, patron, personal, credito = componentes(bruto, interes[:, None])
    n = (bruto + patron) / (w * z * dolar)
    neto = (bruto - renta - personal + credito) / dolar + ((1 + r) * a)[:, None]
    dn = np.diff(n, axis=1)
    pendiente = np.divide(
        np.diff(neto, axis=1), dn, where=dn > 1e-12, out=np.zeros_like(dn)
    )
    intercepto = neto[:, :-1] - pendiente * n[:, :-1]
    return n, pendiente, intercepto


@njit(cache=True)
def optimizar_trabajo(a, ev, n, sueldo, disponible, psi, exhaustivo):
    """Enumera cada tramo fiscal. En cada intervalo de ahorro su óptimo es analítico."""
    N = a.size
    v = np.full(N, -1e100)
    ap = np.zeros(N)
    h = np.zeros(N)
    pendiente = (ev[1:] - ev[:-1]) / np.diff(a)
    c_inter = 1 / np.sqrt(np.maximum(pendiente, 1.0e-30))
    # La búsqueda restringida se contrasta contra TODOS los intervalos en el equilibrio final.
    pila = [(0, N - 1, 0, N - 2)]
    while pila:
        baja, alta, jmin, jmax = pila.pop()
        i = (baja + alta) // 2
        if exhaustivo:
            jmin, jmax = 0, N - 2
        mejor_j = jmin
        for k in range(sueldo.shape[1]):
            un, dos = n[i, k], n[i, k + 1]
            if dos - un < 1e-12:
                continue
            s, b = sueldo[i, k], disponible[i, k]
            escala = np.sqrt(s / psi)
            for j in range(jmin, jmax + 1):
                if a[j] >= b + s * dos:
                    break
                hj = min(dos, max(un, escala / c_inter[j]))
                candidato = min(a[j + 1], max(a[j], b + s * hj - c_inter[j]))
                saldo = b - candidato
                cinter = (saldo + np.sqrt(saldo**2 + 4 * s * escala)) / 2
                c = min(saldo + s * dos, max(saldo + s * un, cinter))
                if c <= 0:
                    continue
                hh = min(dos, max(un, escala / c))
                valor = (
                    -1 / c - psi * hh**3 / 3 + ev[j] + (candidato - a[j]) * pendiente[j]
                )
                if valor > v[i]:
                    v[i], ap[i], h[i], mejor_j = valor, candidato, hh, j
        if i > baja:
            pila.append((baja, i - 1, jmin, mejor_j))
        if i < alta:
            pila.append((i + 1, alta, mejor_j, jmax))
    return v, ap, h


def hogar(r, a, z, P, par, dolar, v_ini=None, certificar=False, exhaustivo=False):
    beta, psi, casa, F = (par[k] for k in ("beta", "psi", "casa", "F"))
    kl = (par["alpha"] / (r + par["delta"])) ** (1 / (1 - par["alpha"]))
    w = (1 - par["alpha"]) * kl ** par["alpha"]
    efectivo = (1 + r) * a - componentes(0.0, r * a * dolar)[0] / dolar
    piezas = [segmentos(a, zi, r, w, dolar) for zi in z]
    v = np.zeros((a.size, z.size)) if v_ini is None else v_ini.copy()

    def resolver(ev, exhaustivo):
        e0 = [
            alternativas(a, efectivo, ev[:, i], 0.0, psi, 1.0, 0.0, casa)
            for i in range(z.size)
        ]
        e1 = [
            optimizar_trabajo(a, ev[:, i], *piezas[i], psi, exhaustivo)
            for i in range(z.size)
        ]
        v0, ap0, c0 = (np.column_stack([x[d] for x in e0]) for d in (0, 1, 3))
        v1, ap1, h = (np.column_stack([x[d] for x in e1]) for d in range(3))
        bruto = bruto_sobre_coste(w * z * h * dolar)
        renta, patron, personal, credito = componentes(bruto, r * a[:, None] * dolar)
        neto = (bruto - renta - personal + credito) / dolar
        c1 = (1 + r) * a[:, None] + neto - ap1
        umbral = np.maximum(v1 - v0, 0)
        p = -np.expm1(-umbral / F)
        coste = F * p - umbral * np.exp(-umbral / F)
        b = (1 - p) * v0 + p * v1 - coste
        flujo = -(1 - p) / c0 - p * (1 / c1 + psi * h**3 / 3) - coste
        return b, ap0, ap1, h, p, flujo, c0, c1, (renta, patron, personal, credito), v1

    for it in range(100):
        q = resolver(beta * (v @ P.T), exhaustivo)
        bellman = float(np.max(np.abs(q[0] - v)))
        if bellman < 2e-9:
            break
        Q = loteria_trabajo(a, P, q[4], q[1:3])
        nivel = v.ravel()
        for _ in range(45):
            siguiente = q[5].ravel() + beta * (Q @ nivel)
            cambio = siguiente - nivel
            nivel = siguiente
        v = (nivel + beta * (cambio.max() + cambio.min()) / (2 * (1 - beta))).reshape(
            v.shape
        )
    else:
        raise RuntimeError("Bellman no convergió")
    auditoria = None
    if certificar:
        completo = resolver(beta * (v @ P.T), True)
        auditoria = float(np.max(np.abs(completo[-1] - q[-1])))
        if auditoria > 1e-8:
            raise RuntimeError(f"Poda salarial no válida: {auditoria}")
    _, ap0, ap1, h, p, flujo, c0, c1, imp, _ = q
    Q = loteria_trabajo(a, P, p, (ap0, ap1))
    qt = Q.T.tocsr()
    mu = np.zeros(Q.shape[0])
    mu[: z.size] = np.asarray(vfi.markov_stationary(P))
    for j in range(30000):
        nueva = qt @ mu
        if np.abs(nueva - mu).max() < 1e-14:
            break
        mu = nueva
    else:
        raise RuntimeError("Distribución sin convergencia")
    resid_mu = float(np.max(np.abs(nueva - mu)))
    mu = nueva.reshape(p.shape)
    K = np.sum(mu * a[:, None])
    L = np.sum(mu * z * p * h)
    empleo = np.sum(mu * p)
    horas = np.sum(mu * p * h)
    renta, patron, personal, credito = imp
    renta_total = (
        np.sum(mu * (p * renta + (1 - p) * componentes(0.0, r * a[:, None] * dolar)[0]))
        / dolar
    )
    totales = [renta_total] + [
        np.sum(mu * p * x) / dolar for x in (patron, personal, credito)
    ]
    G = sum(totales[:3]) - totales[-1]
    C = np.sum(mu * ((1 - p) * c0 + p * c1))
    Y = K ** par["alpha"] * L ** (1 - par["alpha"])
    E = np.array([v for v, _ in por_quintil(dict(a=a, mu=mu, n=p, K=K))])
    H = np.array([v for v, _ in por_quintil(dict(a=a, mu=mu, n=p * h, K=K))])
    prob = np.r_[0.0, mu.sum(1).cumsum()]
    riqueza = np.r_[0.0, np.cumsum(a * mu.sum(1)) / K]
    rango = np.linspace(0, 1, 201)
    curva = np.interp(rango, prob, riqueza)
    assert c0.min() >= casa - 1e-10 and c1.min() > 0
    resumen = dict(
        n_a=len(a),
        n_z=len(z),
        r=r,
        w=w,
        K=K,
        L=L,
        Y=Y,
        C_incluye_casa=C,
        G=G,
        G_sobre_Y=G / Y,
        empleo_pct=100 * empleo,
        horas_ocupados=80 * horas / empleo,
        empleo_por_quintil_pct=(100 * E).tolist(),
        horas_ocupados_por_quintil=(80 * H / E).tolist(),
        top1_pct=100 * (1 - np.interp(0.99, prob, riqueza)),
        lorenz=dict(p=rango.tolist(), fiscal=curva.tolist()),
        recaudacion=dict(
            zip(("ISR", "nomina_patronal", "nomina_personal", "credito_EITC"), totales)
        ),
        residuos=dict(
            capital=K - kl * L,
            bienes=Y + casa * (1 - empleo) - par["delta"] * K - C - G,
            invarianza_K=K - np.sum(mu * ((1 - p) * ap0 + p * ap1)),
            masa_tope=mu[-1].sum(),
            bellman=bellman,
            distribucion=resid_mu,
            probabilidad=mu.sum() - 1,
            verificacion_valor_trabajo_todos_los_tramos=auditoria,
        ),
    )
    return resumen, v


def equilibrio(na, nz, par, igualar_medias=False):
    a = 100.0 * np.linspace(0, 1, na) ** 3
    zz, P = vfi.rouwenhorst(nz, par["rho"], par["sigma"])
    z, P = np.exp(np.asarray(zz)), np.asarray(P)
    z /= np.asarray(vfi.markov_stationary(P)) @ z
    dolar = 63795.13 / (par["w"] * par["L"] / par["empleo"])
    ultimo = None

    def exceso(r):
        nonlocal ultimo
        q, ultimo = hogar(r, a, z, P, par, dolar, ultimo)
        print(
            f"{na}×{nz} r={r:.8f}: capital={q['residuos']['capital']:.8f}", flush=True
        )
        return q["residuos"]["capital"]

    if igualar_medias:
        # Cambia solamente el coste fijo y el coste marginal de esfuerzo.
        # La escala monetaria sigue siendo la misma que en el ejercicio principal.
        def momentos(x):
            nonlocal ultimo
            ajustado = dict(par, F=np.exp(x[1]), psi=np.exp(x[2]))
            q, ultimo = hogar(x[0], a, z, P, ajustado, dolar, ultimo, exhaustivo=True)
            return [
                q["residuos"]["capital"],
                q["empleo_pct"] / 100 - par["empleo"],
                (q["horas_ocupados"] - par["horas_entre_ocupados"]) / 80,
            ]

        sol = root(
            momentos,
            [0.103, np.log(0.075), np.log(7.27)],
            options={"eps": 1e-9},
            tol=1e-8,
        )
        if max(abs(x) for x in momentos(sol.x)) > 2e-7:
            raise RuntimeError("Los objetivos de recalibración no convergieron")
        r = sol.x[0]
        par = dict(par, F=np.exp(sol.x[1]), psi=np.exp(sol.x[2]))
    else:
        r = brentq(exceso, 0.097, 0.105, xtol=5e-11)
    q, _ = hogar(
        r, a, z, P, par, dolar, ultimo, certificar=True, exhaustivo=igualar_medias
    )
    if max(abs(x) for x in q["residuos"].values()) > 2e-7:
        raise RuntimeError(str(q["residuos"]))
    q.update(
        dolares_por_unidad=dolar,
        costo_laboral_referente_por_ocupado=par["w"] * par["L"] / par["empleo"],
        recalibracion_laboral=igualar_medias,
        supuestos=__doc__,
        fuentes={"ISR_y_EITC": IRS, "nomina": SSA, "salario_dolares": AWI},
        parametros_privados={
            k: par[k]
            for k in ("beta", "psi", "F", "casa", "alpha", "delta", "rho", "sigma")
        },
    )
    return q


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--activos", type=int, default=600)
    parser.add_argument("--estados", type=int, default=25)
    parser.add_argument("--igualar-medias", action="store_true")
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    par = json.loads((DATA / "a6_empleo_participacion_usa.json").read_text())[
        "referencia"
    ]
    q = equilibrio(args.activos, args.estados, par, args.igualar_medias)
    destino = args.salida or (
        DATA
        / (
            "a6_fisco_usa_participacion_medias.json"
            if args.igualar_medias
            else "a6_fisco_usa_participacion.json"
        )
    )
    destino.write_text(json.dumps(q, ensure_ascii=False, indent=2) + "\n")
    print(
        {
            k: v
            for k, v in q.items()
            if k
            in (
                "G_sobre_Y",
                "top1_pct",
                "empleo_pct",
                "empleo_por_quintil_pct",
                "horas_ocupados_por_quintil",
                "residuos",
            )
        }
    )

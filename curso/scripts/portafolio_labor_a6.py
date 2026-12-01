"""Ejercicio a precios fijos con dos activos y un pago inesperado de un año.

La comparación de programas estadounidenses permanentes de las láminas se
reproduce con scripts.portafolio_estacionario_usa_a6.

Ejecutar desde MAV con python -m scripts.portafolio_labor_a6 [--nb 135 --nk 67].
Puede guardar las trayectorias con --csv notebooks/data_curso/a6_dos_activos_trayectorias.csv.
Necesita numpy, scipy y puremacro. Numba acelera la optimización.
"""

import argparse
import csv
from pathlib import Path
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from puremacro import vfi

try:
    from numba import njit
except ImportError:

    def njit(function):
        return function


BETA, PSI = 0.96, 1.8


@dataclass
class Economia:
    b: np.ndarray  # activo líquido
    k: np.ndarray  # principal ilíquido
    salarios: np.ndarray
    P: np.ndarray
    rb: float
    rk: float
    acceso: float


class Politicas(NamedTuple):
    v: np.ndarray
    bp: np.ndarray
    indice_kp: np.ndarray
    c: np.ndarray
    n: np.ndarray


@njit
def rama(b, recursos, futuro, salario, precio, completa):
    """Óptimo global sobre b' continuo contra continuación lineal por tramos.

    Los recursos ya están ordenados. Diferencias crecientes permiten podar
    intervalos de b' aun cuando el valor de continuación no sea cóncavo.
    """
    N = len(recursos)
    valores = np.full(N, -np.inf)
    ahorro = np.zeros(N)
    consumo = np.zeros(N)
    horas = np.zeros(N)
    pendiente = (futuro[1:] - futuro[:-1]) / np.diff(b)
    c_interior = 1 / np.sqrt(precio * np.maximum(pendiente, 1e-30))
    escala = np.sqrt(salario / (PSI * precio))
    n_interior = (
        np.ones(len(pendiente)) if completa else np.minimum(1.0, escala / c_interior)
    )
    pila = [(0, N - 1, 0, len(b) - 2)]
    while pila:
        ilo, ihi, jlo, jhi = pila.pop()
        i = (ilo + ihi) // 2
        opt = jlo
        for j in range(jlo, jhi + 1):
            if b[j] >= recursos[i] + salario:
                break
            bp = min(
                max(
                    recursos[i] + salario * n_interior[j] - precio * c_interior[j], b[j]
                ),
                b[j + 1],
            )
            caja = recursos[i] - bp
            if completa:
                n = 1.0
                c = (caja + salario) / precio
            else:
                # Raíz estable de precio*c² - caja*c - salario*escala = 0.
                disc = np.sqrt(caja**2 + 4 * precio * salario * escala)
                c = (
                    (caja + disc) / (2 * precio)
                    if caja >= 0
                    else 2 * salario * escala / (disc - caja)
                )
                n = min(1.0, escala / c)
                c = (caja + salario * n) / precio
            if c <= 0:
                continue
            v = -1 / c - PSI * n**3 / 3 + futuro[j] + (bp - b[j]) * pendiente[j]
            if v > valores[i]:
                valores[i], ahorro[i], consumo[i], horas[i], opt = v, bp, c, n, j
        if i > ilo:
            pila.append((ilo, i - 1, jlo, opt))
        if i < ihi:
            pila.append((i + 1, ihi, opt, jhi))
    return valores, ahorro, consumo, horas


def decidir(e, v, transferencia=0.0, impuesto=0.0, completa=False):
    """Políticas físicas y valores condicionales a acceso 0/1 y a la oferta."""
    nb, nk, nz = v.shape
    shape = (2, nb * nk, nz)
    vs = np.full(shape, -np.inf)
    bs, cs, ns = (np.zeros(shape) for _ in range(3))
    ks = np.zeros(shape, dtype=int)
    caja = ((1 + e.rb) * e.b[:, None] + (1 + e.rk) * e.k[None, :]).ravel()
    orden = np.argsort(caja)
    riqueza = caja[orden] + transferencia
    actual = orden % nk
    descuento = BETA * (v @ e.P.T)
    for z, salario in enumerate(e.salarios):
        for j, kp in enumerate(e.k):
            vals, bp, c, n = rama(
                e.b, riqueza - kp, descuento[:, j, z], salario, 1 + impuesto, completa
            )
            # Sin acceso sólo se puede mantener el principal. Con acceso se
            # elige libremente k', incluida la posibilidad de mantenerlo.
            for acceso, candidatos in enumerate((actual == j, vals > vs[1, orden, z])):
                ids = orden[candidatos]
                vs[acceso, ids, z] = vals[candidatos]
                bs[acceso, ids, z] = bp[candidatos]
                ks[acceso, ids, z] = j
                cs[acceso, ids, z] = c[candidatos]
                ns[acceso, ids, z] = n[candidatos]
    assert np.isfinite(vs).all() and np.all(cs > 0)
    return Politicas(*(x.reshape((2, nb, nk, nz)) for x in (vs, bs, ks, cs, ns)))


def media_acceso(e, x):
    return (1 - e.acceso) * x[0] + e.acceso * x[1]


def transicion(e, p):
    """Matriz fila-estocástica de la política (lotería en el activo líquido)."""
    shape = p.bp.shape[1:]
    size = np.prod(shape)
    filas, columnas, pesos = [], [], []
    for acceso, prob in enumerate((1 - e.acceso, e.acceso)):
        bp = p.bp[acceso]
        j = np.searchsorted(e.b, bp, side="right").clip(1, len(e.b) - 1) - 1
        t = (bp - e.b[j]) / (e.b[j + 1] - e.b[j])
        for zp in range(len(e.P)):
            for jb, masa in ((j, 1 - t), (j + 1, t)):
                filas.append(np.arange(size))
                columnas.append(
                    ((jb * len(e.k) + p.indice_kp[acceso]) * len(e.P) + zp).ravel()
                )
                pesos.append((prob * masa * e.P[:, zp]).ravel())
    q = coo_matrix(
        (np.concatenate(pesos), (np.concatenate(filas), np.concatenate(columnas))),
        shape=(size, size),
    ).tocsr()
    q.eliminate_zeros()
    return q


def resolver(nb=135, nk=67, max_b=36.0, max_k=75.0, acceso=0.25):
    z, P = vfi.tauchen(7, 0.90, 0.20, 3.0)
    e = Economia(
        max_b * np.linspace(0, 1, nb) ** 2,
        max_k * np.linspace(0, 1, nk) ** 2,
        1.312 * np.exp(z),
        np.asarray(P),
        0.0,
        0.02051,
        acceso,
    )
    v = np.full((nb, nk, len(z)), -25.0)
    for _ in range(130):
        p = decidir(e, v)
        error_v = np.max(np.abs(media_acceso(e, p.v) - v))
        if error_v < 1e-8:
            break
        q = transicion(e, p)
        u = media_acceso(e, -1 / p.c - PSI * p.n**3 / 3).ravel()
        v = v.ravel()
        for _ in range(65):
            v = u + BETA * (q @ v)
        v = v.reshape(nb, nk, len(z))
    else:
        raise RuntimeError(f"Bellman no convergió: {error_v}")
    q = transicion(e, p)
    if not np.allclose(q.sum(axis=1), 1) or q.data.min() < -1e-12:
        raise ValueError("Transición inválida")
    qt = q.T.tocsr()
    mu = np.full(q.shape[0], 1 / q.shape[0])
    for _ in range(25000):
        siguiente = qt @ mu
        if abs(siguiente - mu).sum() < 1e-12:
            break
        mu = siguiente
    else:
        raise RuntimeError("Distribución invariante no convergió")
    mu = siguiente.reshape(v.shape)
    assert np.isclose(mu.sum(), 1) and mu.min() >= 0
    if max(mu[-1].sum(), mu[:, -1].sum()) > 1e-6:
        raise ValueError("La masa en el límite superior requiere ampliar la malla")
    return e, v, p, q, mu


def quintil_inferior(e, mu):
    riqueza = e.b[:, None] + e.k
    valores, grupos = np.unique(riqueza.ravel(), return_inverse=True)
    masa = np.bincount(grupos, weights=mu.sum(axis=2).ravel(), minlength=len(valores))
    fraccion = np.clip(0.2 - (masa.cumsum() - masa), 0, masa)
    fraccion = np.divide(fraccion, masa, out=np.zeros_like(masa), where=masa > 0)
    q1 = np.broadcast_to(fraccion[grupos].reshape(riqueza.shape)[:, :, None], mu.shape)
    assert np.isclose((q1 * mu).sum(), 0.2)
    return q1


def agregado(e, p, mu):
    bp = p.bp
    kp = e.k[p.indice_kp]
    peso = np.array([1 - e.acceso, e.acceso])[:, None, None, None] * mu
    return np.array([(peso * x).sum() for x in (p.c, e.salarios * p.n, bp, kp, p.n)])


def inicial(s):
    e, v, p, q, mu = s
    C, Y, B, K, H = agregado(e, p, mu)
    marca = e.b[:, None, None] <= Y / 24
    iliquido = e.k[None, :, None] >= Y / 12
    whtm = np.broadcast_to(marca & iliquido, mu.shape)
    phtm = np.broadcast_to(marca & ~iliquido, mu.shape)
    top = [mu[-1].sum(), mu[:, -1].sum()]
    assert np.isclose(C, Y + e.rb * B + e.rk * K, atol=1e-8)
    # Un pago de 0.04 en un año, sin impuesto, mide la respuesta bruta
    # dentro de cada grupo de liquidez a precios y continuación fijos.
    con_pago = decidir(e, v, transferencia=0.04)
    respuesta = media_acceso(e, con_pago.c - p.c) / 0.04
    pmc = {}
    for nombre, grupo in (
        ("ricos al día", whtm),
        ("pobres al día", phtm),
        ("con liquidez", ~(whtm | phtm)),
    ):
        pmc[nombre] = (mu * grupo * respuesta).sum() / mu[grupo].sum()
    return dict(C=C, Ylab=Y, B=B, K=K, H=H, top=top, whtm=whtm, phtm=phtm, pmc=pmc)


def experimentos(s, horizonte=10):
    """Simula un anuncio imprevisto en t=0. Devuelve series de variaciones agregadas.

    Filas de la ruta 0..horizonte; columnas C, Y laboral, b', k', n divididas
    por el mismo B fiscal. 'grupos' da las variaciones de consumo por persona
    en Q1, fuera de Q1 y entre los ricos al día, también divididas por B.
    """
    e, v, p, q, mu = s
    base = agregado(e, p, mu)
    q1 = quintil_inferior(e, mu)
    whtm = inicial(s)["whtm"]
    # Valor descontado del costo marginal de un cambio proporcional de c
    # durante toda la vida, conservando las horas que tenía cada estado.
    flujo = media_acceso(e, 1 / p.c).ravel()
    anualidad = np.full(
        q.shape[0], float(np.average(flujo, weights=mu.ravel())) / (1 - BETA)
    )
    for _ in range(1500):
        proxima = flujo + BETA * (q @ anualidad)
        if np.max(np.abs(proxima - anualidad)) < 1e-11:
            break
        anualidad = proxima
    else:
        raise RuntimeError("Falló la evaluación del consumo equivalente")
    anualidad = proxima.reshape(v.shape)
    resultados = {}
    gasto_comun = None
    for regla in ("Q1 completa", "Universal", "Q1 libre"):
        focal = q1 if regla != "Universal" else np.ones_like(mu)

        def evaluar(tasa):
            libre = decidir(e, v, impuesto=tasa)
            pago = 0.04 if regla == "Q1 completa" else gasto_comun / (mu * focal).sum()
            oferta = decidir(e, v, pago, tasa, regla == "Q1 completa")
            acepta = oferta.v >= libre.v
            # La misma elegibilidad se sortea antes del shock de acceso si hay empate en Q1.
            elegido = Politicas(
                *(np.where(acepta, x, y) for x, y in zip(oferta, libre))
            )
            masa = np.sum(mu * focal * media_acceso(e, acepta))
            momentos = agregado(e, elegido, mu * focal) + agregado(
                e, libre, mu * (1 - focal)
            )
            return (
                tasa * momentos[0] - pago * masa,
                momentos,
                pago,
                masa,
                libre,
                elegido,
            )

        tasa = brentq(lambda t: evaluar(t)[0], 0.0, 0.025, xtol=1e-12)
        error, impacto, pago, masa, libre, elegido = evaluar(tasa)
        gasto = pago * masa
        if gasto_comun is None:
            gasto_comun = gasto
        assert abs(error) < 1e-9 and abs(gasto - gasto_comun) < 1e-9
        delta = impacto - base
        assert abs(delta[0] + delta[2] + delta[3] - delta[1]) < 1e-8
        politica_cohorte = [(focal, elegido), (1 - focal, libre)]
        entrante = np.zeros(mu.size)
        for fraccion, dec in politica_cohorte:
            entrante += transicion(e, dec).T @ (mu * fraccion).ravel()
        assert abs(entrante.sum() - 1) < 1e-10
        ruta = [delta / gasto]
        for _ in range(1, horizonte + 1):
            mu_t = entrante.reshape(mu.shape)
            cambio = (agregado(e, p, mu_t) - base) / gasto
            activos_heredados = (1 + e.rb) * ruta[-1][2] + (1 + e.rk) * ruta[-1][3]
            assert (
                abs(cambio[0] + cambio[2] + cambio[3] - cambio[1] - activos_heredados)
                < 1e-6
            )
            ruta.append(cambio)
            entrante = q.T @ entrante
        grupos, bienestar = {}, {}
        for nombre, grupo in (
            ("Todos", np.ones_like(mu)),
            ("Q1", q1),
            ("Q2-Q5", 1 - q1),
            ("ricos al día", whtm),
        ):
            # Al condicionar en la etiqueta Q1 ya sorteada, se conoce la
            # elegibilidad del hogar, incluido el nodo fronterizo fraccionado.
            oferta_grupo = focal
            if regla != "Universal" and nombre == "Q1":
                oferta_grupo = 1.0
            elif regla != "Universal" and nombre == "Q2-Q5":
                oferta_grupo = 0.0
            dc = oferta_grupo * media_acceso(e, elegido.c - p.c) + (
                1 - oferta_grupo
            ) * media_acceso(e, libre.c - p.c)
            dv = oferta_grupo * media_acceso(e, elegido.v - p.v) + (
                1 - oferta_grupo
            ) * media_acceso(e, libre.v - p.v)
            peso = mu * grupo
            grupos[nombre] = (peso * dc).sum() / peso.sum() / gasto
            ganancia = (peso * dv).sum()
            valor_consumo = (peso * anualidad).sum()
            bienestar[nombre] = 10000 * ganancia / (valor_consumo - ganancia)
        assert np.isclose(grupos["Todos"], ruta[0][0])
        assert np.isclose(grupos["Todos"], 0.2 * grupos["Q1"] + 0.8 * grupos["Q2-Q5"])
        resultados[regla] = dict(
            tasa=tasa,
            pago=pago,
            cobertura=masa,
            gasto=gasto,
            ruta=np.array(ruta),
            grupos=grupos,
            cev_pb=bienestar,
        )
    return resultados


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nb", type=int, default=135)
    parser.add_argument("--nk", type=int, default=67)
    parser.add_argument("--csv", type=Path, help="Guardar las tres trayectorias en CSV")
    args = parser.parse_args()
    if args.nb < 3 or args.nk < 3:
        parser.error("Ambas mallas requieren al menos tres nodos.")
    sol = resolver(args.nb, args.nk)
    est = inicial(sol)
    for k in ("C", "Ylab", "B", "K", "H", "top"):
        print(k, est[k])
    for k in ("whtm", "phtm"):
        print(k, sol[-1][est[k]].sum())
    print("PMC a un pago único de 0.04 por grupo:", est["pmc"])
    programas = experimentos(sol)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(
                [
                    "programa",
                    "t",
                    "consumo",
                    "ingreso_laboral",
                    "ahorro_liquido",
                    "ahorro_iliquido",
                    "horas",
                ]
            )
            for nombre in ("Universal", "Q1 libre", "Q1 completa"):
                for t, row in enumerate(programas[nombre]["ruta"]):
                    writer.writerow([nombre, t, *row])
    for regla, res in programas.items():
        print(regla, {k: v for k, v in res.items() if k != "ruta"})
        print("t 0, 1, 3, 5, 10: (C,Ylab,b',k',n) / gasto")
        print(res["ruta"][[0, 1, 3, 5, 10]])

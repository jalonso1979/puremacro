"""Reglas permanentes con participación, horas y una o dos cuentas, en GE anual.

python -m scripts.reglas_empleo_cartera_a6 --salida dos_activos.json
python -m scripts.reglas_empleo_cartera_a6 --liquidos 360 --iliquidos 1 --salida un_activo.json
Para la figura de riesgo: --liquidos 280 --iliquidos 1 --estados 15 --riesgo SIGMA;
valores de SIGMA: 0.07, 0.117, 0.138349, 0.161, 0.22.
Con --iliquidos 1 sólo hay una cuenta, de rendimiento r y acceso continuo.
Un hogar elige tras observar el acceso y el costo de trabajo. Puede renunciar
al pago. Se permiten loterías justas entre dos carteras factibles, incluso
no adyacentes cuando la regla de patrimonio hace no cóncava la continuación.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import root
from .portafolio_ge_a6 import frontera
from .contraste_ahorro_adyacente_a6 import resolver_ahorro
from .portafolio_estacionario_usa_a6 import Calibracion, DATOS, malla

REGLAS = (
    "Sin programa",
    "Universal",
    "Sin empleo",
    "Con empleo",
    "Patrimonio bajo",
    "Ingreso laboral bajo",
)


@njit
def planes(
    g,
    valor,
    r,
    w,
    tau,
    pago,
    regla,
    limite,
    psi,
    F,
    casa,
    beta,
    spread,
    acceso,
    adyacente=False,
    renta=0.0,
    frisch=0.5,
    oferta=None,
    solo_jornada=False,
    limite_patrimonio=-1.0,
):
    lim_pat = limite if limite_patrimonio < 0.0 else limite_patrimonio
    M, Z = valor.shape
    if adyacente and len(g.k) != 1:
        raise ValueError("El contraste de ahorro adyacente requiere un activo")
    eventos = 4 if regla >= 6 else 2  # acceso y, para el quinto salarial, oferta
    forma = (2 * eventos, M, Z)
    lo = np.zeros(forma, np.int32)
    hi = np.zeros(forma, np.int32)
    f, c, n, tomar, probs = (
        np.zeros(forma),
        np.zeros(forma),
        np.zeros(forma),
        np.zeros(forma),
        np.zeros(forma),
    )
    nuevo = np.zeros_like(valor)
    costo = np.zeros_like(valor)
    caja = g.total + (1 - renta) * (r * g.total - spread * g.liquido)
    ev = beta * (valor @ g.P.T)
    todos = np.arange(M)
    nk = len(g.k)
    for j in range(Z):
        futuro = ev[:, j]
        wage = w * g.z[j]
        for evento in range(eventos):
            abierto = evento % 2
            prob_ac = acceso if abierto else 1.0 - acceso
            if regla >= 6:
                if oferta is None:
                    raise ValueError("Se requiere la oferta por productividad")
                prob_ac *= oferta[j] if evento >= 2 else 1 - oferta[j]
            if prob_ac == 0.0:
                continue
            for k in range(1 if abierto else nk):
                ids = todos if abierto else todos[k::nk]
                orden = g.orden if abierto else ids
                hull = orden if adyacente else frontera(g.total, futuro, orden)
                vals = np.empty((2, len(ids)))
                for empleo in range(int(solo_jornada), 2):
                    d = 2 * evento + empleo
                    salario = (1 - renta) * wage if empleo else 0.0
                    b = 0.0 if empleo else casa
                    recibe = (
                        regla == 1
                        or (regla == 2 and not empleo)
                        or (regla == 3 and empleo)
                        or regla == 4
                        or regla == 5
                        or (evento >= 2 and (regla == 6 or empleo))
                    )
                    # Un hogar puede trabajar sin cobrar aunque supere el tope de ingreso.
                    v, l, h, x, cc, nn = resolver_ahorro(
                        g.total,
                        futuro,
                        hull,
                        caja,
                        ids,
                        salario,
                        1 + tau,
                        False,
                        psi,
                        0.0,
                        1.0,
                        b,
                        adyacente,
                        frisch,
                    )
                    cobra = np.zeros(len(ids))
                    if recibe:
                        tope = min(1.0, limite / wage) if regla == 5 and empleo else 1.0
                        vo, ll, hh, xx, co, no = resolver_ahorro(
                            g.total,
                            futuro,
                            hull,
                            caja + pago,
                            ids,
                            salario,
                            1 + tau,
                            False,
                            psi,
                            max(0.0, (regla - 6) * 0.25),
                            tope,
                            b,
                            adyacente,
                            frisch,
                        )
                        for u, i in enumerate(ids):
                            if (regla != 4 or g.total[i] <= lim_pat) and vo[u] >= v[u]:
                                v[u], l[u], h[u], x[u], cc[u], nn[u] = (
                                    vo[u],
                                    ll[u],
                                    hh[u],
                                    xx[u],
                                    co[u],
                                    no[u],
                                )
                                cobra[u] = 1.0
                    vals[empleo] = v
                    for u, i in enumerate(ids):
                        lo[d, i, j], hi[d, i, j], f[d, i, j] = l[u], h[u], x[u]
                        c[d, i, j], n[d, i, j], tomar[d, i, j] = cc[u], nn[u], cobra[u]
                for u, i in enumerate(ids):
                    if solo_jornada:
                        probs[2 * evento + 1, i, j] = prob_ac
                        nuevo[i, j] += prob_ac * vals[1, u]
                        continue
                    dif = max(0.0, vals[1, u] - vals[0, u])
                    p = -np.expm1(-dif / F)
                    probs[2 * evento, i, j] = prob_ac * (1 - p)
                    probs[2 * evento + 1, i, j] = prob_ac * p
                    nuevo[i, j] += prob_ac * (vals[0, u] + dif - F * p)
                    costo[i, j] += prob_ac * (F * p - dif * np.exp(-dif / F))
    return nuevo, lo, hi, f, c, n, tomar, probs, costo


@njit
def transicion(P, x, lo, hi, f, probs, hacia_delante):
    out = np.zeros_like(x)
    xn = x if hacia_delante else x @ P.T
    for d in range(probs.shape[0]):
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                pr = probs[d, i, j]
                l, h, t = lo[d, i, j], hi[d, i, j], f[d, i, j]
                if hacia_delante:
                    out[l, j] += pr * (1 - t) * xn[i, j]
                    out[h, j] += pr * t * xn[i, j]
                else:
                    out[i, j] += pr * ((1 - t) * xn[l, j] + t * xn[h, j])
    return out @ P if hacia_delante else out


def economia(
    g,
    p,
    regla,
    limite,
    x,
    v,
    mu,
    psi,
    F,
    casa,
    spread,
    acceso,
    adyacente=False,
    renta=0.0,
    frisch=0.5,
    oferta=None,
    solo_jornada=False,
    limite_patrimonio=-1.0,
):
    r, tau, pago = x
    kl = (p.alpha / (r + p.delta)) ** (1 / (1 - p.alpha))
    w = (1 - p.alpha) * kl**p.alpha
    for _ in range(160):
        nv, lo, hi, f, c, n, toma, pr, costo = planes(
            g,
            v,
            r,
            w,
            tau,
            pago,
            regla,
            limite,
            psi,
            F,
            casa,
            p.beta,
            spread,
            acceso,
            adyacente,
            renta,
            frisch,
            oferta,
            solo_jornada,
            limite_patrimonio,
        )
        bell = np.max(abs(nv - v))
        activos = pr > 0
        invc = np.divide(1.0, c, out=np.zeros_like(c), where=c > 0)
        uc = -(pr * invc).sum(axis=0)
        flujo = (
            uc
            - (pr * psi * n ** (1 + 1 / frisch) / (1 + 1 / frisch)).sum(axis=0)
            - costo
        )
        if bell < 8e-10:
            break
        for _ in range(45):
            v = flujo + p.beta * transicion(g.P, v, lo, hi, f, pr, False)
    else:
        raise RuntimeError(f"Bellman {bell}")
    for _ in range(1800):
        sig = transicion(g.P, mu, lo, hi, f, pr, True)
        dmu = abs(sig - mu).sum()
        if dmu < 4e-12:
            break
        mu = sig
    else:
        # Una prueba patrimonial puede hacer muy lenta la iteración directa.
        # Resolver la misma ecuación de invariancia con masa unitaria y
        # certificar positividad y el residuo de la transición original.
        from scipy.sparse.linalg import LinearOperator, gmres

        forma = mu.shape
        inicial = mu.ravel().copy()
        inicial /= inicial.sum()

        def ecuacion(x):
            y = transicion(g.P, x.reshape(forma), lo, hi, f, pr, True)
            return x - y.ravel() + inicial * x.sum()

        operador = LinearOperator((mu.size, mu.size), matvec=ecuacion, dtype=float)
        x, info = gmres(
            operador,
            inicial,
            x0=inicial,
            rtol=3e-14,
            atol=1e-15,
            restart=55,
            maxiter=120,
        )
        if info or x.min() < -4e-10:
            raise RuntimeError(f"Distribución en Krylov: {info}, mínimo {x.min()}")
        mu = x.clip(0.0).reshape(forma)
        mu /= mu.sum()
        dmu = abs(transicion(g.P, mu, lo, hi, f, pr, True) - mu).sum()
        if dmu > 2e-10:
            raise RuntimeError(f"Distribución {dmu}")
    peso = pr * mu
    E = peso[1::2].sum()
    H = (peso * n).sum()
    L = (peso * n * g.z).sum()
    C = (c * peso).sum()
    compras = C - casa * (1 - E)
    B = (mu * g.liquido[:, None]).sum()
    K = (mu * g.total[:, None]).sum()
    Y = K**p.alpha * L ** (1 - p.alpha)
    cobra = (peso * toma).sum()
    ahorro = g.total[lo] * (1 - f) + g.total[hi] * f
    casa_rama = np.zeros_like(c)
    casa_rama[::2] = casa
    origen = g.total + (1 - renta) * (r * g.total - spread * g.liquido)
    errhog = (
        (1 + tau) * (c - casa_rama)
        + ahorro
        - origen[:, None]
        - (1 - renta) * w * g.z * n
        - pago * toma
    )
    if (
        c[activos].min() <= 0
        or (c - casa_rama)[activos].min() < -1e-8
        or abs(errhog[activos]).max() > 2e-8
        or abs(mu.sum() - 1) > 1e-9
    ):
        raise ArithmeticError("Presupuesto del hogar o masa")
    if regla == 5 and np.any((w * g.z * n > limite + 1e-10) & (toma > 0) & activos):
        raise ArithmeticError("El ingreso de un receptor excede el tope")
    res = dict(
        r=r,
        w=w,
        tasa=tau,
        pago=pago,
        empleo=E,
        horas=80 * H,
        horas_ocupado=80 * H / E,
        K=K,
        L=L,
        Y=Y,
        C=C,
        Cmerc=compras,
        cobran=cobra,
        liquido=B / K,
        psi=psi,
        F=F,
        capital=K - kl * L,
        bienes=Y + casa * (1 - E) - C - p.delta * K - spread * B,
        impuesto_consumo=tau,
        impuesto_renta=renta,
        base_renta=w * L + r * K - spread * B,
        gobierno=tau * compras + renta * (w * L + r * K - spread * B) - pago * cobra,
        gasto=pago * cobra,
        consumo_util=(mu * uc).sum(),
        utilidad=(mu * flujo).sum(),
        bellman=bell,
        distribucion=dmu,
        presupuesto_hogar=abs(errhog[activos]).max(),
        invariante_activos=abs((peso * ahorro).sum() - K),
        techo_b=mu[g.liquido == g.b[-1]].sum(),
        techo_k=mu[g.iliquido == g.k[-1]].sum() if len(g.k) > 1 else 0.0,
        error_valor=abs((1 - p.beta) * (mu * v).sum() - (mu * flujo).sum()),
    )
    return res, v, mu


def calcular(nb, nk, nz, riesgo=None, diferencial=0.004):
    p = Calibracion.desde_datos()
    if riesgo is not None:
        from dataclasses import replace

        p = replace(p, sigma=riesgo)
    g, _ = malla(nb, nk, p, nz=nz, bmax=50 if nk == 1 else 16, kmax=40)
    a = json.loads((DATOS / "a6_empleo_participacion_usa.json").read_text())[
        "referencia"
    ]
    casa = a["casa"]
    limite = 0.5 * a["w"] * a["L"] / a["empleo"]
    spread, acceso = (0.0, 1.0) if nk == 1 else (diferencial, 0.25)
    ss = None
    filas = {}
    Eobj, hobj = 0.7920914033235936, 42.63111293698267
    for regla, nombre in enumerate(REGLAS[:1] if riesgo is not None else REGLAS):
        if ss is None:
            v = np.full((len(g.total), nz), -20.0)
            mu = np.full_like(v, 1 / v.size)
        else:
            v, mu = ss[1:]

        def evaluar(x):
            nonlocal v, mu, datos
            if regla:
                r, tau, pago = x[0], x[1] * 0.01, x[2] * 0.01
                psi, F = ss[0]["psi"], ss[0]["F"]
            else:
                r, psi, F = x[0], np.exp(x[1]), np.exp(x[2])
                tau = pago = 0.0
            datos, v, mu = economia(
                g, p, regla, limite, (r, tau, pago), v, mu, psi, F, casa, spread, acceso
            )
            mercado = datos["capital"] / 3.4
            if regla:
                return np.array(
                    [
                        mercado,
                        (tau * datos["Cmerc"] - p.presupuesto) / p.presupuesto,
                        datos["gasto"] / p.presupuesto - 1,
                    ]
                )
            if riesgo is not None:
                return np.array([mercado, np.log(psi / a["psi"]), np.log(F / a["F"])])
            objetivos = [
                mercado,
                datos["empleo"] / Eobj - 1,
                datos["horas_ocupado"] / hobj - 1,
            ]
            return np.array(objetivos)

        datos = None
        x0 = (
            [0.08, np.log(a["psi"]), np.log(a["F"])]
            if not regla
            else [
                ss[0]["r"],
                0.4,
                p.presupuesto / (1, 0.2, 0.8, 0.2, 0.45)[regla - 1] * 100,
            ]
        )
        sol = root(evaluar, x0, tol=2e-9, options={"eps": 1e-8})
        resid = np.max(abs(evaluar(sol.x)))
        if resid > 2e-7:
            # La función de exceso cambia de pendiente cuando cambia la cartera óptima.
            for paso in (1e-11, 1e-13):
                sol = root(
                    evaluar, sol.x, tol=1e-10, options={"eps": paso, "factor": 0.01}
                )
                resid = np.max(abs(evaluar(sol.x)))
                if resid < 2e-7:
                    break
        if resid > 2e-7 or abs(datos["bienes"]) > 1e-7 or abs(datos["gobierno"]) > 1e-8:
            raise RuntimeError(f"{nombre}: {sol.message} {resid}, {datos}")
        if not regla:
            ss = datos.copy(), v.copy(), mu.copy()
        base = ss[0]
        # CRRA gamma=2: a horas fijas, U((1+g)c)-U(c)=E[1/c]*g/(1+g).
        delta = datos["utilidad"] - base["utilidad"]
        datos["cev_pct"] = 100 * delta / (-base["consumo_util"] - delta)
        filas[nombre] = datos
        print(
            nombre,
            "E,H,r,CEV",
            *[round(datos[k], 6) for k in ("empleo", "horas", "r", "cev_pct")],
            "liquidez",
            round(datos["liquido"], 5),
            flush=True,
        )
    return dict(
        malla=[nb, nk, nz],
        limite=limite,
        presupuesto=p.presupuesto,
        casa=casa,
        spread=spread,
        acceso=acceso,
        sigma=p.sigma,
        resultados=filas,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg, default in [("liquidos", 67), ("iliquidos", 37), ("estados", 15)]:
        parser.add_argument("--" + arg, type=int, default=default)
    parser.add_argument(
        "--riesgo",
        type=float,
        help="Sensibilidad sin programa, parámetros laborales fijos de un activo.",
    )
    parser.add_argument(
        "--diferencial",
        type=float,
        default=0.004,
        help="Diferencial anual de la cuenta líquida en el modelo de dos activos.",
    )
    parser.add_argument("--salida", type=Path, required=True)
    op = parser.parse_args()
    op.salida.write_text(
        json.dumps(
            calcular(op.liquidos, op.iliquidos, op.estados, op.riesgo, op.diferencial),
            indent=2,
        )
        + "\n"
    )

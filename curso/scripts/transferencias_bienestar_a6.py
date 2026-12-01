"""Bienestar de tres transferencias inesperadas de un año, con impuesto al consumo.

Este ejercicio usa la calibración ilustrativa previa a EE.UU. Para la comparación
de programas permanentes de las láminas, use scripts.programas_permanentes_usa_a6.

Desde la carpeta MAV: python -m scripts.transferencias_bienestar_a6
El año inicial define elegibilidad y cobertura. No hay deuda pública. Desde
el año siguiente los hogares vuelven al régimen sin impuestos ni transferencias.
"""

import csv
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from puremacro.vfi import lottery_push
from scipy.optimize import root

from .aiyagari_horas import resolver
from .transferencias_aiyagari import interpolar, utilidad

BETA, ALPHA, DELTA = 0.96, 0.36, 0.08
OFERTA = 0.04


def valor_estacionario(s, flujo):
    """Valor descontado de un flujo bajo las políticas y transición iniciales."""
    v = flujo / (1 - BETA)
    for _ in range(2000):
        nuevo = flujo + BETA * interpolar(s["a"], s["ap"], v @ s["P"].T)
        if abs(nuevo - v).max() < 1e-11:
            return nuevo
        v = nuevo
    raise RuntimeError("No convergió la evaluación del estado estacionario")


def hogar(s, R, wz, precio, pago, jornada_completa, marginal_futuro):
    """EGM condicional a cada alternativa: c, horas y activos de mañana."""
    a = s["a"]
    escala = np.sqrt(wz / (1.8 * precio))
    c_endo = (precio * marginal_futuro) ** -0.5
    n_endo = (
        np.ones_like(c_endo) if jornada_completa else np.minimum(1.0, escala / c_endo)
    )
    a_endo = (a[:, None] + precio * c_endo - wz * n_endo - pago) / R
    if np.any(np.diff(a_endo, axis=0) <= 0):
        raise RuntimeError("Malla endógena no monótona")
    ap = np.column_stack([np.interp(a, col, a) for col in a_endo.T])
    b = R * a[:, None] + pago - ap
    if jornada_completa:
        n = np.ones_like(b)
        c = (b + wz) / precio
    else:
        c_int = (b + np.sqrt(b * b + 4 * precio * wz * escala)) / (2 * precio)
        c = np.minimum(c_int, (b + wz) / precio)
        n = np.minimum(1.0, escala / c)
    if c.min() <= 0:
        raise ValueError("Consumo no positivo")
    return ap, c, n


def distribucion_q1(s):
    masa = s["mu"].sum(axis=1)
    cuota = np.clip(0.2 - (masa.cumsum() - masa), 0, masa)
    return np.divide(cuota, masa, out=np.zeros_like(cuota), where=masa > 0)[:, None]


def valores(s, pol, Vsig):
    ap, c, n = pol
    return utilidad(c, n) + BETA * interpolar(s["a"], ap, Vsig @ s["P"].T)


def transicion(s, Vss, q1, politica, B, x, guardar=False):
    """Backward: políticas. Forward: hogares, mercados y presupuesto fiscal."""
    a, z, P, mu0 = s["a"], np.exp(s["z"]), s["P"], s["mu"]
    logkl = x[:-1]
    tau = x[-1]
    kl = np.exp(logkl)
    R = 1 - DELTA + ALPHA * kl ** (ALPHA - 1)
    w = (1 - ALPHA) * kl**ALPHA
    T = len(kl)
    pols = []
    csig, Rsig, Vsig = s["c"], 1 + s["r"], Vss
    for t in range(T - 1, 0, -1):
        marginal = BETA * Rsig * (csig**-2 @ P.T)
        pol = hogar(s, R[t], w[t] * z, 1.0, 0.0, False, marginal)
        if politica == "Jornada completa" or guardar:
            Vsig = valores(s, pol, Vsig)
        pols.append(pol)
        csig, Rsig = pol[1], R[t]

    marginal = BETA * Rsig * (csig**-2 @ P.T)
    precio = 1 + tau
    sin = hogar(s, R[0], w[0] * z, precio, 0.0, False, marginal)
    pago = {
        "Universal": B,
        "Q1": B / 0.2,
        "Jornada completa": OFERTA,
        "Sin programa": 0.0,
    }[politica]
    con = hogar(
        s, R[0], w[0] * z, precio, pago, politica == "Jornada completa", marginal
    )
    if politica == "Jornada completa":
        v0, v1 = valores(s, sin, Vsig), valores(s, con, Vsig)
        receptores = q1 * (v1 > v0)
    else:
        receptores = q1 if politica == "Q1" else np.ones_like(mu0)
    gasto = pago * (mu0 * receptores).sum()
    C0 = (mu0 * ((1 - receptores) * sin[1] + receptores * con[1])).sum()
    L0 = (mu0 * z * ((1 - receptores) * sin[2] + receptores * con[2])).sum()

    mu = lottery_push(mu0 * (1 - receptores), sin[0], a, P) + lottery_push(
        mu0 * receptores, con[0], a, P
    )
    K = [s["K"]]
    L = [L0]
    C = [C0]
    if guardar:
        A = [(mu0 * ((1 - receptores) * sin[0] + receptores * con[0])).sum()]
        M = [mu0.sum()]

        # Presupuesto individual de cada alternativa antes de la decisión.
        def error_hogar(pol, pago):
            ap, c, n = pol
            return abs(precio * c + ap - R[0] * a[:, None] - w[0] * z * n - pago).max()

        error_hh = [max(error_hogar(sin, 0.0), error_hogar(con, pago))]
    for t, (ap, c, n) in enumerate(reversed(pols), start=1):
        if guardar:
            A.append((mu * ap).sum())
            M.append(mu.sum())
            error_hh.append(abs(c + ap - R[t] * a[:, None] - w[t] * z * n).max())
        K.append((mu * a[:, None]).sum())
        L.append((mu * z * n).sum())
        C.append((mu * c).sum())
        mu = lottery_push(mu, ap, a, P)
    K, L, C = map(np.asarray, (K, L, C))
    residuo = np.r_[np.log(K / L) - logkl, gasto / C0 - tau]
    if not guardar:
        return residuo
    if politica != "Jornada completa":
        v0, v1 = valores(s, sin, Vsig), valores(s, con, Vsig)
    v = (1 - receptores) * v0 + receptores * v1
    # Para Q1 usamos la asignación dentro del nodo fronterizo, no una segunda
    # lotería independiente para pertenecer al grupo que se está evaluando.
    if politica == "Q1":
        vq1 = v1
    elif politica == "Jornada completa":
        vq1 = np.maximum(v0, v1)
    else:
        vq1 = v
    kfin = (mu * a[:, None]).sum()
    Ksig = np.r_[K[1:], kfin]
    Y = K**ALPHA * L ** (1 - ALPHA)
    impuesto = np.r_[tau, np.zeros(T - 1)]
    pagos = np.r_[gasto, np.zeros(T - 1)]
    recaudacion = impuesto * C
    errores = dict(
        capital=np.asarray(A) - Ksig,
        salario=w - (1 - ALPHA) * Y / L,
        tasa=R - 1 - (ALPHA * Y / K - DELTA),
        gobierno=pagos - recaudacion,
        bienes=Y + (1 - DELTA) * K - C - Ksig,
        hogar=error_hh,
        masa=np.asarray(M) - 1,
    )
    max_error = {k: float(np.max(np.abs(e))) for k, e in errores.items()}
    if (
        not all(np.isfinite(list(max_error.values())))
        or max(max_error.values()) > 2e-8
        or max_error["gobierno"] > 2e-9
        or abs(mu.sum() - 1) > 1e-9
    ):
        raise RuntimeError(f"Falló la comprobación por fecha: {max_error}")
    senda = dict(
        K=K,
        K_siguiente=Ksig,
        ahorro=A,
        L=L,
        Y=Y,
        C=C,
        r=R - 1,
        w=w,
        tau=impuesto,
        pagos=pagos,
        recaudacion=recaudacion,
        **{f"error_{k}": v for k, v in errores.items()},
    )
    return dict(
        gasto=gasto,
        tau=tau,
        v=v,
        vq1=vq1,
        kfin=kfin,
        cobertura=(mu0 * receptores).sum(),
        bienes=max_error["bienes"],
        max_error_capital=max_error["capital"],
        max_error_salario=max_error["salario"],
        max_error_tasa=max_error["tasa"],
        max_error_gobierno=max_error["gobierno"],
        max_error_hogar=max_error["hogar"],
        max_error_masa=max_error["masa"],
        senda=senda,
        gobierno=gasto - tau * C0,
        error_kl=abs(residuo[:-1]).max(),
        desv_terminal=kfin / s["K"] - 1,
    )


def experimento(n_a=1000, T=150, *, incluir_sendas=False):
    s = resolver(n_a=n_a)
    Vss = valor_estacionario(s, utilidad(s["c"], s["n"]))
    base_consumo = valor_estacionario(s, 1 / s["c"])
    q1 = distribucion_q1(s)
    mu = s["mu"]
    inicio = np.r_[np.full(T, np.log(s["K"] / s["L"])), 0.005]

    def resolver_camino(politica, B):
        def residuos(x):
            return transicion(s, Vss, q1, politica, B, x)

        ajuste = root(
            residuos,
            inicio,
            method="anderson",
            options={"fatol": 2e-10, "maxiter": 125, "jac_options": {"alpha": 0.55}},
        )
        if not ajuste.success or abs(residuos(ajuste.x)).max() > 1e-8:
            raise RuntimeError(
                f"Sin convergencia en {politica}: residuo {abs(residuos(ajuste.x)).max():.3g}. "
                "En mallas gruesas el salto de asistencia de un nodo puede impedir "
                "el vaciado con decisiones puras. Refine la malla de activos."
            )
        return transicion(s, Vss, q1, politica, B, ajuste.x, guardar=True)

    # El contrato con requisito determina B. En los otros dos programas tanto
    # presupuesto como composición de la población inicial siguen idénticos.
    condicion = resolver_camino("Jornada completa", 0.0)
    B = condicion["gasto"]
    for nombre, res in (
        ("Universal", resolver_camino("Universal", B)),
        ("Q1", resolver_camino("Q1", B)),
        ("Jornada completa", condicion),
    ):
        # M = suma descontada de 1/c con la política inicial del grupo.
        # W(c*(1+lambda),n)-W(c,n)=M*lambda/(1+lambda).
        delta = (mu * (res.pop("v") - Vss)).sum()
        delta_q1 = (mu * q1 * (res.pop("vq1") - Vss)).sum()
        D = (mu * base_consumo).sum()
        D_q1 = (mu * q1 * base_consumo).sum()

        def equivalente(d, m):
            return 10000 * d / (m - d)

        senda = res.pop("senda")
        impacto_consumo = (senda["C"][0] - (mu * s["c"]).sum()) / B
        impacto_ahorro = (senda["ahorro"][0] - (mu * s["ap"]).sum()) / B
        impacto_ingreso = (senda["w"][0] * senda["L"][0] - s["w"] * s["L"]) / B
        impacto_renta = (senda["r"][0] - s["r"]) * s["K"] / B
        ingreso_bruto = (
            impacto_ingreso + impacto_renta + 1 - senda["recaudacion"][0] / B
        )
        if not np.isclose(
            impacto_consumo + impacto_ahorro, ingreso_bruto, atol=1e-7, rtol=0
        ):
            raise RuntimeError("No cuadra la identidad de ingresos e impactos por peso")
        if incluir_sendas:
            res["senda"] = senda
        yield dict(
            programa=nombre,
            n_activos=n_a,
            horizonte=T,
            pago_receptor=res["gasto"] / res["cobertura"],
            dC_sobre_B=impacto_consumo,
            dA_sobre_B=impacto_ahorro,
            dW_L_sobre_B=impacto_ingreso,
            K_dr_sobre_B=impacto_renta,
            cev_todos_pb=equivalente(delta, D),
            cev_q1_pb=equivalente(delta_q1, D_q1),
            cev_resto_pb=equivalente(delta - delta_q1, D - D_q1),
            **res,
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--activos", type=int, default=1000)
    p.add_argument("--periodos", type=int, default=150)
    p.add_argument(
        "--sendas",
        type=Path,
        help="guardar cantidades, precios y residuos de cada año en CSV",
    )
    args = p.parse_args()
    if args.activos < 2 or args.periodos < 2:
        p.error("Los nodos de activos y el horizonte deben ser mayores que uno")
    filas = list(
        experimento(args.activos, args.periodos, incluir_sendas=args.sendas is not None)
    )
    if args.sendas is not None:
        with args.sendas.open("w", newline="", encoding="utf-8") as archivo:
            campos = ["programa", "t", *filas[0]["senda"].keys()]
            detalle = csv.DictWriter(archivo, fieldnames=campos)
            detalle.writeheader()
            for fila in filas:
                senda = fila.pop("senda")
                for t in range(args.periodos):
                    detalle.writerow(
                        dict(
                            programa=fila["programa"],
                            t=t,
                            **{k: v[t] for k, v in senda.items()},
                        )
                    )
    salida = csv.DictWriter(sys.stdout, fieldnames=list(filas[0]))
    salida.writeheader()
    salida.writerows(filas)

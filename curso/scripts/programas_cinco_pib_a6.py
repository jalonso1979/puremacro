"""Equilibrios anuales con empleo, jornada y gasto igual al 5% del PIB de cada régimen.

python -m scripts.programas_cinco_pib_a6 --malla 320 1 15 --impuesto consumo --salida datos.json
python -m scripts.programas_cinco_pib_a6 --cuadros --salida notebooks/data_curso/a6_programas_cinco_pib.json
python -m scripts.programas_cinco_pib_a6 --malla 280 1 15 --frisch 0.25 --riesgo --salida riesgo.json
"""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, root

from .portafolio_estacionario_usa_a6 import Calibracion, DATOS, elegibilidad, malla
from .portafolio_ge_a6 import fraccion_patrimonio, fraccion_quintil
from .reglas_empleo_cartera_a6 import REGLAS, economia, planes, transicion

NOMBRES = REGLAS + ("Quinto salarial", "Quinto, 20 horas", "Quinto, 40 horas")
GASTO_PIB = 0.05
REF = json.loads((DATOS / "a6_empleo_participacion_usa.json").read_text())["referencia"]
RANGOS = {"P0–P1": (0, .01), "Q1": (0, .20), "Q5": (.80, 1), "P99–P100": (.99, 1)}


def resolver(
    nb,
    nk,
    nz,
    impuesto,
    reglas,
    frisch=0.5,
    riesgo=False,
    solo_jornada=False,
    inicio=None,
    progreso=None,
    calibrar_liquidez=False,
    por_patrimonio=False,
    diferencial=.004,
    prob_acceso=.25,
    trabajo_fijo=None,
    limite_patrimonio=None,
):
    p = Calibracion.desde_datos()
    g, prob = malla(nb, nk, p, nz=nz, bmax=50 if nk == 1 else 16, kmax=40)
    oferta = elegibilidad(prob)
    spread, acceso = (0.0, 1.0) if nk == 1 else (diferencial, prob_acceso)
    if not 0 < acceso <= 1 or spread < 0 or (calibrar_liquidez and spread == 0):
        raise ValueError("Revise la probabilidad de acceso y el diferencial inicial.")
    casa = 0.0 if solo_jornada else REF["casa"]
    limite = 0.5 * REF["w"] * REF["L"] / REF["empleo"]
    lim_pat = -1.0 if limite_patrimonio is None else float(limite_patrimonio)
    v = np.full((len(g.total), nz), -20.0)
    mu = np.full_like(v, 1 / v.size)
    objetivo_e, objetivo_h = 0.7920914033235936, 42.63111293698267

    def cerrar(func, x0, fiscal=False):
        x = x0
        if np.max(np.abs(func(x))) < 9e-8:
            return
        for eps, factor in [(1e-8, 0.12), (1e-10, 0.02), (1e-12, 0.01)]:
            sol = root(func, x, tol=1e-9, options={"eps": eps, "factor": factor})
            x = sol.x
            residual = np.max(np.abs(func(x)))
            if residual < 9e-8:
                return
        if fiscal:
            # Los umbrales de cobro pueden cambiar la cartera óptima cerca
            # de la raíz. Se prueban diferencias centradas y otro punto inicial.
            for escala in (1.0, 1.008, .992):
                z = least_squares(func, np.asarray(x0)*escala, jac="3-point",
                                  diff_step=1e-5, xtol=2e-13, ftol=2e-13, gtol=2e-13,
                                  max_nfev=60)
                residual = np.max(abs(np.asarray(func(z.x))))
                if residual < 9e-8:
                    return
        raise ValueError(f"Equilibrio: {residual:.4g}, {x}: {sol.message}")

    def actualizar(r, psi, F, tasa=0.0, pago=0.0):
        nonlocal v, mu, d
        tc, ty = (tasa, 0.0) if impuesto == "consumo" else (0.0, tasa)
        d, v, mu = economia(
            g,
            p,
            regla,
            limite,
            (r, tc, pago),
            v,
            mu,
            psi,
            F,
            casa,
            spread,
            acceso,
            renta=ty,
            frisch=frisch,
            oferta=oferta,
            solo_jornada=solo_jornada,
            limite_patrimonio=lim_pat,
        )

    ajustar_spread = calibrar_liquidez
    mejor_error, mejor_x = np.inf, None

    def calibrar(x):
        nonlocal spread
        nonlocal mejor_error, mejor_x
        if trabajo_fijo is not None:
            actualizar(x[0], *trabajo_fijo)
            return np.array([d["capital"]/3.4])
        if ajustar_spread:
            spread = np.exp(x[3])
        if solo_jornada:
            actualizar(x[0], np.exp(x[1]), 0.0)
            return [d["capital"] / 3.4, d["horas"] / (objetivo_e * objetivo_h) - 1]
        actualizar(x[0], np.exp(x[1]), np.exp(x[2]))
        resid = [
            d["capital"] / 3.4,
            d["empleo"] / objetivo_e - 1,
            d["horas_ocupado"] / objetivo_h - 1,
        ]
        if ajustar_spread:
            resid.append(d["liquido"]/p.objetivo_liquido - 1)
            error = max(abs(np.asarray(resid)))
            if error < mejor_error:
                mejor_error, mejor_x = error, x.copy()
        return resid

    regla, d = 0, {}
    psi_inicial = REF["psi"] * (objetivo_h / 80) ** (2 - 1 / frisch)
    x0 = [REF["r"], np.log(psi_inicial)]
    if not solo_jornada:
        x0.append(np.log(REF["F"]))
    if inicio and NOMBRES[0] in inicio:
        s = inicio[NOMBRES[0]]
        x0 = [s["r"], np.log(s["psi"])]
        if not solo_jornada:
            x0.append(np.log(s["F"]))
    if calibrar_liquidez:
        if nk < 2 or solo_jornada:
            raise ValueError("La calibración de liquidez requiere dos cuentas y participación.")
        x0.append(np.log(spread))
    if trabajo_fijo is not None:
        if calibrar_liquidez or solo_jornada or min(trabajo_fijo) <= 0:
            raise ValueError("Para comprobar otra malla, fije el diferencial y los dos costos laborales positivos.")
        x0 = x0[:1]
    try:
        cerrar(calibrar, x0)
    except ValueError:
        if not ajustar_spread or mejor_x is None:
            raise
        # La elección discreta de cartera puede saltarse la cuota líquida exacta.
        # Cerramos los mercados y ajustamos los dos momentos laborales a cada
        # diferencial cercano. La cuota SCF entonces se compara con su valor observado.
        ajustar_spread = False
        centro = round(np.exp(mejor_x[3]), 5)
        for paso in (0, 1, -1, 2, -2, 5, -5, 10, -10):
            spread = centro + paso*1e-5
            try:
                cerrar(calibrar, mejor_x[:3])
            except ValueError:
                continue
            if abs(d["liquido"]-p.objetivo_liquido) <= .001:
                break
        else:
            raise ValueError("No se obtuvo equilibrio a menos de 0.10 puntos de la cuota SCF.")
    base, v0, mu0 = d.copy(), v.copy(), mu.copy()
    psi, F = base["psi"], base["F"]
    if riesgo:
        filas = []
        for sigma in [0.07, 0.117, Calibracion.desde_datos().sigma, 0.161, 0.22]:
            p = replace(p, sigma=sigma)
            g, _ = malla(nb, nk, p, nz=nz, bmax=50 if nk == 1 else 16, kmax=40)

            def mercado(x):
                actualizar(x[0], psi, F)
                return [d["capital"] / 3.4]

            cerrar(mercado, [base["r"]])
            assert abs(d["bienes"]) < 1e-7
            filas.append({"sigma": sigma, **d})
            print(frisch, sigma, d["r"], d["horas"], flush=True)
        return dict(malla=[nb, nk, nz], frisch=frisch, base=base, resultados=filas)

    base = d.copy()
    if limite_patrimonio is None:
        # Calibración intuitiva: Q1 del patrimonio inicial sin programa (P20).
        marg_a = mu0.sum(axis=1)
        ord_a = g.orden if nk > 1 else np.arange(len(g.total))
        cdf_a = np.cumsum(marg_a[ord_a])
        lim_pat = float(g.total[ord_a[np.searchsorted(cdf_a, 0.20)]])
    # Valor presente de la utilidad de consumo del Q1 inicial para su CEV
    # a precios permanentes, incluyendo los cambios futuros de estado.
    _, lo, hi, f, c, n, toma, pr, costo = planes(
        g,
        v0,
        base["r"],
        base["w"],
        0.0,
        0.0,
        0,
        limite,
        psi,
        F,
        casa,
        p.beta,
        spread,
        acceso,
        False,
        0.0,
        frisch,
        oferta,
        solo_jornada,
        lim_pat,
    )
    uc = -np.divide(pr, c, out=np.zeros_like(c), where=c > 0).sum(axis=0)
    Uc = uc / (1 - p.beta)
    for _ in range(1000):
        sig = uc + p.beta * transicion(g.P, Uc, lo, hi, f, pr, False)
        if abs(sig - Uc).max() < 1e-10:
            break
        Uc = sig
    peso0 = mu0 * fraccion_quintil(g, mu0)
    base["cev_pct"] = base["cev_q1"] = 0.0
    if por_patrimonio:
        pesos = {k: mu0*fraccion_patrimonio(g, mu0, *inter) for k, inter in RANGOS.items()}
        pesos["Total"] = mu0
        def perfiles(nivel, valor, regla, cc, nn, toma, pr):
            empleo = pr[1::2].sum(axis=0)
            horas = (pr * nn).sum(axis=0)
            compras = (pr * cc).sum(axis=0) - casa * (1-empleo)
            ingreso = (1-nivel["impuesto_renta"]) * (
                nivel["w"]*g.z*horas + (nivel["r"]*g.total-spread*g.liquido)[:, None]
            ) + nivel["pago"] * (pr*toma).sum(axis=0)
            out = {}
            for k, peso in pesos.items():
                def media(x):
                    return float((peso*x).sum()/peso.sum())
                cambio = media(valor-v0)
                out[k] = dict(compras=media(compras), renta_disponible=media(ingreso),
                              horas=80*media(horas), empleo=100*media(empleo),
                              cev=100*cambio/(-media(Uc)-cambio))
            if regla == 0:
                np.testing.assert_allclose([out["Total"][k] for k in ("compras","renta_disponible","horas","empleo")],
                                           [nivel["Cmerc"],nivel["base_renta"],nivel["horas"],100*nivel["empleo"]], rtol=2e-7)
            return out
        base["grupos_iniciales"] = perfiles(base, v0, 0, c, n, toma, pr)
        mensual = base["w"]*base["L"]/12
        liquidez_baja = g.liquido <= mensual/2
        iliquido_alto = g.iliquido >= mensual
        base["grupos_liquidez"] = {
            "poca_liquidez_y_poco_iliquido": float(mu0[liquidez_baja & ~iliquido_alto].sum()),
            "poca_liquidez_con_iliquido": float(mu0[liquidez_baja & iliquido_alto].sum()),
            "con_colchon_liquido": float(mu0[~liquidez_baja].sum()),
        }
        np.testing.assert_allclose(sum(base["grupos_liquidez"].values()), 1, atol=1e-9)
        base["poca_liquidez_con_iliquido"] = base["grupos_liquidez"]["poca_liquidez_con_iliquido"]
        base["masa_cero"] = float(mu0[g.total == 0].sum())
    filas = {NOMBRES[0]: base}
    for regla in reglas:
        if solo_jornada and regla == 2:
            raise ValueError("Sin receptores cuando se exige trabajar en el referente")
        v, mu = v0.copy(), mu0.copy()

        def mercados(x):
            r, tasa, pago = x
            actualizar(r, psi, F, tasa, pago)
            B = GASTO_PIB * d["Y"]
            return [d["capital"] / 3.4, d["gobierno"] / B, d["gasto"] / B - 1]

        q = (1, 0.36, 0.82, 0.55, 0.43, 0.20, 0.17, 0.16)[regla - 1]
        x0 = [base["r"], 0.056, GASTO_PIB * base["Y"] / q]
        if inicio and NOMBRES[regla] in inicio:
            anterior = inicio[NOMBRES[regla]]
            x0 = [anterior["r"], anterior["impuesto_" + impuesto], anterior["pago"]]
        cerrar(mercados, x0, fiscal=True)
        if abs(d["gobierno"]) > 1e-8 or abs(d["bienes"]) > 1e-7:
            raise ArithmeticError(d)
        du = d["utilidad"] - base["utilidad"]
        d["cev_pct"] = 100 * du / (-base["consumo_util"] - du)
        duq = (peso0 * (v - v0)).sum()
        d["cev_q1"] = 100 * duq / (-(peso0 * Uc).sum() - duq)
        if por_patrimonio:
            _, _, _, _, cc, nn, toma, pr, _ = planes(
                g, v, d["r"], d["w"], d["impuesto_consumo"], d["pago"], regla,
                limite, psi, F, casa, p.beta, spread, acceso, False, d["impuesto_renta"],
                frisch, oferta, solo_jornada, lim_pat)
            d["grupos_iniciales"] = perfiles(d, v, regla, cc, nn, toma, pr)
            np.testing.assert_allclose(d["grupos_iniciales"]["Q1"]["cev"], d["cev_q1"], atol=1e-8)
        filas[NOMBRES[regla]] = d
        if progreso is not None:
            progreso.write_text(json.dumps(filas, indent=2, ensure_ascii=False) + "\n")
        print(nk, impuesto, NOMBRES[regla], d["cev_pct"], d["empleo"], flush=True)
    return dict(
        malla=[nb, nk, nz],
        solo_jornada=solo_jornada,
        impuesto=impuesto,
        gasto_sobre_pib=GASTO_PIB,
        limite=limite,
        limite_patrimonio=lim_pat,
        casa=casa,
        diferencial=spread,
        acceso=acceso,
        resultados=filas,
    )


def calibracion_cartera(tabla):
    base = tabla["resultados"]["Sin programa"]
    scf = json.loads((DATOS / "a6_usa_liquidez_scf.json").read_text())["estimaciones"]
    trabajo = json.loads((DATOS / "a6_empleo_participacion_usa.json").read_text())["objetivos_scf_2022"]
    return dict(
        malla=tabla["malla"], acceso=tabla["acceso"], diferencial=tabla["diferencial"],
        psi=base["psi"], F=base["F"],
        objetivos=dict(**trabajo, fraccion_liquida=scf["fraccion_liquida_no_negativa"]),
        modelo=dict(empleo=base["empleo"], horas_ocupados=base["horas_ocupado"],
                    fraccion_liquida=base["liquido"]),
        poca_liquidez_con_iliquido=dict(scf=scf["ricos_al_dia"], modelo=base["poca_liquidez_con_iliquido"]),
        grupos_liquidez=dict(modelo=base["grupos_liquidez"], scf={
            "poca_liquidez_y_poco_iliquido": scf["pobres_al_dia"],
            "poca_liquidez_con_iliquido": scf["ricos_al_dia"],
            "con_colchon_liquido": scf["con_liquidez"],
        }),
    )


def cuadros(archivo=None):
    """Resuelve hogares, distribuciones y mercados en las mallas de cada cuadro.

    El archivo de partida aporta la especificación y precios iniciales. Cada
    solución vuelve a calcular las políticas, sus momentos y los residuos.
    """
    previo = json.loads((archivo or DATOS / "a6_programas_cinco_pib.json").read_text())

    def recalcular(tabla, grupos=False, lim_pat=None):
        filas = tabla["resultados"]
        base = filas["Sin programa"]
        reglas = [i for i, nombre in enumerate(NOMBRES) if i and nombre in filas]
        dos = tabla["malla"][1] > 1
        return resolver(*tabla["malla"], tabla["impuesto"], reglas, inicio=filas,
                        solo_jornada=tabla.get("solo_jornada", False), por_patrimonio=grupos,
                        diferencial=tabla["diferencial"], prob_acceso=tabla["acceso"],
                        trabajo_fijo=(base["psi"], base["F"]) if dos else None,
                        limite_patrimonio=lim_pat)

    un_activo = [recalcular(tabla, True) for tabla in previo["un_activo"]]
    dos = {t: [recalcular(tabla, True) for tabla in tablas]
           for t, tablas in previo["dos_activos"].items()}
    principal = next(tabla for tabla in dos["consumo"] if "Quinto salarial" in tabla["resultados"])
    return dict(
        escala=previo["escala"],
        grupos_iniciales=previo["grupos_iniciales"],
        calibracion_dos_cuentas=calibracion_cartera(principal),
        un_activo=un_activo,
        dos_activos=dos,
        solo_jornada=[recalcular(tabla) for tabla in previo["solo_jornada"]],
        sensibilidad_un_activo=[recalcular(tabla) for tabla in previo["sensibilidad_un_activo"]],
        sensibilidad_acceso=[recalcular(tabla, True) for tabla in previo["sensibilidad_acceso"]],
    )


def escribir_patrimonio(datos, ruta):
    """Niveles y cambios de los cuatro grupos iniciales en los 32 regímenes."""
    filas = []
    tablas = datos["un_activo"] + [t for bloques in datos["dos_activos"].values() for t in bloques]
    for tabla in tablas:
        resultados = tabla["resultados"]
        base = resultados["Sin programa"]["grupos_iniciales"]
        for regla, resultado in resultados.items():
            if regla == "Sin programa":
                continue
            for grupo in RANGOS:
                antes, despues = base[grupo], resultado["grupos_iniciales"][grupo]
                fila = dict(cuentas=1 if tabla["malla"][1] == 1 else 2,
                            impuesto=tabla["impuesto"], regla=regla, patrimonio_inicial=grupo)
                for k, unidad in (("compras", "pct"), ("renta_disponible", "pct"),
                                  ("horas", "horas_semana"), ("empleo", "pp")):
                    fila[k+"_sin_programa"] = antes[k]
                    fila[k+"_con_programa"] = despues[k]
                    cambio = 100*(despues[k]/antes[k]-1) if unidad == "pct" else despues[k]-antes[k]
                    fila[k+"_cambio_"+unidad] = cambio
                fila["bienestar_cev_pct"] = despues["cev"]
                filas.append(fila)
    filas.sort(key=lambda f: (f["cuentas"], f["impuesto"], NOMBRES.index(f["regla"]),
                               list(RANGOS).index(f["patrimonio_inicial"])))
    with ruta.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, filas[0], lineterminator="\n")
        w.writeheader()
        w.writerows(filas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--malla", type=int, nargs=3, default=[320, 1, 15])
    ap.add_argument(
        "--cuadros",
        action="store_true",
        help="Replica todos los cuadros fiscales, incluyendo las mallas de sensibilidad.",
    )
    ap.add_argument("--impuesto", choices=["consumo", "renta"], default="consumo")
    ap.add_argument(
        "--reglas", type=int, nargs="+", choices=range(1, 9), default=list(range(1, 9))
    )
    ap.add_argument("--frisch", type=float, default=0.5)
    ap.add_argument("--solo-jornada", action="store_true")
    ap.add_argument("--riesgo", action="store_true")
    ap.add_argument("--calibrar-liquidez", action="store_true",
                    help="Ajusta el diferencial de dos cuentas a la fracción líquida de la SCF.")
    ap.add_argument("--por-patrimonio", action="store_true",
                    help="Calcula consumo, ingreso, trabajo y bienestar para rangos iniciales de riqueza.")
    ap.add_argument("--diferencial", type=float, default=.004,
                    help="Costo anual de la cuenta líquida, o valor inicial si se calibra.")
    ap.add_argument("--acceso", type=float, default=.25, help="Probabilidad anual de ajustar el principal ilíquido.")
    ap.add_argument("--trabajo-fijo", type=float, nargs=2, metavar=("PSI","F"),
                    help="Mantiene los costos laborales al comprobar una malla alternativa.")
    ap.add_argument(
        "--progreso",
        type=Path,
        help="Guarda los equilibrios aceptados al completar cada regla.",
    )
    ap.add_argument(
        "--inicio",
        type=Path,
        help="Equilibrios previos usados sólo como punto inicial.",
    )
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--csv-patrimonio", type=Path, help="Exporta los cuatro grupos de cada política con --cuadros.")
    op = ap.parse_args()
    if op.cuadros:
        datos = cuadros(op.inicio)
        if op.csv_patrimonio:
            escribir_patrimonio(datos, op.csv_patrimonio)
    else:
        if op.csv_patrimonio:
            ap.error("--csv-patrimonio requiere --cuadros.")
        inicio = json.loads(op.inicio.read_text())["resultados"] if op.inicio else None
        datos = resolver(
            *op.malla,
            op.impuesto,
            op.reglas,
            op.frisch,
            op.riesgo,
            op.solo_jornada,
            inicio,
            op.progreso,
            op.calibrar_liquidez,
            op.por_patrimonio,
            op.diferencial,
            op.acceso,
            op.trabajo_fijo,
        )
    op.salida.write_text(
        json.dumps(datos, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )

"""Comprueba la jornada por ocupado del modelo de Krusell–Smith de la clase.

python -m scripts.diagnostico_jornada_ks_a6 --salida jornada.json
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from statsmodels.tsa.filters.hp_filter import hpfilter

from .ciclos_ks_participacion_a6 import intervalo, reglas, resolver_hogar, secuencia, simular
from .portafolio_estacionario_usa_a6 import Calibracion, DATOS, malla


def ciclos(Y, H, E):
    # El filtro es lineal. Aplicado a los tres logaritmos debe dar h = H - E
    # incluso si la serie por ocupado se construye primero en niveles.
    series = [hpfilter(100*np.log(v), lamb=6.25)[0][30:-30] for v in (Y, H, E, H/E)]
    y, horas, empleo, jornada = series
    np.testing.assert_allclose(horas-empleo, jornada, atol=5e-11)
    out = {}
    for nombre, v in zip(("H", "E", "horas_ocupado"), series[1:]):
        out[nombre] = dict(de=float(v.std()), corr_y=float(np.corrcoef(v, y)[0, 1]),
                           pendiente_y=float(np.cov(v, y, ddof=0)[0, 1]/y.var()))
    np.testing.assert_allclose(out["H"]["pendiente_y"]-out["E"]["pendiente_y"],
                               out["horas_ocupado"]["pendiente_y"], atol=1e-10)
    return out


def contraste_impacto(mu, a, kg, N, E, centro):
    # Se conserva el mismo costo individual de trabajar en ambos estados.
    K = float((mu * a[:, None]).sum())
    i, f = intervalo(kg, K)
    masa = np.array([1-f, f])[:, None, None] * mu
    def grupos(estado):
        prob = E[estado, i:i+2]
        jornada = np.divide(80*N[estado, i:i+2], prob,
                            out=np.zeros_like(prob), where=prob>0)
        return masa*prob, jornada
    m0, h0 = grupos(centro)
    m1, h1 = grupos(centro+1)
    ambos, entran, salen = np.minimum(m0, m1), (m1-m0).clip(0), (m0-m1).clip(0)
    antes, despues = (m0*h0).sum()/m0.sum(), (m1*h1).sum()/m1.sum()
    dentro = (ambos*(h1-h0)).sum()/m1.sum()
    entrada = (entran*(h1-antes)).sum()/m1.sum()
    salida = -(salen*(h0-antes)).sum()/m1.sum()
    np.testing.assert_allclose(dentro+entrada+salida, despues-antes, atol=1e-10)
    return dict(antes=antes, despues=despues, empleo_antes=m0.sum(), empleo_despues=m1.sum(),
                cambio_horas=despues-antes, jornadas_comunes=dentro,
                composicion_entradas=entrada, composicion_salidas=salida,
                horas_medias_entrantes=(entran*h1).sum()/entran.sum() if entran.sum()>0 else None,
                masa_entrante=entran.sum(), masa_saliente=salen.sum())


def auditar(archivo):
    d = json.loads(archivo.read_text())
    na, nz, nk, ns = d["malla"]
    p = Calibracion.desde_datos()
    micro, pi = malla(na, 1, p, nz=nz, bmax=60)
    agg, _ = malla(3, 1, replace(p, rho=d["ptf_rho"], sigma=d["ptf_sigma"]), nz=ns)
    hogar = json.loads((DATOS/"a6_reglas_participacion_un_activo.json").read_text())
    ref = hogar["resultados"]["Sin programa"]
    ks, ls = ref["K"], ref["L"]
    kg = ks*np.exp(np.linspace(-.13, .13, nk))
    sf, lab = reglas(np.asarray(d["leyes"]), kg, ks, ls)
    par = (p.alpha, p.delta, p.beta, ref["psi"], ref["F"], hogar["casa"])
    a, z, P = micro.b, micro.z, micro.P
    V = np.full((ns, nk, na, nz), -20.)
    _, pol, err = resolver_hogar(V, agg.P, P, kg, a, z, agg.z, sf, lab, par)
    mu0 = np.zeros((na,nz))
    j, f = intervalo(a, ks)
    mu0[j], mu0[j+1] = (1-f)*pi, f*pi
    muestras = []
    for semilla in (d["semilla"]+1, d["semilla"]+129):
        hist = secuencia(agg.P, d["validacion"]+250, semilla)
        serie, _ = simular(hist, a, z, P, kg, mu0, *pol)
        K, _, L, E, H, _ = serie[250:].T
        Y = agg.z[hist[250:]]*K**p.alpha*L**(1-p.alpha)
        muestras.append(dict(semilla=semilla, resultados=ciclos(Y, H, E)))
    for nombre, val in muestras[0]["resultados"].items():
        np.testing.assert_allclose(val["corr_y"], d["HA"][nombre]["corr_y"], atol=1e-5)
    _, mu_ref = simular(np.full(350, ns//2), a, z, P, kg, mu0, *pol)
    impacto = contraste_impacto(mu_ref, a, kg, pol[4], pol[5], ns//2)
    impacto.update(ptf_antes=agg.z[ns//2], ptf_despues=agg.z[ns//2+1])
    np.testing.assert_allclose([impacto["antes"],impacto["despues"]],
                               [r["horas_ocupado"] for r in d["impactos"][ns//2:ns//2+2]], atol=2e-5)
    return dict(malla=d["malla"], bellman=err, anios_validacion=d["validacion"],
                ciclos=muestras, impacto=impacto)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    res = {k: auditar(DATOS/(name+".json")) for k,name in
           (("base","a6_ciclos_ks"),("refinada","a6_ciclos_ks_refinada"))}
    args.salida.write_text(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False)+"\n")

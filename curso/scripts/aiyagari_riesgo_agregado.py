"""Dos fechas y múltiples estados de PTF. Réplica: python -m scripts.aiyagari_riesgo_agregado."""

import argparse
import json
from math import comb
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares


from .aiyagari_usa_a6 import RHO, SIGMA, resolver_usa
from .aiyagari_horas import proceso


def precios(K, L, Z, alpha, delta):
    Y = Z * K ** alpha * L ** (1 - alpha)
    return (1 - delta) + alpha * Y / K, (1 - alpha) * Y / L


def hogar(recursos, salario, psi):
    """Consumo y jornada dados los recursos de activos netos del ahorro."""
    # Con gamma=2 y Frisch=1/2, la condición interior es n*c=raíz(wz/psi).
    escala = np.sqrt(salario / psi)
    c_interior = (recursos + np.sqrt(recursos**2 + 4 * salario * escala)) / 2
    n = np.minimum(1.0, escala / c_interior)
    return recursos + salario * n, n


def estados_agregados(n):
    """Distribución binomial con media uno y desviación de 0.02 para cualquier n."""
    if n < 2:
        raise ValueError("Se requieren al menos dos estados agregados.")
    pasos = n - 1
    ptf = 1 + .04*(np.arange(n) - pasos/2)/np.sqrt(pasos)
    prob = np.array([comb(pasos, i)/2**pasos for i in range(n)])
    if ptf.min() <= 0:
        raise ValueError("La malla elegida debe tener productividad positiva.")
    np.testing.assert_allclose([prob.sum(), prob@ptf, prob@((ptf-1)**2)], [1, 1, .02**2])
    return ptf, prob


def evaluar(x, base, a0, z, transicion, ptf, probabilidades=None):
    alpha, delta, beta, psi = (base[k] for k in ("alpha", "delta", "beta", "psi"))
    z0 = np.tile(z, 2)
    if probabilidades is None:
        probabilidades = np.full(len(ptf), 1/len(ptf))
    L0, *L1 = x[:1+len(ptf)]
    R0, w0 = precios(a0.mean(), L0, 1.0, alpha, delta)
    # Parametrizar a1 como fracción de los recursos máximos garantiza c0>0.
    a1 = x[1+len(ptf):] * (R0 * a0 + w0 * z0)
    c0, n0 = hogar(R0 * a0 - a1, w0 * z0, psi)
    K1 = a1.mean()
    margen = c0 ** -2
    mercados = [L0 - np.mean(z0 * n0)]
    filas = []
    for Z, L, prob in zip(ptf, L1, probabilidades, strict=True):
        R, w = precios(K1, L, Z, alpha, delta)
        c, n = hogar(R * a1[:, None], w * z, psi)
        prom = lambda v: (transicion * v).sum(axis=1).mean()
        mercados.append(L - prom(z * n))
        margen -= prob * beta * R * (transicion * c ** -2).sum(axis=1)
        Y = Z * K1 ** alpha * L ** (1 - alpha)
        filas.append((Z, K1, w, L, prom(n), Y, prom(c)))
    Y0 = a0.mean() ** alpha * L0 ** (1 - alpha)
    bienes0 = Y0 + (1 - delta) * a0.mean() - K1 - c0.mean()
    return np.r_[mercados, np.minimum(a1, margen)], bienes0, filas


def resolver(estados=2, base=None):
    if base is None:
        base = resolver_usa()
    z, P = proceso(RHO, SIGMA, 2, "rouwenhorst", True)
    # Dos saldos de igual probabilidad que conservan el capital medio del referente.
    a0 = base["K"] * np.repeat([0.2, 1.8], 2)
    ptf, prob = estados_agregados(estados)
    args = (base, a0, np.exp(z), np.tile(P, (2, 1)), ptf, prob)
    inicio = [0.7] * (estados+1) + [0.15, 0.25, 0.35, 0.45]
    ajuste = least_squares(lambda x: evaluar(x, *args)[0], inicio,
                          bounds=([0.01] * (estados+1) + [0.] * 4,
                                  [1.] * (estados+1) + [0.9999] * 4),
                          xtol=1e-13, ftol=1e-13, gtol=1e-13)
    residuos, bienes0, filas = evaluar(ajuste.x, *args)
    assert ajuste.success and max(abs(residuos)) < 1e-8 and abs(bienes0) < 1e-8
    for _, K, _, _, _, Y, C in filas:
        assert abs(Y + (1 - base["delta"]) * K - C) < 1e-8
    return filas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estados", type=int, default=5)
    parser.add_argument("--salida", type=Path)
    op = parser.parse_args()
    filas = resolver(op.estados)
    _, probabilidades = estados_agregados(op.estados)
    if op.salida:
        names = ("ptf", "K", "salario", "L", "jornada", "Y", "C")
        contenido = [dict(probabilidad=q, **dict(zip(names, fila))) for q, fila in zip(probabilidades, filas)]
        op.salida.write_text(json.dumps(contenido, indent=2, allow_nan=False)+"\n")
    print("Z, K, w, L efectivo, jornada media, Y, C")
    for fila in filas:
        print(" ".join(f"{x:.6f}" for x in fila))

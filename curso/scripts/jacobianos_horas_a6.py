"""Respuesta lineal de equilibrio con oferta laboral endógena y un activo.

Desde MAV: python -m scripts.jacobianos_horas_a6
"""

import numpy as np
from scipy.linalg import solve

from .aiyagari_transicion import trayectoria, transicion
from .aiyagari_usa_a6 import resolver_usa


def respuesta_lineal(ee, perfil, paso=1e-5):
    """Derivada direccional en el EE; perfil se expresa en unidades de PTF."""
    Z = np.ones(len(perfil))
    x = np.full(len(perfil), np.log(ee["K"] / ee["L"]))
    residuo, base = trayectoria(ee, Z, x)
    if max(abs(residuo)) > 1e-8:
        raise ValueError("La trayectoria base debe partir del equilibrio estacionario.")

    def diferencia_residuo(dz, dx):
        mas = trayectoria(ee, Z + paso * dz, x + paso * dx)[0]
        menos = trayectoria(ee, Z - paso * dz, x - paso * dx)[0]
        return (mas - menos) / (2 * paso)

    matriz = np.column_stack([diferencia_residuo(0, e) for e in np.eye(len(x))])
    rhs = diferencia_residuo(perfil, 0)
    dx = solve(matriz, -rhs)
    if np.max(abs(matriz @ dx + rhs)) > 1e-9:
        raise ArithmeticError("El sistema lineal de mercados no cierra.")
    mas = trayectoria(ee, Z + paso * perfil, x + paso * dx)[1]
    menos = trayectoria(ee, Z - paso * perfil, x - paso * dx)[1]
    derivadas = {
        v: (mas[v] - menos[v]) / (2 * paso) for v in ("K", "L", "H", "C", "Y", "K_fin")
    }
    k_sig = np.r_[derivadas["K"][1:], derivadas["K_fin"]]
    bienes = (
        derivadas["Y"] + (1 - ee["delta"]) * derivadas["K"] - derivadas["C"] - k_sig
    )
    if max(abs(bienes)) > 2e-7 or abs(derivadas["K"][0]) > 1e-9:
        raise ArithmeticError(
            "La derivada no satisface recursos o capital predeterminado."
        )
    return base, derivadas


if __name__ == "__main__":
    ee = resolver_usa()
    T = 50
    perfil = 0.85 ** np.arange(T)
    base, d = respuesta_lineal(ee, perfil)
    # El cambio porcentual lineal para una innovación de +.01 es 100*.01*dX/X.
    # Comprobación independiente: volver a resolver dos transiciones no lineales.
    eps = 1e-4
    sube = transicion(ee, T=T, impulso=eps)
    baja = transicion(ee, T=T, impulso=-eps)
    for v in ("K", "H", "L", "Y", "C"):
        lineal = d[v] / base[v]
        simulada = (sube[v] - baja[v]) / (2 * eps * base[v])
        error = np.max(abs(lineal - simulada))
        if error > 2e-4:
            raise ArithmeticError(
                f"Derivada de {v} incompatible con la transición: {error}"
            )
        print(f"{v}: t=0 {lineal[0]:+.6f}%  t=1 {lineal[1]:+.6f}%  error {error:.2e}")

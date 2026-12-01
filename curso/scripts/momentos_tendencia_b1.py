"""Momentos poblacionales HP(1600) de los niveles de la SOE con tendencia.

Desde la raíz del curso: python scripts/momentos_tendencia_b1.py
Dependencias: numpy, pandas y puremacro (la versión fijada en los cuadernos).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from puremacro.dsge import load_mod


def momentos_niveles(modelo, desviaciones, n_frecuencias=8192):
    """Integra la densidad espectral de log Y, log C y TB/Y tras el filtro HP."""
    if n_frecuencias < 256 or n_frecuencias % 2:
        raise ValueError("Se requiere un número par de frecuencias, al menos 256.")
    if set(desviaciones) != set(modelo.shocks):
        raise ValueError("Se requiere la desviación de cada innovación ortogonal del modelo.")
    variables = ["y", "c", "tby"]
    frecuencias = 2 * np.pi * np.fft.rfftfreq(n_frecuencias)
    rezago = np.exp(-1j * frecuencias)
    componente = 1600 * (2 - 2 * np.cos(frecuencias)) ** 2
    hp = componente / (1 + componente)
    # En log Y_t y log C_t aparece log Gamma_{t-1}, suma de g hasta t-1.
    # La ganancia HP anula exactamente la frecuencia cero.
    tendencia_hp = np.zeros_like(rezago)
    tendencia_hp[1:] = hp[1:] * rezago[1:] / (1 - rezago[1:])
    ponderacion = np.full(len(frecuencias), 2.0 / n_frecuencias)
    ponderacion[[0, -1]] /= 2
    covarianza = np.zeros((3, 3))
    for choque, desviacion in desviaciones.items():
        impulso = modelo.irf(choque, n_frecuencias - 1, size=desviacion)
        estacionarias = impulso[variables].copy()
        estacionarias[["y", "c"]] /= modelo.steady_state[["y", "c"]]
        respuesta = np.fft.rfft(estacionarias, axis=0) * hp[:, None]
        tendencia = np.fft.rfft(impulso.g) * tendencia_hp
        respuesta[:, :2] += tendencia[:, None]
        covarianza += np.einsum("f,fi,fj->ij", ponderacion, respuesta, respuesta.conj()).real
    sy, sc, stb = np.sqrt(np.diag(covarianza))
    return {"sigma_y_pct": 100 * sy, "sigma_c_sobre_y": sc / sy,
            "corr_tby_y": covarianza[0, 2] / (sy * stb)}


if __name__ == "__main__":
    ruta = Path(__file__).resolve().parents[1] / "modelos/b1_soe_ag.mod"
    filas = {}
    for nombre, rho_g, phi_k, sigma_z, sigma_g in [
        ("Desarrollada", .01, 2.0, .008, .002),
        ("Emergente", .72, 3.5, .004, .006),
    ]:
        modelo = load_mod(ruta, params={"rho_g": rho_g, "phi_k": phi_k})
        filas[nombre] = momentos_niveles(modelo, {"e_z": sigma_z, "e_g": sigma_g})
    print(pd.DataFrame.from_dict(filas, orient="index").to_string(float_format="%.6f"))

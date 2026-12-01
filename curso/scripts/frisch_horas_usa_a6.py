"""Sensibilidad anual de la oferta laboral manteniendo la jornada media de EE.UU.

Desde MAV: python -m scripts.frisch_horas_usa_a6
"""

import numpy as np
from scipy.optimize import least_squares

from .aiyagari_horas import economia_a_tasa, lorenz_riqueza
from .aiyagari_usa_a6 import H_OBJ, HORAS_DISPONIBLES, resolver_usa


def igualar_jornada(base, frisch):
    """Encuentra simultáneamente el rendimiento r y el peso psi para cada Frisch."""
    a, z, P = (base[k] for k in ("a", "z", "P"))
    beta, alpha, delta = (base[k] for k in ("beta", "alpha", "delta"))

    def evaluar(x):
        r, log_psi = x
        return economia_a_tasa(
            r, a, z, P, True, frisch, np.exp(log_psi), beta, alpha, delta, H_OBJ
        )

    def residuos(x):
        s = evaluar(x)
        return [s["exceso"] / base["K"], (s["mu"] * s["n"]).sum() / H_OBJ - 1]

    # El nuevo peso mantiene el costo marginal en las horas objetivo como valor inicial.
    psi_inicial = base["psi"] * H_OBJ ** (1 / base["frisch"] - 1 / frisch)
    opt = least_squares(
        residuos,
        [base["r"], np.log(psi_inicial)],
        bounds=([0.001, -6], [1 / beta - 1.00001, 9]),
        xtol=1e-11,
        gtol=1e-11,
        ftol=1e-11,
    )
    s = evaluar(opt.x)
    mu = s["mu"]
    K, L = s["K"], s["L"]
    Y = K**alpha * L ** (1 - alpha)
    bienes = Y - (mu * s["c"]).sum() - delta * K
    if (
        not opt.success
        or np.max(np.abs(residuos(opt.x))) > 1e-8
        or abs(bienes) > 1e-8
        or abs(mu.sum() - 1) > 1e-9
    ):
        raise RuntimeError("El ajuste no reproduce las horas o no vacía los mercados.")
    return (
        s["psi"],
        100 * s["r"],
        K / Y,
        HORAS_DISPONIBLES * (mu * s["n"]).sum(),
        lorenz_riqueza(a, mu.sum(axis=1))[2],
        100 * mu[0].sum(),
        bienes,
    )


if __name__ == "__main__":
    base = resolver_usa()
    print("Frisch, psi, r (%), K/Y, horas semanales, Gini, en cero (%), residuo bienes")
    for phi in (0.125, 0.25, 0.5, 1.0, 2.0):
        print(phi, *igualar_jornada(base, phi), flush=True)

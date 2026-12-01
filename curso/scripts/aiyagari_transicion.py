"""A6: transición MIT del Aiyagari con jornada endógena. Ejecutar como módulo."""

import numpy as np
from scipy.optimize import root
from puremacro.vfi import lottery_push

from scripts.aiyagari_horas import resolver


def trayectoria(ee, Z, log_kl, mu_inicial=None, guardar_distribucion=False):
    """Retroceder desde la política terminal y avanzar desde la distribución inicial."""
    a, P, z = ee["a"], ee["P"], np.exp(ee["z"])
    kl = np.exp(log_kl)
    beta, psi, alpha, delta, frisch = (
        ee[k] for k in ("beta", "psi", "alpha", "delta", "frisch")
    )
    flexible, horas_fijas = ee["flexible"], ee["horas_fijas"]
    R = 1 - delta + alpha * Z * kl ** (alpha - 1)
    w = (1 - alpha) * Z * kl**alpha
    c_sig, R_sig = ee["c"], 1 + ee["r"]
    politicas = []
    for t in reversed(range(len(Z))):
        wz = w[t] * z
        escala = (wz / psi) ** frisch
        c_endo = (beta * R_sig * (c_sig ** (-2) @ P.T)) ** (-0.5)
        n_endo = (
            np.minimum(1.0, escala / c_endo ** (2 * frisch))
            if flexible
            else horas_fijas
        )
        a_endo = (a[:, None] + c_endo - wz * n_endo) / R[t]
        if np.any(np.diff(a_endo, axis=0) <= 0):
            raise ValueError("Malla endógena no monótona")
        ap = np.column_stack([np.interp(a, col, a) for col in a_endo.T])
        b = R[t] * a[:, None] - ap
        if not flexible:
            n = np.full_like(ap, horas_fijas)
            c = b + wz * n
        else:
            if frisch == 0.5:
                c_int = 0.5 * (b + np.sqrt(b * b + 4 * wz * escala))
            else:
                c_int = c_sig.copy()
                for _ in range(70):
                    ingreso = wz * escala * c_int ** (-2 * frisch)
                    paso = (c_int - b - ingreso) / (1 + 2 * frisch * ingreso / c_int)
                    c_int -= np.minimum(paso, 0.5 * c_int)
                    if np.max(abs(paso)) < 1e-11:
                        break
                else:
                    raise ArithmeticError("No converge la condición intratemporal")
            c = np.minimum(c_int, b + wz)
            n = np.minimum(1.0, escala / c ** (2 * frisch))
        politicas.append((ap, c, n))
        c_sig, R_sig = c, R[t]

    mu = ee["mu"] if mu_inicial is None else mu_inicial
    distribuciones = []
    K, L, C, H = (np.empty(len(Z)) for _ in range(4))
    for t, (ap, c, n) in enumerate(reversed(politicas)):
        if guardar_distribucion:
            distribuciones.append(mu)
        K[t] = (mu * a[:, None]).sum()
        L[t] = (mu * z * n).sum()
        C[t] = (mu * c).sum()
        H[t] = (mu * n).sum()
        mu = lottery_push(mu, ap, a, P)
    Y = Z * K**alpha * L ** (1 - alpha)
    K_fin = (mu * a[:, None]).sum()
    bienes = Y + (1 - delta) * K - C - np.r_[K[1:], K_fin]
    camino = dict(
        K=K, L=L, C=C, H=H, Y=Y, r=R - 1, w=w, bienes=bienes, K_fin=K_fin, masa=mu.sum()
    )
    if guardar_distribucion:
        camino["mu"] = np.stack(distribuciones)
    return np.log(K / L) - log_kl, camino


def transicion(ee, T=100, impulso=0.01, mu_inicial=None, guardar_distribucion=False):
    if mu_inicial is not None:
        if (
            mu_inicial.shape != ee["mu"].shape
            or np.any(mu_inicial < 0)
            or not np.isclose(mu_inicial.sum(), 1.0)
        ):
            raise ValueError("Distribución inicial inválida")
    Z = 1 + impulso * 0.85 ** np.arange(T)
    inicio = np.full(T, np.log(ee["K"] / ee["L"]))
    # Una única incógnita K/L por fecha basta: ambos precios son funciones de K/L y Z.
    sol = root(
        lambda x: trayectoria(ee, Z, x, mu_inicial)[0],
        inicio,
        method="anderson",
        options={"fatol": 1e-10, "maxiter": 120, "jac_options": {"alpha": 0.5}},
    )
    residuos, camino = trayectoria(ee, Z, sol.x, mu_inicial, guardar_distribucion)
    if (
        not sol.success
        or np.max(np.abs(residuos)) > 1e-8
        or np.max(np.abs(camino["bienes"])) > 1e-8
        or abs(camino["masa"] - 1) > 1e-9
    ):
        raise RuntimeError("Transición sin convergencia o desequilibrio de mercados")
    camino["error_kl"] = np.max(np.abs(residuos))
    return camino


if __name__ == "__main__":
    from argparse import ArgumentParser
    from .aiyagari_usa_a6 import resolver_usa

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--usa", action="store_true", help="usar la calibración de las diapositivas")
    args = parser.parse_args()
    estado = resolver_usa() if args.usa else resolver(n_a=1000)
    niveles = {
        **estado,
        "C": (estado["mu"] * estado["c"]).sum(),
        "H": (estado["mu"] * estado["n"]).sum(),
    }
    for T in (100, 150):
        senda = transicion(estado, T)
        print("Horizonte", T)
        for clave in ("K", "L", "H", "Y", "C"):
            print(clave, 100 * (senda[clave][[0, 1, 4, 10, -1]] / niveles[clave] - 1))
        print("Máximo error en log(K/L):", senda["error_kl"])
        print("Máximo desequilibrio de bienes:", abs(senda["bienes"]).max())
        print(
            "Desviación terminal del capital (%):",
            100 * (senda["K_fin"] / niveles["K"] - 1),
        )

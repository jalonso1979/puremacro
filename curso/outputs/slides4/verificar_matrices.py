"""Coteja las matrices de las láminas con las reglas fiscales y el .mod de CIA."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from puremacro.dsge import load_mod
from scripts.ciclos_rbc_a4 import _solve_rbc_klein, anclas_monetarias


def fiscal(psi):
    alpha, beta, delta, nu, sigma = .33, .99, .025, 1., 2.
    tau, sg, horas = .25, .15, 1 / 3
    rho_a, rho_q, rho_tau, rho_g = .6573, .8685, .9, .9
    kappa = alpha * (1 - tau) / (1 / beta - 1 + delta)
    si = delta * kappa
    sc = 1 - sg - si
    omega = sc / (sc + psi * sg)
    u, v = sigma * omega, sigma * (1 - omega)
    phi, b = 1 - beta * (1 - delta), 1 - alpha
    chi = alpha + nu * horas / (1 - horas)
    A = np.array([[kappa, 0, 0], [phi * b, u, -phi * b], [0, 0, 0]])
    B = np.array([[(1-delta)*kappa + alpha, -sc, b], [0, u, 0], [alpha, -u, -chi]])
    D = np.array([[1, si, 0, -sg],
                  [phi*rho_a, 1-beta*(1-delta)*rho_q, -phi*rho_tau, v*(1-rho_g)],
                  [1, 0, -1, -v]])
    sol, _ = _solve_rbc_klein(alpha=alpha, beta=beta, delta=delta, nu=nu, sigma=sigma,
                              tau_ss=tau, gy_ss=sg, l_ss=horas, rho_a=rho_a, rho_q=rho_q,
                              rho_tau=rho_tau, rho_g=rho_g, elasticidad_cruzada_uc=-v)
    # El código del curso usa [k(-1), a, q, tau en niveles, log G] y controles [c,l].
    # La identidad sobre una base de todos los estados comprueba cualquier combinación.
    politicas = np.vstack((np.eye(5)[0], sol.F))
    impulsos = np.eye(5)[1:].copy()
    impulsos[2] /= 1 - tau
    return A @ politicas @ sol.G - B @ politicas - D @ impulsos


def efectivo(h):
    parametros = dict(cash_i=h, rho_m=.8, **anclas_monetarias())
    modelo = load_mod(ROOT / "modelos/a4_rbc_cia.mod", params=parametros)
    ee = modelo.steady_state
    alpha, delta, nu, sigma = .33, .025, 1.5, 2.
    d, b = parametros["beta"] * (1-delta), 1-alpha
    phi, chi = 1-d, alpha + nu * ee["l"] / (1-ee["l"])
    kappa, sc = ee["k"]/ee["y"], ee["c"]/ee["y"]
    recurso = [(1-delta)*kappa + alpha, -sc, b]
    if h == 0:
        A = np.array([[kappa, 0, 0], [0, 1-sigma, 0], [-phi-d*alpha, 0, chi+phi*b]])
        B = np.array([recurso, [-alpha, 1, chi], [-alpha, 0, chi]])
    else:
        A = np.array([[kappa, 0, 0], [alpha, -sigma, b], [-phi, -d*sigma, phi*(chi+b)]])
        B = np.array([recurso, [0, 0, chi+b], [0, -sigma, 0]])
    irf = modelo.irf("e_m", size=.01, horizon=41)
    k_previo = np.r_[0, irf.k.to_numpy()[:-1]] / ee["k"]
    z = np.vstack((k_previo, irf.c / ee["c"], irf.l / ee["l"]))
    impulso = np.zeros_like(z[:, :-1])
    impulso[1] = parametros["rho_m"] * irf.Gamma.to_numpy()[:-1] / ee["Gamma"]
    return A @ z[:, 1:] - B @ z[:, :-1] - impulso


if __name__ == "__main__":
    for nombre, funcion, casos in [
        ("Fiscal, psi", fiscal, [-.3, 0., .5]),
        ("CIA, h", efectivo, [0, 1]),
    ]:
        for caso in casos:
            residuos = funcion(caso)
            print(f"{nombre}={caso}: máximo residuo absoluto {np.abs(residuos).max():.3e}")
            np.testing.assert_allclose(residuos, 0, atol=1e-10)

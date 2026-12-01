"""Compara Klein y Bellman para el mismo RBC trimestral. python -m scripts.bellman_rbc_a4"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from puremacro.vfi import rouwenhorst
from puremacro.vfi.solve import solve_vfi
from scripts.ciclos_rbc_a4 import _solve_rbc_klein
from figuras_curso import setup_style, guardar, LAMINA, S1, S2


def asignacion(k, a, kp, mu):
    """Máximo estático de log(c)+mu log(1-l), condicional a k'."""
    alpha, delta = 0.33, 0.025
    escala = np.exp(a) * k**alpha
    inversion = kp - (1 - delta) * k
    lo, hi = np.zeros(np.broadcast_shapes(escala.shape, inversion.shape)), 1.0
    for _ in range(38):
        l = (lo + hi) / 2
        y = escala * l ** (1 - alpha)
        exceso = mu * (y - inversion) * l - (1 - alpha) * y * (1 - l)
        lo, hi = np.where(exceso < 0, l, lo), np.where(exceso < 0, hi, l)
    l = (lo + hi) / 2
    y = escala * l ** (1 - alpha)
    return y, y - inversion, l


def respuesta_global(nk, na, horizonte=21):
    alpha, beta, delta, rho, sig = 0.33, 0.99, 0.025, 0.95, 0.007
    lbar = 1 / 3
    kbar = lbar * (alpha / (1 / beta - 1 + delta)) ** (1 / (1 - alpha))
    ybar = kbar**alpha * lbar ** (1 - alpha)
    cbar = ybar - delta * kbar
    mu = (1 - alpha) * ybar * (1 - lbar) / (lbar * cbar)
    k = np.linspace(0.72 * kbar, 1.28 * kbar, nk)
    a, P = rouwenhorst(na, rho, sig)
    np.testing.assert_allclose(P @ a, rho * a, atol=1e-12)
    np.testing.assert_allclose(P @ (a * a) - (P @ a) ** 2, sig**2, atol=1e-12)
    y, c, l = asignacion(k[None, :, None], a[None, None, :], k[:, None, None], mu)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = np.where(c > 0, np.log(c) + mu * np.log1p(-l), -np.inf)
    V, pol, _, _, _ = solve_vfi(ret, P, beta, tol=1e-8, n_howard=30)
    # Interpolación parabólica local del objetivo de Bellman alrededor del máximo.
    Q = ret + beta * (V @ P.T)[:, None, :]
    ik, ia = np.indices(pol.shape)
    mid = Q[pol, ik, ia]
    np.testing.assert_allclose(mid, V, rtol=0, atol=1e-8)
    left = Q[np.maximum(0, pol - 1), ik, ia]
    right = Q[np.minimum(nk - 1, pol + 1), ik, ia]
    offset = np.zeros_like(V)
    interior = (
        (pol > 0)
        & (pol < nk - 1)
        & np.isfinite(left)
        & np.isfinite(right)
        & (2 * mid > left + right)
    )
    offset[interior] = 0.5 * (right[interior] - left[interior]) / (2 * mid - left - right)[interior]
    pos = pol + np.clip(offset, -0.5, 0.5)
    kp = np.interp(pos.ravel(), np.arange(nk), k).reshape(pos.shape)

    # Mejora continua desde la VFI discreta: la envolvente de la etapa estática
    # da u_c = beta*d(EV)/dk'. Los pasos de Howard valoran la política interpolada.
    def evaluar(spline, puntos, derivada=0):
        return np.column_stack([spline[j](puntos[:, j], derivada) for j in range(na)])

    for _ in range(32):
        ev = V @ P.T
        spline = [CubicSpline(k, ev[:, j]) for j in range(na)]
        anterior = kp.copy()
        # Newton sobre la condición marginal. Derivada de c respecto de k'
        # por diferenciación del óptimo estático intraperiodo.
        for _ in range(9):
            y, c, l = asignacion(k[:, None], a[None, :], kp, mu)
            mpl = (1 - alpha) * y / l
            fl = mu * (mpl * l + c) - (1 - alpha) * (mpl * (1 - l) - y)
            dc = mpl * mu * l / fl - 1
            err = 1 / c - beta * evaluar(spline, kp, 1)
            den = -dc / c**2 - beta * evaluar(spline, kp, 2)
            siguiente = np.clip(kp - err / den, k[0], k[-1])
            if np.max(abs(siguiente - kp)) < 1e-11:
                break
            kp = siguiente
        y, c, l = asignacion(k[:, None], a[None, :], kp, mu)
        utilidad = np.log(c) + mu * np.log1p(-l)
        for _ in range(35):
            ev = V @ P.T
            V = utilidad + beta * evaluar([CubicSpline(k, ev[:, j]) for j in range(na)], kp)
        if np.max(abs(kp - anterior)) < 1e-9:
            break
    else:
        raise RuntimeError("La política continua no convergió")
    pos = (kp - k[0]) / (k[1] - k[0])
    low = np.clip(pos.astype(int), 0, nk - 2)
    frac = np.clip(pos - low, 0, 1)
    obs = np.stack([y / ybar, c / cbar, l / lbar], axis=-1)

    def esperado(a0):
        mass = np.zeros_like(V)
        j = np.searchsorted(a, a0) - 1
        w = (a0 - a[j]) / (a[j + 1] - a[j])
        mass[nk // 2, j : j + 2] = [1 - w, w]
        camino = []
        for _ in range(horizonte):
            if mass[[0, -1]].sum() > 1e-5:
                raise RuntimeError("Ampliar el dominio de capital")
            camino.append(np.sum(mass[:, :, None] * obs, axis=(0, 1)))
            futuro = np.zeros_like(mass)
            np.add.at(futuro, (low, ia), mass * (1 - frac))
            np.add.at(futuro, (low + 1, ia), mass * frac)
            mass = futuro @ P
            np.testing.assert_allclose(mass.sum(), 1, atol=1e-11)
        return np.array(camino)

    return 100 * (esperado(0.01) - esperado(0.0))


def main():
    setup_style()
    gruesa = respuesta_global(161, 9)
    global_ = respuesta_global(321, 15)
    sol, ss = _solve_rbc_klein(nu=1, rho_a=0.95)
    state = np.array([0.0, 0.01, 0.0, 0.0, 0.0])
    local = []
    for _ in global_:
        c, l = sol.F @ state
        y = state[1] + ss["alpha"] * state[0] + (1 - ss["alpha"]) * l
        local.append(100 * np.array([y, c, l]))
        state = sol.G @ state
    print("Klein, Bellman (impacto y,c,l)", local[0], global_[0])
    print("Cambio máximo al refinar (pp)", np.max(np.abs(global_ - gruesa)))
    fig, axes = plt.subplots(1, 3, figsize=LAMINA["ancha_baja"], layout="constrained")
    for j, (ax, nombre) in enumerate(zip(axes, ["Producto", "Consumo", "Horas"])):
        ax.plot(np.array(local)[:, j], label="Klein", **S1)
        ax.plot(global_[:, j], label="Bellman", marker="o", ms=3, markevery=4, **S2)
        ax.set_title(nombre)
        ax.set_xlabel("Trimestres")
    axes[0].set_ylabel("Desviación (%)")
    guardar(fig, "fig_a4_bellman_klein.pdf")


if __name__ == "__main__":
    main()

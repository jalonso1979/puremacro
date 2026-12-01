"""Equilibrio estacionario de A6 con jornada flexible (EGM + lotería).

Ejecutar desde MAV: python -m scripts.aiyagari_horas
La solución con jornada fija usa la misma tecnología y el mismo proceso de productividad.
"""

import numpy as np
from scipy.optimize import brentq

from puremacro import vfi


def hogar(
    r, w, z, P, a, *, flexible=True, psi=1.8, frisch=0.5, beta=0.96, horas_fijas=1.0
):
    """Políticas c, n, a' con gamma=2 y n<=1."""
    salario = w * np.exp(z)
    escala = (salario / psi) ** frisch
    eta = 2 * frisch
    R = 1 + r

    # Con gamma*Frisch=1, al fijar a' se tiene n=min(1,escala/c).
    # La raíz positiva de c²-bc-salario*escala=0 da la solución interior.
    def consumo_horas(ap, aproximacion=None):
        b = R * a[:, None] - ap
        if not flexible:
            return b + salario * horas_fijas, np.full_like(b, horas_fijas)
        if eta == 1:
            c_int = 0.5 * (b + np.sqrt(b * b + 4 * salario * escala))
        else:
            # Newton sobre la raíz interior, iniciado con el consumo de la iteración anterior.
            c_int = (
                np.maximum(b, 0.0) + (salario * escala) ** (1 / (1 + eta))
                if aproximacion is None
                else aproximacion.copy()
            )
            for _ in range(50):
                ingreso = salario * escala * c_int ** (-eta)
                paso = (c_int - b - ingreso) / (1 + eta * ingreso / c_int)
                c_int -= np.minimum(paso, 0.5 * c_int)
                if np.max(np.abs(paso)) < 1e-11:
                    break
            else:
                raise RuntimeError("Falló la inversión del margen laboral")
        c = np.minimum(c_int, b + salario)
        return c, np.minimum(1.0, escala / c**eta)

    c, n = consumo_horas(a[:, None])
    for _ in range(2500):
        c_endo = (beta * R * (c**-2 @ P.T)) ** -0.5
        n_endo = np.minimum(1.0, escala / c_endo**eta) if flexible else horas_fijas
        a_endo = (c_endo + a[:, None] - salario * n_endo) / R
        if np.any(np.diff(a_endo, axis=0) <= 0):
            raise ValueError("Malla endógena no monótona")
        ap = np.column_stack([np.interp(a, a_endo[:, j], a) for j in range(len(z))])
        c_new, n = consumo_horas(ap, c)
        if np.min(c_new) <= 0:
            raise ValueError("Consumo no factible")
        if np.max(np.abs(c_new - c)) < 1e-10:
            return c_new, n, ap
        c = c_new
    raise RuntimeError("EGM no convergió")


def economia_a_tasa(r, a, z, P, flexible, frisch, psi, beta, alpha, delta, horas_fijas):
    kl = (alpha / (r + delta)) ** (1 / (1 - alpha))
    w = (1 - alpha) * kl**alpha
    c, n, ap = hogar(
        r,
        w,
        z,
        P,
        a,
        flexible=flexible,
        frisch=frisch,
        psi=psi,
        beta=beta,
        horas_fijas=horas_fijas,
    )
    mu = vfi.lottery_distribution(ap, a, P)
    K = (mu * a[:, None]).sum()
    L = (mu * np.exp(z) * n).sum()
    return dict(
        a=a,
        z=z,
        P=P,
        c=c,
        n=n,
        ap=ap,
        mu=mu,
        r=r,
        w=w,
        K=K,
        L=L,
        exceso=K - kl * L,
        beta=beta,
        psi=psi,
        alpha=alpha,
        delta=delta,
        frisch=frisch,
        flexible=flexible,
        horas_fijas=horas_fijas,
    )


def proceso(rho, sigma, n_z, metodo, normalizar):
    if metodo == "rouwenhorst":
        z, P = vfi.rouwenhorst(n_z, rho, sigma)
    elif metodo == "tauchen":
        z, P = vfi.tauchen(n_z, rho, sigma, 3.0)
    else:
        raise ValueError("Método de discretización no reconocido")
    if normalizar:
        z = z - np.log(np.asarray(vfi.markov_stationary(P)) @ np.exp(z))
    return np.asarray(z), np.asarray(P)


def resolver(
    *,
    flexible=True,
    frisch=0.5,
    n_a=1000,
    a_min=0.0,
    a_max=100.0,
    sigma=0.20,
    productividad_media_uno=False,
    beta=0.96,
    psi=1.8,
    alpha=0.36,
    delta=0.08,
    rho=0.90,
    n_z=7,
    metodo="tauchen",
    horas_fijas=1.0,
):
    """Precios competitivos y medida invariante con oferta laboral efectiva L."""
    z, P = proceso(rho, sigma, n_z, metodo, productividad_media_uno)
    a = a_min + (a_max - a_min) * np.linspace(0, 1, n_a) ** 3

    def evaluar(r):
        return economia_a_tasa(
            r, a, z, P, flexible, frisch, psi, beta, alpha, delta, horas_fijas
        )

    techo = 1 / beta - 1

    # Menos riesgo reduce la demanda de autoseguro y acerca la tasa al techo.
    # Se amplía el intervalo sólo si hace falta para el cruce de activos.
    def exceso(tasa):
        return evaluar(tasa)["exceso"]

    r_alta = 0.96 * techo
    if exceso(r_alta) < 0:
        r_alta = 0.995 * techo
    r = brentq(exceso, 0.001, r_alta, xtol=1e-12)
    sol = evaluar(r)
    mu, c, n = sol["mu"], sol["c"], sol["n"]
    sol["Y"] = sol["K"] ** alpha * sol["L"] ** (1 - alpha)
    bienes = sol["Y"] - (mu * c).sum() - delta * sol["K"]
    if abs(sol["exceso"]) > 1e-7 or abs(bienes) > 1e-7 or abs(mu.sum() - 1) > 1e-10:
        raise ValueError("No se vacían los mercados o no se conserva la masa")
    if mu[-1].sum() > 1e-7:
        raise ValueError("Demasiada masa en el tope de la malla")
    # a está ordenado. La Lorenz de riqueza neta puede caer bajo cero si hay deuda.
    _, _, sol["gini"] = lorenz_riqueza(a, mu.sum(axis=1))
    return sol


def lorenz_riqueza(a, masa):
    """Curva de Lorenz de activos netos, que admite deuda y exige una media positiva."""
    masa = masa / masa.sum()
    patrimonio = masa @ a
    if patrimonio <= 0:
        raise ValueError("El patrimonio medio debe ser positivo")
    pop = np.r_[0.0, np.cumsum(masa)]
    curva = np.r_[0.0, np.cumsum(masa * a) / patrimonio]
    gini = 1.0 - masa @ (curva[:-1] + curva[1:])
    return pop, curva, gini


def por_quintil(sol):
    """Masa fraccional en fronteras para quintiles de igual población."""
    a, n, mu = sol["a"], sol["n"], sol["mu"]
    masa = mu.sum(axis=1)
    fin = masa.cumsum()
    inicio = fin - masa
    for j in range(5):
        peso = np.maximum(0.0, np.minimum(fin, (j + 1) / 5) - np.maximum(inicio, j / 5))
        frac = np.divide(peso, masa, out=np.zeros_like(peso), where=masa > 0)
        qm = mu * frac[:, None]
        yield (qm * n).sum() / qm.sum(), (peso * a).sum() / sol["K"]


if __name__ == "__main__":
    for flexible in (True, False):
        s = resolver(flexible=flexible)
        print("Horas flexibles" if flexible else "Jornada fija")
        for k in ("r", "w", "K", "L", "Y", "gini", "exceso"):
            print(f"  {k} = {s[k]:.8f}")
        print(
            "  (jornada, participación en riqueza) por quintil:", list(por_quintil(s))
        )

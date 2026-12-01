"""Transferencias de un año con la calibración ilustrativa previa a EE.UU.

Los programas estadounidenses permanentes se reproducen con
scripts.programas_permanentes_usa_a6. Para la respuesta individual de consumo
ante un pequeño pago, véase scripts.transferencias_pmc_usa_a6. Ejecutar desde MAV
con python -m scripts.transferencias_aiyagari. El hogar vuelve al régimen
inicial a partir del próximo periodo. Todos los impactos son a precios fijos.
"""
import numpy as np

from .aiyagari_horas import resolver


def utilidad(c, n):
    # CRRA con gamma=2 y jornada con Frisch=0.5, psi=1.8.
    return -1 / c - 0.6 * n**3


def interpolar(a, x, y):
    return np.column_stack([np.interp(x[:, j], a, y[:, j]) for j in range(y.shape[1])])


def valor_futuro(s):
    a, ap, P = s["a"], s["ap"], s["P"]
    flujo = utilidad(s["c"], s["n"])
    v = flujo / (1 - 0.96)
    for _ in range(2000):
        esperanza = v @ P.T
        siguiente = flujo + 0.96 * interpolar(a, ap, esperanza)
        if np.max(np.abs(siguiente - v)) < 1e-11:
            return siguiente @ P.T
        v = siguiente
    raise RuntimeError("Falló la evaluación de la política estacionaria")


def decision(s, esperanza, pago, piso):
    """Resuelve la decisión de hoy, incluido el mínimo de jornada para cobrar."""
    a = s["a"]
    salario = s["w"] * np.exp(s["z"])
    riqueza = (1 + s["r"]) * a[:, None] + pago

    def evaluar(ap):
        b = riqueza - ap
        producto = salario * np.sqrt(salario / 1.8)
        # Raíz positiva de c² - b c - producto = 0, antes de imponer límites en n.
        raiz = np.sqrt(b**2 + 4 * producto)
        cint = np.where(b >= 0, (b + raiz) / 2, 2 * producto / (raiz - b))
        n = np.clip(np.sqrt(salario / 1.8) / cint, piso, 1)
        c = b + salario * n
        valor = utilidad(c, n) + 0.96 * interpolar(a, ap, esperanza)
        return valor, c, n, ap

    # El valor de continuación se interpola en la malla. El presupuesto da
    # la cota factible aun para quien trabaja la jornada completa.
    inferior = np.zeros_like(s["ap"])
    superior = np.minimum(a[-1], riqueza + salario - 1e-10)
    for _ in range(68):
        tercio = (superior - inferior) / 3
        izq, der = inferior + tercio, superior - tercio
        izquierda = evaluar(izq)[0] > evaluar(der)[0]
        inferior = np.where(izquierda, inferior, izq)
        superior = np.where(izquierda, der, superior)
    return evaluar((inferior + superior) / 2)


def experimento(s):
    a, mu = s["a"], s["mu"]
    masa = mu.sum(axis=1)
    # Si el umbral cae dentro de un nodo, se sortea la fracción necesaria.
    cuota = np.clip(0.2 - (masa.cumsum() - masa), 0, masa)
    q1 = np.divide(cuota, masa, out=np.zeros_like(masa), where=masa > 0)[:, None]
    esperanza = valor_futuro(s)
    sin = decision(s, esperanza, 0., 0.)
    oferta = 0.04
    con_requisito = decision(s, esperanza, oferta, 1.0)
    cobran = q1 * (con_requisito[0] > sin[0])
    gasto = oferta * (mu * cobran).sum()

    for nombre, pago, receptores, con in (
        ("Universal", gasto, np.ones_like(mu), decision(s, esperanza, gasto, 0.)),
        ("Q1 sin requisito", gasto / 0.2, q1, decision(s, esperanza, gasto / 0.2, 0.)),
        ("Q1 con jornada completa", oferta, cobran, con_requisito),
    ):
        peso = mu * receptores
        dc, dn, da = (con[i] - sin[i] for i in (1, 2, 3))
        dy = s["w"] * np.exp(s["z"]) * dn
        # Respuestas por peso transferido, incluyendo el ingreso laboral.
        respuestas = [float(np.sum(peso * x) / gasto) for x in (dc, da, dy)]
        if not np.isclose(pago * peso.sum(), gasto) or not np.isclose(
            respuestas[0] + respuestas[1], 1 + respuestas[2]
        ):
            raise ValueError("El presupuesto fiscal o doméstico no cuadra")
        yield nombre, pago, float(peso.sum()), gasto, *respuestas


if __name__ == "__main__":
    print("Programa | pago | cobertura | gasto | consumo/B | ahorro/B | ingreso laboral/B")
    for fila in experimento(resolver()):
        print(fila[0], *(f"{v:.5f}" for v in fila[1:]), sep=" | ")

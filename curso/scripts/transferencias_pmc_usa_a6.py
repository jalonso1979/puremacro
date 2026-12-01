"""Respuesta individual de consumo, trabajo y ahorro a un peso de liquidez.

El pago se ofrece por separado a cada hogar, una sola vez, a precios y políticas
futuras del equilibrio sin programa. Ejecute desde la carpeta MAV:

    python -m scripts.transferencias_pmc_usa_a6
    python -m scripts.portafolio_estacionario_usa_a6 --estados /tmp/a6_cartera
    python -m scripts.transferencias_pmc_usa_a6 --estado-dos-activos /tmp/a6_cartera/Base.npz

Cada cuantía se expresa en unidades del ingreso laboral medio anual del
equilibrio correspondiente. Los grupos se definen antes del pago.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .aiyagari_usa_a6 import resolver_usa
from .verificar_portafolio_ge_a6 import household

DATOS = Path(__file__).resolve().parents[1] / "notebooks/data_curso"


def respuestas(mu, grupos, sin_pago, con_pago, pago):
    """Filas por grupo. Cada columna es el cambio en bienes por peso recibido."""
    dc, dl, da = [(x - x0) / pago for x0, x in zip(sin_pago, con_pago)]
    if np.max(np.abs(dc + da - dl - 1)) > 1e-5:
        raise ArithmeticError(
            "El presupuesto individual de la transferencia no cierra."
        )
    filas = []
    for nombre, grupo in grupos.items():
        peso = mu * grupo
        masa = peso.sum()
        filas.append(
            dict(
                grupo=nombre,
                masa=masa,
                pago=pago,
                consumo=np.sum(peso * dc) / masa,
                ingreso_laboral=np.sum(peso * dl) / masa,
                ahorro=np.sum(peso * da) / masa,
            )
        )
    return filas


def un_activo(s, fraccion):
    """Reoptimiza el ahorro con la Euler del referente y el recurso adicional."""
    a, z, P = s["a"], np.exp(s["z"]), s["P"]
    salario, R = s["w"] * z, 1 + s["r"]
    if s["frisch"] != 0.5 or not s["flexible"]:
        raise ValueError("La inversión analítica de la jornada requiere Frisch=0.5.")
    escala = np.sqrt(salario / s["psi"])
    c_endo = (s["beta"] * R * (s["c"] ** -2 @ P.T)) ** -0.5
    n_endo = np.minimum(1, escala / c_endo)
    origen = (a[:, None] + c_endo - salario * n_endo) / R

    def decisiones(pago):
        ahorro = np.column_stack(
            [np.interp(a + pago / R, columna, a) for columna in origen.T]
        )
        disponible = R * a[:, None] + pago - ahorro
        c_int = (disponible + np.sqrt(disponible**2 + 4 * salario * escala)) / 2
        c = np.minimum(c_int, disponible + salario)
        n = np.minimum(1, escala / c)
        return c, n * salario, ahorro

    sin = decisiones(0)
    limitado = sin[2] == a[0]
    grupos = {"Todos": 1.0, "Ahorro en el límite": limitado, "Ahorradores": ~limitado}
    pago = fraccion * s["w"] * s["L"]
    return respuestas(s["mu"], grupos, sin, decisiones(pago), pago)


def dos_activos(resumen, archivo, fraccion):
    """Resuelve de nuevo ambas carteras con el valor futuro del referente."""
    datos = json.loads(resumen.read_text())
    base, p = datos["regimenes"]["Base"], datos["calibracion"]
    with np.load(archivo) as estado:
        b, k, z, P = (estado[n] for n in ("b", "k", "z", "P"))
        forma = (len(b), len(k), len(z))
        v, mu = (estado[n].reshape(forma) for n in ("v", "mu"))
    if list(forma) != datos["malla"]:
        raise ValueError("La malla de los estados difiere del resumen.")
    cartera = (b[:, None] + k).ravel()
    pesos = np.array([1 - p["acceso"], p["acceso"]])[:, None, None, None]

    def decisiones(pago):
        pol = household(
            b,
            k,
            z,
            P,
            v,
            base["r"],
            base["w"],
            payment=pago,
            beta_h=p["beta"],
            psi_h=p["psi"],
            spread_h=base["spread"],
        )
        cartera_sig = (1 - pol.q) * cartera[pol.j0] + pol.q * cartera[pol.j1]
        return tuple(
            np.sum(x * pesos, axis=0)
            for x in (pol.c, pol.h * z * base["w"], cartera_sig)
        )

    sin = decisiones(0)
    if abs(np.sum(mu * sin[0]) - base["C"]) > 1e-9:
        raise ValueError(
            "Los estados y el resumen corresponden a referentes distintos."
        )
    ingreso = base["w"] * base["L"]
    poca_liquidez = b[:, None, None] <= ingreso / 24
    patrimonio = k[None, :, None] >= ingreso / 12
    grupos = {
        "Todos": 1.0,
        "Poca liquidez, patrimonio escaso": poca_liquidez & ~patrimonio,
        "Poca liquidez, patrimonio ilíquido": poca_liquidez & patrimonio,
        "Con colchón líquido": ~poca_liquidez,
    }
    pago = fraccion * ingreso
    return respuestas(mu, grupos, sin, decisiones(pago), pago)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--estado-dos-activos", type=Path, help="Base.npz del referente"
    )
    parser.add_argument(
        "--resumen-dos-activos",
        type=Path,
        default=DATOS / "a6_dos_activos_usa_estacionario.json",
    )
    args = parser.parse_args()
    base = resolver_usa()
    for etiqueta, fraccion in [
        ("Marginal por la derecha", 1e-7),
        ("Pago del 1%", 0.01),
    ]:
        print(f"Un activo. {etiqueta}")
        print(pd.DataFrame(un_activo(base, fraccion)).to_string(index=False))
    if args.estado_dos_activos:
        print("Dos activos. Pago del 1%")
        print(
            pd.DataFrame(
                dos_activos(args.resumen_dos_activos, args.estado_dos_activos, 0.01)
            ).to_string(index=False)
        )

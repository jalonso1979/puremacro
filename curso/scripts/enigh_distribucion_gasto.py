"""Cuadro de ingreso y gasto de Slides06mav, ENIGH 2022 (nueva serie).

Pasar el concentrado de hogares (CSV o Stata) o el extracto .npz de PureMacro.
Con la versión del curso, pasar el concentradohogar.csv de INEGI. Si el paquete
instalado incluye el extracto, se puede omitir el nombre del archivo.
Fuente: https://www.inegi.org.mx/programas/enigh/nc/2022/#microdatos
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


def quintiles(ordenar_por, medir, pesos):
    """Participación en el total, repartiendo los empates entre quintiles."""
    _, grupo = np.unique(ordenar_por, return_inverse=True)
    peso = np.bincount(grupo, weights=pesos)
    monto = np.bincount(grupo, weights=pesos * medir)
    fin = np.cumsum(peso)
    inicio = fin - peso
    bordes = np.linspace(0, fin[-1], 6)
    resultado = []
    for piso, techo in zip(bordes[:-1], bordes[1:]):
        masa = np.maximum(0, np.minimum(fin, techo) - np.maximum(inicio, piso))
        assert np.isclose(masa.sum(), techo - piso)
        resultado.append(100 * np.sum((masa / peso) * monto) / monto.sum())
    assert np.isclose(sum(resultado), 100)
    return resultado


def datos(ruta):
    nombres = ("ing_cor", "gasto_mon", "factor")
    if ruta.suffix == ".npz":
        with np.load(ruta) as archivo:
            return tuple(archivo[n].astype(float) for n in nombres)
    import pandas as pd
    if ruta.suffix == ".dta":
        df = pd.read_stata(ruta, columns=list(nombres), convert_categoricals=False)
    else:
        df = pd.read_csv(ruta, usecols=nombres, encoding="latin1")
    return tuple(df[n].to_numpy(dtype=float) for n in nombres)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archivo", type=Path, nargs="?", help="Concentrado de hogares 2022 (.csv, .dta o .npz)")
    ruta = parser.parse_args().archivo
    if ruta is None:
        from importlib.resources import files
        ruta = files("puremacro.trade") / "_datafiles" / "enigh2022_household_policy.npz"
    if not ruta.is_file():
        parser.error("Indique el concentradohogar.csv de la ENIGH 2022: "
                     "https://www.inegi.org.mx/programas/enigh/nc/2022/#microdatos")
    y, c, w = datos(ruta)
    assert np.all(np.isfinite([y, c, w])) and np.all(w > 0)
    print(f"Hogares: {len(w):,}. Población expandida: {w.sum():,.0f}.")
    for nombre, rango, variable in [("Ingreso por ingreso", y, y),
                                    ("Gasto por gasto", c, c),
                                    ("Gasto por ingreso", y, c)]:
        print(nombre, " ".join(f"{v:.4f}" for v in quintiles(rango, variable, w)))

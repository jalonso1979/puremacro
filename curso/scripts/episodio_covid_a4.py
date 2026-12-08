"""Cuñas latentes españolas entre 2019T4 y 2020T2 con el mismo RBC de cuatro observables."""

from pathlib import Path

import pandas as pd

from scripts.cunas_latentes_a4 import (
    R,
    ajustar,
    comprobar_filtro,
    cuantiles_rho,
    datos_espana,
    trayectorias,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / (
    "reviews/2026-12-04-ocho-mazos/datos4"
    if (ROOT / "Slides04mav.tex").exists()
    else "outputs/slides4"
)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    crece, fechas = datos_espana("2021-10-01")
    obs = (crece - crece.mean()).to_numpy()
    comprobar_filtro(obs[:8])
    ventanas = ("2019-10-01", "2020-04-01")
    cantidades = 100 * crece.loc["2020-01-01":"2020-04-01"].sum()
    cantidades.rename("cambio_log").to_csv(OUT / "cantidades_covid_espana.csv")
    periodos = []
    persistencias = []
    for nodos in [19, 31]:
        ajuste = ajustar(obs, nodos, R)
        _, _, efectos, _ = trayectorias(obs, ajuste, fechas, periodo=ventanas)
        periodos.append(efectos.droplevel(0))
        persistencias.append(
            pd.DataFrame(
                cuantiles_rho(ajuste),
                index=["eficiencia", "trabajo", "inversion"],
                columns=["p05", "p50", "p95"],
            )
        )
    for nombre, tablas in (("cunas", periodos), ("persistencias", persistencias)):
        pd.concat(tablas, keys=[19, 31], names=["nodos", "variable"]).to_csv(
            OUT / f"{nombre}_covid_espana.csv"
        )
    print(periodos[-1].round(3), cantidades.round(3), sep="\n")


if __name__ == "__main__":
    main()

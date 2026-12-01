"""Calibración anual de EE. UU. para A6, PWT 11.0 (2022), SCF 2022 y NLSY97.

Réplica: python -m scripts.aiyagari_usa_a6
"""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .aiyagari_horas import (
    economia_a_tasa,
    proceso,
    resolver,
    por_quintil,
    lorenz_riqueza,
)
from .aiyagari_empleo import EMPLEO_SCF, HORAS_SCF

RHO, SIGMA = 0.911714, 0.138349
HORAS_DISPONIBLES = 80
H_OBJ = EMPLEO_SCF * HORAS_SCF / HORAS_DISPONIBLES
PWT = Path(__file__).resolve().parents[1] / "notebooks/data_curso/t01_pwt110.csv.gz"


@lru_cache(maxsize=1)
def calibracion():
    datos = pd.read_csv(
        PWT, usecols=["code", "year", "rnna", "rgdpna", "labsh", "delta"]
    )
    d = datos.loc[datos.code.eq("USA") & datos.year.eq(2022)].iloc[0]
    ky = d.rnna / d.rgdpna
    alpha, delta = 1 - d.labsh, d.delta
    r = alpha / ky - delta
    z, P = proceso(RHO, SIGMA, 7, "rouwenhorst", True)
    a = 100 * np.linspace(0, 1, 1000) ** 3

    def residuos(x):
        beta, psi = x
        s = economia_a_tasa(r, a, z, P, True, 0.5, psi, beta, alpha, delta, H_OBJ)
        return [
            np.log(s["K"] / s["L"])
            - np.log((alpha / (r + delta)) ** (1 / (1 - alpha))),
            np.log(np.sum(s["mu"] * s["n"]) / H_OBJ),
        ]

    opt = least_squares(
        residuos,
        [0.91, 18.0],
        bounds=([0.75, 0.01], [1 / (1 + r) - 0.0001, 200]),
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
    )
    if not opt.success or abs(np.array(residuos(opt.x))).max() > 1e-8:
        raise RuntimeError(f"Falló la calibración de EE.UU.: {opt.message}")
    return dict(
        beta=opt.x[0],
        psi=opt.x[1],
        alpha=alpha,
        delta=delta,
        rho=RHO,
        sigma=SIGMA,
        n_z=7,
        metodo="rouwenhorst",
        productividad_media_uno=True,
        horas_fijas=H_OBJ,
    )


def resolver_usa(**cambios):
    """Al variar una restricción o elasticidad, beta y psi siguen en su calibración."""
    return resolver(**(calibracion() | cambios))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--salida", type=Path)
    args = parser.parse_args()
    s = resolver_usa()
    a, mu, c, n = (s[k] for k in ("a", "mu", "c", "n"))
    masa = mu.sum(axis=1)
    pop, lorenz, gini = lorenz_riqueza(a, masa)
    hogares = por_quintil(s)
    fila = dict(
        **calibracion(),
        n_a=len(a),
        a_min=a[0],
        a_max=a[-1],
        horas_disponibles=HORAS_DISPONIBLES,
        empleo_scf=EMPLEO_SCF,
        horas_ocupados_scf=HORAS_SCF,
        K=s["K"],
        L=s["L"],
        Y=s["Y"],
        C=np.sum(mu * c),
        r=s["r"],
        w=s["w"],
        K_Y=s["K"] / s["Y"],
        horas_semanales=HORAS_DISPONIBLES * np.sum(mu * n),
        gini=gini,
        b50=np.interp(0.50, pop, lorenz),
        top1=1 - np.interp(0.99, pop, lorenz),
        en_cero=masa[0],
        restriccion=np.sum(mu * (s["ap"] == a[0])),
        mediana_patrimonio=a[np.searchsorted(masa.cumsum(), 0.5)],
        activos_medio_mes=masa[a <= s["w"] * s["L"] / 24].sum(),
        B_programas=0.0032 * s["Y"],
        residuo_capital=s["exceso"],
    )
    for j, (horas, participacion) in enumerate(hogares, 1):
        fila[f"horas_q{j}"] = HORAS_DISPONIBLES * horas
        fila[f"riqueza_q{j}"] = participacion
    print(pd.Series(fila).to_string())
    if args.salida:
        pd.DataFrame([fila]).to_csv(args.salida, index=False)

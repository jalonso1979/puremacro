"""Persistencia del salario real por hora para A6, panel Vella-Verbeek (NLSY).

Ejecutar desde MAV: python -m scripts.persistencia_salarial_a6
Se usa el extracto wage_panel de linearmodels 7.0 (sin descargar datos).
También acepta la ruta del archivo wage_panel.csv.bz2 del paquete.
SHA-256: ee4f36706491d6348614f06bfcd5b2eef411603590a996ebb061078ae1024e78.
https://github.com/bashtage/linearmodels/tree/v7.0/linearmodels/datasets/wage_panel
Fuente: Vella y Verbeek (1998), Journal of Applied Econometrics 13(2), 163–183.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def estimar(log_salario, exper2):
    # Efectos de persona y de año. La experiencia lineal es colineal con éstos.
    def doble_centrado(x):
        return x - x.mean(axis=0) - x.mean(axis=1)[:, None] + x.mean()

    y = doble_centrado(log_salario)
    x = doble_centrado(exper2)
    y = y - x * ((x*y).sum() / (x*x).sum())
    lapsos = np.arange(1, y.shape[1])
    # La diferencia entre dos observaciones cancela el efecto fijo individual.
    emp = np.array([np.mean((y[:, k:] - y[:, :-k])**2) for k in lapsos])

    def errores(parametros):
        rho, var_innovacion, var_transitoria = parametros
        # (1-rho^k)/(1-rho^2) = sum_{j=0}^{k-1} rho^j/(1+rho).
        factor = np.cumsum(rho ** (lapsos - 1)) / (1 + rho)
        return 2 * (var_transitoria + var_innovacion * factor) - emp

    fit = least_squares(errores, [.8, .04, .04], bounds=([0., 0., 0.], [1., np.inf, np.inf]),
                        ftol=1e-12, gtol=1e-12, xtol=1e-12)
    if not fit.success:
        raise RuntimeError(fit.message)
    rho, var_p, var_t = fit.x
    return [rho, np.sqrt(var_p), np.sqrt(var_t)]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archivo", nargs="?", type=Path)
    args = parser.parse_args()
    if args.archivo is None:
        from linearmodels.datasets import wage_panel
        d = wage_panel.load()
    else:
        d = pd.read_csv(args.archivo)
    salario = d.pivot(index="nr", columns="year", values="lwage")
    exper2 = d.pivot(index="nr", columns="year", values="expersq")
    assert salario.columns.tolist() == list(range(1980, 1988))
    assert salario.shape == (545, 8) and not salario.isna().any().any()
    assert salario.index.equals(exper2.index) and salario.columns.equals(exper2.columns)
    y, e = salario.to_numpy(), exper2.to_numpy()
    print("rho, DE innovación persistente, DE transitoria:", estimar(y, e))
    # Reestimar los controles y los momentos en cada muestra de historias completas.
    rng = np.random.default_rng(20261124)
    remuestras = []
    for _ in range(999):
        indices = rng.integers(0, len(y), size=len(y))
        remuestras.append(estimar(y[indices], e[indices]))
    print("Intervalos percentiles 95%:", np.quantile(remuestras, [.025, .975], axis=0))
    print("Réplicas con rho > .9999:", np.sum(np.array(remuestras)[:, 0] > .9999))

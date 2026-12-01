"""Reproduce el puente RBC–VAR, los ejes estimados y la escala monetaria de Slides5."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.api import VAR

from scripts.ciclos_rbc_a4 import _solve_rbc_klein
from scripts.nubes_margenes_a5 import series

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def modelo_y_observables():
    solucion, estacionario = _solve_rbc_klein(nu=1, rho_a=0.95)
    alpha = estacionario["alpha"]
    horas = solucion.F[1, :3]
    producto_por_hora = np.array([alpha, 1, 0]) - alpha * horas
    medicion = np.vstack(([0, 0, -1], producto_por_hora, horas))
    np.testing.assert_array_equal(
        medicion.round(3),
        [
            [0, 0, -1],
            [0.412, 0.768, -0.335],
            [-0.250, 0.703, 1.015],
        ],
    )

    h = medicion[1:, :2]
    g = solucion.G[:2, :2]
    a = h @ g @ np.linalg.inv(h)
    np.testing.assert_array_equal(a.round(3), [[0.975, 0.044], [-0.015, 0.923]])
    for horizonte in range(21):
        estado = h @ np.linalg.matrix_power(g, horizonte)[:, 1]
        observable = np.linalg.matrix_power(a, horizonte) @ h[:, 1]
        np.testing.assert_allclose(estado, observable, atol=5e-15)


def proyecciones_de_los_residuos():
    _, cambios, _ = series()
    for nombre, variables in [("gali", ["x", "l"]), ("fisher", ["p", "x", "l"])]:
        var = VAR(cambios[variables].to_numpy()).fit(4)
        p = np.linalg.cholesky(var.sigma_u)
        filas = var.long_run_effects() @ p
        primero = filas[0] / np.linalg.norm(filas[0])
        if nombre == "gali":
            ejes = np.column_stack((primero, [-primero[1], primero[0]]))
        else:
            equipo = -primero
            neutral = filas[1] - (filas[1] @ equipo) * equipo
            neutral /= np.linalg.norm(neutral)
            otro = np.cross(equipo, neutral)
            if filas[2] @ otro < 0:
                otro *= -1
            ejes = np.column_stack((equipo, neutral, otro))
        coordenadas = np.linalg.solve(p, var.resid.T).T
        choques = coordenadas @ ejes
        archivo = pd.read_csv(OUT / f"nube_{nombre}.csv", index_col=0, parse_dates=True)
        np.testing.assert_array_equal(
            archivo.index.to_numpy(), cambios.index[4:].to_numpy()
        )
        np.testing.assert_allclose(
            archivo.to_numpy(),
            np.column_stack((coordenadas, choques)),
            rtol=0,
            atol=6e-9,
        )
        np.testing.assert_allclose(choques @ (p @ ejes).T, var.resid, atol=4e-15)


def escala_monetaria():
    datos = pd.read_csv(
        ROOT / "notebooks/data_curso/a5_gk2015_eeuu.csv",
        index_col="date",
        parse_dates=True,
    )
    variables = ["gs1", "logcpi", "logip", "ebp"]
    observables = datos[variables].copy()
    observables[["logcpi", "logip"]] *= 100
    var = VAR(observables.to_numpy()).fit(12)
    errores = pd.DataFrame(var.resid, index=datos.index[12:], columns=variables)
    muestra = errores.join(datos.ff4_tc).loc["1991-01":"2012-06"].dropna()
    assert len(muestra) == 258
    momentos = muestra.cov(ddof=0).loc[variables, "ff4_tc"]
    impacto = 0.25 * momentos / momentos.gs1
    primera = sm.OLS(muestra.gs1, sm.add_constant(muestra.ff4_tc)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": False}
    )
    trayectoria = var.ma_rep(24) @ impacto.to_numpy()
    np.testing.assert_array_equal(
        momentos[["gs1", "ebp"]].round(6), [0.002767, 0.001599]
    )
    np.testing.assert_array_equal(trayectoria[[12, 24], 2].round(2), [-0.38, -0.53])
    assert round(primera.params.ff4_tc, 2) == 1.15
    assert round(primera.tvalues.ff4_tc**2, 1) == 19.7
    assert round(100 * impacto.ebp, 2) == 14.45
    pd.DataFrame({"cov_con_FF4": momentos, "impacto_tasa_25pb": impacto}).to_csv(
        OUT / "escala_monetaria.csv", index_label="variable", float_format="%.9f"
    )


if __name__ == "__main__":
    modelo_y_observables()
    proyecciones_de_los_residuos()
    escala_monetaria()
    print(
        "Verificados 21 horizontes del RBC, 208 trimestres de cada nube y el proxy-SVAR."
    )

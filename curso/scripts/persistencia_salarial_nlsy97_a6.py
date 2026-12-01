"""Persistencia anual del salario horario en siete rondas del NLSY97.

Desde MAV: python -m scripts.persistencia_salarial_nlsy97_a6 --salida resultados.json
Con --archivo nlsy97-raw.csv se usa el mismo extracto del NLS Investigator sin red.
Sólo se guardan estadísticas agregadas. Requiere NumPy, pandas y SciPy.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

COMMIT = "91c5c33f45839851d65a8213fb488a9097c3ea81"
REPO = "svanomm/labor-economics-final"
URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data/nlsy97-raw.csv"
SHA256 = "bc49492cbfe8395df6012dd093152596b49dea96d887de8d31fe60cfd082ae00"
YEARS = np.array([2010, 2011, 2013, 2015, 2017, 2019, 2021])
# CV_HRLY_PAY.01, salario base por hora del empleo 01 de la lista de esa ronda.
WAGE = [
    "T5208500",
    "T6658700",
    "T8130800",
    "U0010700",
    "U1847600",
    "U3445700",
    "U4951300",
]
SEX, BIRTH, SAMPLE, ID = "R0536300", "R0536402", "R1235800", "R0000100"
LEFT, RIGHT = np.triu_indices(len(YEARS), 1)
GAP = YEARS[RIGHT] - YEARS[LEFT]
LAGS = np.unique(GAP)
PARAMS = ("rho_anual", "sigma_innovacion_anual", "sigma_transitoria")


def load(path):
    if path is None:
        with urlopen(URL, timeout=60) as response:
            source = response.read()
    else:
        source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError("El SHA-256 del CSV difiere del extracto indicado.")
    data = pd.read_csv(
        io.BytesIO(source), usecols=[ID, SEX, BIRTH, SAMPLE, *WAGE]
    ).sort_values(ID)
    assert data[ID].is_unique and len(data) == 8984
    return data.loc[data[SAMPLE] == 1]


def select(data, trim):
    # Los percentiles son específicos de ronda y anteriores al filtro de panel completo.
    wage = data[WAGE].to_numpy(dtype=float) / 100
    wage[wage <= 0] = np.nan
    bounds = np.nanquantile(wage, [trim, 1 - trim], axis=0)
    keep = ((wage >= bounds[0]) & (wage <= bounds[1])).all(axis=1)
    age = YEARS[None, :] - data[BIRTH].to_numpy()[keep, None]
    return np.log(wage[keep]), age, data[SEX].to_numpy()[keep], bounds


def fit(log_wage, age, sex):
    def residualize(value):
        out = np.empty_like(value)
        for group in np.unique(sex):
            use = sex == group
            block = value[use]
            out[use] = (
                block - block.mean(0) - block.mean(1, keepdims=True) + block.mean()
            )
        return out

    # Efectos fijos de persona y sexo por ronda absorben también la inflación común.
    # La edad lineal es colineal con persona y ronda.
    y = residualize(log_wage)
    a2 = residualize(age.astype(float) ** 2)
    y -= a2 * ((a2 * y).sum() / (a2 * a2).sum())
    difference = (y[:, RIGHT] - y[:, LEFT]) ** 2
    observed = np.array([difference[:, GAP == k].mean() for k in LAGS])

    def model(x):
        rho, var_persistent, var_temporary = x
        # La suma sigue definida en el límite de raíz unitaria.
        factor = np.cumsum(rho ** np.arange(max(LAGS))) / (1 + rho)
        return 2 * (var_temporary + var_persistent * factor[LAGS - 1])

    result = least_squares(
        lambda x: model(x) - observed,
        [0.88, 0.035, 0.04],
        bounds=([0.0, 0.0, 0.0], [1.0, np.inf, np.inf]),
        ftol=1e-11,
        xtol=1e-11,
        gtol=1e-11,
    )
    if not result.success:
        raise RuntimeError(result.message)
    rho, vp, vt = result.x
    return np.array([rho, np.sqrt(vp), np.sqrt(vt)]), observed, model(result.x)


def report(data, repeats, seed):
    y, age, sex, bounds = select(data, 0.01)
    estimated, observed, implied = fit(y, age, sex)
    rng = np.random.default_rng(seed)
    draws = np.empty((repeats, len(estimated)))
    for j in range(repeats):
        ix = rng.integers(0, len(y), len(y))
        draws[j] = fit(y[ix], age[ix], sex[ix])[0]
    ci = np.quantile(draws, [0.025, 0.975], axis=0)
    sensitivity = {}
    for name, group in [("hombres", sex == 1), ("mujeres", sex == 2)]:
        sensitivity[name] = dict(
            personas=int(group.sum()),
            estimaciones=dict(zip(PARAMS, fit(y[group], age[group], sex[group])[0])),
        )
    positive, ages_positive, sexes_positive, _ = select(data, 0)
    sensitivity["sin_recorte"] = dict(
        personas=len(positive),
        estimaciones=dict(zip(PARAMS, fit(positive, ages_positive, sexes_positive)[0])),
    )
    return dict(
        fuente=dict(
            encuesta="Bureau of Labor Statistics. National Longitudinal Survey of Youth 1997.",
            documentacion="https://nlsinfo.org/content/cohorts/nlsy97/topical-guide/employment/wages",
            extraccion="Extracto bruto de NLS Investigator conservado por Steven VanOmmeren (2025).",
            csv=URL,
            sha256=SHA256,
            codigo_variables=f"https://github.com/{REPO}/blob/{COMMIT}/data/nlsy97-raw.sdf",
            referencias_por_ronda=dict(zip(map(str, YEARS), WAGE)),
        ),
        muestra=dict(
            base_transversal=len(data),
            salarios_positivos_siete_rondas=len(positive),
            personas=len(y),
            observaciones=y.size,
            mujeres=int((sex == 2).sum()),
            edad_nominal=[int(age.min()), int(age.max())],
            rondas=YEARS.tolist(),
            seleccion="Ambos sexos de la muestra transversal original. Salario horario positivo del empleo 01 en las siete rondas. Se excluye cada historia con algún salario fuera de P1–P99 de esa ronda. Sin ponderadores longitudinales.",
            empleo="Primer empleo de la lista en cada ronda. Puede cambiar el empleador y el empleo puede haber terminado. Se mide en entrevista, al cierre o al inicio en empleos cortos. No se exige continuidad ni horas mínimas. El extracto carece de horas por empleo y del indicador de empleo principal.",
            cortes_dolares_nominales=bounds.tolist(),
        ),
        especificacion=dict(
            tiempo="Diferencias entre años nominales de las rondas, de uno a once años. Faltan fechas individuales de entrevista y de medición del salario en este extracto.",
            controles="Efectos de persona y sexo por ronda, y edad al cuadrado. El nivel común de precios se absorbe por ronda.",
            modelo="Log salario residual = componente AR(1) + componente iid. Innovaciones ortogonales y varianzas estables. El componente iid incluye error de medición.",
            momentos="Media de los cambios al cuadrado para cada lapso nominal. Se promedian pares con el mismo lapso y se da igual peso a los once lapsos.",
            lags=LAGS.tolist(),
            numero_de_pares_por_lapso=[int((GAP == k).sum()) * len(y) for k in LAGS],
            momentos_observados=observed.tolist(),
            momentos_ajustados=implied.tolist(),
        ),
        estimaciones=dict(zip(PARAMS, estimated)),
        bootstrap=dict(
            remuestras=repeats,
            semilla=seed,
            unidad="Historia individual completa, condicionada al recorte previo; se reestiman controles y parámetros.",
            intervalos_percentiles_95=dict(zip(PARAMS, ci.T.tolist())),
            replicas_con_rho_mayor_a_09999=int((draws[:, 0] > 0.9999).sum()),
        ),
        sensibilidad=sensitivity,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archivo", type=Path, help="CSV bruto con SHA-256 verificado")
    p.add_argument("--salida", type=Path, help="JSON de estimaciones y momentos")
    p.add_argument("--remuestras", type=int, default=999)
    p.add_argument("--semilla", type=int, default=20261124)
    args = p.parse_args()
    if args.remuestras < 1:
        p.error("Se requiere al menos una remuestra.")
    result = (
        json.dumps(
            report(load(args.archivo), args.remuestras, args.semilla),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    if args.salida:
        args.salida.write_text(result, encoding="utf-8")
    else:
        print(result, end="")

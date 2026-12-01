"""Reproduce las tablas de la SCF 2022 de Slides06mav con numpy y pandas.

Uso: python scripts/tablas_scf_a6.py /ruta/a/zips > data_curso/a6_scf2022_quintiles.csv
Archivos públicos del Board of Governors (versión consultada 24 de noviembre de 2026):
https://www.federalreserve.gov/econres/files/scfp2022excel.zip
https://www.federalreserve.gov/econres/files/scf2022s.zip
Documentación: https://www.federalreserve.gov/econres/scf_2022.htm
Diccionario: https://www.federalreserve.gov/econres/files/codebk2022.txt

Los quintiles y sus estadísticas se calculan por separado en cada imputación
con el peso familiar WGT (su factor constante 1/5 se cancela en los cocientes).
Se promedian las cinco estimaciones. Para contrastes Q5−Q1 con error
estándar de diseño e imputación, usar --contrastes y el archivo adicional
https://www.federalreserve.gov/econres/files/scf2022rw1s.zip. El método
MEANIT del diccionario usa 999 réplicas de la primera imputación y la
variación entre las cinco imputaciones. Se recalculan los quintiles y las
distribuciones demográficas objetivo en cada réplica. Los intervalos al
95% usan la aproximación normal.

--trabajo-colas añade a los quintiles el 1% inferior y superior de patrimonio.
Estas colas son subconjuntos de Q1 y Q5. Se informa el número mínimo de
adultos de una celda de edad y sexo entre las cinco imputaciones.

INCOME: ingreso familiar total antes de impuestos, año calendario 2021;
WAGEINC: salarios familiares del mismo año; NETWORTH: activos menos deudas
a fecha de entrevista. Se conservan los ceros y patrimonios negativos. Para
las distribuciones marginales cada familia se ordena por la variable de la
fila. Para obtener ingreso y patrimonio ajustados, se estiman por separado
dos regresiones en niveles por mínimos cuadrados ponderados con WGT. Los
regresores son una constante, sexo de la persona de referencia (indicador
mujer), edad centrada en la media ponderada y su cuadrado. El nivel ajustado
es la media ponderada del resultado más el residuo, por lo que conserva el
total observado. Se conservan valores ajustados negativos. Se reportan las
cuotas de estos niveles en quintiles de patrimonio observado y en quintiles
calculados de nuevo sobre patrimonio ajustado. También se incluye la
distribución marginal del ingreso ajustado, ordenado por él mismo. La
especificación en logaritmos estima log(INCOME) por separado en cada imputación
sólo para ingresos positivos. Se multiplica exp(residuo) por una constante que
conserva la suma ponderada de los ingresos positivos. Los ingresos no positivos
conservan su valor y todas las familias entran en los quintiles y sus totales.
El ajuste del patrimonio, que admite deudas netas, se mantiene en niveles.
--diagnosticos informa el tratamiento de los ceros, los saldos de las familias
y la descomposición simétrica de la diferencia Q5−Q1 de horas por adulto.

Cada persona de referencia o pareja de 25–64 años contribuye su peso familiar
al análisis laboral. Empleo: asalariado o independiente en el trabajo principal
actual (la SCF incluye ausencias con reincorporación prevista). Horas: semana normal en el trabajo principal y en otros trabajos,
sólo entre ocupados. Las celdas usan edad propia (25–34,35–44,45–54,55–64)
y sexo propio. Hay al menos 22 personas en cada celda y quintil, también
al restringir la muestra a los ocupados. La tasa se estandariza con la composición de todos los adultos
elegibles y las horas con la de todos los ocupados elegibles.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ARCHIVES = {
    "scfp2022excel.zip": "5f73e38bc9260cb0a4aa132fb62db460644c357a4f2a4ea3a6ba81e89c0115f4",
    "scf2022s.zip": "409e6811df895766d50b2f597c10b1b3c5813e7d3e0e45d910ad26c0cb07f4eb",
}


def load(directory):
    for name, digest in ARCHIVES.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Versión inesperada de {name}. Verifique su procedencia.")

    summary = pd.read_csv(directory / "scfp2022excel.zip", usecols=[
        "Y1", "YY1", "WGT", "INCOME", "NETWORTH", "WAGEINC", "HHSEX", "AGE", "OCCAT1",
        "LIQ", "NMMF", "STOCKS", "BOND", "CCBAL",
    ])
    cols = ["y1", "x14", "x19", "x103", "x8021", "x4106", "x4706",
            "x4110", "x4710", "x4507", "x5107"]
    with ZipFile(directory / "scf2022s.zip") as archive, archive.open("p22i6.dta") as dta:
        full = pd.read_stata(dta, columns=cols, convert_categoricals=False)
    families = summary.merge(full.rename(columns={"y1": "Y1"}), validate="one_to_one", on="Y1")
    assert len(families) == len(summary) == len(full) == 22975
    assert families["YY1"].nunique() == 4595
    assert not families.isna().any().any() and families["WGT"].gt(0).all()
    assert (families["Y1"] // 10 == families["YY1"]).all()
    assert (families["AGE"] == families["x14"]).all()
    assert (families["HHSEX"] == families["x8021"]).all()
    assert (families["OCCAT1"].isin([1, 2]) == families["x4106"].isin([1, 2])).all()
    return families


def group_weights(family, rank, intervals):
    """Split boundary mass proportionally among all families tied at a value."""
    mass = family.groupby(rank)["WGT"].sum()
    high = mass.cumsum()
    low = high - mass
    weights = []
    for lo, hi in intervals:
        left, right = lo * high.iloc[-1], hi * high.iloc[-1]
        overlap = (np.minimum(high, right) - np.maximum(low, left)).clip(lower=0)
        weights.append(family["WGT"] * family[rank].map(overlap / mass))
    weights = np.asarray(weights)
    assert np.allclose(weights.sum(axis=1), [(hi - lo) * high.iloc[-1] for lo, hi in intervals])
    return weights


def quintile_weights(family, rank):
    cuts = np.linspace(0, 1, 6)
    weights = group_weights(family, rank, list(zip(cuts[:-1], cuts[1:])))
    assert np.allclose(weights.sum(axis=0), family["WGT"])
    return weights


def cell_standard_mean(values, weights, cells, target):
    """Direct standardization, retaining the measured economic rank."""
    totals = pd.Series(np.asarray(values) * weights).groupby(cells).sum()
    mass = pd.Series(weights).groupby(cells).sum()
    assert (mass > 0).all() and mass.index.equals(target.index)
    return (target * totals / mass).sum()


def composition(cells, weights):
    mass = pd.Series(np.asarray(weights)).groupby(cells).sum()
    return mass / mass.sum()


def labor_results(family, quintiles, counts=False, standardize=True):
    # Replicate each family weight for both eligible adults before calculating rates.
    def adults(age, sex, status, main, second):
        out = family[[age, sex, status, main, second]].copy()
        out.columns = ["age", "sex", "status", "main", "second"]
        return out.assign(family_row=np.arange(len(family)))

    persons = pd.concat([adults("x14", "x8021", "x4106", "x4110", "x4507"),
                         adults("x19", "x103", "x4706", "x4710", "x5107")])
    persons = persons[persons["age"].between(25, 64)].reset_index(drop=True)
    assert persons["sex"].isin([1, 2]).all() and persons["status"].isin([0, 1, 2]).all()
    employed = persons["status"].gt(0).to_numpy()
    assert np.array_equal(employed, persons["main"].gt(0))
    # Code -1 is zero hours on secondary jobs. Zero is inapplicable.
    assert persons["second"].ge(-1).all()
    hours = (persons["main"] + persons["second"].clip(lower=0)).to_numpy()
    return labor_por_persona(family, quintiles, persons, employed, hours, counts, standardize)


def labor_por_persona(family, quintiles, persons, employed, hours, counts=False, standardize=True):
    """Tasas y jornadas por rango familiar, ponderando a cada adulto elegible."""
    rows = persons["family_row"].to_numpy()
    cells = ((persons["age"] - 25) // 10 * 2 + persons["sex"]).to_numpy()
    weights = family["WGT"].to_numpy()[rows]
    target = composition(cells, weights)
    workers_target = composition(cells[employed], weights[employed])
    out = []
    support = []
    for q_weights in quintiles:
        person_weights = q_weights[rows]
        work_weights = person_weights[employed]
        tasa = np.average(employed, weights=person_weights)
        horas_ocupados = np.average(hours[employed], weights=work_weights)
        horas_por_adulto = np.average(np.where(employed, hours, 0), weights=person_weights)
        assert np.isclose(horas_por_adulto, tasa * horas_ocupados)
        if standardize:
            out.append([100 * tasa, 100 * cell_standard_mean(employed, person_weights, cells, target),
                        horas_ocupados, cell_standard_mean(hours[employed], work_weights,
                                                           cells[employed], workers_target)])
        else:
            out.append([100 * tasa, horas_ocupados])
        if counts:
            included = person_weights > 0
            occupied = included & employed
            support.append([included.sum(), occupied.sum(),
                            np.bincount(cells[included] - 1, minlength=8).min(),
                            np.bincount(cells[occupied] - 1, minlength=8).min()])
    names = (["empleo_pct", "empleo_ajustado_pct", "horas_ocupados", "horas_ocupados_ajustadas"]
             if standardize else ["empleo_pct", "horas_ocupados"])
    result = dict(zip(names, np.asarray(out).T))
    if counts:
        result.update(zip(["adultos", "ocupados", "adultos_menor_celda", "ocupados_menor_celda"],
                          np.asarray(support).T))
    return result


def tabla_trabajo_colas(imputaciones):
    extremos = np.linspace(0, 1, 6)
    intervalos = [(0, .01), *zip(extremos[:-1], extremos[1:]), (.99, 1)]
    nombres = ["P0–P1", "Q1", "Q2", "Q3", "Q4", "Q5", "P99–P100"]
    estimaciones = []
    for familia in imputaciones:
        grupos = group_weights(familia, "NETWORTH", intervalos)
        trabajo = labor_results(familia, grupos, counts=True)
        estimaciones.append(pd.DataFrame(trabajo, index=nombres))
    por_grupo = pd.concat(estimaciones).groupby(level=0, sort=False)
    tasas = ["empleo_pct", "empleo_ajustado_pct", "horas_ocupados", "horas_ocupados_ajustadas"]
    conteos = ["adultos", "ocupados", "adultos_menor_celda", "ocupados_menor_celda"]
    return por_grupo[tasas].mean().join(por_grupo[conteos].min().add_suffix("_min")).join(
        por_grupo[["adultos", "ocupados"]].max().add_suffix("_max"))


def ingreso_log_ajustado(ingreso, diseno, pesos):
    """Equivalente en dólares a exp(residuo) a un mismo perfil demográfico."""
    positivos = ingreso > 0
    x, w, y = diseno[positivos], pesos[positivos], ingreso[positivos]
    raiz_w = np.sqrt(w)
    coef = np.linalg.lstsq(x * raiz_w[:, None], np.log(y) * raiz_w, rcond=None)[0]
    residuo = np.log(y) - x @ coef
    factor = np.exp(residuo)
    ajustado = ingreso.astype(float).copy()
    ajustado[positivos] = factor * ((w @ y) / (w @ factor))
    assert np.isclose(pesos @ ajustado, pesos @ ingreso)
    assert np.array_equal(ajustado[~positivos], ingreso[~positivos])
    return ajustado


def estimates(family):
    family = family.reset_index(drop=True)
    assert len(family) == family["YY1"].nunique() == 4595
    wealth_quintiles = quintile_weights(family, "NETWORTH")
    result = {}
    for variable in ["WAGEINC", "INCOME", "NETWORTH"]:
        q = wealth_quintiles if variable == "NETWORTH" else quintile_weights(family, variable)
        totals = q @ family[variable].to_numpy()
        result[f"{variable}_orden_propio_pct"] = 100 * totals / totals.sum()

    weights = family["WGT"].to_numpy()
    age = family["AGE"].to_numpy()
    age_centered = age - np.average(age, weights=weights)
    design = np.column_stack([np.ones(len(family)), family["HHSEX"].eq(2),
                              age_centered, age_centered ** 2])
    root_weights = np.sqrt(weights)
    for variable in ["INCOME", "NETWORTH"]:
        observed = family[variable].to_numpy()
        coefficients = np.linalg.lstsq(design * root_weights[:, None],
                                       observed * root_weights, rcond=None)[0]
        residual = observed - design @ coefficients
        # La estimación con intercepto conserva el total y elimina la proyección lineal.
        assert np.allclose(design.T @ (weights * residual),
                           0, atol=1e-11 * np.abs(design.T) @ (weights * np.abs(observed)))
        adjusted = np.average(observed, weights=weights) + residual
        assert np.isclose(np.dot(weights, adjusted), np.dot(weights, observed))
        family[f"{variable}_ajustado"] = adjusted

    adjusted_income = family["INCOME_ajustado"].to_numpy()
    income_quintiles = quintile_weights(family, "INCOME_ajustado")
    result["INCOME_ajustado_orden_propio_pct"] = 100 * (income_quintiles @ adjusted_income) / (weights @ adjusted_income)
    adjusted_quintiles = quintile_weights(family, "NETWORTH_ajustado")
    income_log = ingreso_log_ajustado(family["INCOME"].to_numpy(), design, weights)
    family["INCOME_ajustado_log"] = income_log
    for rank, quintiles in [
        ("propio", quintile_weights(family, "INCOME_ajustado_log")),
        ("patrimonio_observado", wealth_quintiles),
        ("patrimonio_ajustado", adjusted_quintiles),
    ]:
        result[f"INCOME_ajustado_log_orden_{rank}_pct"] = (
            100 * (quintiles @ income_log) / (weights @ income_log)
        )
    for variable in ["INCOME", "NETWORTH"]:
        total = weights @ family[variable].to_numpy()
        result[f"{variable}_orden_patrimonio_pct"] = 100 * (wealth_quintiles @ family[variable].to_numpy()) / total
        for rank, quintiles in [("observado", wealth_quintiles), ("ajustado", adjusted_quintiles)]:
            result[f"{variable}_ajustado_orden_patrimonio_{rank}_pct"] = (
                100 * (quintiles @ family[f"{variable}_ajustado"].to_numpy()) / total
            )
    for row in result.values():
        assert np.isclose(row.sum(), 100)
    result.update(labor_results(family, wealth_quintiles))
    return pd.DataFrame.from_dict(result, orient="index", columns=[f"Q{n}" for n in range(1, 6)])


def diagnosticos(familias):
    resultados = []
    grupos = []
    for f in familias:
        pesos = f.WGT.to_numpy()
        trabajo = labor_results(f, quintile_weights(f, "NETWORTH"))
        p = trabajo["empleo_pct"] / 100
        h = trabajo["horas_ocupados"]
        # H=p*h dentro de cada imputación; luego se combinan las estimaciones.
        H = p * h
        empleo = (p[4] - p[0]) * (h[4] + h[0]) / 2
        jornada = (h[4] - h[0]) * (p[4] + p[0]) / 2
        assert np.isclose(empleo + jornada, H[4] - H[0])
        resultados.append(dict(
            familias_ingreso_cero=int(f.INCOME.eq(0).sum()),
            familias_ingreso_negativo=int(f.INCOME.lt(0).sum()),
            ingreso_no_positivo_pct=100 * np.average(f.INCOME.le(0), weights=pesos),
            horas_adulto_Q1=H[0], horas_adulto_Q5=H[4], diferencia_horas=H[4]-H[0],
            contrib_empleo_horas=empleo, contrib_jornada_horas=jornada,
        ))
        liquido = f.LIQ + f.NMMF + f.STOCKS + f.BOND - f.CCBAL
        for nombre, filtro in [
            ("todas_las_familias", np.ones(len(f), dtype=bool)),
            ("referencia_25_64", f.AGE.between(25, 64)),
            ("referencia_25_64_salarios_positivos", f.AGE.between(25, 64) & f.WAGEINC.gt(0)),
        ]:
            fila = dict(muestra=nombre, familias=int(filtro.sum()))
            for variable, saldo in (("patrimonio", f.NETWORTH), ("liquidez_neta", liquido)):
                for signo, indicador in (("cero", saldo.eq(0)), ("no_positivo", saldo.le(0))):
                    fila[f"{variable}_{signo}_pct"] = 100 * np.average(indicador[filtro], weights=pesos[filtro])
            grupos.append(fila)
    stats = pd.DataFrame(resultados)
    return dict(
        fuente="SCF 2022, medias con WGT por imputación y promedio de las cinco estimaciones.",
        hogares_y_horas="Quintiles del patrimonio de todas las familias. Trabajo de persona de referencia y pareja elegibles (25–64), horas habituales en todos los empleos, cero si no trabajan.",
        liquidez_neta="LIQ + NMMF + STOCKS + BOND − CCBAL; véase scripts/liquidez_scf_a6.py.",
        sin_ingreso_positivo_n_por_imputacion=stats.familias_ingreso_cero.tolist(),
        con_ingreso_negativo_n_por_imputacion=stats.familias_ingreso_negativo.tolist(),
        medios=stats.drop(columns=["familias_ingreso_cero", "familias_ingreso_negativo"]).mean().to_dict(),
        saldos_por_muestra=pd.DataFrame(grupos).groupby("muestra").mean().to_dict(orient="index"),
    )


def labor_contrasts(family):
    results = labor_results(family, quintile_weights(family, "NETWORTH"))
    gaps = {name: row[-1] - row[0] for name, row in results.items()}
    gaps["cambio_brecha_empleo_pp"] = gaps["empleo_ajustado_pct"] - gaps["empleo_pct"]
    gaps["cambio_brecha_horas"] = gaps["horas_ocupados_ajustadas"] - gaps["horas_ocupados"]
    return gaps


def uncertainty(directory, imputations):
    path = directory / "scf2022rw1s.zip"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "0135b0bcc2858bd326010ef16c1ca6c7c10f55e53c93e4f3b92fd408b342f239":
        raise ValueError("Versión inesperada de los pesos replicados SCF.")
    with ZipFile(path) as archive:
        [name] = archive.namelist()
        with archive.open(name) as dta:
            replicate_weights = pd.read_stata(dta, convert_categoricals=False).set_index("y1")
    first = imputations[0].set_index("Y1")
    assert first.index.is_unique and set(first.index) == set(replicate_weights.index)
    replicate_weights = replicate_weights.loc[first.index].fillna(0)
    estimates_by_replicate = []
    for replicate in range(1, 1000):
        w = replicate_weights[f"wt1b{replicate}"] * replicate_weights[f"mm{replicate}"]
        assert w.ge(0).all() and np.isclose(w.sum(), 5 * first["WGT"].sum(), rtol=0.01)
        selected = first.loc[w > 0].assign(WGT=w[w > 0]).reset_index(drop=True)
        estimates_by_replicate.append(labor_contrasts(selected))

    estimates_by_imputation = pd.DataFrame([labor_contrasts(g) for g in imputations])
    mean = estimates_by_imputation.mean()
    imputation_var = (6 / 5) * estimates_by_imputation.var(ddof=1)
    sample_var = pd.DataFrame(estimates_by_replicate).var(ddof=1)
    se = np.sqrt(sample_var + imputation_var)
    return pd.DataFrame({"Q5_menos_Q1": mean, "EE_muestral": np.sqrt(sample_var),
                         "EE_imputacion_ajustado": np.sqrt(imputation_var), "EE_total": se,
                         "IC95_inferior": mean - 1.96 * se, "IC95_superior": mean + 1.96 * se})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="Directorio con los dos ZIP de la SCF")
    salida = parser.add_mutually_exclusive_group()
    salida.add_argument("--contrastes", action="store_true", help="IC de los contrastes laborales Q5−Q1")
    salida.add_argument("--diagnosticos", action="store_true", help="Saldos, ceros y horas por persona (JSON)")
    salida.add_argument("--trabajo-colas", action="store_true", help="Empleo y jornada en quintiles y colas de patrimonio (CSV)")
    args = parser.parse_args()
    data = load(args.directory)
    imputations = [g.reset_index(drop=True) for _, g in data.groupby(data["Y1"] % 10)]
    assert len(imputations) == 5
    if args.diagnosticos:
        print(json.dumps(diagnosticos(imputations), ensure_ascii=False, indent=2))
        return
    if args.contrastes:
        table = uncertainty(args.directory, imputations)
    elif args.trabajo_colas:
        table = tabla_trabajo_colas(imputations)
        table.to_csv(sys.stdout, index_label="grupo_patrimonio", float_format="%.6f")
        return
    else:
        table = sum(estimates(g) for g in imputations) / 5
    table.to_csv(sys.stdout, index_label="indicador", float_format="%.6f")


if __name__ == "__main__":
    main()

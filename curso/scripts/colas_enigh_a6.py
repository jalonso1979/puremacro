"""Ingreso, gasto y trabajo en las colas de la ENIGH 2022 y contraste con la SCF.

python -m scripts.colas_enigh_a6 /ruta/ENIGH/2022 --scf /ruta/a/zips --salida colas.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .enigh_distribucion_gasto import quintiles
from .tablas_scf_a6 import group_weights, labor_por_persona, labor_results, load

HOGAR = ["folioviv", "foliohog"]
PERSONA = HOGAR + ["numren"]
QUINTILES = list(zip(np.arange(5)/5, np.arange(1, 6)/5))
RANGOS = [(0, .01), *QUINTILES, (.99, 1)]
ETIQUETAS = ["1% inferior", "Q1", "Q2", "Q3", "Q4", "Q5", "1% superior"]


def leer(raiz, nombres, columnas):
    for nombre in nombres:
        for ext in (".dta", ".csv"):
            archivo = raiz/(nombre+ext)
            if archivo.is_file():
                if ext == ".dta":
                    d = pd.read_stata(archivo, columns=columnas, convert_categoricals=False)
                else:
                    d = pd.read_csv(archivo, usecols=columnas, encoding="utf-8-sig",
                                    dtype={k: str for k in columnas if k in PERSONA})
                return d, archivo
    raise FileNotFoundError(f"Falta la tabla {nombres[0]} en {raiz}")


def mexico(raiz):
    h, fh = leer(raiz, ["concen","concentradohogar"], HOGAR+["ing_cor", "gasto_mon", "factor"])
    per, fp = leer(raiz, ["pobla","poblacion"], PERSONA+["parentesco","edad","sexo","num_trabaj"])
    jobs, fj = leer(raiz, ["trabajos"], PERSONA+["id_trabajo","htrab"])
    h = h.rename(columns={"factor":"WGT"}).reset_index(drop=True)
    h["family_row"] = h.index
    assert not h.duplicated(HOGAR).any() and not per.duplicated(PERSONA).any()
    assert not jobs.duplicated(PERSONA+["id_trabajo"]).any()
    assert h.WGT.gt(0).all() and h[["ing_cor","gasto_mon"]].ge(0).all().all()
    assert jobs.htrab.between(1,168).all()
    empleo = jobs.groupby(PERSONA).agg(horas=("htrab","sum"), trabajos=("id_trabajo","size"))
    per = per.merge(empleo, on=PERSONA, how="left", validate="one_to_one")
    empleos_declarados = pd.to_numeric(per.num_trabaj, errors="coerce").fillna(0)
    np.testing.assert_array_equal(empleos_declarados, per.trabajos.fillna(0))
    assert int(empleos_declarados.sum()) == len(jobs)
    parentesco = pd.to_numeric(per.parentesco)
    per = per.loc[per.edad.between(25,64) & (parentesco.eq(101) | parentesco.between(201,205))]
    per = per.merge(h[HOGAR+["family_row"]], on=HOGAR, how="left", validate="many_to_one")
    assert per.family_row.notna().all()
    per["age"] = per.edad.astype(int)
    per["sex"] = pd.to_numeric(per.sexo).astype(int)
    assert per.sex.isin([1,2]).all()
    trabaja = per.trabajos.notna().to_numpy()
    horas = per.horas.fillna(0).to_numpy()
    ingresos = {}
    laboral = {}
    for orden, nombre in (("ing_cor","ingreso"), ("gasto_mon","gasto")):
        pesos = group_weights(h, orden, RANGOS)
        np.testing.assert_allclose(pesos[1:6].sum(axis=0), h.WGT)
        for medida in (["ing_cor","gasto_mon"] if orden=="ing_cor" else ["gasto_mon"]):
            montos = h[medida].to_numpy()
            cuotas = 100*(pesos@montos)/(h.WGT@montos)
            np.testing.assert_allclose(cuotas[1:6], quintiles(h[orden], montos, h.WGT))
            ingresos[orden+"_"+medida] = cuotas.tolist()
        res = labor_por_persona(h,pesos,per,trabaja,horas.clip(0,168),counts=True)
        sin_tope = labor_por_persona(h,pesos,per,trabaja,horas,standardize=False)
        res["horas_sin_tope"] = sin_tope["horas_ocupados"]
        laboral[nombre] = {k:v.tolist() for k,v in res.items()}
    return dict(hogares=len(h), hogares_expandidos=float(h.WGT.sum()),
                adultos=len(per), ocupados=int(trabaja.sum()), horas_mayores_168=int((horas>168).sum()),
                archivos_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (fh,fp,fj)},
                cuotas_del_total=ingresos, trabajo_por_orden=laboral)


def estados_unidos(raiz):
    familias = load(raiz)
    imputaciones = []
    for _, f in familias.groupby(familias.Y1%10):
        pesos = group_weights(f, "INCOME", RANGOS)
        imputaciones.append(labor_results(f, pesos, counts=True, standardize=False))
    return {k: np.mean([imp[k] for imp in imputaciones], axis=0).tolist()
            for k in imputaciones[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("enigh", type=Path)
    parser.add_argument("--scf", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    datos = dict(rangos=ETIQUETAS,
                 fuentes={"mexico": "INEGI, ENIGH 2022, nueva serie", "eeuu": "Federal Reserve, SCF 2022"},
                 poblacion="Hogares para los rangos. Personas de referencia y parejas de 25–64 años para el trabajo.",
                 medicion="Tasa de empleo en porcentaje y horas semanales en todos los empleos por ocupado. En México se limita a 168 la suma de horas por persona. Ingreso corriente trimestral en México e ingreso familiar de 2021 en EE.UU.",
                 mexico=mexico(args.enigh), eeuu_por_ingreso=estados_unidos(args.scf))
    args.salida.write_text(json.dumps(datos, indent=2, ensure_ascii=False, allow_nan=False)+"\n")

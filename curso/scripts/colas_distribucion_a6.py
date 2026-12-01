"""Reproduce las tablas de colas y las series de la figura de tres paneles.

Desde MAV, con los ZIP de la SCF indicados en scripts/tablas_scf_a6.py y el
CSV (o CSV.gz) de los hogares del PSID, ejecutar:
python -m scripts.colas_distribucion_a6 RUTA_ZIPS_SCF PSID.csv.gz

PSID: datos de encuesta usados como insumo por Bayer, Calderón y Kuhn (2026),
no series sintéticas del modelo. Descarga fija, para uso según las condiciones
del proveedor original; no se redistribuyen microdatos en el curso:
https://raw.githubusercontent.com/LuisCald/DD_replication/a45ea647641a772d0826b7b2cb922c4246459296/data/processed/PSID.csv.gz
Documentación: data/processed/README.md y code/stata/new_waves/psid_new_constructs.do
en el mismo repositorio. Las cuotas de los grupos y sus puntos de corte en
dólares se exportan por separado. El percentil p es el primer valor observado
en el que la frecuencia ponderada acumulada alcanza p.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.tablas_scf_a6 import ingreso_log_ajustado, labor_results, load, quintile_weights


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks" / "data_curso"
GROUPS = {"P0–P1": (0, .01), **{f"Q{q+1}": (q/5, (q+1)/5) for q in range(5)},
          "P99–P100": (.99, 1)}
PSID_SHA = "76f43e73d678dbe1e38011d75d265230953112428e43281612ab1d4e06de1123"


def acumulada(orden, variable, pesos):
    """En un empate dividir proporcionalmente masa y dólares al cruzar un corte."""
    g = pd.DataFrame({"orden": orden, "w": pesos, "total": pesos * variable})
    g = g.groupby("orden", sort=True)[["w", "total"]].sum()
    g = g[g.w > 0]
    return (np.r_[0, g.w.cumsum() / g.w.sum()],
            np.r_[0, g.total.cumsum() / g.total.sum()])


def cuotas(orden, variable, pesos):
    masa, monto = acumulada(orden, variable, pesos)
    res = {k: 100 * (np.interp(hi, masa, monto) - np.interp(lo, masa, monto))
           for k, (lo, hi) in GROUPS.items()}
    assert np.isclose(sum(res[f"Q{i}"] for i in range(1, 6)), 100)
    return res


def percentiles(valores, pesos):
    masa = pd.Series(pesos).groupby(valores).sum().sort_index()
    cdf = masa.cumsum().to_numpy() / masa.sum()
    return dict(zip(("P1", "P99"), masa.index.to_numpy()[np.searchsorted(cdf, [.01, .99])]))


def scf(f):
    w = f.WGT.to_numpy()
    edad = f.AGE.to_numpy() - np.average(f.AGE, weights=w)
    x = np.column_stack([np.ones(len(f)), f.HHSEX.eq(2), edad, edad**2])
    ingreso = f.INCOME.to_numpy()
    patrimonio = f.NETWORTH.to_numpy()
    ingreso_aj = ingreso_log_ajustado(ingreso, x, w)
    b = np.linalg.lstsq(x*np.sqrt(w[:, None]), patrimonio*np.sqrt(w), rcond=None)[0]
    patrimonio_aj = patrimonio - x @ b + np.average(patrimonio, weights=w)
    indicadores = dict(salarios=f.WAGEINC.to_numpy(), ingreso=ingreso, ingreso_aj=ingreso_aj,
                       patrimonio=patrimonio, patrimonio_aj=patrimonio_aj)
    filas = pd.DataFrame({k: cuotas(v, v, w) for k, v in indicadores.items()}).T
    trabajo = labor_results(f, quintile_weights(f, "NETWORTH"))
    cortes = pd.DataFrame({k: percentiles(v, w) for k, v in indicadores.items()}).T
    return filas, trabajo, acumulada(patrimonio, patrimonio, w), cortes


def psid(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as archivo:
            huella = hashlib.file_digest(archivo, "sha256").hexdigest()
    else:
        with path.open("rb") as archivo:
            huella = hashlib.file_digest(archivo, "sha256").hexdigest()
    if huella != PSID_SHA:
        raise ValueError("El extracto descomprimido del PSID difiere de la versión documentada.")
    d = pd.read_csv(path, usecols=["year", "weight", "wealth", "consum", "income"])
    f = d.loc[d.year.eq(2007) & d.weight.gt(0)].dropna()
    w, a, c, y = (f[name].to_numpy() for name in ("weight", "wealth", "consum", "income"))
    tabla = pd.DataFrame({
        "ingreso_por_patrimonio": cuotas(a, y, w),
        "gasto_por_patrimonio": cuotas(a, c, w),
        "gasto_por_gasto": cuotas(c, c, w),
    }).T
    cortes = pd.DataFrame({k:percentiles(v, w) for k, v in
                           (("patrimonio", a), ("gasto", c), ("ingreso", y))}).T
    return tabla, len(f), cortes


def modelo():
    from scripts.aiyagari_empleo import estacionario, trabajo_por_quintil

    par = json.loads((DATA / "a6_empleo_participacion_usa.json").read_text())["referencia"]
    s = estacionario(par["r"], par["F"], par["nodos_activos"], n_z=par["nodos_z"],
                     rouwenhorst_normalizado=True, iterar_politica=True,
                     **{k:par[k] for k in ("casa", "beta", "alpha", "delta", "psi", "rho", "sigma")})
    assert abs(s["exceso"]) < 1e-6 and abs(s["K"] - par["K"]) < 1e-6
    # El solucionador admite ruido de redondeo inferior a 10^-12 en la masa.
    mu = s["mu"].sum(axis=1)
    assert mu.min() > -1e-12
    e, h = trabajo_por_quintil(s, horas_scf=par["horas_entre_ocupados"])
    assert np.allclose(e, par["empleo_por_quintil_pct"], atol=1e-5)
    assert np.allclose(h, par["horas_ocupados_por_quintil"], atol=1e-5)
    return e, h, acumulada(s["a"], s["a"], np.maximum(0, mu))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scf", type=Path)
    parser.add_argument("psid", type=Path)
    args = parser.parse_args()
    f = load(args.scf)
    implicaciones = [scf(g.reset_index(drop=True)) for _, g in f.groupby(f.Y1 % 10)]
    tabla_scf = sum(x[0] for x in implicaciones) / len(implicaciones)
    tabla_psid, n, cortes_psid = psid(args.psid)
    cortes_scf = sum(x[3] for x in implicaciones) / len(implicaciones)
    cortes = pd.concat({"SCF_USD_2025": cortes_scf, "PSID_USD_2019T4": cortes_psid},
                       names=["fuente_y_unidades", "indicador"])
    cortes.to_csv(DATA / "a6_scf_psid_percentiles.csv", float_format="%.4f")
    tablas = pd.concat({"SCF": tabla_scf, "PSID": tabla_psid}, names=["fuente", "indicador"])
    tablas.to_csv(DATA / "a6_scf_psid_colas.csv", float_format="%.8f")
    e_mod, h_mod, lorenz_mod = modelo()
    e_scf = np.mean([res[1]["empleo_pct"] for res in implicaciones], axis=0)
    h_scf = np.mean([res[1]["horas_ocupados"] for res in implicaciones], axis=0)
    rango = np.linspace(0, 1, 201)
    l_scf = np.mean([np.interp(rango, *x[2]) for x in implicaciones], axis=0)
    l_mod = np.interp(rango, *lorenz_mod)
    pd.DataFrame({"rango": rango, "SCF": l_scf, "modelo": l_mod}).to_csv(
        DATA / "a6_lorenz_scf_participacion.csv", index=False, float_format="%.9f")
    pd.DataFrame({"quintil": np.arange(1,6), "empleo_scf": e_scf, "empleo_modelo": e_mod,
                  "jornada_scf": h_scf, "jornada_modelo": h_mod}).to_csv(
        DATA / "a6_margenes_scf_participacion.csv", index=False, float_format="%.6f")
    print(tablas.round(3).to_string())
    print("PSID, familias con peso y registros completos:", n)
    print("Cola superior de patrimonio SCF/modelo (%):", 100*(1-l_scf[-3]), 100*(1-l_mod[-3]))


if __name__ == "__main__":
    main()

"""Riesgo del ingreso por hora en ENOE 2005–2019, edades 20–62.

python -m scripts.riesgo_enoe_2005_2019_a6 /ruta/ENOE --salida resultados.json
Sólo se guardan momentos agregados. Los archivos de entrevistas son temporales.
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, nnls

from .momentos_edad_enoe_a6 import ID, RHO, ajuste_rho, diseno


GRUPOS = np.arange(20, 61, 5)
TIPOS = ("ocupados", "subordinados")


def leer_trimestre(raiz, t):
    anio, trimestre = 2005 + t // 4, t % 4 + 1
    stem = f"sdemt{trimestre}{anio % 100:02}"
    candidatas = [p for p in (raiz / f"{anio}trim{trimestre}_dta").iterdir()
                  if p.stem.lower() == stem and p.suffix.lower() == ".dta"]
    if len(candidatas) != 1:
        raise ValueError(f"Se esperaba una tabla {stem}, se encontraron {len(candidatas)}.")
    cols = ID + ["upm", "r_def", "c_res", "n_ent", "sex", "eda", "clase2",
                 "ingocup", "hrsocup", "pos_ocu", "fac"]
    with pd.read_stata(candidatas[0], iterator=True, convert_categoricals=False) as r:
        d = r.read(columns=cols).apply(pd.to_numeric)
    d = d.loc[d.r_def.eq(0) & d.c_res.isin([1, 3]) & d.eda.between(20, 62)
              & d.n_ent.between(1, 5) & d.sex.isin([1, 2]) & d.clase2.eq(1)
              & d.fac.gt(0) & d.ingocup.gt(0) & d.hrsocup.between(1, 168)].dropna(
                  subset=ID + ["upm"]).copy()
    d["entrada"] = t - d.n_ent
    llave = ID + ["upm", "sex", "entrada"]
    d = d.loc[~d.duplicated(llave, keep=False)].copy()
    d["persona"] = pd.util.hash_pandas_object(d[llave].astype("int64"), index=False)
    if d.persona.duplicated().any():
        raise ArithmeticError("Colisión en el identificador de persona.")
    d["y"] = np.log(d.ingocup / (d.hrsocup * (52/12)))
    d["grupo"] = (d.eda - 20).astype(int) // 5
    d["upm"] = d.ent.astype("int64") * 10**8 + d.upm.astype("int64")
    return d[["persona", "upm", "eda", "sex", "fac", "pos_ocu", "grupo", "y"]]


def variables(d):
    edad = (d.eda.to_numpy(dtype=float) - 41) / 10
    return np.column_stack([edad, edad**2, d.sex.to_numpy() == 2, d.y])


def depurar(raiz, carpeta):
    momentos = {tipo: np.zeros((4, 4)) for tipo in TIPOS}
    for t in range(60):
        d = leer_trimestre(raiz, t)
        for tipo in TIPOS:
            sub = d if tipo == "ocupados" else d.loc[d.pos_ocu.eq(1)]
            g = sub.groupby("grupo").y
            sub = sub.loc[sub.y.between(g.transform("quantile", q=.01),
                                        g.transform("quantile", q=.99))].copy()
            x = variables(sub)
            w = sub.fac.to_numpy()
            x -= np.average(x, weights=w, axis=0)
            momentos[tipo] += x.T @ (w[:, None] * x)
            sub[["edad_c", "edad2_c", "sexo_c", "y_c"]] = x
            sub[["persona", "upm", "eda", "fac", "edad_c", "edad2_c", "sexo_c",
                 "y_c"]].to_parquet(carpeta / f"{tipo}-{t}.parquet", index=False)
        if t % 4 == 3:
            print("Año leído", 2005 + t//4, flush=True)
    return {k: np.linalg.solve(a[:3, :3], a[:3, 3]) for k, a in momentos.items()}


def suficientes(carpeta, tipo, coef):
    # El trimestre de origen fija la edad, la UPM y el peso del par.
    previos = []
    acumulados = []
    for t in range(60):
        d = pd.read_parquet(carpeta / f"{tipo}-{t}.parquet").set_index("persona")
        d["r"] = d.y_c - d[["edad_c", "edad2_c", "sexo_c"]].to_numpy() @ coef
        d = d[["upm", "eda", "fac", "r"]]
        for k, orig in enumerate([d, *reversed(previos)]):
            if k:
                destino = d[["r", "eda"]].rename(columns={"r": "r_sig", "eda": "eda_sig"})
                pares = orig.join(destino, how="inner")
                pares = pares.loc[(pares.eda_sig - pares.eda).abs() <= 1].copy()
            else:
                pares = orig.assign(r_sig=orig.r)
            pares["grupo"] = (pares.eda.astype(int) - 20) // 5
            pares["lag"] = k
            w, x, y = pares.fac, pares.r, pares.r_sig
            terminos = pares.assign(n=1, wx=w*x, wy=w*y, wxy=w*x*y, w_edad=w*pares.eda)
            acumulados.append(terminos.groupby(["upm", "grupo", "lag"], sort=False)[
                ["n", "fac", "wx", "wy", "wxy", "w_edad"]].sum())
        previos = (previos + [d])[-4:]
        if t % 4 == 3:
            tot = pd.concat(acumulados).groupby(level=[0, 1, 2], sort=False).sum()
            acumulados = [tot]
    tot = pd.concat(acumulados).groupby(level=[0, 1, 2]).sum()
    # Una remuestra toma todas las entrevistas de la misma UPM conjuntamente.
    ids = tot.index.get_level_values(0).unique()
    idx = pd.MultiIndex.from_product([ids, range(len(GRUPOS)), range(5)])
    return tot.reindex(idx, fill_value=0).to_numpy().reshape(len(ids), len(GRUPOS)*5, 6)


def ajustar(matriz, replicas):
    def blancos(sumas):
        n, w, x, y, xy, age = sumas.T
        if (n < 300).any():
            raise ValueError("Faltan pares en una celda de edad y rezago.")
        return n, xy/w - x*y/w**2, age/w

    n, gamma, edades = blancos(matriz.sum(axis=0))
    # Edad media efectiva a rezago cero. El último intervalo sólo abarca 60–62.
    representantes = edades[::5]
    xs = [diseno(r, representantes, 20) for r in RHO]
    xs[-1] = xs[-1][:, 1:]

    def estimacion(n, g):
        w = np.sqrt(n/n.sum())
        obj = g*w
        costo = [nnls(x*w[:, None], obj)[1] for x in xs]
        j = int(np.argmin(costo))
        def evaluar(r):
            return ajuste_rho(r, g, w, representantes, 20)
        mejor = evaluar(RHO[j])
        limites = (RHO[max(0, j-1)], RHO[min(j+1, len(RHO)-1)])
        opt = minimize_scalar(lambda r: evaluar(r)["sse"], bounds=limites,
                              method="bounded", options={"xatol": 1e-10})
        return min((mejor, evaluar(opt.x)), key=lambda f: f["sse"])

    fit = estimacion(n, gamma)
    rng = np.random.default_rng(26112026)
    # Bootstrap multiplicador por UPM. Se mantiene la depuración salarial.
    muestras = []
    for _ in range(replicas):
        pesos = rng.exponential(size=matriz.shape[0])
        nb, gb, _ = blancos((pesos @ matriz.reshape(len(pesos), -1)).reshape(-1, 6))
        muestras.append(estimacion(nb, gb)["rho_anual"])
    return dict(ajuste=fit, n_upm=len(matriz), entrevistas=int(n[::5].sum()),
                pares_anuales=int(n[4::5].sum()), edades=representantes.tolist(),
                autocovarianzas=gamma.reshape(-1, 5).tolist(),
                pares=n.reshape(-1, 5).astype(int).tolist(),
                intervalo_rho_anual=np.quantile(muestras, [.025,.975]).tolist() if replicas else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raiz", type=Path)
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--replicas", type=int, default=199)
    args = p.parse_args()
    if args.replicas < 0:
        p.error("El número de réplicas debe ser no negativo.")
    out = dict(fuente="INEGI ENOE, SDEMT, 2005T1–2019T4", edad=[20, 62],
               recorte="P1–P99 por trimestre, tramo de edad y muestra",
               depuracion="MCO ponderados por FAC: edad, edad al cuadrado, sexo y media propia por trimestre",
               inferencia=f"{args.replicas} remuestras multiplicadoras por UPM; regresión salarial y edades representativas fijas")
    with tempfile.TemporaryDirectory(prefix="mav6-enoe-") as tmp:
        carpeta = Path(tmp)
        coef = depurar(args.raiz, carpeta)
        for tipo in TIPOS:
            out[tipo] = ajustar(suficientes(carpeta, tipo, coef[tipo]), args.replicas)
            print(tipo, out[tipo]["ajuste"], flush=True)
    args.salida.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2) + "\n")

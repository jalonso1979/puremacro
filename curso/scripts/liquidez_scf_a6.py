"""Carteras de la SCF 2022 comparables con las dos cuentas del modelo A6.

Desde MAV: python -m scripts.liquidez_scf_a6 /ruta/scfp2022excel.zip
El archivo CSV del Board of Governors define todos los componentes.
Documentación: https://www.federalreserve.gov/econres/scf_2022.htm
"""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .tablas_scf_a6 import ARCHIVES


def momentos(h):
    w = h.WGT
    liq = h.LIQ + h.NMMF + h.STOCKS + h.BOND - h.CCBAL
    iliq = h.NETWORTH - liq
    y = np.average(h.WAGEINC, weights=w)
    efectiva_b = liq.clip(lower=0)
    efectiva_k = iliq.clip(lower=0)
    pocos = liq <= y / 24
    rico = iliq >= y / 12

    def media(x):
        return np.average(x, weights=w)

    return dict(
        familias=len(h),
        salario_medio=y,
        fraccion_liquida_no_negativa=media(efectiva_b) / media(efectiva_b + efectiva_k),
        fraccion_liquida_patrimonio_neto=media(liq) / media(h.NETWORTH),
        ricos_al_dia=media(pocos & rico),
        pobres_al_dia=media(pocos & ~rico),
        con_liquidez=media(~pocos),
        saldo_liquido_negativo=media(liq < 0),
        otro_patrimonio_negativo=media(iliq < 0),
        liquidez_baja_ingreso_propio=media(liq <= h.WAGEINC / 24),
        ricos_al_dia_ingreso_propio=media(
            (liq <= h.WAGEINC / 24) & (iliq >= h.WAGEINC / 12)
        ),
    )


def medir(archivo, replicas=None):
    if (
        hashlib.sha256(archivo.read_bytes()).hexdigest()
        != ARCHIVES["scfp2022excel.zip"]
    ):
        raise ValueError("El archivo difiere del extracto documentado de la SCF 2022.")
    campos = [
        "Y1",
        "YY1",
        "AGE",
        "WGT",
        "WAGEINC",
        "LIQ",
        "NMMF",
        "STOCKS",
        "BOND",
        "CCBAL",
        "NETWORTH",
    ]
    data = pd.read_csv(archivo, usecols=campos)
    implicaciones = [
        d.loc[d.AGE.between(25, 64) & d.WAGEINC.gt(0)].copy()
        for _, d in data.groupby(data.Y1 % 10)
    ]
    completo = [momentos(h) for h in implicaciones]
    avg = {key: float(np.mean([x[key] for x in completo])) for key in completo[0]}
    resultado = dict(
        encuesta="SCF 2022, cinco imputaciones con WGT. Importes del extracto en dólares de 2025, según la edición del extracto consultada.",
        archivo_sha256=ARCHIVES["scfp2022excel.zip"],
        muestra="Familias con persona de referencia de 25 a 64 años e ingresos salariales positivos en 2021.",
        liquido="LIQ + NMMF + STOCKS + BOND − CCBAL: cuentas transaccionales, fondos de inversión distintos a los monetarios y títulos directos, menos deuda de tarjetas.",
        iliquido="NETWORTH menos el saldo líquido. Incluye vivienda, jubilación, negocios y otros activos y deudas.",
        definiciones="Las participaciones agregadas usan los cocientes entre sumas ponderadas. Para compararlas con b,k≥0 en el modelo, la medida principal trunca cada saldo negativo en cero. Los grupos usan poca liquidez si b≤salario medio anual/24 y patrimonio ilíquido significativo si k≥salario medio anual/12. Las cifras ingreso_propio aplican los mismos factores al salario de cada familia. Medidas de clase, diferentes de la definición de Kaplan, Violante y Weidner.",
        estimaciones=avg,
        por_imputacion=completo,
    )

    if replicas:
        if (
            hashlib.sha256(replicas.read_bytes()).hexdigest()
            != "0135b0bcc2858bd326010ef16c1ca6c7c10f55e53c93e4f3b92fd408b342f239"
        ):
            raise ValueError("Pesos de réplica no reconocidos.")
        prim = implicaciones[0].set_index("Y1")
        with ZipFile(replicas) as archive, archive.open(archive.namelist()[0]) as f:
            pesos = (
                pd.read_stata(f, convert_categoricals=False)
                .set_index("y1")
                .loc[prim.index]
                .fillna(0)
            )
        R = pd.DataFrame(
            [
                momentos(prim.assign(WGT=pesos[f"wt1b{r}"] * pesos[f"mm{r}"]))
                for r in range(1, 1000)
            ]
        )
        imputa = pd.DataFrame(completo)
        columnas = [
            "fraccion_liquida_no_negativa",
            "ricos_al_dia",
            "pobres_al_dia",
            "con_liquidez",
            "ricos_al_dia_ingreso_propio",
        ]
        se = (R[columnas].var(ddof=1) + 1.2 * imputa[columnas].var(ddof=1)) ** 0.5
        resultado["incertidumbre"] = {
            "metodo": "999 réplicas públicas SCF de la primera imputación; se recalculan el salario medio y los umbrales por réplica. Se suma 6/5 veces la varianza entre los cinco estimadores imputados. Intervalos normales del 95%.",
            "ic95": {
                name: [avg[name] - 1.96 * v, avg[name] + 1.96 * v]
                for name, v in se.items()
            },
        }
    return resultado


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archivo", type=Path)
    p.add_argument("--salida", type=Path)
    p.add_argument(
        "--replicas",
        type=Path,
        help="Archivo oficial scf2022rw1s.zip para intervalos al 95%",
    )
    args = p.parse_args()
    out = (
        json.dumps(
            medir(args.archivo, args.replicas),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    if args.salida:
        args.salida.write_text(out, encoding="utf-8")
    else:
        print(out, end="")

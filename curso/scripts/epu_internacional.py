"""Proyecciones locales de producción industrial para los Mazos 4 y 5.

Desde MAV, ejecutar python -m scripts.epu_internacional. Para reconstruir
también el panel, añadir --fuentes All_Country_Data.xlsx DF_INDSERV.csv.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from notebooks import _nbstyle

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "notebooks/data_curso/a4_epu_industria_mensual.csv"
OUT = ROOT / "reviews/2026-11-29-slides04"
PAISES = {
    "USA": ("US", "Estados Unidos"), "MEX": ("Mexico", "México"),
    "CAN": ("Canada", "Canadá"), "DEU": ("Germany", "Alemania"),
    "FRA": ("France", "Francia"), "JPN": ("Japan", "Japón"),
}
MESES = pd.period_range("1996-01", "2019-12", freq="M")
REZAGOS = 6
HORIZONTE = 24


def preparar_panel(libro_epu, archivo_ocde):
    epu = pd.read_excel(libro_epu, sheet_name="EPU")
    epu = epu.loc[pd.to_numeric(epu["Year"], errors="coerce").between(1996, 2019)].copy()
    epu["mes"] = pd.PeriodIndex.from_fields(year=epu.Year.astype(int), month=epu.Month.astype(int), freq="M")
    ip = pd.read_csv(archivo_ocde, low_memory=False)
    ip = ip.query("FREQ == 'M' and MEASURE == 'PRVM' and UNIT_MEASURE == 'IX' "
                  "and ACTIVITY == 'BTE' and ADJUSTMENT == 'Y' and METHODOLOGY == 'N'")
    ip = ip.pivot(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE")
    ip.index = pd.PeriodIndex(ip.index, freq="M")
    paises = []
    for code, (columna, _) in PAISES.items():
        datos = pd.DataFrame({"epu": epu.set_index("mes")[columna], "industria": ip[code]}, index=MESES)
        if datos.isna().any().any() or (datos.industria <= 0).any():
            raise ValueError(f"Panel incompleto o índice industrial inválido en {code}")
        paises.append(datos.assign(pais=code).rename_axis("mes").reset_index())
    pd.concat(paises)[["pais", "mes", "epu", "industria"]].to_csv(PANEL, index=False)


def proyecciones(datos):
    """Mismas fechas de origen en cada país y horizonte. Errores HAC puntuales."""
    datos = datos.set_index("mes").sort_index()
    if not datos.index.equals(MESES) or datos.isna().any().any():
        raise ValueError("Se requieren observaciones consecutivas de enero de 1996 a diciembre de 2019")
    log_ip = 100 * np.log(datos.industria)
    pasado = pd.DataFrame({"epu": datos.epu, "crecimiento": log_ip.diff()})
    controles = sm.add_constant(pd.concat(
        [pasado.shift(j).add_suffix(f"_{j}") for j in range(1, REZAGOS + 1)], axis=1
    ))
    controles = controles.iloc[:-HORIZONTE].dropna()
    innovacion = sm.OLS(datos.epu.loc[controles.index], controles).fit().resid
    escala = innovacion.std(ddof=1)
    regresores = controles.assign(sorpresa=innovacion / escala)
    filas = []
    for h in range(HORIZONTE + 1):
        respuesta = (log_ip.shift(-h) - log_ip.shift(1)).loc[controles.index]
        ajuste = sm.OLS(respuesta, regresores, missing="raise").fit(
            cov_type="HAC", cov_kwds={"maxlags": h + 1, "kernel": "bartlett", "use_correction": True}
        )
        beta = ajuste.params["sorpresa"]
        ee = ajuste.bse["sorpresa"]
        margen = norm.ppf(.95) * ee
        filas.append((h, beta, ee, beta - margen, beta + margen, int(ajuste.nobs), escala))
    return pd.DataFrame(filas, columns=["h", "respuesta", "ee_hac", "p05", "p95", "n", "de_epu"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fuentes", nargs=2, type=Path, metavar=("EPU_XLSX", "OCDE_CSV"))
    args = parser.parse_args()
    if args.fuentes:
        preparar_panel(*args.fuentes)
    panel = pd.read_csv(PANEL)
    panel["mes"] = pd.PeriodIndex(panel.mes, freq="M")
    _nbstyle.apply_style(theme="papel", perfil="lamina")
    fig, ejes = plt.subplots(2, 3, figsize=_nbstyle.LAMINA["ancha"], sharex=True, sharey=True, layout="constrained")
    resultados = []
    for eje, (pais, (_, nombre)) in zip(ejes.flat, PAISES.items()):
        irf = proyecciones(panel.loc[panel.pais == pais, ["mes", "epu", "industria"]])
        resultados.append(irf.assign(pais=pais))
        eje.fill_between(irf.h, irf.p05, irf.p95, color=_nbstyle.BANDA, linewidth=0)
        eje.axhline(0, color=_nbstyle.SPINE, linewidth=.7)
        eje.plot(irf.h, irf.respuesta, **_nbstyle.S1)
        eje.set_title(nombre, loc="left", pad=2)
        eje.set_xlim(0, HORIZONTE)
        eje.set_xticks([0, 6, 12, 18, 24])
        eje.grid(axis="x", visible=False)
    fig.supylabel("Producción industrial (%)", fontsize=9)
    fig.supxlabel("Meses desde la sorpresa de EPU", fontsize=9)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(resultados, ignore_index=True).to_csv(OUT / "epu_respuestas.csv", index=False)
    fig.savefig(ROOT / "graphs/fig_a4_epu_internacional.pdf", bbox_inches="tight", pad_inches=.03)
    plt.close(fig)


if __name__ == "__main__":
    main()

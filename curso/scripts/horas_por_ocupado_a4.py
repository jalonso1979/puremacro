"""Horas por ocupado observadas en los paneles de cuñas del Mazo 4.

El constructor del panel (MASTER_AllPlots_BGP_Clean_c.m, en el repositorio de
investigación) usa H = horas de las cuentas trimestrales de la OCDE fuera de
O-Q cuando el país las publica en toda la muestra. Si no, pone H = 480·EMP:
horas por ocupado fijas. En esos siete países (Australia, Corea del Sur,
Estados Unidos, Japón, Nueva Zelanda, Reino Unido y Suiza) el factor laboral
log(1 - tau_l) = log(C/Y) + 3 log(H/EMP) + cte se reducía a log(C/Y).

Este guion sustituye el 480 por horas por ocupado observadas, con la misma
media en 2000T1-2006T4, y recalcula con las fórmulas del constructor lo que
depende de H: psi_c, A, tau_stat, logA y logS. No toca Y, C, I, K, EMP,
alpha_c, beta_c, tau_dyn ni logD. Donde la serie usada no tiene horas trimestrales (la de la OCDE para Nueva Zelanda
empieza en 2009T1 y la de la OIT para Corea del Sur en 2000T1) deja NaN: no imputa.
Hay series nacionales más largas (Stats NZ, HLFS, desde 1986; Statistics Korea, EAPS, desde 1982).

Desde la raíz:
    python3 -m scripts.horas_por_ocupado_a4 --descargar   # baja los insumos públicos
    python3 -m scripts.horas_por_ocupado_a4               # reconstruye y congela
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from puremacro.sa.x11 import x11_arima

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_curso"
BUNDLE = DATA / "bundle_2026A"
INSUMOS = "horas_por_ocupado_insumos.csv"
PANEL = "wedges_panel_BGP_clean_nu2.csv"
PANEL95 = "wedges_bca_1995_2025.csv"
SLIM = "wedges_bca_slim.csv"
CURSO = "wedges_bca_curso.csv"

# Constantes del constructor MATLAB: horas disponibles y de jornada por trimestre,
# curvaturas, ventana de calibración y recorte de percentiles.
H_DISP, H_JORNADA, NU, SIGMA = 1152.0, 480.0, 2, 1.0
BASE0, BASE1 = pd.Timestamp("2000-01-01"), pd.Timestamp("2006-10-01")
P_BAJO, P_ALTO, MIN_BASE = 5, 95, 8
AGREGADOS = ("EA20", "EU27", "EU27_2020")

FUENTES = {
    "USA": "BLS PRS85006023: horas semanales medias del sector empresarial no agrícola "
           "(coinciden con HOANBS/PRS85006013 salvo redondeo)",
    "GBR": "OCDE DF_QNA_BY_ACTIVITY_EMPDC: horas EMP/H entre ocupados EMP/PS, desestacionalizadas",
    "NZL": "OCDE DF_QNA_BY_ACTIVITY_EMPDC: horas EMP/H entre ocupados EMP/PS, sin ajuste "
           "(X-11 de puremacro); desde 2009T1",
    "CHE": "Eurostat namq_10_a10_e: horas THS_HW (SCA) entre ocupados THS_PER (SA), EMP_DC",
    "AUS": "ABS 6202.0: horas mensuales A84426277X entre ocupados A84423043C, desestacionalizadas",
    "JPN": "MHLW Maikin Kinrō Tōkei: índice de horas totales por trabajador, todas las ramas, "
           "establecimientos de 5 o más (X-11 de puremacro)",
    "KOR": "OIT DF_HOW_TEMP_SEX_NB: horas semanales efectivas en el empleo principal (semana que "
           "contiene el 15), encuesta de población activa (X-11 de puremacro); desde 2000T1; "
           "ruptura metodológica en 2015T1",
}

URL_OCDE = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_BY_ACTIVITY_EMPDC,"
            "/Q..GBR+NZL....._T.....?startPeriod=1990")
URL_EUROSTAT = ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/namq_10_a10_e/"
                "Q.THS_HW+THS_PER.TOTAL.SCA+SA.EMP_DC.CH?format=SDMX-CSV&startPeriod=1990")
URL_ABS = "https://www.abs.gov.au/statistics/labour/employment-and-unemployment/labour-force-australia/oct-2026/"
URL_MHLW = "https://www.e-stat.go.jp/stat-search/file-download?statInfId=000032189777&fileKind=1"
URL_OIT = ("https://sdmx.ilo.org/rest/data/ILO,DF_HOW_TEMP_SEX_NB,1.0/KOR.Q.HOW_TEMP_NB.SEX_T"
           "?startPeriod=1990")


# ---------------------------------------------------------------------------
# 1. Insumos públicos (red): se bajan una vez y se congelan en INSUMOS
# ---------------------------------------------------------------------------
def _bajar(url: str, **cabeceras) -> bytes:
    pedido = urllib.request.Request(url, headers={"User-Agent": "MAV-curso", **cabeceras})
    with urllib.request.urlopen(pedido, timeout=180) as r:
        return r.read()


def _trimestre(t: pd.Series) -> pd.Series:
    return pd.PeriodIndex(t.astype(str).str.replace("-Q", "Q"), freq="Q").to_timestamp()


def _abs(tabla: str, serie: str) -> pd.Series:
    hoja = pd.read_excel(io.BytesIO(_bajar(URL_ABS + f"{tabla}.xlsx")), sheet_name="Data1", header=None)
    j = [k for k in range(1, hoja.shape[1]) if hoja.iloc[9, k] == serie][0]
    return pd.Series(pd.to_numeric(hoja.iloc[10:, j], errors="coerce").to_numpy(),
                     index=pd.to_datetime(hoja.iloc[10:, 0])).dropna()


def descargar() -> pd.DataFrame:
    """Baja las series de horas y ocupados de las seis fuentes y las congela sin transformar."""
    filas = []

    def agregar(code, serie, s, ajuste, fuente):
        s = s[s.index >= "1990-01-01"]
        filas.append(pd.DataFrame({"code": code, "date": s.index.strftime("%Y-%m-%d"), "serie": serie,
                                   "valor": s.to_numpy(), "ajuste": ajuste, "fuente": fuente}))

    o = pd.read_csv(io.BytesIO(_bajar(URL_OCDE, Accept="application/vnd.sdmx.data+csv; charset=utf-8")))
    o = o[(o.TRANSACTION == "EMP") & (o.ACTIVITY == "_T")]
    for code, ajuste in [("GBR", "Y"), ("NZL", "N")]:
        for unidad, serie in [("H", "horas_millones"), ("PS", "ocupados_miles")]:
            g = o[(o.REF_AREA == code) & (o.ADJUSTMENT == ajuste) & (o.UNIT_MEASURE == unidad)]
            s = pd.Series(g.OBS_VALUE.to_numpy(), index=_trimestre(g.TIME_PERIOD)).sort_index()
            agregar(code, serie, s, "SA" if ajuste == "Y" else "NSA",
                    f"OCDE DF_QNA_BY_ACTIVITY_EMPDC EMP/{unidad} _T")
    e = pd.read_csv(io.BytesIO(_bajar(URL_EUROSTAT)))
    for unidad, ajuste, serie in [("THS_HW", "SCA", "horas_miles"), ("THS_PER", "SA", "ocupados_miles")]:
        g = e[(e.unit == unidad) & (e.s_adj == ajuste)]
        s = pd.Series(g.OBS_VALUE.to_numpy(), index=_trimestre(g.TIME_PERIOD)).sort_index()
        agregar("CHE", serie, s, ajuste, f"Eurostat namq_10_a10_e {unidad} EMP_DC TOTAL")
    agregar("AUS", "horas_mensuales_miles", _abs("62020017", "A84426277X"), "SA", "ABS 6202.0 A84426277X")
    agregar("AUS", "ocupados_miles", _abs("62020001", "A84423043C"), "SA", "ABS 6202.0 A84423043C")
    m = pd.read_csv(io.BytesIO(_bajar(URL_MHLW)), dtype=str, encoding="cp932")
    m.columns = [c.strip() for c in m.columns]
    m = m.apply(lambda c: c.str.strip())
    m = m[(m["種別"] == "指数") & (m["産業分類"] == "TL") & (m["規模"] == "T")
          & (m["就業形態"] == "0") & (m["月"] != "CY")]
    s = pd.Series(pd.to_numeric(m["総実労働時間"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(m["年"] + "-" + m["月"] + "-01")).dropna().sort_index()
    agregar("JPN", "indice_horas_totales", s[~s.index.duplicated()], "NSA",
            "MHLW Maikin (e-Stat 000032189777) 総実労働時間 TL T 0, 2020=100")
    k = pd.read_csv(io.BytesIO(_bajar(URL_OIT, Accept="application/vnd.sdmx.data+csv;version=1.0.0")))
    k = k[(k.FREQ == "Q") & (k.SEX == "SEX_T")]
    agregar("KOR", "horas_semanales", pd.Series(k.OBS_VALUE.to_numpy(), index=_trimestre(k.TIME_PERIOD)).sort_index(),
            "NSA", "OIT DF_HOW_TEMP_SEX_NB HOW_TEMP_NB SEX_T")
    datos = pd.concat(filas, ignore_index=True)
    datos.to_csv(DATA / INSUMOS, index=False)
    return datos


# ---------------------------------------------------------------------------
# 2. Horas por ocupado trimestrales y desestacionalizadas
# ---------------------------------------------------------------------------
def _x11(s: pd.Series) -> pd.Series:
    """X-11 nativo de puremacro sobre el logaritmo: mismo resultado en cualquier máquina."""
    s = s.dropna()
    if len(pd.date_range(s.index[0], s.index[-1], freq="QS")) != len(s):
        raise ValueError("serie trimestral con huecos")
    return pd.Series(np.exp(x11_arima(np.log(s.to_numpy()), period=4, mode="add").sa), index=s.index)


def _trimestral(s: pd.Series) -> pd.Series:
    """Media trimestral de una serie mensual; sólo trimestres completos."""
    q = s.resample("QS").agg(["mean", "count"])
    return q.loc[q["count"] == 3, "mean"]


def horas_por_ocupado() -> dict[str, pd.Series]:
    """Horas por ocupado de cada país, trimestrales y desestacionalizadas, en las unidades de su fuente."""
    d = pd.read_csv(DATA / INSUMOS, parse_dates=["date"])
    s = {(c, v): g.set_index("date").valor.sort_index() for (c, v), g in d.groupby(["code", "serie"])}
    usa = pd.read_csv(DATA / "PRS85006023.csv", index_col=0, parse_dates=True).iloc[:, 0]
    return {
        "USA": usa,
        "GBR": s["GBR", "horas_millones"] / s["GBR", "ocupados_miles"],
        "NZL": _x11(s["NZL", "horas_millones"] / s["NZL", "ocupados_miles"]),
        "CHE": (s["CHE", "horas_miles"] / s["CHE", "ocupados_miles"]).dropna(),
        "AUS": _trimestral(s["AUS", "horas_mensuales_miles"]) / _trimestral(s["AUS", "ocupados_miles"]),
        "JPN": _x11(_trimestral(s["JPN", "indice_horas_totales"])),
        "KOR": _x11(s["KOR", "horas_semanales"]),
    }


# ---------------------------------------------------------------------------
# 3. Fórmulas del constructor
# ---------------------------------------------------------------------------
def _winsor(x: np.ndarray) -> np.ndarray:
    """winsor() del constructor: prctile de MATLAB = percentil de Hazen."""
    x = np.asarray(x, float).copy()
    bien = np.isfinite(x)
    bajo, alto = np.percentile(x[bien], [P_BAJO, P_ALTO], method="hazen")
    x[bien] = np.clip(x[bien], bajo, alto)
    return x


def _tau(Y, C, EMP, H, alpha, psi):
    hH = H / EMP
    h = np.clip(hH / H_DISP, 1e-6, .999)
    return (1 - alpha) * (Y / EMP) / hH * H_DISP / (psi * h**NU * (C / EMP)**SIGMA)


def _psi(g: pd.DataFrame, base: np.ndarray) -> float:
    hH = _winsor((g.H / g.EMP).to_numpy()[base])
    h = np.clip(hH / H_DISP, 1e-6, .999)
    pml = (1 - g.alpha_c.iloc[0]) * _winsor((g.Y / g.EMP).to_numpy()[base]) / hH * H_DISP
    return float(np.mean(pml / (h**NU * _winsor((g.C / g.EMP).to_numpy()[base])**SIGMA)))


def _logA(g: pd.DataFrame) -> pd.Series:
    return np.log(g.Y / (g.K**g.alpha_c * g.H**(1 - g.alpha_c)))


def _ventana(hpw: pd.Series, fechas: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp, float]:
    """Ventana de calibración y media de la fuente en ella.

    Es 2000T1-2006T4, la del constructor. La serie de la OCDE para Nueva Zelanda
    empieza en 2009: su ventana son sus primeros 28 trimestres con horas."""
    obs = hpw.reindex(pd.DatetimeIndex(fechas)).dropna()
    b0, b1 = BASE0, BASE1
    if obs.loc[b0:b1].size < MIN_BASE:
        b0, b1 = obs.index[0], obs.index[min(27, len(obs) - 1)]
    return b0, b1, float(obs.loc[b0:b1].mean())


def _horas(g: pd.DataFrame, hpw: pd.Series, media: float) -> pd.Series:
    """H = ocupados × horas por ocupado, con la escala de 480 horas por trimestre en la ventana."""
    return g.EMP * H_JORNADA * hpw.reindex(pd.DatetimeIndex(g.date)).to_numpy() / media


# ---------------------------------------------------------------------------
# 4. Los paneles
# ---------------------------------------------------------------------------
def _num(x: float) -> str:
    """Formato de writetable de MATLAB (15 cifras significativas, NaN)."""
    return "NaN" if not np.isfinite(x) else f"{x:.15g}"


def parchear_panel(hpw: dict[str, pd.Series]) -> tuple[pd.DataFrame, dict]:
    """Reescribe sólo las filas de los siete países en el panel de 33 (formato MATLAB intacto)."""
    texto = (DATA / PANEL).read_text().splitlines()
    cab = texto[0].split(",")
    p = pd.read_csv(DATA / PANEL)
    p["date"] = pd.to_datetime(p.qdate, format="%d-%b-%Y")
    constantes = {}
    for code, serie in hpw.items():
        fila = p.code == code
        g = p.loc[fila].copy()
        b0, b1, media = _ventana(serie, g.date)
        g["H"] = _horas(g, serie, media)
        base = ((g.date >= b0) & (g.date <= b1) & g.H.notna()).to_numpy()
        psi = _psi(g, base)
        g["psi_c"] = psi
        g["A"] = g.Y / (g.K**g.alpha_c * g.H**(1 - g.alpha_c))
        g["tau_stat"] = _tau(g.Y, g.C, g.EMP, g.H, g.alpha_c, psi)
        g["logA"], g["logS"] = np.log(g.A), np.log(g.tau_stat)
        g["use_hours"], g["use_privH"] = 1, 0
        p.loc[fila, g.columns] = g
        constantes[code] = (psi, b0, b1, media)
    cambian = ["H", "psi_c", "A", "tau_stat", "logA", "logS", "use_hours", "use_privH"]
    j = {c: cab.index(c) for c in cambian}
    for i, linea in enumerate(texto[1:]):
        campos = linea.split(",")
        if campos[0] in hpw:
            for c in cambian:
                campos[j[c]] = _num(float(p.iloc[i][c]))
            texto[i + 1] = ",".join(campos)
    (DATA / PANEL).write_text("\n".join(texto) + "\n")
    return p, constantes


def _empalmar(archivo: str, nuevo: pd.DataFrame, codigos) -> None:
    """Escribe ``nuevo`` con pandas pero conserva byte a byte las filas de los demás países.

    Los tres derivados se escribieron con pandas; releerlos y reescribirlos cambia la
    última cifra de algunos números ajenos al cambio. Sólo se sustituyen las líneas de
    ``codigos``, en el mismo orden de filas."""
    viejo = (DATA / archivo).read_text().splitlines()
    lineas = nuevo.to_csv(index=False).splitlines()
    if lineas[0] != viejo[0] or len(lineas) != len(viejo):
        raise ValueError(f"{archivo}: cambió la cabecera o el número de filas")
    k = viejo[0].split(",").index("code")
    salida = [viejo[0]]
    for a, b in zip(lineas[1:], viejo[1:]):
        if a.split(",")[k] != b.split(",")[k]:
            raise ValueError(f"{archivo}: cambió el orden de las filas")
        salida.append(a if b.split(",")[k] in codigos else b)
    (DATA / archivo).write_text("\n".join(salida) + "\n")


def parchear_1995(hpw: dict[str, pd.Series], constantes: dict) -> pd.DataFrame:
    """Mismo cambio en el panel extendido de 10 países, con psi_c y escala del panel de 33."""
    w = pd.read_csv(DATA / PANEL95, parse_dates=["date"])
    for code in sorted(set(w.code) & set(hpw)):
        psi, b0, b1, media = constantes[code]
        fila = w.code == code
        g = w.loc[fila].copy()
        g["H"] = _horas(g, hpw[code], media)
        g["psi_c"] = psi
        g["tau_stat"] = _tau(g.Y, g.C, g.EMP, g.H, g.alpha_c, psi)
        g["logA"], g["logS"] = _logA(g), np.log(g.tau_stat)
        g["use_hours"] = 1
        w.loc[fila, g.columns] = g
    w["date"] = w.date.dt.strftime("%Y-%m-%d")
    _empalmar(PANEL95, w, set(hpw))
    return w


def derivados(p: pd.DataFrame, codigos) -> None:
    """wedges_bca_slim.csv (figuras_curso.panel_cunas_bca) y wedges_bca_curso.csv (subconjunto)."""
    d = p[~p.code.isin(AGREGADOS)]
    slim = pd.DataFrame({
        "code": d.code.to_numpy(), "date": d.date.dt.strftime("%Y-%m-%d").to_numpy(),
        "cunaA": 100.0 * d.logA.to_numpy(), "cunaL": -100.0 * d.logS.to_numpy(),
        "cunaX": 100.0 * d.logD.to_numpy(), "pib": 100.0 * np.log(d.RGDP.to_numpy()),
    }).sort_values(["code", "date"])
    _empalmar(SLIM, slim, codigos)
    viejo = pd.read_csv(DATA / CURSO)
    nuevo = (p.assign(date=p.date.dt.strftime("%Y-%m-%d"))
              .set_index(["code", "date"])
              .loc[pd.MultiIndex.from_frame(viejo[["code", "date"]]), viejo.columns[2:]]
              .reset_index())
    _empalmar(CURSO, nuevo, codigos)


# ---------------------------------------------------------------------------
# 5. Congelar: data_curso/ y el paquete, con su fila del manifiesto
# ---------------------------------------------------------------------------
NOTAS = {
    INSUMOS: ("Horas y ocupados de seis países; fuentes en dataflow_id",
              "OCDE DF_QNA_BY_ACTIVITY_EMPDC GBR+NZL; Eurostat namq_10_a10_e CH; ABS 6202.0 "
              "A84426277X y A84423043C; e-Stat 000032189777; OIT DF_HOW_TEMP_SEX_NB KOR",
              "Insumos sin transformar de scripts/horas_por_ocupado_a4.py (EUA usa PRS85006023); "
              "añadido 8-dic-2026"),
    PANEL: (None, None, "AUS, CHE, GBR, JPN, KOR, NZL y USA con horas por ocupado observadas en "
            "lugar de 480 fijas (scripts/horas_por_ocupado_a4.py, 8-dic-2026); la serie de NZL (OCDE) empieza en 2009"),
    PANEL95: (None, None, "GBR, JPN, KOR y USA con horas por ocupado observadas "
              "(scripts/horas_por_ocupado_a4.py, 8-dic-2026); la serie de KOR (OIT) empieza en 2000"),
    SLIM: (None, None, "Regenerado del panel con horas por ocupado observadas, 8-dic-2026"),
    CURSO: (None, None, "Subconjunto del panel, regenerado con horas por ocupado observadas, 8-dic-2026"),
}


def _sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def _resumen(ruta: Path) -> tuple[str, str]:
    d = pd.read_csv(ruta)
    fecha = "qdate" if "qdate" in d.columns else "date"
    return f"{pd.to_datetime(d[fecha], format='mixed').max():%Y-%m-%d}", str(len(d))


def congelar(descargado: bool) -> None:
    """Copia los cinco archivos al paquete y actualiza sus filas del manifiesto.

    Los paneles conservan su fuente y su fecha de descarga; los insumos cambian de
    fecha sólo cuando se vuelven a bajar."""
    man = pd.read_csv(BUNDLE / "manifest.csv", dtype=str, keep_default_na=False)
    for archivo, (fuente, flujo, nota) in NOTAS.items():
        shutil.copy2(DATA / archivo, BUNDLE / archivo)
        ultima, n = _resumen(DATA / archivo)
        fila = {"serie": Path(archivo).stem, "archivo": archivo, "ultima_obs": ultima, "n_obs": n,
                "sha256": _sha256(BUNDLE / archivo), "estado": "congelado", "nota": nota}
        if fuente is not None:
            fila.update(fuente=fuente, dataflow_id=flujo)
        nueva = archivo not in set(man.archivo)
        if nueva or (fuente is not None and descargado):
            fila["fecha_descarga"] = f"{pd.Timestamp.today():%Y-%m-%d}"
        if nueva:
            man = pd.concat([man, pd.DataFrame([fila])])
        else:
            for k, v in fila.items():
                man.loc[man.archivo == archivo, k] = v
    man = man.sort_values("archivo", key=lambda s: s.str.lower(), kind="stable")
    man.to_csv(BUNDLE / "manifest.csv", index=False, quoting=csv.QUOTE_MINIMAL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--descargar", action="store_true", help="bajar de nuevo los insumos públicos")
    args = parser.parse_args()
    if args.descargar:
        descargar()
    hpw = horas_por_ocupado()
    panel, constantes = parchear_panel(hpw)
    parchear_1995(hpw, constantes)
    derivados(panel, set(hpw))
    congelar(args.descargar)
    for code, (psi, b0, b1, media) in constantes.items():
        print(f"{code}: {FUENTES[code]}\n     psi_c = {psi:.6g}, ventana {b0:%Y-%m}..{b1:%Y-%m}, "
              f"media de la fuente {media:.4g}")

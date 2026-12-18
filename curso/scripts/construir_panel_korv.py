"""Reconstruye el panel congelado ``korv_panel_klems.csv`` desde EU-KLEMS 2023 (Mazos 1 y 2).

    python3 -m scripts.construir_panel_korv [--klems DIR] [--congelar]

``DIR`` contiene los tres archivos de la edición 2023 de EU-KLEMS (LUISS):
``national_accounts.csv``, ``capital_accounts.csv`` y ``labour_accounts.csv``. Por
omisión se usa ``$MAV_KLEMS_CACHE`` (o ``data_curso/euklems_raw``, como en
``figuras_curso.py``). Si los originales se guardan por separado, defina
``MAV_KLEMS_ROOT`` como la carpeta que contiene ``MacroAccounts/euklems``
y ``LaborMarkets/euklems``. No es necesario copiar los archivos.

Escribe ``notebooks/data_curso/korv_panel_klems.csv``. Con ``--congelar`` copia además
el archivo al paquete ``bundle_2026A`` y reescribe su fila de ``manifest.csv``
(``figuras_curso.py`` revierte ``data_curso/`` al paquete en cada corrida).

Construcción. Sigue a ``puremacro/tools_curso_korv_build.py``, que produjo el panel del
12-oct-2026: mismas columnas y misma convención de grupos del cargador
``puremacro.klems.load_klems_panel`` (rama TOT). En los países europeos y Japón ``u`` es el
código educativo 1 y ``s`` los códigos 2-3; ``alinear_grupos_educativos``
(``scripts/modelos_crecimiento_a2.py``) los invierte, porque el código 1 es la categoría
superior. En EUA ``u`` es sin bachillerato y ``s`` bachillerato o más. Corrige tres
defectos de aquella versión (8-dic-2026):

1. ``P_C`` es el deflactor anual del consumo de los hogares de la OCDE
   (``t01_blocks/y_oecd_ana.csv.gz``, ``cons_hh_defl``), con la misma periodicidad anual que
   los precios del equipo y los salarios de EU-KLEMS. La versión anterior leía la serie
   ``log_conp_deflator_q`` de ``panel_Q.parquet`` en el cuarto trimestre, que es el
   logaritmo del consumo real de los hogares y no su deflactor.
2. EUA: la documentación de EU-KLEMS llama a ``Share_W`` cuota salarial, pero en las
   celdas finas (educación 11-15 x edad x sexo) no se comporta como cuota de la masa
   salarial: suma 100 cada año, pero en 2015 corr(Share_E, Share_W) es .17, frente a
   .88-.94 en Alemania, Francia, Italia, España y Japón. Lo leemos como salario relativo
   de la celda normalizado a sumar 100 (una inferencia a partir de los datos, no algo que
   la fuente declare). La masa salarial de cada grupo se toma proporcional a la suma de
   ``Share_E*Share_W`` de sus celdas. Con esa lectura los salarios relativos de 2015
   (bachillerato = 1) son 0.75, 1.10, 1.76 y 2.25, cerca de los de la BLS (0.73, 1.09,
   1.68, 1.98); leída como cuota, sin bachillerato se ganaba 2.2 veces el salario de
   bachillerato.
3. AUT, DEU, ESP, FIN, FRA, ITA y NLD publican cuotas educativas del total sólo desde 2008;
   antes el cargador las sintetiza con los 19 sectores. Regla: no se usa una primera
   diferencia cuyos dos años vienen de construcciones distintas (total publicado frente a
   síntesis sectorial). En estos datos la regla omite la diferencia de 2008 de esos siete
   países y, con ella, el instrumento de 2009 (su rezago). El Reino Unido usa la síntesis
   todos los años y EUA el total publicado todos los años.

Muestra: las 25 economías del panel de octubre, que eran las que tenían precio del consumo
en la fuente trimestral de entonces. Con el deflactor de la OCDE también tendrían datos
completos Bulgaria, Chipre, Croacia, Malta y Rumania (2009-2021); se dejan fuera para que
el panel cambie sólo por las tres correcciones. Ojo con Chipre: su precio relativo del
equipo sube 22 puntos log al año; si se añade al panel, el GMM de tres momentos da
sigma_eu = .37 (J = 16.7).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from puremacro.klems import _KLEMS_TO_ISO3, load_klems_panel

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "notebooks" / "data_curso"
BUNDLE = DATA / "bundle_2026A"
SALIDA = DATA / "korv_panel_klems.csv"
ARCHIVOS = ("national_accounts.csv", "capital_accounts.csv", "labour_accounts.csv")
ECONOMIAS = ("AUT", "BEL", "CZE", "DEU", "DNK", "ESP", "EST", "FIN", "FRA", "GBR", "GRC", "HUN",
             "IRL", "ITA", "JPN", "LTU", "LUX", "LVA", "NLD", "POL", "PRT", "SVK", "SVN", "SWE", "USA")
MOMENTOS = ["dlog_ls_lu", "dlog_ws_wu", "dlog_ke_lu", "dlog_wu_pk", "dlog_lsushare", "dlog_pk_pc"]
COLUMNAS = ["code", "year", *MOMENTOS, "dlog_ns_nu", "k_equip_share_inner"]
FUENTE = "EU KLEMS 2023 via puremacro.klems + OCDE (scripts/construir_panel_korv.py)"
FLUJO = ("load_klems_panel, industria TOT -> momentos KORV anuales (dlog_ls_lu, dlog_ws_wu, "
         "dlog_ke_lu, ...); 25 economias, 1996-2021")
NOTA = ("anual (columna year); reconstruido el 8-dic-2026 con scripts/construir_panel_korv.py: "
        "P_C = deflactor anual del consumo de los hogares (OCDE), no consumo real; "
        "masa salarial de EUA por celda = Share_E x Share_W; sin la diferencia de 2008 en "
        "AUT, DEU, ESP, FIN, FRA, ITA y NLD, que mezcla cuotas sintetizadas por sectores y "
        "publicadas")


def _cuotas_salariales_eua(lab: pd.DataFrame) -> pd.DataFrame:
    """Cuotas de la masa salarial de EUA por grupo, con masa por celda = Share_E*Share_W."""
    celdas = lab[(lab.geo_code == "US") & (lab.nace_r2_code == "TOT")
                 & lab.education.isin([11, 12, 13, 14, 15]) & lab.age.isin(range(11, 18))].copy()
    celdas["masa"] = celdas.Share_E * celdas.Share_W
    celdas["grupo"] = celdas.education.map({11: "low", 12: "med", 13: "med", 14: "high", 15: "high"})
    masa = celdas.groupby(["year", "grupo"]).masa.sum(min_count=1).unstack("grupo")
    cuotas = masa.div(masa.sum(axis=1), axis=0)
    return cuotas.rename(columns=lambda g: f"cuota_{g}").reset_index()


def _construccion_cuotas(lab: pd.DataFrame) -> pd.DataFrame:
    """'total' si el archivo laboral publica las cuotas educativas del total; si no, 'sectores'.

    Mismo criterio que ``load_klems_panel``: prefiere la fila TOT (códigos agregados 1-3 con
    edades 1-3, o códigos finos 11-15 con edades 11-17) y, donde falta, sintetiza con sectores.
    """
    tot = lab[lab.nace_r2_code == "TOT"]
    agregados = tot.education.isin([1, 2, 3]) & tot.age.isin([1, 2, 3])
    finos = tot.education.isin([11, 12, 13, 14, 15]) & tot.age.isin(range(11, 18))
    celdas = tot[agregados | finos]
    publica = celdas.groupby(["geo_code", "year"])[["Share_E", "Share_W"]].count().min(axis=1) > 0
    out = publica.rename("publica").reset_index()
    out["code"] = out.geo_code.map(_KLEMS_TO_ISO3)
    out["construccion"] = np.where(out.publica, "total", "sectores")
    return out.dropna(subset=["code"])[["code", "year", "construccion"]]


def _deflactor_consumo() -> pd.DataFrame:
    """log P_C anual: deflactor implícito del consumo de los hogares (OCDE, 2020 = 100)."""
    ana = pd.read_csv(DATA / "t01_blocks" / "y_oecd_ana.csv.gz")
    pc = ana[ana.variable == "cons_hh_defl"].copy()
    pc["year"] = pc.date.str[:4].astype(int)
    pc["log_p_c"] = np.log(pc.value)
    return pc[["code", "year", "log_p_c"]]


def construir_panel(directorio: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Panel de momentos KORV, las diferencias que omite la regla 3 y las economías completas
    que quedan fuera de la muestra."""
    k = load_klems_panel(cache_dir=directorio, industry="TOT", include_investment=True)
    if k.empty:
        raise RuntimeError(f"load_klems_panel devolvió vacío con {directorio}")
    lab = pd.read_csv(directorio / "labour_accounts.csv", index_col=0)

    # Corrección 2: masa salarial de EUA por celda = Share_E * Share_W.
    eua = k.code.eq("USA")
    cuotas = k.loc[eua, ["year"]].merge(_cuotas_salariales_eua(lab), on="year", how="left")
    for grupo in ("low", "med", "high"):
        k.loc[eua, f"lab_{grupo}"] = k.loc[eua, "comp_total"].to_numpy() * cuotas[f"cuota_{grupo}"].to_numpy()

    # Grupos del constructor original: u = 'low' del cargador, s = 'med' + 'high'.
    k["l_u"] = k.hours_low
    k["l_s"] = k.hours_med + k.hours_high
    k["w_u"] = k.lab_low / k.hours_low.replace(0, np.nan)
    k["w_s"] = (k.lab_med + k.lab_high) / k.l_s.replace(0, np.nan)
    k["ls_u_share"] = k.lab_low / k.comp_total.replace(0, np.nan)

    # Corrección 1: P_C anual = deflactor del consumo de los hogares.
    df = (k.merge(_deflactor_consumo(), on=["code", "year"], how="left")
           .merge(_construccion_cuotas(lab), on=["code", "year"], how="left")
           .sort_values(["code", "year"]).reset_index(drop=True))
    piso = 1e-9
    niveles = {
        "dlog_ls_lu": np.log(df.l_s.clip(lower=piso) / df.l_u.clip(lower=piso)),
        "dlog_ws_wu": np.log(df.w_s.clip(lower=piso) / df.w_u.clip(lower=piso)),
        "dlog_ke_lu": np.log(df.i_equip.clip(lower=piso) / df.l_u.clip(lower=piso)),
        "dlog_wu_pk": np.log(df.w_u.clip(lower=piso) / df.p_equip_index.clip(lower=piso)),
        "dlog_lsushare": np.log(df.ls_u_share.clip(lower=piso)),
        "dlog_pk_pc": np.log(df.p_equip_index.clip(lower=piso)) - df.log_p_c,
    }
    consecutivo = df.groupby("code").year.diff().eq(1)
    for col, nivel in niveles.items():
        df[col] = nivel.groupby(df.code).diff().where(consecutivo)
    # P_C debe cubrir toda fila que ya tiene los momentos de salarios, horas y equipo.
    if df.loc[df[MOMENTOS[:-1]].notna().all(axis=1), "dlog_pk_pc"].isna().any():
        raise RuntimeError("falta el deflactor del consumo en alguna fila del panel")

    # Corrección 3: la diferencia debe unir dos años con la misma construcción de las cuotas.
    misma = df.construccion.eq(df.groupby("code").construccion.shift())
    omitidas = df.loc[df[MOMENTOS].notna().all(axis=1) & ~misma, ["code", "year"]]
    df.loc[~misma, MOMENTOS] = np.nan

    # Instrumento de Katz-Murphy: horas relativas del año anterior (NaN si ese año se omitió).
    df["dlog_ns_nu"] = df.groupby("code").dlog_ls_lu.shift(1).where(consecutivo)
    df["k_equip_share_inner"] = 0.5
    completo = df.dropna(subset=MOMENTOS)
    fuera = sorted(set(completo.code) - set(ECONOMIAS))
    panel = completo[completo.code.isin(ECONOMIAS)][COLUMNAS].reset_index(drop=True)
    omitidas = omitidas[omitidas.code.isin(ECONOMIAS)].reset_index(drop=True)
    return panel, omitidas, fuera


def _directorio_klems(argumento: str | None, temporal: Path) -> Path:
    candidatos = [argumento] if argumento else [
        os.environ.get("MAV_KLEMS_CACHE"), str(DATA / "euklems_raw")]
    for c in candidatos:
        if c and all((Path(c).expanduser() / a).exists() for a in ARCHIVOS):
            return Path(c).expanduser().resolve()
    raiz = os.environ.get("MAV_KLEMS_ROOT")
    if argumento is None and raiz:
        base = Path(raiz).expanduser().resolve()
        originales = {
            nombre: base / ("LaborMarkets" if nombre == "labour_accounts.csv" else "MacroAccounts")
            / "euklems" / nombre for nombre in ARCHIVOS
        }
        if all(p.is_file() for p in originales.values()):
            # El cargador requiere los tres archivos juntos. No se modifican los originales.
            for nombre, origen in originales.items():
                (temporal / nombre).symlink_to(origen)
            return temporal
    raise FileNotFoundError(
        "sin los archivos crudos de EU-KLEMS 2023 (" + ", ".join(ARCHIVOS) + "); "
        "indique --klems DIR, MAV_KLEMS_CACHE o MAV_KLEMS_ROOT")


def _sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def congelar(ruta: Path, n_obs: int, ultima: int, fecha: str) -> None:
    """Copia el panel al paquete y reescribe sólo su fila del manifiesto."""
    shutil.copy2(ruta, BUNDLE / ruta.name)
    manifiesto = BUNDLE / "manifest.csv"
    lineas = manifiesto.read_text(encoding="utf-8").splitlines(keepends=True)
    posicion = [i for i, linea in enumerate(lineas) if linea.startswith("korv_panel_klems,")]
    if len(posicion) != 1:
        raise RuntimeError("el manifiesto debe tener exactamente una fila korv_panel_klems")
    fila = io.StringIO()
    csv.writer(fila, lineterminator="\n").writerow(
        ["korv_panel_klems", ruta.name, FUENTE, FLUJO, fecha, f"{ultima}-01-01", n_obs,
         _sha256(ruta), "congelado", NOTA])
    lineas[posicion[0]] = fila.getvalue()
    manifiesto.write_text("".join(lineas), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--klems", help="directorio con los tres CSV de EU-KLEMS 2023")
    ap.add_argument("--congelar", action="store_true",
                    help="copiar al paquete bundle_2026A y actualizar su fila del manifiesto")
    ap.add_argument("--fecha", default=f"{pd.Timestamp.today():%Y-%m-%d}",
                    help="fecha_descarga de la fila del manifiesto (por omisión, hoy)")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        panel, omitidas, fuera = construir_panel(_directorio_klems(args.klems, Path(tmp)))
    panel.to_csv(SALIDA, index=False)
    print(f"[ok] {SALIDA.relative_to(REPO)}: {len(panel)} país-años, {panel.code.nunique()} "
          f"economías, {panel.year.min()}-{panel.year.max()}")
    print("  diferencias omitidas por mezclar construcciones: "
          + ", ".join(f"{c} {y}" for c, y in omitidas.itertuples(index=False)))
    print("  economías con datos completos fuera de la muestra: " + ", ".join(fuera))
    if args.congelar:
        congelar(SALIDA, len(panel), int(panel.year.max()), args.fecha)
        print(f"  [congelado] {BUNDLE.name}/{SALIDA.name} y su fila de manifest.csv")


if __name__ == "__main__":
    main()

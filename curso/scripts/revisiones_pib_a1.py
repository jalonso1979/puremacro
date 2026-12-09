"""Mazo A1: contraste de Mankiw–Shapiro sobre las revisiones del PIB en 42 áreas.

Lee el archivo congelado de ediciones de la OCDE (``oecd_stes_vintages_gdp.csv.gz``,
``DSD_STES_REVISIONS``), desestacionaliza cada edición con el mismo filtro
(``figuras_curso._ms_panel_vintages``, ficticias trimestrales dentro de la edición) y
estima el par de regresiones news/noise por área con errores de Newey–West. Imprime
las cifras de la lámina «Mankiw--Shapiro en 42 economías bajo ajuste estacional
homogéneo» y dibuja ``graphs/nb/fig_mankiw_shapiro_cross_country.pdf``: las áreas
ordenadas por la pendiente sobre el preliminar, con el veredicto al 5% de cada una.
Es la sección 4.1 del cuaderno T01_B, archivado el 1-dic-2026.

Uso desde la raíz del repositorio:
    python3 -m scripts.revisiones_pib_a1
    python3 -m scripts.figuras_en scripts.revisiones_pib_a1
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figuras_curso import (LAMINA, NOTA, SPINE, TINTA, UNIVERSAL_COLORS, _MS_AGREGADOS,
                           _MS_VINTAGES, _ms_panel_vintages, guardar, ruta_dato, setup_style)

MIN_OBS = 12   # pares (preliminar, final) mínimos por área
FILAS = 21     # 42 áreas en dos columnas de 21
MARCA = {"noise": ("o", UNIVERSAL_COLORS[1]), "news": ("^", UNIVERSAL_COLORS[4]),
         "indeterminate": ("s", UNIVERSAL_COLORS[3]), "neither": ("D", UNIVERSAL_COLORS[0])}
NOMBRE = {"noise": "ruido", "news": "noticia", "indeterminate": "indeterminado",
          "neither": "ninguno"}


def panel_bruto(paises=None):
    """El archivo tal como llega, sin desestacionalizar: lo que la lámina llama «en bruto»."""
    from puremacro.fetch.realtime import VintagePanel

    s = pd.read_csv(ruta_dato(_MS_VINTAGES), dtype={"edition": str})
    if paises is not None:
        s = s[s["code"].isin(paises)]
    return VintagePanel(df=pd.DataFrame({
        "country": s["code"].astype(str), "variable": s["variable"].astype(str),
        "date": pd.PeriodIndex(s["date"].astype(str), freq="Q").to_timestamp(),
        "vintage": pd.to_datetime(s["edition"], format="%Y%m"),
        "value": pd.to_numeric(s["value"]), "provider": "oecd_stes",
        "series_id": s["code"].astype(str) + ".Q.B1GQ_Q...", "units": "level"}))


def contrastes() -> tuple[pd.DataFrame, float]:
    """Tabla news/noise por área (panel ajustado) y beta de México en bruto."""
    panel, _ = _ms_panel_vintages()
    if panel is None:
        raise FileNotFoundError(f"falta {_MS_VINTAGES} en data_curso/")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = panel.news_or_noise_panel(hac_lags="auto", min_obs=MIN_OBS)
        bruto = panel_bruto(["MEX"]).news_or_noise("MEX", hac_lags="auto")
    return tab, float(bruto.beta_on_preliminary)


def cifras(tab: pd.DataFrame, beta_mex_bruto: float) -> dict:
    """Lo que la lámina escribe con letra; las guardias saltan si deja de ser cierto."""
    ok = tab[tab["ok"]]
    paises = ok[~ok["country"].isin(_MS_AGREGADOS)]   # la zona euro no es un país
    fila = ok.set_index("country")
    c = dict(
        areas=len(ok), paises=len(paises),
        negativos=int((paises["beta_on_preliminary"] < 0).sum()),
        veredictos=ok["verdict"].value_counts().to_dict(),
        beta_usa=float(fila.loc["USA", "beta_on_preliminary"]),
        beta_esp=float(fila.loc["ESP", "beta_on_preliminary"]),
        beta_mex=float(fila.loc["MEX", "beta_on_preliminary"]),
        p_mex=float(fila.loc["MEX", "p_beta_on_preliminary"]),
        beta_mex_bruto=beta_mex_bruto,
    )
    assert (c["areas"], c["paises"], c["negativos"]) == (42, 41, 33), c
    assert c["veredictos"] == {"noise": 14, "news": 12, "indeterminate": 12, "neither": 4}, c
    for clave, valor in (("beta_usa", -0.097), ("beta_esp", -0.040), ("beta_mex", 0.045),
                         ("p_mex", 0.56), ("beta_mex_bruto", -0.31)):
        decimales = len(str(valor).split(".")[1])
        assert abs(c[clave] - valor) <= 0.5 * 10 ** -decimales, (clave, c[clave], valor)
    return c


def figura(tab: pd.DataFrame) -> None:
    """Las 42 áreas en dos columnas, de la pendiente más negativa a la más positiva."""
    setup_style()
    bosque = tab[tab["ok"]].sort_values("beta_on_preliminary").reset_index(drop=True)
    lo = bosque["beta_on_preliminary"] - 1.96 * bosque["se_beta_on_preliminary"]
    hi = bosque["beta_on_preliminary"] + 1.96 * bosque["se_beta_on_preliminary"]
    holgura = 0.05 * (hi.max() - lo.min())
    mediana = float(bosque["beta_on_preliminary"].median())
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=LAMINA["completa"], layout="constrained")
    for j, ax in enumerate(axes):
        tramo = bosque.iloc[j * FILAS:(j + 1) * FILAS]
        yf = np.arange(len(tramo))
        for veredicto, (mk, col) in MARCA.items():
            m = (tramo["verdict"] == veredicto).to_numpy()
            if not m.any():
                continue
            ax.errorbar(tramo["beta_on_preliminary"].to_numpy()[m], yf[m],
                        xerr=1.96 * tramo["se_beta_on_preliminary"].to_numpy()[m],
                        fmt=mk, color=col, ecolor=SPINE, elinewidth=1.0, capsize=1.8,
                        ms=4.2, lw=0)
        ax.axvline(0, color=TINTA, ls="--", lw=1.3)
        ax.axvline(mediana, color=SPINE, ls=":", lw=1.3)
        ax.set_yticks(yf)
        ax.set_yticklabels([c + (" *" if c in _MS_AGREGADOS else "") for c in tramo["country"]],
                           fontsize=6.5)
        for i, c in enumerate(tramo["country"]):
            if c in ("USA", "MEX", "ESP"):
                ax.get_yticklabels()[i].set_fontweight("bold")
        ax.set_ylim(-0.8, FILAS - 0.2)
        ax.set_xlim(lo.min() - holgura, hi.max() + holgura)

    # Cada veredicto se nombra a la altura de su fila central, pegado al margen izquierdo.
    for veredicto in MARCA:
        filas = np.flatnonzero((bosque["verdict"] == veredicto).to_numpy())
        if not len(filas):
            continue
        i0 = int(filas[len(filas) // 2])
        axes[i0 // FILAS].annotate(f"{NOMBRE[veredicto]} ({len(filas)})", xy=(0.015, i0 % FILAS),
                                   xycoords=("axes fraction", "data"), ha="left", va="center",
                                   color=NOTA, fontsize="small")
    fig.supxlabel("$\\hat{\\beta}$ en $r_t = \\alpha + \\beta\\, y^p_t + "
                  "\\varepsilon_t$  (IC 95%, Newey–West; * zona euro)")
    guardar(fig, "nb/fig_mankiw_shapiro_cross_country.pdf")


def main() -> dict:
    tab, beta_mex_bruto = contrastes()
    c = cifras(tab, beta_mex_bruto)
    v = c["veredictos"]
    print(f"México: beta sobre el preliminar {c['beta_mex_bruto']:+.2f} en bruto y "
          f"{c['beta_mex']:+.3f} (p = {c['p_mex']:.2f}) con el filtro")
    print(f"beta < 0 en {c['negativos']} de {c['paises']} países; EUA {c['beta_usa']:+.3f}, "
          f"ESP {c['beta_esp']:+.3f}")
    print(f"Veredictos en {c['areas']} áreas: ruido {v['noise']}, noticia {v['news']}, "
          f"indeterminado {v['indeterminate']}, ninguno {v['neither']}")
    figura(tab)
    return c


if __name__ == "__main__":
    main()
